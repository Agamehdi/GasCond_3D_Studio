# -*- coding: utf-8 -*-
"""
Gas-Condensate Sector Model — simulation core
==============================================
Synthetic (non-proprietary) full-physics screening engine for a multi-well
gas-condensate sector model:

* Corner-point style, curvilinear (non-rectangular) grid that follows a curved,
  double-plunging, asymmetric anticline with a saddle.
* Faults with along-strike throw taper and hanging-wall drag; cross-fault
  connections are built from layer juxtaposition (NNCs) with a transmissibility
  multiplier, so partially/fully sealing compartments are honoured.
* Wet-gas ("vaporised oil", Rv) + live condensate (Rs) modified black-oil PVT
  with water; Papay z-factor, Lee-Gonzalez-Eakin gas viscosity.
* IMPES: implicit pressure (volume-balance / partial-volume formulation),
  explicit component (gas, condensate, water) transport with phase-potential
  upwinding and gravity; adaptive time stepping (dp, CFL, dS limits).
* Condensate banking is NOT imposed: it emerges from mass conservation —
  gas flowing into a cell below dew point carries more vaporised condensate
  than the cell can hold, so liquid accumulates above the static (CCE) dropout.
* Optional capillary-number (velocity stripping) relative-permeability effect.
* Producers (gas-rate or BHP control), gas injectors (cycling) and water
  injectors (rate control with BHP limit). Numerical edge aquifer.

All internal units are SI (Pa, m, m3, s). Surface volumes in sm3.
"""

import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

PSI = 6894.757293168
BAR = 1.0e5
MD = 9.869233e-16
CP = 1.0e-3
DAY = 86400.0
G_ACC = 9.80665
SM3_PER_SCF = 0.028316846592
SM3_PER_STB = 0.158987294928
P_SC = 101325.0
T_SC = 288.706  # 60 F


# =============================================================================
# Utilities
# =============================================================================
def smooth_field(u, v, seed, n_modes=6, kmax=4.0, amp=1.0):
    """Cheap smooth random field from random Fourier modes (deterministic)."""
    rng = np.random.default_rng(seed)
    f = np.zeros_like(u, dtype=float)
    for _ in range(n_modes):
        kx, ky = rng.uniform(0.5, kmax, 2) * np.pi
        ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
        a = rng.normal(0.0, 1.0)
        f += a * np.cos(kx * u + ph1) * np.cos(ky * v + ph2)
    f /= max(np.std(f), 1e-12)
    return amp * f


def refined_nodes(n_cells, centres, factor, width):
    """Tartan refinement: node positions on [0,1] denser around 'centres'."""
    if n_cells < 1:
        raise ValueError("need at least one cell")
    s = np.linspace(0.0, 1.0, 4001)
    dens = np.ones_like(s)
    if factor > 1.0 and len(centres):
        for c in centres:
            dens += (factor - 1.0) * np.exp(-((s - c) / max(width, 1e-4)) ** 2)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(s))])
    cdf /= cdf[-1]
    return np.interp(np.linspace(0.0, 1.0, n_cells + 1), cdf, s)


# =============================================================================
# PVT
# =============================================================================
class PVT:
    """Tabulated wet-gas / live-condensate / water PVT (SI)."""

    def __init__(self, gas_sg, temp_f, pdew_pa, cgr_stb_mmscf, rv_min_frac,
                 rv_exp, rs_at_dew_scf_stb, mu_o_cp, api, bw, cw_1psi,
                 mu_w_cp, p_max_pa):
        self.gas_sg = gas_sg
        self.T_K = (temp_f - 32.0) * 5.0 / 9.0 + 273.15
        self.T_R = temp_f + 459.67
        self.pdew = pdew_pa
        self.rv_init = cgr_stb_mmscf * SM3_PER_STB / (1.0e6 * SM3_PER_SCF)
        self.rv_min_frac = rv_min_frac
        self.rv_exp = rv_exp
        self.rs_dew = rs_at_dew_scf_stb * SM3_PER_SCF / SM3_PER_STB
        self.mu_o = mu_o_cp * CP
        self.mu_w = mu_w_cp * CP
        self.bw_ref = bw
        self.cw = cw_1psi / PSI
        self.p_ref = pdew_pa
        sg_o = 141.5 / (131.5 + api)
        self.rho_o_sc = 999.0 * sg_o
        self.rho_g_sc = 1.2232 * gas_sg
        self.rho_w_sc = 1030.0

        self.p_tab = np.linspace(0.5 * BAR, max(p_max_pa, pdew_pa) * 1.4, 600)
        p_psia = self.p_tab / PSI
        # Sutton pseudo-criticals (condensate gas)
        tpc = 169.2 + 349.5 * gas_sg - 74.0 * gas_sg ** 2
        ppc = 756.8 - 131.0 * gas_sg - 3.6 * gas_sg ** 2
        tpr = self.T_R / tpc
        ppr = p_psia / ppc
        z = 1.0 - 3.52 * ppr / 10 ** (0.9813 * tpr) + 0.274 * ppr ** 2 / 10 ** (0.8157 * tpr)
        z = np.clip(z, 0.25, 2.5)
        self.z_tab = z
        self.bg_tab = (P_SC / self.p_tab) * z * self.T_K / T_SC  # rm3/sm3
        # Lee-Gonzalez-Eakin viscosity (cP)
        mg = 28.97 * gas_sg
        rho_gcc = (p_psia * mg / (z * 10.7316 * self.T_R)) * 0.0160185  # g/cc
        K = (9.4 + 0.02 * mg) * self.T_R ** 1.5 / (209.0 + 19.0 * mg + self.T_R)
        X = 3.5 + 986.0 / self.T_R + 0.01 * mg
        Y = 2.4 - 0.2 * X
        self.mug_tab = 1e-4 * K * np.exp(X * rho_gcc ** Y) * CP
        # Saturated Rv (vaporised condensate) and Rs (dissolved gas in condensate)
        pr = np.clip(self.p_tab / pdew_pa, 0.0, 1.0)
        self.rv_tab = self.rv_init * (rv_min_frac + (1.0 - rv_min_frac) * pr ** rv_exp)
        self.rs_tab = self.rs_dew * pr ** 0.85
        self.bo_tab = 1.0 + 0.0036 * self.rs_tab   # rm3/sm3 (Standing-like)

    # ---- table lookups ----
    def bg(self, p):
        return np.interp(p, self.p_tab, self.bg_tab)

    def mug(self, p):
        return np.interp(p, self.p_tab, self.mug_tab)

    def rv(self, p):
        return np.interp(p, self.p_tab, self.rv_tab)

    def rs(self, p):
        return np.interp(p, self.p_tab, self.rs_tab)

    def bo(self, p):
        return np.interp(p, self.p_tab, self.bo_tab)

    def bw(self, p):
        return self.bw_ref * (1.0 - self.cw * (p - self.p_ref))

    def flash(self, p, Ng, No, Nw):
        """Split surface component volumes into phases at pressure p.

        Returns dict with reservoir phase volumes, partial volumes, Rv/Rs of
        the phases actually present, FVFs, and the oil/gas surface amounts.
        """
        Bg, Bo, Bw = self.bg(p), self.bo(p), self.bw(p)
        Rv, Rs = self.rv(p), self.rs(p)
        den = np.maximum(1.0 - Rs * Rv, 1e-6)
        G = (Ng - Rs * No) / den
        L = (No - Rv * Ng) / den
        rv_v = Rv.copy()
        rs_l = Rs.copy()
        vg = (Bg - Bo * Rv) / den
        vo = (Bo - Bg * Rs) / den
        gas_only = L < 0.0
        liq_only = (G < 0.0) & ~gas_only
        G = np.where(gas_only, Ng, G)
        L = np.where(gas_only, 0.0, L)
        rv_v = np.where(gas_only, No / np.maximum(Ng, 1e-30), rv_v)
        vg = np.where(gas_only, Bg, vg)
        vo = np.where(gas_only, 0.0, vo)
        G = np.where(liq_only, 0.0, G)
        L = np.where(liq_only, No, L)
        rs_l = np.where(liq_only, Ng / np.maximum(No, 1e-30), rs_l)
        vg = np.where(liq_only, 0.0, vg)
        vo = np.where(liq_only, Bo, vo)
        G = np.maximum(G, 0.0)
        L = np.maximum(L, 0.0)
        Vg, Vo, Vw = Bg * G, Bo * L, Bw * Nw
        return dict(Vg=Vg, Vo=Vo, Vw=Vw, Vf=Vg + Vo + Vw, vg=vg, vo=vo, vw=Bw,
                    Bg=Bg, Bo=Bo, Bw=Bw, rv=rv_v, rs=rs_l, G=G, L=L)

    def cce_liquid_fraction(self, p, rv0=None):
        """Constant-composition-expansion liquid volume fraction of HC volume."""
        rv0 = self.rv_init if rv0 is None else rv0
        p = np.atleast_1d(np.asarray(p, float))
        Ng = np.ones_like(p)
        fl = self.flash(p, Ng, rv0 * Ng, np.zeros_like(p))
        return fl["Vo"] / np.maximum(fl["Vo"] + fl["Vg"], 1e-30)


# =============================================================================
# Relative permeability
# =============================================================================
def relperm(Sg, So, Sw, rp, X=None):
    """Three-phase Corey (gas / condensate / water).

    rp: dict with swc, scc, sgc, sgr, ng, no, nw, krg_end, kro_end, krw_end.
    X : optional capillary-number immiscibility factor (1 = immiscible curves,
        0 = straight-line miscible curves). Implements velocity stripping.
    """
    swc, scc, sgc, sgr = rp["swc"], rp["scc"], rp["sgc"], rp["sgr"]
    ng, no, nw = rp["ng"], rp["no"], rp["nw"]
    kge, koe, kwe = rp["krg_end"], rp["kro_end"], rp["krw_end"]
    if X is not None:
        scc = scc * X
        sgc = sgc * X
        ng = 1.0 + (ng - 1.0) * X
        no = 1.0 + (no - 1.0) * X
        kge = X * kge + (1.0 - X) * 1.0
        koe = X * koe + (1.0 - X) * 1.0
    # gas trapping by water invasion
    winv = np.clip((Sw - swc) / max(1.0 - swc - sgr, 1e-6), 0.0, 1.0)
    sg_crit = sgc + (sgr - sgc) * winv
    mob_hc = np.maximum(1.0 - swc - scc - sgc, 1e-6)
    sgs = np.clip((Sg - sg_crit) / mob_hc, 0.0, 1.0)
    sos = np.clip((So - scc) / mob_hc, 0.0, 1.0)
    sws = np.clip((Sw - swc) / max(1.0 - swc - sgr, 1e-6), 0.0, 1.0)
    krg = kge * sgs ** ng
    kro = koe * sos ** no
    krw = kwe * sws ** nw
    return krg, kro, krw


# =============================================================================
# Grid
# =============================================================================
def build_grid(gp, wells, faults):
    """Build a curvilinear corner-point grid of an anticline with faults.

    gp: geometry parameters dict. wells: list of well dicts (u, v used for
    refinement). faults: list of fault dicts (u1,v1,u2,v2,throw,down,tm,active).
    """
    ni, nj, nk = int(gp["ni"]), int(gp["nj"]), int(gp["nk"])
    L, W = gp["length_m"], gp["width_m"]
    act_wells = [w for w in wells if w.get("active", True)]
    u_n = refined_nodes(ni, [w["u"] for w in act_wells], gp["refine_factor"], gp["refine_width"])
    v_n = refined_nodes(nj, [w["v"] for w in act_wells], gp["refine_factor"], gp["refine_width"] * L / W)
    UU, VV = np.meshgrid(u_n, v_n, indexing="ij")  # (ni+1, nj+1)

    # ---- curvilinear map geometry: curved (banana) axis, shear, rotation ----
    s_n = 2.0 * UU - 1.0
    a = (UU - 0.5) * L
    b = (VV - 0.5) * W
    x = a + gp["shear"] * b
    y = b + gp["axis_bend_m"] * (1.0 - s_n ** 2)
    th = math.radians(gp["azimuth_deg"])
    X = x * math.cos(th) - y * math.sin(th)
    Y = x * math.sin(th) + y * math.cos(th)
    X -= X.min()
    Y -= Y.min()

    # ---- base structure (top reservoir) on nodes ----
    def structure(u, v):
        s = 2.0 * u - 1.0
        t = 2.0 * v - 1.0
        asym = gp["asymmetry"]
        t_eff = np.where(t > 0, t * (1.0 + asym), t * (1.0 - asym))
        dome = 1.0 - np.exp(-((s / gp["sigma_axis"]) ** 2 + (t_eff / gp["sigma_cross"]) ** 2))
        saddle = gp["saddle_m"] * np.exp(-((s - gp["saddle_pos"]) / 0.16) ** 2) * np.exp(-(t / 0.7) ** 2)
        rough = smooth_field(u, v, gp["seed"], amp=gp["roughness_m"])
        return gp["crest_depth_m"] + gp["relief_m"] * dome + saddle + rough

    base_top = structure(UU, VV)
    thick_n = gp["thickness_m"] * (1.0 + gp["thinning"] * (np.abs(2 * VV - 1) ** 2)) \
        * (1.0 + 0.08 * smooth_field(UU, VV, gp["seed"] + 7))
    thick_n = np.maximum(thick_n, 0.2 * gp["thickness_m"])

    # ---- faults: side of each column (cell centre, logical-metre coords) ----
    uc = 0.5 * (u_n[1:] + u_n[:-1])
    vc = 0.5 * (v_n[1:] + v_n[:-1])
    UC, VC = np.meshgrid(uc, vc, indexing="ij")
    act_faults = [f for f in faults if f.get("active", True)]

    def fault_geom(f, u, v):
        p1 = np.array([f["u1"] * L, f["v1"] * W])
        p2 = np.array([f["u2"] * L, f["v2"] * W])
        d = p2 - p1
        ln = max(np.hypot(*d), 1e-9)
        tvec = d / ln
        nvec = np.array([-tvec[1], tvec[0]])
        rx, ry = u * L - p1[0], v * W - p1[1]
        par = (rx * tvec[0] + ry * tvec[1]) / ln
        perp = rx * nvec[0] + ry * nvec[1]
        return par, perp

    def taper(par):
        x = np.clip(2.0 * par - 1.0, -1.0, 1.0)
        return np.where((par >= 0) & (par <= 1), (1.0 - x ** 2) ** 0.5, 0.0) ** 0.6

    sides = []  # per fault, (ni,nj) array of +1 / -1
    for f in act_faults:
        _, perp_c = fault_geom(f, UC, VC)
        sides.append(np.where(perp_c >= 0, 1, -1))

    # displacement evaluated at each cell's 4 corner nodes with the cell's side
    corner_idx = [(0, 0), (1, 0), (1, 1), (0, 1)]  # c0..c3 offsets
    top_c = np.zeros((ni, nj, 4))
    thk_c = np.zeros((ni, nj, 4))
    for c, (di, dj) in enumerate(corner_idx):
        Un = UU[di:di + ni, dj:dj + nj]
        Vn = VV[di:di + ni, dj:dj + nj]
        z = base_top[di:di + ni, dj:dj + nj].copy()
        for f, sd in zip(act_faults, sides):
            par, perp = fault_geom(f, Un, Vn)
            down_side = 1 if f.get("down", "A") == "A" else -1
            drag = np.exp(-np.abs(perp) / max(gp["fault_drag_m"], 1.0))
            disp = f["throw"] * taper(par) * (0.35 + 0.65 * drag)
            z += np.where(sd == down_side, disp, 0.0)
        top_c[:, :, c] = z
        thk_c[:, :, c] = thick_n[di:di + ni, dj:dj + nj]

    # ---- layering ----
    lf = np.asarray(gp["layer_frac"], float)[:nk]
    if len(lf) < nk:
        lf = np.concatenate([lf, np.ones(nk - len(lf))])
    lf = lf / lf.sum()
    cum = np.concatenate([[0.0], np.cumsum(lf)])
    ztop = top_c[:, :, None, :] + cum[None, None, :-1, None] * thk_c[:, :, None, :]
    zbot = top_c[:, :, None, :] + cum[None, None, 1:, None] * thk_c[:, :, None, :]

    # ---- areal geometry per column ----
    cx = np.stack([X[di:di + ni, dj:dj + nj] for di, dj in corner_idx], axis=-1)
    cy = np.stack([Y[di:di + ni, dj:dj + nj] for di, dj in corner_idx], axis=-1)
    area = 0.5 * np.abs(
        sum(cx[..., k] * cy[..., (k + 1) % 4] - cx[..., (k + 1) % 4] * cy[..., k] for k in range(4)))
    xc = cx.mean(-1)
    yc = cy.mean(-1)
    dx = 0.5 * (np.hypot(cx[..., 1] - cx[..., 0], cy[..., 1] - cy[..., 0])
                + np.hypot(cx[..., 2] - cx[..., 3], cy[..., 2] - cy[..., 3]))
    dy = 0.5 * (np.hypot(cx[..., 3] - cx[..., 0], cy[..., 3] - cy[..., 0])
                + np.hypot(cx[..., 2] - cx[..., 1], cy[..., 2] - cy[..., 1]))

    h = (zbot - ztop).mean(-1)                      # (ni,nj,nk)
    dcen = 0.5 * (ztop + zbot).mean(-1)

    # ---- properties: layer-cake + correlated lateral heterogeneity ----
    rng_seed = gp["seed"]
    kmult = np.asarray(gp["layer_kmult"], float)[:nk]
    if len(kmult) < nk:
        kmult = np.concatenate([kmult, np.ones(nk - len(kmult))])
    phimult = np.asarray(gp["layer_phimult"], float)[:nk]
    if len(phimult) < nk:
        phimult = np.concatenate([phimult, np.ones(nk - len(phimult))])
    kh = np.zeros((ni, nj, nk))
    phi = np.zeros((ni, nj, nk))
    for k in range(nk):
        g = smooth_field(UC, VC, rng_seed + 31 * (k + 1), n_modes=8, kmax=6.0)
        kh[:, :, k] = gp["k_md"] * kmult[k] * np.exp(gp["sigma_lnk"] * g - 0.5 * gp["sigma_lnk"] ** 2)
        phi[:, :, k] = np.clip(gp["phi"] * phimult[k] * (1.0 + 0.25 * gp["sigma_lnk"] * g), 0.03, 0.40)
    kz = kh * gp["kvkh"]

    # ---- active cells: irregular outline + water-leg cut-off ----
    s_c = 2 * UC - 1
    t_c = 2 * VC - 1
    rad = 0.93 + 0.07 * smooth_field(UC, VC, rng_seed + 99, n_modes=5, kmax=3.0)
    inside = (s_c ** 2 + t_c ** 2 * 1.0) <= rad ** 2
    shallow = ztop.min(-1) <= gp["gwc_m"] + gp["water_leg_m"]
    active = inside[:, :, None] & shallow & (h > 0.05)

    # ---- fault blocks label ----
    if sides:
        code = np.zeros((ni, nj), int)
        for n_, sd in enumerate(sides):
            code += ((sd > 0).astype(int)) << n_
        _, block = np.unique(code, return_inverse=True)
        block = block.reshape(ni, nj)
    else:
        block = np.zeros((ni, nj), int)

    # ---- index maps ----
    nact = int(active.sum())
    idx = -np.ones((ni, nj, nk), int)
    idx[active] = np.arange(nact)

    # ---- connections ----
    ci, cj, T, isf = [], [], [], []
    fault_segments = []  # (x0,y0,x1,y1) for plotting
    fault_face_tm = {}

    def half_T(k_arr, area_f, dist):
        return k_arr * area_f / np.maximum(dist, 1e-3)

    # direction I: column (i,j) -> (i+1,j); A corners c1,c2 ; B corners c0,c3
    # direction J: column (i,j) -> (i,j+1); A corners c3,c2 ; B corners c0,c1
    for direc in ("I", "J"):
        if direc == "I":
            A_sl = (slice(0, ni - 1), slice(None))
            B_sl = (slice(1, ni), slice(None))
            ca, cb = (1, 2), (0, 3)
        else:
            A_sl = (slice(None), slice(0, nj - 1))
            B_sl = (slice(None), slice(1, nj))
            ca, cb = (3, 2), (0, 1)
        # edge geometry (shared nodes)
        ex0, ey0 = cx[A_sl][..., ca[0]], cy[A_sl][..., ca[0]]
        ex1, ey1 = cx[A_sl][..., ca[1]], cy[A_sl][..., ca[1]]
        elen = np.hypot(ex1 - ex0, ey1 - ey0)
        mx, my = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        dA = np.hypot(xc[A_sl] - mx, yc[A_sl] - my)
        dB = np.hypot(xc[B_sl] - mx, yc[B_sl] - my)
        # fault crossing & multiplier
        tm = np.ones_like(elen)
        crossing = np.zeros_like(elen, bool)
        um = 0.5 * (UC[A_sl] + UC[B_sl])
        vm = 0.5 * (VC[A_sl] + VC[B_sl])
        for f, sd in zip(act_faults, sides):
            par, _ = fault_geom(f, um, vm)
            cr = (sd[A_sl] != sd[B_sl]) & (taper(par) > 1e-3)
            crossing |= cr
            tm = np.where(cr, tm * f["tm"], tm)
        # face depth intervals (per layer), face-averaged on each side
        za_t = 0.5 * (ztop[A_sl][..., ca[0]] + ztop[A_sl][..., ca[1]])
        za_b = 0.5 * (zbot[A_sl][..., ca[0]] + zbot[A_sl][..., ca[1]])
        zb_t = 0.5 * (ztop[B_sl][..., cb[0]] + ztop[B_sl][..., cb[1]])
        zb_b = 0.5 * (zbot[B_sl][..., cb[0]] + zbot[B_sl][..., cb[1]])
        ia, ja = np.meshgrid(np.arange(ni)[A_sl[0]], np.arange(nj)[A_sl[1]], indexing="ij")
        ib, jb = np.meshgrid(np.arange(ni)[B_sl[0]], np.arange(nj)[B_sl[1]], indexing="ij")
        # normal (non-fault) k-k connections
        for k in range(nk):
            nf = ~crossing
            a_id = idx[ia, ja, k]
            b_id = idx[ib, jb, k]
            ok = nf & (a_id >= 0) & (b_id >= 0)
            if not np.any(ok):
                continue
            hA = (za_b[..., k] - za_t[..., k])
            hB = (zb_b[..., k] - zb_t[..., k])
            af = elen * 0.5 * (hA + hB)
            tA = half_T(kh[A_sl][..., k], af, dA)
            tB = half_T(kh[B_sl][..., k], af, dB)
            tt = tA * tB / np.maximum(tA + tB, 1e-30)
            ci.append(a_id[ok]); cj.append(b_id[ok]); T.append(tt[ok]); isf.append(np.zeros(ok.sum(), bool))
        # fault NNCs via juxtaposition overlap
        fi = np.argwhere(crossing)
        for (p, q) in fi:
            if active[ia[p, q], ja[p, q]].any() or active[ib[p, q], jb[p, q]].any():
                fault_segments.append((ex0[p, q], ey0[p, q], ex1[p, q], ey1[p, q], tm[p, q]))
            for ka in range(nk):
                a_id = idx[ia[p, q], ja[p, q], ka]
                if a_id < 0:
                    continue
                for kb in range(nk):
                    b_id = idx[ib[p, q], jb[p, q], kb]
                    if b_id < 0:
                        continue
                    ov = min(za_b[p, q, ka], zb_b[p, q, kb]) - max(za_t[p, q, ka], zb_t[p, q, kb])
                    if ov <= 0.01:
                        continue
                    af = elen[p, q] * ov
                    tA = kh[ia[p, q], ja[p, q], ka] * af / max(dA[p, q], 1e-3)
                    tB = kh[ib[p, q], jb[p, q], kb] * af / max(dB[p, q], 1e-3)
                    tt = tm[p, q] * tA * tB / max(tA + tB, 1e-30)
                    ci.append(np.array([a_id])); cj.append(np.array([b_id]))
                    T.append(np.array([tt])); isf.append(np.array([True]))
    # vertical
    for k in range(nk - 1):
        a_id = idx[:, :, k]
        b_id = idx[:, :, k + 1]
        ok = (a_id >= 0) & (b_id >= 0)
        tA = kz[:, :, k] * area / np.maximum(0.5 * h[:, :, k], 1e-3)
        tB = kz[:, :, k + 1] * area / np.maximum(0.5 * h[:, :, k + 1], 1e-3)
        tt = tA * tB / np.maximum(tA + tB, 1e-30)
        ci.append(a_id[ok]); cj.append(b_id[ok]); T.append(tt[ok]); isf.append(np.zeros(ok.sum(), bool))

    ci = np.concatenate(ci).astype(int)
    cj = np.concatenate(cj).astype(int)
    T = np.concatenate(T) * MD  # k in mD -> m2  (T in m3)
    isf = np.concatenate(isf)

    # ---- active cell vectors ----
    I, J, K = np.nonzero(active)
    Vb = area[I, J] * h[I, J, K]
    pv0 = Vb * phi[I, J, K]
    depth = dcen[I, J, K]

    # water-leg / boundary cells for numerical aquifer
    nb = np.zeros((ni, nj), bool)
    col_act = active.any(-1)
    pad = np.pad(col_act, 1, constant_values=False)
    nb = col_act & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    edge_cell = nb[I, J]

    return dict(
        ni=ni, nj=nj, nk=nk, u_n=u_n, v_n=v_n, X=X, Y=Y, cx=cx, cy=cy, xc=xc, yc=yc,
        area=area, dx=dx, dy=dy, ztop=ztop, zbot=zbot, h=h, dcen=dcen, kh=kh, kz=kz, phi=phi,
        active=active, idx=idx, I=I, J=J, K=K, nact=nact, Vb=Vb, pv0=pv0, depth=depth,
        ci=ci, cj=cj, T=T, is_fault=isf, fault_segments=fault_segments, block=block,
        edge_cell=edge_cell, UC=UC, VC=VC, layer_frac=lf, n_faults=len(act_faults),
    )


def locate_wells(grid, wells, rw_m):
    """Attach completion cells and Peaceman WI to each well (copy)."""
    out = []
    u_n, v_n = grid["u_n"], grid["v_n"]
    for w in wells:
        w = dict(w)
        i = int(np.clip(np.searchsorted(u_n, w["u"]) - 1, 0, grid["ni"] - 1))
        j = int(np.clip(np.searchsorted(v_n, w["v"]) - 1, 0, grid["nj"] - 1))
        k1 = int(np.clip(w["k_top"] - 1, 0, grid["nk"] - 1))
        k2 = int(np.clip(w["k_bot"] - 1, k1, grid["nk"] - 1))
        cells, wis, ks = [], [], []
        for k in range(k1, k2 + 1):
            c = grid["idx"][i, j, k]
            if c < 0:
                continue
            dxx, dyy = grid["dx"][i, j], grid["dy"][i, j]
            r0 = 0.14 * math.hypot(dxx, dyy)
            kk = grid["kh"][i, j, k] * MD
            hh = grid["h"][i, j, k]
            wi = 2.0 * math.pi * kk * hh / max(math.log(r0 / rw_m) + w.get("skin", 0.0), 0.05)
            cells.append(c); wis.append(wi); ks.append(k)
        w.update(i=i, j=j, cells=np.array(cells, int), WI=np.array(wis), ks=ks,
                 x=float(grid["xc"][i, j]), y=float(grid["yc"][i, j]))
        out.append(w)
    return out


# =============================================================================
# Simulator
# =============================================================================
class Simulator:
    def __init__(self, grid, pvt, rp, wells, sp_):
        self.g = grid
        self.pvt = pvt
        self.rp = rp
        self.sp = sp_
        self.wells = wells
        n = grid["nact"]
        self.n = n
        g = grid
        self.ci, self.cj, self.T = g["ci"], g["cj"], g["T"]
        self.dD = g["depth"][self.cj] - g["depth"][self.ci]
        self.cr = sp_["cr_1psi"] / PSI
        pv = g["pv0"].copy()
        # numerical aquifer on edge cells in water leg
        self.aq_mask = g["edge_cell"] & (g["depth"] > sp_["gwc_m"])
        pv[self.aq_mask] *= sp_["aquifer_pv_mult"]
        self.pv_ref = pv
        self.p_ref = sp_["p_init_pa"]
        # face area per connection for velocity (approx)
        self._init_state()
        self.Nc_X = np.ones(n)

    # ---------------------------------------------------------------- init
    def _init_state(self):
        g, pvt, sp_ = self.g, self.pvt, self.sp
        D = g["depth"]
        gwc = sp_["gwc_m"]
        p0 = sp_["p_init_pa"]   # at GWC
        # hydrostatic: integrate in depth with iterated gas density
        p = np.where(D < gwc, p0, p0 + pvt.rho_w_sc / pvt.bw_ref * G_ACC * (D - gwc))
        for _ in range(4):
            rho_g = (pvt.rho_g_sc + pvt.rv_init * pvt.rho_o_sc) / pvt.bg(p)
            p = np.where(D < gwc, p0 + rho_g * G_ACC * (D - gwc), p)
        self.p = p
        Vp = self.vp(p)
        gas = D < gwc
        swc = self.rp["swc"]
        Sw = np.where(gas, swc, 1.0)
        Bg = pvt.bg(p)
        rv0 = np.minimum(pvt.rv_init, np.where(p >= pvt.pdew, pvt.rv_init, pvt.rv(p)))
        self.Ng = np.where(gas, Vp * (1 - Sw) / Bg, 0.0)
        self.No = self.Ng * rv0
        self.Nw = Vp * Sw / pvt.bw(p)
        self.rv0 = np.where(gas, rv0, pvt.rv_init)
        self.N0 = (self.Ng.sum(), self.No.sum(), self.Nw.sum())
        self.state = pvt.flash(self.p, self.Ng, self.No, self.Nw)

    def vp(self, p):
        return self.pv_ref * (1.0 + self.cr * (p - self.p_ref))

    # ---------------------------------------------------------------- props
    def phase_props(self, p, fl):
        pvt = self.pvt
        Vf = np.maximum(fl["Vf"], 1e-30)
        Sg, So, Sw = fl["Vg"] / Vf, fl["Vo"] / Vf, fl["Vw"] / Vf
        X = self.Nc_X if self.sp.get("nc_effect") else None
        krg, kro, krw = relperm(Sg, So, Sw, self.rp, X)
        mug = pvt.mug(p)
        lam = np.vstack([krg / mug, kro / pvt.mu_o, krw / pvt.mu_w])
        rho = np.vstack([
            (pvt.rho_g_sc + fl["rv"] * pvt.rho_o_sc) / fl["Bg"],
            (pvt.rho_o_sc + fl["rs"] * pvt.rho_g_sc) / fl["Bo"],
            pvt.rho_w_sc / fl["Bw"],
        ])
        # xi[c, alpha, cell]: surface component c per reservoir m3 of phase alpha
        z = np.zeros_like(p)
        xi = np.array([
            [1.0 / fl["Bg"], fl["rs"] / fl["Bo"], z],
            [fl["rv"] / fl["Bg"], 1.0 / fl["Bo"], z],
            [z, z, 1.0 / fl["Bw"]],
        ])
        vbar = np.vstack([fl["vg"], fl["vo"], fl["vw"]])
        return dict(Sg=Sg, So=So, Sw=Sw, krg=krg, kro=kro, krw=krw, lam=lam, rho=rho,
                    xi=xi, vbar=vbar, mug=mug)

    # ---------------------------------------------------------------- wells
    def well_controls(self, t, pp):
        """Explicit well control decisions -> list of dict per active well."""
        pvt = self.pvt
        ctrl = []
        for w in self.wells:
            if not w.get("active", True) or len(w["cells"]) == 0 or t < w["start_s"]:
                continue
            c = w["cells"]
            D = self.g["depth"][c]
            Dref = D.min()
            if w["type"] == "Producer":
                rho_w = float(np.mean(pp["rho"][0, c]))
                hd = rho_w * G_ACC * (D - Dref)
                PIg = w["WI"] * (pp["lam"][0, c] * pp["xi"][0, 0, c] + pp["lam"][1, c] * pp["xi"][0, 1, c])
                if w["control"] == "Gas rate" and PIg.sum() > 0:
                    pwf = (np.sum(PIg * (self.p[c] - hd)) - w["rate_si"]) / PIg.sum()
                    pwf = max(pwf, w["bhp_si"])
                else:
                    pwf = w["bhp_si"]
                ctrl.append(dict(w=w, kind="prod", pwf=pwf, pwfk=pwf + hd))
            else:
                comp = 0 if w["type"] == "Gas injector" else 2
                B = pvt.bg(self.p[c]) if comp == 0 else pvt.bw(self.p[c])
                mu = pvt.mug(self.p[c]) if comp == 0 else pvt.mu_w
                lam_t = (pp["krg"][c] + pp["kro"][c] + pp["krw"][c]) / mu
                lam_t = np.maximum(lam_t, 0.05 / mu)
                share = w["WI"] * lam_t
                share = share / share.sum()
                q = w["rate_si"] * share
                q_res = q * B
                pwfk = self.p[c] + q_res / (w["WI"] * lam_t)
                rho_inj = (pvt.rho_g_sc / B) if comp == 0 else pvt.rho_w_sc / B
                pwf_ref = float(np.mean(pwfk - rho_inj * G_ACC * (D - Dref)))
                if pwf_ref > w["bhp_si"]:
                    scale = max(w["bhp_si"] - float(np.mean(self.p[c])), 0.0) / \
                        max(pwf_ref - float(np.mean(self.p[c])), 1e-6)
                    q *= scale
                    pwf_ref = w["bhp_si"]
                ctrl.append(dict(w=w, kind="inj", comp=comp, q=q, pwf=pwf_ref))
        return ctrl

    # ---------------------------------------------------------------- step
    def step(self, t, dt):
        """Attempt one IMPES step of length dt. Returns (ok, info)."""
        pvt, sp_ = self.pvt, self.sp
        n = self.n
        p_old = self.p
        fl = self.state
        pp = self.phase_props(p_old, fl)
        ci, cj, T = self.ci, self.cj, self.T

        # partial volume / compressibility terms
        dp_eps = 2.0e3
        fl2 = pvt.flash(p_old + dp_eps, self.Ng, self.No, self.Nw)
        dVf_dp = (fl2["Vf"] - fl["Vf"]) / dp_eps
        Vp = self.vp(p_old)
        acc = self.pv_ref * self.cr - dVf_dp
        acc = np.maximum(acc, 1e-14 * self.pv_ref)

        # phase potentials & upwinding (old pressure)
        rho_f = 0.5 * (pp["rho"][:, ci] + pp["rho"][:, cj])          # (3, nc)
        grav = rho_f * G_ACC * self.dD[None, :]                           # (3, nc)
        dphi = (p_old[cj] - p_old[ci])[None, :] - grav                   # >0 : j -> i
        up = np.where(dphi > 0, cj[None, :], ci[None, :])                # upstream cell
        ph = np.arange(3)[:, None]
        Ta = T[None, :] * pp["lam"][ph, up]                               # (3, nc)
        xi_up = pp["xi"][:, ph, up]                                       # (c, 3, nc)
        vb = pp["vbar"]
        w_i = np.einsum("cn,can->an", vb[:, ci], xi_up)                   # (3,nc)
        w_j = np.einsum("cn,can->an", vb[:, cj], xi_up)
        c_i = dt * (Ta * w_i)   # coefficient in eq i for phase a
        c_j = dt * (Ta * w_j)

        diag = acc.copy()
        rhs = acc * p_old + (fl["Vf"] - Vp)
        # eq i: - sum_a c_i,a [(p_j - p_i) - grav_a]
        np.add.at(diag, ci, c_i.sum(0))
        np.add.at(diag, cj, c_j.sum(0))
        np.add.at(rhs, ci, -(c_i * grav).sum(0))
        np.add.at(rhs, cj, (c_j * grav).sum(0))
        rows = np.concatenate([ci, cj])
        cols = np.concatenate([cj, ci])
        vals = np.concatenate([-c_i.sum(0), -c_j.sum(0)])

        # wells
        ctrl = self.well_controls(t, pp)
        for cw in ctrl:
            w = cw["w"]
            c = w["cells"]
            if cw["kind"] == "prod":
                open_ = (p_old[c] > cw["pwfk"])
                coef = w["WI"] * np.einsum("an,an->n", pp["lam"][:, c],
                                           np.einsum("cn,can->an", vb[:, c], pp["xi"][:, :, c]))
                coef = dt * coef * open_
                np.add.at(diag, c, coef)
                np.add.at(rhs, c, coef * cw["pwfk"])
                cw["open"] = open_
            else:
                src = np.zeros((3, len(c)))
                src[cw["comp"]] = cw["q"]
                np.add.at(rhs, c, dt * np.einsum("cn,cn->n", vb[:, c], src))

        A = sp.csr_matrix((np.concatenate([diag, vals]),
                           (np.concatenate([np.arange(n), rows]), np.concatenate([np.arange(n), cols]))),
                          shape=(n, n))
        try:
            p_new = spla.spsolve(A, rhs)
        except Exception:
            return False, dict(reason="linear solver")
        if not np.all(np.isfinite(p_new)):
            return False, dict(reason="non-finite pressure")
        dpmax = float(np.max(np.abs(p_new - p_old)))

        # fluxes with new pressure, same upwinding
        flux = Ta * ((p_new[cj] - p_new[ci])[None, :] - grav)             # (3,nc) res m3/s into i
        comp_flux = np.einsum("can,an->cn", xi_up, flux)                  # (3,nc) into i
        dN = np.zeros((3, n))
        for c_ in range(3):
            np.add.at(dN[c_], ci, comp_flux[c_])
            np.add.at(dN[c_], cj, -comp_flux[c_])
        # outflow (res. volume) for CFL
        out_v = np.zeros(n)
        tot = flux.sum(0)
        np.add.at(out_v, ci, np.maximum(-flux, 0).sum(0))
        np.add.at(out_v, cj, np.maximum(flux, 0).sum(0))

        well_res = []
        for cw in ctrl:
            w = cw["w"]
            c = w["cells"]
            if cw["kind"] == "prod":
                q_ph = w["WI"][None, :] * pp["lam"][:, c] * np.maximum(p_new[c] - cw["pwfk"], 0.0)[None, :]
                q_ph *= cw["open"][None, :]
                q_c = np.einsum("can,an->cn", pp["xi"][:, :, c], q_ph)      # surface rates per completion
                for c_ in range(3):
                    np.add.at(dN[c_], c, -q_c[c_])
                np.add.at(out_v, c, q_ph.sum(0))
                well_res.append(dict(name=w["name"], type=w["type"], qg=q_c[0].sum(), qo=q_c[1].sum(),
                                     qw=q_c[2].sum(), bhp=cw["pwf"], qres=q_ph.sum(0)))
            else:
                np.add.at(dN[cw["comp"]], c, cw["q"])
                well_res.append(dict(name=w["name"], type=w["type"],
                                     qg=-cw["q"].sum() if cw["comp"] == 0 else 0.0, qo=0.0,
                                     qw=-cw["q"].sum() if cw["comp"] == 2 else 0.0, bhp=cw["pwf"],
                                     qres=None))
        cfl = float(np.max(out_v * dt / np.maximum(Vp, 1e-9)))

        Ng = self.Ng + dt * dN[0]
        No = self.No + dt * dN[1]
        Nw = self.Nw + dt * dN[2]
        scale = np.maximum(Vp / np.maximum(fl["Bg"], 1e-9), 1e-9)
        neg = min(float(np.min(Ng / scale)), float(np.min(No * 50 / scale)), 0.0)
        fl_new = pvt.flash(p_new, np.maximum(Ng, 0), np.maximum(No, 0), np.maximum(Nw, 0))
        Vfn = np.maximum(fl_new["Vf"], 1e-30)
        dS = float(np.max(np.abs(np.vstack([fl_new["Vg"] / Vfn - pp["Sg"],
                                             fl_new["Vo"] / Vfn - pp["So"],
                                             fl_new["Vw"] / Vfn - pp["Sw"]]))))
        info = dict(dpmax=dpmax, cfl=cfl, dS=dS, neg=neg)
        ok = (dpmax <= sp_["dp_max_pa"]) and (cfl <= sp_["cfl_max"]) and (dS <= sp_["ds_max"]) and (neg > -1e-3)
        if not ok:
            return False, info

        # accept
        self.p = p_new
        self.Ng, self.No, self.Nw = np.maximum(Ng, 0), np.maximum(No, 0), np.maximum(Nw, 0)
        self.state = fl_new
        # capillary-number factor for next step (velocity stripping)
        if sp_.get("nc_effect"):
            fa = np.zeros(n)
            areaf = T / np.maximum(1e-30, 1.0)  # placeholder not used
            gflux = np.abs(flux[0])
            np.add.at(fa, ci, gflux)
            np.add.at(fa, cj, gflux)
            g = self.g
            Iw, Jw, Kw = g["I"], g["J"], g["K"]
            a_face = np.sqrt(g["area"][Iw, Jw]) * g["h"][Iw, Jw, Kw] * 4.0
            u = fa / np.maximum(a_face, 1e-6)
            for cw, wr in zip(ctrl, well_res):
                if cw["kind"] == "prod":
                    c = cw["w"]["cells"]
                    req = np.sqrt(g["area"][Iw[c], Jw[c]] / math.pi) * 0.25
                    u[c] = np.maximum(u[c], wr["qres"] / (2 * math.pi * req * g["h"][Iw[c], Jw[c], Kw[c]]))
            Nc = pvt.mug(p_new) * u / max(sp_["ift_nm"] * 1e-3, 1e-9)
            self.Nc_X = 1.0 / (1.0 + (Nc / sp_["nc_base"]) ** sp_["nc_exp"])
        info["wells"] = well_res
        return True, info

    # ---------------------------------------------------------------- run
    def diagnostics(self):
        fl = self.state
        Vf = np.maximum(fl["Vf"], 1e-30)
        Sg, So, Sw = fl["Vg"] / Vf, fl["Vo"] / Vf, fl["Vw"] / Vf
        so_cce = self.pvt.cce_liquid_fraction(self.p, self.rv0) * (1.0 - Sw)
        so_cce = np.where(self.g["depth"] < self.sp["gwc_m"], so_cce, 0.0)
        X = self.Nc_X if self.sp.get("nc_effect") else None
        krg, _, _ = relperm(Sg, So, Sw, self.rp, X)
        return dict(p=self.p.copy(), Sg=Sg, So=So, Sw=Sw, excess=So - so_cce, krg=krg,
                    rv=fl["rv"].copy())


def run_simulation(sim, t_end_s, report_s, snap_every, dt_init_s, dt_max_s, callback=None):
    """Drive the simulator. Returns (field_rows, well_rows, snapshots, log)."""
    t = 0.0
    dt = dt_init_s
    rep_times = np.arange(report_s, t_end_s + 1e-6, report_s)
    if len(rep_times) == 0 or rep_times[-1] < t_end_s - 1e-6:
        rep_times = np.append(rep_times, t_end_s)
    field_rows, well_rows, snaps = [], [], []
    cum = dict(gp=0.0, op=0.0, wp=0.0, gi=0.0, wi=0.0)
    well_cum = {w["name"]: dict(gp=0.0, op=0.0, wp=0.0, gi=0.0, wi=0.0) for w in sim.wells}
    n_steps = 0
    n_cuts = 0
    d0 = sim.diagnostics()
    snaps.append(dict(t=0.0, **{k: d0[k] for k in ("p", "Sg", "So", "Sw", "excess", "krg")}))
    krg0 = {w["name"]: (float(np.sum(w["WI"] * d0["krg"][w["cells"]])) if len(w["cells"]) else 0.0)
            for w in sim.wells}
    for ir, tr in enumerate(rep_times):
        acc = {w["name"]: dict(gp=0.0, op=0.0, wp=0.0, gi=0.0, wi=0.0, bhp=np.nan, tt=0.0) for w in sim.wells}
        t_start = t
        while t < tr - 1e-6:
            dt_try = min(dt, tr - t, dt_max_s)
            for _ in range(12):
                ok, info = sim.step(t, dt_try)
                if ok:
                    break
                n_cuts += 1
                fac = 0.5
                if "cfl" in info:
                    r = max(info["cfl"] / sim.sp["cfl_max"], info["dpmax"] / sim.sp["dp_max_pa"],
                            info["dS"] / sim.sp["ds_max"], 1.0)
                    fac = min(0.7, 0.9 / r)
                dt_try *= fac
                if dt_try < 1.0:
                    raise RuntimeError(f"Time step collapsed at t={t/DAY:.2f} d ({info})")
            n_steps += 1
            for wr in info["wells"]:
                a = acc[wr["name"]]
                if wr["qg"] >= 0:
                    a["gp"] += wr["qg"] * dt_try
                else:
                    a["gi"] += -wr["qg"] * dt_try
                a["op"] += wr["qo"] * dt_try
                if wr["qw"] >= 0:
                    a["wp"] += wr["qw"] * dt_try
                else:
                    a["wi"] += -wr["qw"] * dt_try
                a["bhp"] = wr["bhp"]
            t += dt_try
            r = max(info["cfl"] / sim.sp["cfl_max"], info["dpmax"] / sim.sp["dp_max_pa"],
                    info["dS"] / sim.sp["ds_max"], 1e-3)
            dt = min(dt_try * min(1.5, 0.8 / r), dt_max_s)
        period = max(t - t_start, 1e-9)
        d = sim.diagnostics()
        hcpv = sim.vp(sim.p) * (1 - d["Sw"])
        tot = dict(gp=0.0, op=0.0, wp=0.0, gi=0.0, wi=0.0)
        for w in sim.wells:
            a = acc[w["name"]]
            for k in tot:
                tot[k] += a[k]
                well_cum[w["name"]][k] += a[k]
            krg_now = float(np.sum(w["WI"] * d["krg"][w["cells"]])) if len(w["cells"]) else 0.0
            so_wb = float(np.mean(d["So"][w["cells"]])) if len(w["cells"]) else np.nan
            p_wb = float(np.mean(d["p"][w["cells"]])) if len(w["cells"]) else np.nan
            well_rows.append(dict(
                t_days=t / DAY, well=w["name"], type=w["type"],
                qg=a["gp"] / period, qo=a["op"] / period, qw=a["wp"] / period,
                qgi=a["gi"] / period, qwi=a["wi"] / period, bhp=a["bhp"],
                cum_gp=well_cum[w["name"]]["gp"], cum_op=well_cum[w["name"]]["op"],
                cum_wp=well_cum[w["name"]]["wp"], cum_gi=well_cum[w["name"]]["gi"],
                cum_wi=well_cum[w["name"]]["wi"],
                krg_ratio=krg_now / krg0[w["name"]] if krg0[w["name"]] > 0 else np.nan,
                so_wellblock=so_wb, p_wellblock=p_wb,
            ))
        for k in cum:
            cum[k] += tot[k]
        gasz = sim.g["depth"] < sim.sp["gwc_m"]
        liq_in_place = float(np.sum(sim.state["L"]))
        field_rows.append(dict(
            t_days=t / DAY, qg=tot["gp"] / period, qo=tot["op"] / period, qw=tot["wp"] / period,
            qgi=tot["gi"] / period, qwi=tot["wi"] / period,
            cum_gp=cum["gp"], cum_op=cum["op"], cum_wp=cum["wp"], cum_gi=cum["gi"], cum_wi=cum["wi"],
            p_avg=float(np.sum(sim.p * hcpv) / max(np.sum(hcpv), 1e-9)),
            p_avg_gas=float(np.mean(sim.p[gasz])) if gasz.any() else np.nan,
            liq_in_place=liq_in_place, ng_in_place=float(sim.Ng.sum()), no_in_place=float(sim.No.sum()),
            mb_err_gas=(sim.Ng.sum() + cum["gp"] - cum["gi"] - sim.N0[0]) / max(sim.N0[0], 1e-9),
            mb_err_cond=(sim.No.sum() + cum["op"] - sim.N0[1]) / max(sim.N0[1], 1e-9),
            steps=n_steps, cuts=n_cuts,
        ))
        if (ir + 1) % snap_every == 0 or ir == len(rep_times) - 1:
            snaps.append(dict(t=t, **{k: d[k] for k in ("p", "Sg", "So", "Sw", "excess", "krg")}))
            if callback is not None:
                callback(t, snaps[-1], field_rows)
        elif callback is not None:
            callback(t, None, field_rows)
    return field_rows, well_rows, snaps, dict(steps=n_steps, cuts=n_cuts)


# =============================================================================
# =============================  STREAMLIT APP  ===============================
# =============================================================================

import io
import json
import time
import hashlib
import tempfile
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import animation

GAS_COLOR = "#E53935"
OIL_COLOR = "#2E7D32"
WATER_COLOR = "#1E88E5"
COND_COLOR = "#7CB342"
PRESSURE_COLOR = "#3949AB"
AUX_COLOR = "#FB8C00"
WELL_PALETTE = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#8C564B", "#E377C2",
                "#17BECF", "#BCBD22", "#FF7F0E", "#7F7F7F"]

APP_VERSION = "sector-v1"

# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
SCALAR_DEFAULTS = {
    # grid / structure
    "ni": 34, "nj": 22, "nk": 6,
    "length_m": 9000.0, "width_m": 5000.0, "azimuth_deg": 25.0, "axis_bend_m": 700.0,
    "shear": 0.08, "crest_depth_m": 3000.0, "relief_m": 220.0, "asymmetry": 0.35,
    "sigma_axis": 0.75, "sigma_cross": 0.65, "saddle_m": 25.0, "saddle_pos": 0.05,
    "roughness_m": 4.0, "thickness_m": 45.0, "thinning": 0.25, "fault_drag_m": 900.0,
    "seed": 7, "refine_factor": 5.0, "refine_width": 0.02,
    "gwc_m": 3165.0, "water_leg_m": 50.0,
    # rock
    "k_md": 60.0, "kvkh": 0.10, "phi": 0.18, "sigma_lnk": 0.5, "cr_1psi": 4.0e-6,
    # fluid
    "p_init_psi": 5300.0, "pdew_psi": 4500.0, "temp_f": 250.0, "gas_sg": 0.78,
    "cgr_stb_mmscf": 130.0, "rv_min_frac": 0.10, "rv_exp": 2.5, "rs_dew_scf_stb": 450.0,
    "mu_o_cp": 0.30, "api": 50.0, "bw": 1.02, "cw_1psi": 3.0e-6, "mu_w_cp": 0.40,
    # relperm
    "swc": 0.20, "scc": 0.20, "sgc": 0.05, "sgr": 0.25, "ng": 2.2, "no": 2.5, "nw": 2.5,
    "krg_end": 0.85, "kro_end": 0.50, "krw_end": 0.40,
    "nc_effect": False, "ift_nm": 1.0, "nc_base": 1.0e-5, "nc_exp": 0.6,
    # wells / sim
    "rw_m": 0.10, "years": 6.0, "report_days": 30.4375, "snap_every": 3, "dt_max_days": 30.0,
    "cfl_max": 0.9, "dp_max_bar": 40.0, "ds_max": 0.08, "aquifer_pv_mult": 30.0,
    "live_view": True, "live_layer": 1, "live_well": "P2", "live_zoom_m": 400.0,
    "units": "Field",
}

LAYERS_DEFAULT = pd.DataFrame({
    "Layer": [1, 2, 3, 4, 5, 6],
    "Thickness fraction": [1.0, 1.0, 0.6, 1.2, 1.0, 1.0],
    "k multiplier": [1.5, 0.7, 0.05, 2.0, 1.0, 0.6],
    "phi multiplier": [1.05, 0.95, 0.6, 1.1, 1.0, 0.9],
})

FAULTS_DEFAULT = pd.DataFrame({
    "Name": ["F1 crestal", "F2 transverse", "F3 transverse", "F4 relay"],
    "U1": [0.05, 0.40, 0.70, 0.55], "V1": [0.60, -0.10, -0.10, 0.10],
    "U2": [0.95, 0.32, 0.77, 0.62], "V2": [0.53, 1.10, 1.10, 0.45],
    "Throw m": [20.0, 35.0, 15.0, 10.0],
    "Downthrown side": ["A", "B", "A", "B"],
    "Trans. multiplier": [0.2, 0.02, 0.5, 0.3],
    "Active": [True, True, True, False],
})

WELLS_DEFAULT = pd.DataFrame({
    "Name": ["P1", "P2", "P3", "P4", "GI-1", "WI-1"],
    "Type": ["Producer", "Producer", "Producer", "Producer", "Gas injector", "Water injector"],
    "U (0-1)": [0.25, 0.50, 0.60, 0.80, 0.42, 0.50],
    "V (0-1)": [0.50, 0.47, 0.56, 0.50, 0.62, 0.22],
    "Top layer": [1, 1, 1, 1, 1, 4],
    "Bottom layer": [4, 4, 4, 4, 3, 6],
    "Control": ["Gas rate", "Gas rate", "Gas rate", "Gas rate", "Rate", "Rate"],
    "Rate (MMscf/d or stb/d)": [25.0, 25.0, 25.0, 25.0, 40.0, 8000.0],
    "BHP limit psi": [1800.0, 1800.0, 1800.0, 1800.0, 6500.0, 6500.0],
    "Skin": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    "Start (years)": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    "Active": [True, True, True, True, False, False],
})

TABLE_KEYS = {"layers": LAYERS_DEFAULT, "faults": FAULTS_DEFAULT, "wells": WELLS_DEFAULT}


def init_state():
    for k, v in SCALAR_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v
    for k, df in TABLE_KEYS.items():
        if f"{k}_base" not in st.session_state:
            st.session_state[f"{k}_base"] = df.copy()
    st.session_state.setdefault("scenarios", {})


def _js(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def build_template(tables):
    return {
        "app": "Gas-Condensate Sector Simulation Studio",
        "version": APP_VERSION,
        "parameters": {k: _js(st.session_state.get(k, v)) for k, v in SCALAR_DEFAULTS.items()},
        "tables": {k: tables[k].to_dict(orient="list") for k in TABLE_KEYS},
    }


def apply_template(payload):
    params = payload.get("parameters", {})
    n = 0
    for k in SCALAR_DEFAULTS:
        if k in params:
            st.session_state[k] = params[k]
            n += 1
    for k in TABLE_KEYS:
        if k in payload.get("tables", {}):
            st.session_state[f"{k}_base"] = pd.DataFrame(payload["tables"][k])
            st.session_state.pop(f"{k}_editor", None)
            n += 1
    if n == 0:
        raise ValueError("No recognised parameters in this JSON.")
    return n


# -----------------------------------------------------------------------------
# Unit helpers
# -----------------------------------------------------------------------------
def units(field=True):
    if field:
        return dict(
            qg=lambda x: x * DAY / SM3_PER_SCF / 1e6, qg_u="MMscf/d",
            ql=lambda x: x * DAY / SM3_PER_STB, ql_u="stb/d",
            p=lambda x: x / PSI, p_u="psi",
            cg=lambda x: x / SM3_PER_SCF / 1e9, cg_u="Bscf",
            cl=lambda x: x / SM3_PER_STB / 1e6, cl_u="MMstb",
            cgr=lambda qo, qg: (qo / SM3_PER_STB) / np.maximum(qg / SM3_PER_SCF / 1e6, 1e-12),
            cgr_u="stb/MMscf",
        )
    return dict(
        qg=lambda x: x * DAY / 1e6, qg_u="10⁶ sm³/d",
        ql=lambda x: x * DAY, ql_u="sm³/d",
        p=lambda x: x / BAR, p_u="bar",
        cg=lambda x: x / 1e9, cg_u="10⁹ sm³",
        cl=lambda x: x / 1e6, cl_u="10⁶ sm³",
        cgr=lambda qo, qg: qo / np.maximum(qg / 1e6, 1e-12), cgr_u="sm³/10⁶ sm³",
    )


# -----------------------------------------------------------------------------
# Parameter assembly
# -----------------------------------------------------------------------------
def gather_inputs(tables):
    s = st.session_state
    lay = tables["layers"]
    nk = int(s["nk"])
    lf = list(lay["Thickness fraction"].astype(float))[:nk]
    km = list(lay["k multiplier"].astype(float))[:nk]
    pm = list(lay["phi multiplier"].astype(float))[:nk]
    gp = {k: s[k] for k in ["ni", "nj", "nk", "length_m", "width_m", "azimuth_deg", "axis_bend_m",
                            "shear", "crest_depth_m", "relief_m", "asymmetry", "sigma_axis",
                            "sigma_cross", "saddle_m", "saddle_pos", "roughness_m", "thickness_m",
                            "thinning", "fault_drag_m", "seed", "refine_factor", "refine_width",
                            "gwc_m", "water_leg_m", "k_md", "kvkh", "phi", "sigma_lnk"]}
    gp.update(layer_frac=lf, layer_kmult=km, layer_phimult=pm, seed=int(s["seed"]))
    faults = []
    for _, r in tables["faults"].iterrows():
        try:
            faults.append(dict(name=str(r["Name"]), u1=float(r["U1"]), v1=float(r["V1"]),
                               u2=float(r["U2"]), v2=float(r["V2"]), throw=float(r["Throw m"]),
                               down=str(r["Downthrown side"]), tm=float(r["Trans. multiplier"]),
                               active=bool(r["Active"])))
        except (TypeError, ValueError):
            continue
    wells = []
    for _, r in tables["wells"].iterrows():
        try:
            typ = str(r["Type"])
            rate = float(r["Rate (MMscf/d or stb/d)"])
            if typ == "Water injector":
                rate_si = rate * SM3_PER_STB / DAY
            else:
                rate_si = rate * 1e6 * SM3_PER_SCF / DAY
            wells.append(dict(
                name=str(r["Name"]), type=typ, u=float(r["U (0-1)"]), v=float(r["V (0-1)"]),
                k_top=int(r["Top layer"]), k_bot=int(r["Bottom layer"]),
                control=str(r["Control"]), rate=rate, rate_si=rate_si,
                bhp=float(r["BHP limit psi"]), bhp_si=float(r["BHP limit psi"]) * PSI,
                skin=float(r["Skin"]), start=float(r["Start (years)"]),
                start_s=float(r["Start (years)"]) * 365.25 * DAY, active=bool(r["Active"]),
            ))
        except (TypeError, ValueError):
            continue
    pvt_args = dict(gas_sg=s["gas_sg"], temp_f=s["temp_f"], pdew_pa=s["pdew_psi"] * PSI,
                    cgr_stb_mmscf=s["cgr_stb_mmscf"], rv_min_frac=s["rv_min_frac"],
                    rv_exp=s["rv_exp"], rs_at_dew_scf_stb=s["rs_dew_scf_stb"], mu_o_cp=s["mu_o_cp"],
                    api=s["api"], bw=s["bw"], cw_1psi=s["cw_1psi"], mu_w_cp=s["mu_w_cp"],
                    p_max_pa=max(s["p_init_psi"], max([w["bhp"] for w in wells] + [0])) * PSI * 1.1)
    rp = {k: s[k] for k in ["swc", "scc", "sgc", "sgr", "ng", "no", "nw", "krg_end", "kro_end", "krw_end"]}
    simp = dict(cr_1psi=s["cr_1psi"], gwc_m=s["gwc_m"], p_init_pa=s["p_init_psi"] * PSI,
                aquifer_pv_mult=s["aquifer_pv_mult"], dp_max_pa=s["dp_max_bar"] * BAR,
                cfl_max=s["cfl_max"], ds_max=s["ds_max"], nc_effect=bool(s["nc_effect"]),
                ift_nm=s["ift_nm"], nc_base=s["nc_base"], nc_exp=s["nc_exp"])
    return gp, faults, wells, pvt_args, rp, simp


@st.cache_data(show_spinner=False)
def cached_grid(gp_json, wells_json, faults_json):
    return build_grid(json.loads(gp_json), json.loads(wells_json), json.loads(faults_json))


def get_grid(gp, wells, faults):
    return cached_grid(json.dumps(gp, sort_keys=True), json.dumps(wells, sort_keys=True, default=float),
                       json.dumps(faults, sort_keys=True))


# -----------------------------------------------------------------------------
# Plot helpers (matplotlib maps / sections)
# -----------------------------------------------------------------------------
def layer_polys(g, k):
    m = g["idx"][:, :, k] >= 0
    polys = np.stack([g["cx"], g["cy"]], -1)[m]
    cid = g["idx"][:, :, k][m]
    return polys, cid


def draw_map(ax, g, values, k, wells, title, cmap="viridis", vmin=None, vmax=None, rgb=None,
             cbar_label=None, show_grid=True, zoom=None, contours=None, fig=None):
    polys, cid = layer_polys(g, k)
    if rgb is not None:
        pc = PolyCollection(polys, facecolors=rgb[cid], edgecolors="k" if show_grid else "none",
                            linewidths=0.15)
    else:
        pc = PolyCollection(polys, array=values[cid], cmap=cmap, edgecolors="k" if show_grid else "none",
                            linewidths=0.15)
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    if contours is not None:
        tri = masked_tri(g)
        cols = g["active"].any(-1)
        ax.tricontour(tri, contours[cols], levels=12, colors="k", linewidths=0.6, alpha=0.6)
    for s in g["fault_segments"]:
        ax.plot([s[0], s[2]], [s[1], s[3]], color="k", lw=2.6, solid_capstyle="round")
        ax.plot([s[0], s[2]], [s[1], s[3]], color="#FFD600", lw=1.0, solid_capstyle="round")
    for n, w in enumerate(wells):
        if not w.get("active", True):
            continue
        mk = "o" if w["type"] == "Producer" else ("^" if w["type"] == "Gas injector" else "v")
        col = "white" if w["type"] == "Producer" else ("#FF5252" if w["type"] == "Gas injector" else "#40C4FF")
        ax.plot(w["x"], w["y"], mk, ms=9, mfc=col, mec="k", mew=1.4, zorder=5)
        ax.annotate(w["name"], (w["x"], w["y"]), xytext=(6, 6), textcoords="offset points",
                    fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75), zorder=6)
    ax.set_aspect("equal")
    if zoom is not None:
        xw, yw, rr = zoom
        ax.set_xlim(xw - rr, xw + rr)
        ax.set_ylim(yw - rr, yw + rr)
    else:
        ax.autoscale_view()
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X, m")
    ax.set_ylabel("Y, m")
    if rgb is None and fig is not None:
        cb = fig.colorbar(pc, ax=ax, shrink=0.8)
        if cbar_label:
            cb.set_label(cbar_label)
    return pc


def masked_tri(g):
    import matplotlib.tri as mtri
    cols = g["active"].any(-1)
    x, y = g["xc"][cols], g["yc"][cols]
    tri = mtri.Triangulation(x, y)
    t = tri.triangles
    e = np.max(np.stack([np.hypot(x[t[:, a]] - x[t[:, b]], y[t[:, a]] - y[t[:, b]])
                         for a, b in ((0, 1), (1, 2), (2, 0))], 1), 1)
    loc = np.sqrt(g["area"][cols])
    tri.set_mask(e > 1.8 * np.max(loc[t], 1))
    return tri


def ternary_rgb(Sg, So, Sw, boost=2.0):
    c = np.stack([Sg, np.clip(So * boost, 0, 1), Sw], -1)
    c = c / np.maximum(c.max(-1, keepdims=True), 1e-9)
    return np.clip(c, 0, 1)


def ternary_legend(ax, boost):
    n = 120
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    c = 1 - a - b
    ok = c >= 0
    x = b + 0.5 * c
    y = c * np.sqrt(3) / 2
    rgb = ternary_rgb(a[ok], b[ok] * 1.0, c[ok], boost)
    ax.scatter(x[ok], y[ok], c=rgb, s=6, marker="s", linewidths=0)
    ax.text(-0.02, -0.06, "Gas", ha="center", fontsize=9, color=GAS_COLOR, fontweight="bold")
    ax.text(1.02, -0.06, "Cond.", ha="center", fontsize=9, color=OIL_COLOR, fontweight="bold")
    ax.text(0.5, 0.92, "Water", ha="center", fontsize=9, color=WATER_COLOR, fontweight="bold")
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.12, 1.0)
    ax.axis("off")


def section_polys(g, direction, index, values=None):
    """Cross-section polygons in (distance, depth) along a logical row/column."""
    X, Y = g["X"], g["Y"]
    nk = g["nk"]
    polys, vals, cols = [], [], []
    if direction == "I":
        j = index
        mx = 0.5 * (X[:, j] + X[:, j + 1]); my = 0.5 * (Y[:, j] + Y[:, j + 1])
        n = g["ni"]
        get = lambda i: (i, j)
        left, right = (0, 3), (1, 2)
    else:
        i = index
        mx = 0.5 * (X[i, :] + X[i + 1, :]); my = 0.5 * (Y[i, :] + Y[i + 1, :])
        n = g["nj"]
        get = lambda jj: (i, jj)
        left, right = (0, 1), (3, 2)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(mx), np.diff(my)))])
    for a in range(n):
        ii, jj = get(a)
        for k in range(nk):
            c = g["idx"][ii, jj, k]
            if c < 0:
                continue
            tl = g["ztop"][ii, jj, k, list(left)].mean(); tr = g["ztop"][ii, jj, k, list(right)].mean()
            bl = g["zbot"][ii, jj, k, list(left)].mean(); br = g["zbot"][ii, jj, k, list(right)].mean()
            polys.append([(s[a], tl), (s[a + 1], tr), (s[a + 1], br), (s[a], bl)])
            cols.append(c)
    cols = np.array(cols, int)
    return polys, cols, s


def draw_section(ax, g, direction, index, values, wells, gwc, cmap, vmin, vmax, title, label,
                 rgb=None, vex=10.0, fig=None):
    polys, cols, s = section_polys(g, direction, index)
    if len(polys) == 0:
        ax.text(0.5, 0.5, "No active cells on this line", ha="center", transform=ax.transAxes)
        return
    if rgb is not None:
        pc = PolyCollection(polys, facecolors=rgb[cols], edgecolors="k", linewidths=0.2)
    else:
        pc = PolyCollection(polys, array=values[cols], cmap=cmap, edgecolors="k", linewidths=0.2)
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    ax.axhline(gwc, color=WATER_COLOR, ls="--", lw=1.3)
    ax.text(s[-1], gwc, "  GWC", color=WATER_COLOR, va="center", fontsize=9)
    for w in wells:
        if not w.get("active", True) or len(w["cells"]) == 0:
            continue
        on = (direction == "I" and w["j"] == index) or (direction == "J" and w["i"] == index)
        if on:
            a = w["i"] if direction == "I" else w["j"]
            xw = 0.5 * (s[a] + s[a + 1])
            ztop = g["ztop"][w["i"], w["j"], 0].mean() - 40
            zb = g["zbot"][w["i"], w["j"], max(w["ks"])].mean()
            ax.plot([xw, xw], [ztop, zb], color="k", lw=2.5)
            ax.text(xw, ztop - 5, w["name"], ha="center", fontsize=9, fontweight="bold")
    ax.autoscale_view()
    ax.invert_yaxis()
    ax.set_aspect(vex)
    ax.set_xlabel("Distance along section, m")
    ax.set_ylabel(f"Depth TVD, m (VE ×{vex:g})")
    ax.set_title(title, fontsize=11)
    if rgb is None and fig is not None:
        fig.colorbar(pc, ax=ax, shrink=0.7, label=label)


def cell_to_ijk_value(g, vec, fill=np.nan):
    out = np.full((g["ni"], g["nj"], g["nk"]), fill)
    out[g["I"], g["J"], g["K"]] = vec
    return out


# -----------------------------------------------------------------------------
# 3D mesh
# -----------------------------------------------------------------------------
def mesh3d(g, values, k_range, vex, cmap="Jet", cmin=None, cmax=None, rgb=None, mask=None,
           opacity=1.0, title="", wells=None, show_lines=True, colorbar_title="", ghost=None):
    sel = (g["K"] >= k_range[0]) & (g["K"] <= k_range[1])
    if mask is not None:
        sel &= mask
    cells = np.nonzero(sel)[0]
    traces = []

    def build(cells_, colorvals=None, facecols=None, opac=1.0, name="cells", showscale=True,
              uniform=None):
        if len(cells_) == 0:
            return None
        I, J, K = g["I"][cells_], g["J"][cells_], g["K"][cells_]
        cx, cy = g["cx"][I, J], g["cy"][I, J]
        zt, zb = g["ztop"][I, J, K], g["zbot"][I, J, K]
        x = np.concatenate([cx, cx], 1).ravel()
        y = np.concatenate([cy, cy], 1).ravel()
        z = -np.concatenate([zt, zb], 1).ravel() * vex
        base = (np.arange(len(cells_)) * 8)[:, None]
        tri = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                        [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        ii = (base + tri[None, :, 0]).ravel()
        jj = (base + tri[None, :, 1]).ravel()
        kk = (base + tri[None, :, 2]).ravel()
        kw = dict(x=x, y=y, z=z, i=ii, j=jj, k=kk, opacity=opac, flatshading=True, name=name,
                  lighting=dict(ambient=0.75, diffuse=0.5, specular=0.05), hoverinfo="skip")
        if facecols is not None:
            fc = np.repeat(facecols, 12, axis=0)
            kw["facecolor"] = [f"rgb({int(r*255)},{int(gg*255)},{int(b*255)})" for r, gg, b in fc]
        elif uniform is not None:
            kw["color"] = uniform
        else:
            kw.update(intensity=np.repeat(colorvals, 12), intensitymode="cell", colorscale=cmap,
                      cmin=cmin, cmax=cmax, showscale=showscale,
                      colorbar=dict(title=colorbar_title, len=0.7))
        return go.Mesh3d(**kw)

    if ghost is not None:
        gc = np.nonzero(((g["K"] >= k_range[0]) & (g["K"] <= k_range[1])) & ~mask)[0]
        t = build(gc, opac=0.06, name="other cells", uniform="lightgray")
        if t is not None:
            traces.append(t)
    t = build(cells, colorvals=None if values is None else values[cells],
              facecols=None if rgb is None else rgb[cells], opac=opacity)
    if t is not None:
        traces.append(t)
    if show_lines:
        ktop = k_range[0]
        m = g["idx"][:, :, ktop] >= 0
        cx, cy, zt = g["cx"][m], g["cy"][m], g["ztop"][:, :, ktop][m]
        xs, ys, zs = [], [], []
        for c in range(4):
            c2 = (c + 1) % 4
            for a, b_ in ((cx[:, c], cx[:, c2]),):
                pass
            xs.append(np.stack([cx[:, c], cx[:, c2], np.full(len(cx), np.nan)], 1).ravel())
            ys.append(np.stack([cy[:, c], cy[:, c2], np.full(len(cx), np.nan)], 1).ravel())
            zs.append(np.stack([-zt[:, c] * vex + 0.5, -zt[:, c2] * vex + 0.5, np.full(len(cx), np.nan)], 1).ravel())
        traces.append(go.Scatter3d(x=np.concatenate(xs), y=np.concatenate(ys), z=np.concatenate(zs),
                                   mode="lines", line=dict(color="rgba(0,0,0,0.35)", width=1),
                                   hoverinfo="skip", showlegend=False))
    if wells:
        for n, w in enumerate(wells):
            if not w.get("active", True) or len(w["cells"]) == 0:
                continue
            ztop = g["ztop"][w["i"], w["j"], 0].mean()
            zb = g["zbot"][w["i"], w["j"], max(w["ks"])].mean()
            col = "black" if w["type"] == "Producer" else ("red" if w["type"] == "Gas injector" else "blue")
            traces.append(go.Scatter3d(
                x=[w["x"], w["x"]], y=[w["y"], w["y"]], z=[-(ztop - 120) * vex, -zb * vex],
                mode="lines+text", text=[w["name"], ""], textposition="top center",
                line=dict(color=col, width=8), name=w["name"], showlegend=False))
    fig = go.Figure(traces)
    fig.update_layout(title=title, height=720, margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(xaxis_title="X, m", yaxis_title="Y, m", zaxis_title=f"-Depth × {vex:g}",
                                 aspectmode="data"))
    return fig


# -----------------------------------------------------------------------------
# Banking post-processing
# -----------------------------------------------------------------------------
def bank_metrics(res, thr):
    g = res["grid"]
    prods = [w for w in res["wells"] if w["type"] == "Producer" and w.get("active", True) and len(w["cells"])]
    if not prods:
        return pd.DataFrame()
    xs = g["xc"][g["I"], g["J"]]
    ys = g["yc"][g["I"], g["J"]]
    areas = g["area"][g["I"], g["J"]]
    D = np.vstack([np.hypot(xs - w["x"], ys - w["y"]) for w in prods])
    owner = np.argmin(D, 0)
    rows = []
    for s in res["snaps"]:
        bank = s["excess"] > thr
        for n, w in enumerate(prods):
            m = bank & (owner == n) & np.isin(g["K"], w["ks"])
            a = float(np.sum(areas[m]))
            r_eq = math.sqrt(a / (math.pi * max(len(w["ks"]), 1)))
            r_max = float(D[n, m].max()) if m.any() else 0.0
            liq = float(np.sum(res["pv"][m] * s["So"][m]))
            rows.append(dict(t_years=s["t"] / (365.25 * DAY), well=w["name"], r_eq=r_eq, r_max=r_max,
                             bank_cells=int(m.sum()), bank_liquid_rm3=liq,
                             so_wb=float(np.mean(s["So"][w["cells"]])),
                             p_wb=float(np.mean(s["p"][w["cells"]]))))
    return pd.DataFrame(rows)


def near_well_profile(res, snap, well, max_r):
    g = res["grid"]
    xs = g["xc"][g["I"], g["J"]]
    ys = g["yc"][g["I"], g["J"]]
    r = np.hypot(xs - well["x"], ys - well["y"])
    m = np.isin(g["K"], well["ks"]) & (r <= max_r)
    return r[m], snap["So"][m], snap["excess"][m], snap["p"][m], g["K"][m]


# -----------------------------------------------------------------------------
# Simulation launcher
# -----------------------------------------------------------------------------
def launch(tables, status_slot, live_slot):
    s = st.session_state
    gp, faults, wells, pvt_args, rp, simp = gather_inputs(tables)
    errs = []
    if s["pdew_psi"] >= s["p_init_psi"]:
        errs.append("Initial pressure must be above dew point (the model initialises an undersaturated gas).")
    if not any(w["active"] and w["type"] == "Producer" for w in wells):
        errs.append("At least one active producer is required.")
    if errs:
        for e in errs:
            status_slot.error(e)
        return
    g = get_grid(gp, wells, faults)
    pvt = PVT(**pvt_args)
    W = locate_wells(g, wells, s["rw_m"])
    sim = Simulator(g, pvt, rp, W, simp)
    t_end = s["years"] * 365.25 * DAY
    report = s["report_days"] * DAY
    n_rep = int(math.ceil(t_end / report))
    U = units(s["units"] == "Field")
    live_k = int(np.clip(s["live_layer"] - 1, 0, g["nk"] - 1))
    prog = status_slot.progress(0.0, text="Initialising…")
    t_wall = time.time()
    state = dict(n=0)

    def cb(t, snap, rows):
        state["n"] += 1
        prog.progress(min(state["n"] / n_rep, 1.0),
                      text=f"Simulating: {t/DAY/365.25:5.2f} / {s['years']:.2f} years • "
                           f"{rows[-1]['steps']} steps • {time.time()-t_wall:4.1f} s")
        if snap is not None and s["live_view"]:
            fig = plt.figure(figsize=(15, 4.8))
            gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0])
            ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1]); ax3 = fig.add_subplot(gs[2])
            draw_map(ax1, g, snap["So"], live_k, W, f"Condensate saturation So — layer {live_k+1}",
                     cmap="YlGn", vmin=0, vmax=max(0.35, rp["scc"] + 0.1), show_grid=False, fig=fig,
                     cbar_label="So")
            zw = next((w for w in W if w["name"] == s["live_well"] and len(w["cells"])), None) or \
                next((w for w in W if w["type"] == "Producer" and w.get("active", True) and len(w["cells"])), None)
            if zw is not None:
                draw_map(ax2, g, snap["So"], live_k, W, f"Zoom on {zw['name']} — So, layer {live_k+1}",
                         cmap="YlGn", vmin=0, vmax=max(0.35, rp["scc"] + 0.1), show_grid=True, fig=fig,
                         cbar_label="So", zoom=(zw["x"], zw["y"], s["live_zoom_m"]))
            df = pd.DataFrame(rows)
            ty = df.t_days / 365.25
            ax3.plot(ty, U["qg"](df.qg), color=GAS_COLOR, lw=2, label=f"Gas, {U['qg_u']}")
            ax3.set_xlabel("Years"); ax3.set_ylabel(U["qg_u"], color=GAS_COLOR)
            ax3.set_xlim(0, s["years"])
            ax3b = ax3.twinx()
            ax3b.plot(ty, U["ql"](df.qo), color=OIL_COLOR, lw=2)
            ax3b.set_ylabel(f"Condensate, {U['ql_u']}", color=OIL_COLOR)
            ax3.set_title(f"Field rates — t = {t/DAY/365.25:.2f} yr")
            ax3.grid(alpha=0.3)
            fig.tight_layout()
            live_slot.pyplot(fig, clear_figure=True)
            plt.close(fig)

    s["bhp_min_plot"] = min([w["bhp"] for w in wells if w["type"] == "Producer"] + [s["pdew_psi"]])
    try:
        F, Wr, S, log = run_simulation(sim, t_end, report, int(s["snap_every"]), DAY,
                                       s["dt_max_days"] * DAY, callback=cb)
    except RuntimeError as e:
        status_slot.error(f"Simulation stopped: {e}. Try a smaller max time step or CFL.")
        return
    gasz = g["depth"] < simp["gwc_m"]
    res = dict(grid=g, wells=W, snaps=S, field=pd.DataFrame(F), wellsdf=pd.DataFrame(Wr), log=log,
               pvt=pvt, rp=rp, simp=simp, pv=sim.pv_ref, N0=sim.N0, gas_zone=gasz,
               inputs=dict(gp=gp, faults=faults, wells=wells, pvt=pvt_args),
               wall=time.time() - t_wall, units=s["units"])
    s["result"] = res
    status_slot.success(f"Simulation completed — {log['steps']} time steps, {log['cuts']} step cuts, "
                        f"{res['wall']:.1f} s wall time, {g['nact']:,} active cells.")


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
def sidebar():
    s = st.session_state
    with st.sidebar:
        st.header("⚙️ Sector model setup")
        run = st.button("▶ RUN SIMULATION", type="primary", width="stretch")
        st.caption("Synthetic anticline sector • corner-point grid • IMPES wet-gas model")

        with st.expander("💾 Parameter template (JSON)", expanded=False):
            up = st.file_uploader("Load JSON template", type=["json"], key="tpl_upload")
            if up is not None:
                raw = up.getvalue()
                sig = hashlib.sha256(raw).hexdigest()
                if s.get("_tpl_sig") != sig:
                    try:
                        n = apply_template(json.loads(raw.decode("utf-8")))
                        s["_tpl_sig"] = sig
                        s["_tpl_msg"] = f"✅ Template loaded — {n} items restored."
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load template: {exc}")
            if s.get("_tpl_msg"):
                st.success(s.pop("_tpl_msg"))
            tpl_slot = st.empty()

        with st.expander("1) Structure & grid", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.number_input("NI (along axis)", 8, 80, step=1, key="ni")
            c2.number_input("NJ (across)", 6, 60, step=1, key="nj")
            c3.number_input("NK layers", 1, 12, step=1, key="nk")
            c1, c2 = st.columns(2)
            c1.number_input("Sector length, m", 2000.0, 40000.0, step=500.0, key="length_m")
            c2.number_input("Sector width, m", 1000.0, 20000.0, step=250.0, key="width_m")
            c1.number_input("Axis azimuth, °", -90.0, 90.0, step=5.0, key="azimuth_deg")
            c2.number_input("Axis curvature (sagitta), m", -3000.0, 3000.0, step=100.0, key="axis_bend_m")
            c1.number_input("Crest depth, m TVD", 500.0, 7000.0, step=50.0, key="crest_depth_m")
            c2.number_input("Structural relief, m", 20.0, 1500.0, step=10.0, key="relief_m")
            c1.slider("Flank asymmetry", -0.8, 0.8, step=0.05, key="asymmetry")
            c2.number_input("Saddle depth, m", 0.0, 200.0, step=5.0, key="saddle_m")
            c1.slider("Axial width (σ along)", 0.3, 2.0, step=0.05, key="sigma_axis")
            c2.slider("Cross width (σ across)", 0.2, 1.5, step=0.05, key="sigma_cross")
            c1.slider("Saddle position (−1…1)", -0.8, 0.8, step=0.05, key="saddle_pos")
            c2.number_input("Surface roughness, m", 0.0, 30.0, step=1.0, key="roughness_m")
            c1.number_input("Gross thickness, m", 2.0, 400.0, step=1.0, key="thickness_m")
            c2.slider("Flank thickening", -0.5, 1.0, step=0.05, key="thinning")
            c1.slider("Grid shear", -0.4, 0.4, step=0.02, key="shear")
            c2.number_input("Fault drag length, m", 50.0, 5000.0, step=50.0, key="fault_drag_m")
            c1.number_input("GWC depth, m TVD", 500.0, 8000.0, step=5.0, key="gwc_m")
            c2.number_input("Water leg below GWC, m", 0.0, 500.0, step=5.0, key="water_leg_m")
            st.markdown("**Near-well (tartan) refinement**")
            c1, c2 = st.columns(2)
            c1.slider("Refinement factor", 1.0, 12.0, step=0.5, key="refine_factor",
                      help="Cells around wells become ~this many times smaller. Finer = sharper bank, slower run.")
            c2.slider("Refinement width (fraction)", 0.005, 0.10, step=0.005, key="refine_width")
            st.number_input("Random seed (roughness / heterogeneity)", 0, 9999, step=1, key="seed")

        with st.expander("2) Rock & layering", expanded=False):
            c1, c2 = st.columns(2)
            c1.number_input("Mean horizontal k, mD", 0.1, 5000.0, step=5.0, key="k_md")
            c2.number_input("Kv/Kh", 0.001, 1.0, step=0.01, key="kvkh")
            c1.number_input("Mean porosity", 0.03, 0.40, step=0.01, key="phi")
            c2.slider("Heterogeneity σ(ln k)", 0.0, 1.5, step=0.05, key="sigma_lnk")
            st.number_input("Rock compressibility, 1/psi", 1e-7, 5e-5, step=1e-6, format="%.2e", key="cr_1psi")
            st.caption("Layer table (rows beyond NK are ignored):")
            layers = st.data_editor(s["layers_base"], key="layers_editor", hide_index=True,
                                    num_rows="dynamic", width="stretch")

        with st.expander("3) Faults", expanded=False):
            st.caption("Trace end-points in normalised grid coordinates (U along axis, V across; "
                       "values outside 0–1 extend the fault past the model). Side A = left of U1→U2.")
            faults = st.data_editor(
                s["faults_base"], key="faults_editor", hide_index=True, num_rows="dynamic", width="stretch",
                column_config={
                    "Downthrown side": st.column_config.SelectboxColumn(options=["A", "B"]),
                    "Trans. multiplier": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                    "Active": st.column_config.CheckboxColumn(),
                })

        with st.expander("4) Fluid (wet-gas PVT)", expanded=False):
            c1, c2 = st.columns(2)
            c1.number_input("Initial pressure @ GWC, psi", 500.0, 20000.0, step=50.0, key="p_init_psi")
            c2.number_input("Dew-point pressure, psi", 300.0, 15000.0, step=50.0, key="pdew_psi")
            c1.number_input("Temperature, °F", 80.0, 400.0, step=5.0, key="temp_f")
            c2.number_input("Gas gravity (air = 1)", 0.55, 1.5, step=0.01, key="gas_sg")
            c1.number_input("Initial CGR, stb/MMscf", 1.0, 400.0, step=5.0, key="cgr_stb_mmscf")
            c2.number_input("Condensate API", 30.0, 70.0, step=1.0, key="api")
            c1.slider("Rv at low p (fraction of initial)", 0.0, 0.8, step=0.02, key="rv_min_frac",
                      help="Controls how much condensate can drop out (maximum liquid dropout).")
            c2.slider("Rv decline exponent", 0.5, 6.0, step=0.1, key="rv_exp",
                      help="Higher = condensate drops out faster just below dew point.")
            c1.number_input("Rs of condensate at Pdew, scf/stb", 0.0, 3000.0, step=50.0, key="rs_dew_scf_stb")
            c2.number_input("Condensate viscosity, cP", 0.05, 5.0, step=0.05, key="mu_o_cp")
            c1.number_input("Bw, rb/stb", 0.9, 1.2, step=0.01, key="bw")
            c2.number_input("Water viscosity, cP", 0.1, 2.0, step=0.05, key="mu_w_cp")
            st.number_input("Water compressibility, 1/psi", 0.0, 2e-5, step=1e-6, format="%.2e", key="cw_1psi")

        with st.expander("5) Relative permeability", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.number_input("Swc", 0.0, 0.6, step=0.01, key="swc")
            c2.number_input("Scc (critical cond.)", 0.0, 0.5, step=0.01, key="scc")
            c3.number_input("Sgc", 0.0, 0.3, step=0.01, key="sgc")
            c1.number_input("Sgr (trapped by water)", 0.0, 0.5, step=0.01, key="sgr")
            c2.number_input("ng", 1.0, 6.0, step=0.1, key="ng")
            c3.number_input("nc (cond.)", 1.0, 6.0, step=0.1, key="no")
            c1.number_input("nw", 1.0, 6.0, step=0.1, key="nw")
            c2.number_input("Krg end", 0.05, 1.0, step=0.05, key="krg_end")
            c3.number_input("Krc end", 0.05, 1.0, step=0.05, key="kro_end")
            c1.number_input("Krw end", 0.05, 1.0, step=0.05, key="krw_end")
            st.checkbox("Capillary-number (velocity stripping) effect", key="nc_effect",
                        help="High gas velocity near the well lowers Scc and straightens curves "
                             "(Fevang–Whitson type). Partly offsets condensate blockage.")
            if s["nc_effect"]:
                c1, c2, c3 = st.columns(3)
                c1.number_input("IFT, mN/m", 0.01, 20.0, step=0.1, key="ift_nm")
                c2.number_input("Base Nc", 1e-8, 1e-3, format="%.1e", key="nc_base")
                c3.number_input("Nc exponent", 0.1, 2.0, step=0.05, key="nc_exp")

        with st.expander("6) Wells", expanded=True):
            st.caption("U = position along the anticline axis (0 = W plunge, 1 = E plunge), "
                       "V = across the axis (0 = S flank, 1 = N flank). Injectors are off by default — "
                       "activate GI-1 for gas cycling or WI-1 for water injection.")
            wells = st.data_editor(
                s["wells_base"], key="wells_editor", hide_index=True, num_rows="dynamic", width="stretch",
                column_config={
                    "Type": st.column_config.SelectboxColumn(options=["Producer", "Gas injector", "Water injector"]),
                    "Control": st.column_config.SelectboxColumn(options=["Gas rate", "BHP", "Rate"]),
                    "U (0-1)": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                    "V (0-1)": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                    "Active": st.column_config.CheckboxColumn(),
                })
            st.number_input("Wellbore radius, m", 0.03, 0.5, step=0.01, key="rw_m")

        with st.expander("7) Simulation control", expanded=False):
            c1, c2 = st.columns(2)
            c1.number_input("Duration, years", 0.25, 40.0, step=0.5, key="years")
            c2.number_input("Report interval, days", 5.0, 365.25, step=5.0, key="report_days")
            c1.number_input("Snapshot every N reports", 1, 24, step=1, key="snap_every")
            c2.number_input("Max time step, days", 0.5, 120.0, step=1.0, key="dt_max_days")
            c1.number_input("Max CFL (throughput)", 0.1, 2.0, step=0.1, key="cfl_max")
            c2.number_input("Max Δp per step, bar", 2.0, 200.0, step=2.0, key="dp_max_bar")
            c1.number_input("Max ΔS per step", 0.01, 0.3, step=0.01, key="ds_max")
            c2.number_input("Edge aquifer PV multiplier", 1.0, 1000.0, step=5.0, key="aquifer_pv_mult")
            st.checkbox("Live map during simulation", key="live_view")
            st.number_input("Live-view layer", 1, 12, step=1, key="live_layer")
            st.text_input("Live zoom well (name)", key="live_well")
            st.slider("Live zoom half-width, m", 100.0, 2000.0, step=50.0, key="live_zoom_m")

        st.radio("Display units", ["Field", "Metric"], horizontal=True, key="units")

        tables = {"layers": layers, "faults": faults, "wells": wells}
        tpl = json.dumps(build_template(tables), indent=2, default=_js).encode("utf-8")
        tpl_slot.download_button("⬇ Save all parameters as JSON", data=tpl,
                                 file_name="gc_sector_template.json", mime="application/json",
                                 width="stretch")
    return run, tables


# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
def tab_structure(g, W, pvt, simp, inputs_wells):
    s = st.session_state
    U = units(s["units"] == "Field")
    gas = g["depth"] < simp["gwc_m"]
    pv = g["pv0"]
    Bg = pvt.bg(np.full(g["nact"], simp["p_init_pa"]))
    sw = np.where(gas, s["swc"], 1.0)
    giip = float(np.sum(np.where(gas, pv * (1 - sw) / Bg, 0.0)))
    rv0 = pvt.rv_init
    c = st.columns(6)
    c[0].metric("Grid (NI×NJ×NK)", f"{g['ni']}×{g['nj']}×{g['nk']}")
    c[1].metric("Active cells", f"{g['nact']:,}")
    c[2].metric("Connections / fault NNC", f"{len(g['T']):,} / {int(g['is_fault'].sum()):,}")
    c[3].metric("Fault blocks", f"{len(np.unique(g['block'][g['active'].any(-1)]))}")
    c[4].metric("GIIP", f"{U['cg'](giip):,.1f} {U['cg_u']}")
    c[5].metric("Condensate IIP", f"{U['cl'](giip * rv0):,.2f} {U['cl_u']}")

    bad = [w["name"] for w in W if w.get("active", True) and
           (len(w["cells"]) == 0 or np.any(g["depth"][w["cells"]] > simp["gwc_m"]))]
    if bad:
        st.warning(f"Wells completed partly/fully below the GWC or outside active cells: {', '.join(bad)}. "
                   "Move them (U/V) or change completion layers.")

    c1, c2 = st.columns([1.35, 1])
    with c1:
        prop = st.selectbox("Map property", ["Top depth (structure)", "Permeability kh", "Porosity",
                                             "Fault block", "Cell thickness", "Pore volume"], key="struct_prop")
        k = st.slider("Layer", 1, g["nk"], 1, key="struct_layer") - 1
        fig, ax = plt.subplots(figsize=(9, 6.3))
        top = g["ztop"][:, :, 0, :].mean(-1)
        if prop == "Top depth (structure)":
            vals = g["ztop"][g["I"], g["J"], g["K"]].mean(-1)
            draw_map(ax, g, vals, k, W, f"Top of layer {k+1} — depth TVD (m) with contours",
                     cmap="viridis_r", fig=fig, cbar_label="m TVD", contours=top)
            cols = g["active"].any(-1)
            ax.tricontour(masked_tri(g), top[cols], levels=[simp["gwc_m"]],
                          colors=WATER_COLOR, linewidths=2.2, linestyles="--")
        elif prop == "Permeability kh":
            vals = np.log10(g["kh"][g["I"], g["J"], g["K"]])
            draw_map(ax, g, vals, k, W, f"log10 kh (mD) — layer {k+1}", cmap="jet", fig=fig, cbar_label="log10 mD")
        elif prop == "Porosity":
            draw_map(ax, g, g["phi"][g["I"], g["J"], g["K"]], k, W, f"Porosity — layer {k+1}",
                     cmap="YlOrBr", fig=fig, cbar_label="φ")
        elif prop == "Fault block":
            draw_map(ax, g, g["block"][g["I"], g["J"]].astype(float), k, W, "Fault blocks (compartments)",
                     cmap="tab10", fig=fig, cbar_label="block id")
        elif prop == "Cell thickness":
            draw_map(ax, g, g["h"][g["I"], g["J"], g["K"]], k, W, f"Cell thickness — layer {k+1}",
                     cmap="cividis", fig=fig, cbar_label="m")
        else:
            draw_map(ax, g, g["pv0"], k, W, f"Pore volume — layer {k+1}", cmap="magma", fig=fig,
                     cbar_label="m³")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.caption("Black/yellow lines = fault traces (stair-stepped along cell faces, as in a corner-point model). "
                   "Dashed blue = GWC on top structure. Cells refine around wells (tartan LGR-like refinement).")
    with c2:
        direc = st.radio("Cross-section direction", ["I (along axis)", "J (across axis)"], horizontal=True,
                         key="xs_dir")
        d = "I" if direc.startswith("I") else "J"
        nmax = g["nj"] - 1 if d == "I" else g["ni"] - 1
        prods = [w for w in W if w.get("active", True)]
        dflt = (prods[0]["j"] if d == "I" else prods[0]["i"]) if prods else nmax // 2
        idx = st.slider("Section index", 0, nmax, int(dflt), key="xs_idx")
        xprop = st.selectbox("Section property", ["Layer / fault juxtaposition", "Permeability", "Porosity"],
                             key="xs_prop")
        vex = st.slider("Vertical exaggeration", 1.0, 40.0, 12.0, key="xs_vex")
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        if xprop.startswith("Layer"):
            vals = g["K"].astype(float) + 1
            draw_section(ax, g, d, idx, vals, W, simp["gwc_m"], "Set3", 1, g["nk"],
                         f"Section {d}={idx}", "layer", vex=vex, fig=fig)
        elif xprop == "Permeability":
            draw_section(ax, g, d, idx, np.log10(g["kh"][g["I"], g["J"], g["K"]]), W, simp["gwc_m"], "jet",
                         None, None, f"Section {d}={idx} — log10 k", "log10 mD", vex=vex, fig=fig)
        else:
            draw_section(ax, g, d, idx, g["phi"][g["I"], g["J"], g["K"]], W, simp["gwc_m"], "YlOrBr",
                         None, None, f"Section {d}={idx} — porosity", "φ", vex=vex, fig=fig)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        # volumes per fault block
        blk = g["block"][g["I"], g["J"]]
        rows = []
        for b in np.unique(blk):
            m = (blk == b)
            gi = float(np.sum(np.where(gas[m], pv[m] * (1 - sw[m]) / Bg[m], 0.0)))
            rows.append({"Block": int(b), "Cells": int(m.sum()),
                         f"GIIP, {U['cg_u']}": round(U["cg"](gi), 2),
                         f"CIIP, {U['cl_u']}": round(U["cl"](gi * rv0), 3),
                         "Wells": ", ".join(w["name"] for w in W if w.get("active", True) and len(w["cells"])
                                            and g["block"][w["i"], w["j"]] == b)})
        st.markdown("**In-place volumes per fault block**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("#### 3D corner-point grid")
    c1, c2, c3 = st.columns(3)
    p3 = c1.selectbox("Colour by", ["Depth", "Fault block", "log10 Permeability", "Porosity", "Layer"], key="g3_prop")
    vex = c2.slider("Vertical exaggeration ", 1.0, 30.0, 8.0, key="g3_vex")
    kr = c3.slider("Layers shown", 1, g["nk"], (1, g["nk"]), key="g3_k")
    if p3 == "Depth":
        vals, cm = g["depth"], "Viridis_r"
    elif p3 == "Fault block":
        vals, cm = g["block"][g["I"], g["J"]].astype(float), "Rainbow"
    elif p3 == "log10 Permeability":
        vals, cm = np.log10(g["kh"][g["I"], g["J"], g["K"]]), "Jet"
    elif p3 == "Porosity":
        vals, cm = g["phi"][g["I"], g["J"], g["K"]], "YlOrBr"
    else:
        vals, cm = g["K"].astype(float) + 1, "Portland"
    fig3 = mesh3d(g, vals, (kr[0] - 1, kr[1] - 1), vex, cmap=cm, cmin=float(vals.min()), cmax=float(vals.max()),
                  title=f"3D grid — {p3}", wells=W, colorbar_title=p3)
    st.plotly_chart(fig3, width="stretch")


def tab_pvt(pvt, rp, simp):
    s = st.session_state
    U = units(s["units"] == "Field")
    p = np.linspace(200 * PSI, max(s["p_init_psi"] * 1.05, s["pdew_psi"] * 1.2) * PSI, 300)
    pu = U["p"](p)
    c1, c2, c3 = st.columns(3)
    f = go.Figure()
    f.add_trace(go.Scatter(x=pu, y=pvt.cce_liquid_fraction(p) * 100, line=dict(color=OIL_COLOR, width=3),
                           name="CCE liquid dropout"))
    f.add_vline(x=U["p"](pvt.pdew), line_dash="dash", annotation_text="Pdew")
    f.update_layout(title="Liquid dropout (CCE), % of HC volume", xaxis_title=U["p_u"], yaxis_title="%",
                    template="plotly_white", height=330)
    c1.plotly_chart(f, width="stretch")
    f = go.Figure()
    rv_u = pvt.rv(p) / (SM3_PER_STB / (1e6 * SM3_PER_SCF)) if s["units"] == "Field" else pvt.rv(p) * 1e6
    f.add_trace(go.Scatter(x=pu, y=rv_u, line=dict(color=AUX_COLOR, width=3), name="Rv"))
    f.update_layout(title=f"Saturated Rv (vaporised CGR), {U['cgr_u']}", xaxis_title=U["p_u"],
                    template="plotly_white", height=330)
    c2.plotly_chart(f, width="stretch")
    f = go.Figure()
    f.add_trace(go.Scatter(x=pu, y=np.interp(p, pvt.p_tab, pvt.z_tab), line=dict(color=PRESSURE_COLOR, width=3), name="z"))
    f.add_trace(go.Scatter(x=pu, y=pvt.mug(p) / CP * 10, line=dict(color=GAS_COLOR, width=3, dash="dot"),
                           name="μg ×10, cP"))
    f.update_layout(title="Gas z-factor and viscosity", xaxis_title=U["p_u"], template="plotly_white", height=330,
                    legend=dict(orientation="h"))
    c3.plotly_chart(f, width="stretch")

    c1, c2 = st.columns(2)
    so = np.linspace(0, 1 - rp["swc"], 200)
    sg = 1 - rp["swc"] - so
    sw = np.full_like(so, rp["swc"])
    krg, kro, _ = relperm(sg, so, sw, rp)
    f = go.Figure()
    f.add_trace(go.Scatter(x=so, y=krg, name="Krg", line=dict(color=GAS_COLOR, width=3)))
    f.add_trace(go.Scatter(x=so, y=kro, name="Krc", line=dict(color=OIL_COLOR, width=3)))
    if s["nc_effect"]:
        for X, dash in ((0.5, "dash"), (0.1, "dot")):
            a, b, _ = relperm(sg, so, sw, rp, np.full_like(so, X))
            f.add_trace(go.Scatter(x=so, y=a, name=f"Krg (Nc factor {X})", line=dict(color=GAS_COLOR, dash=dash)))
            f.add_trace(go.Scatter(x=so, y=b, name=f"Krc (Nc factor {X})", line=dict(color=OIL_COLOR, dash=dash)))
    f.add_vline(x=rp["scc"], line_dash="dash", annotation_text="Scc")
    f.update_layout(title="Gas–condensate relative permeability (at Swc)", xaxis_title="So (condensate)",
                    template="plotly_white", height=380, hovermode="x unified")
    c1.plotly_chart(f, width="stretch")
    sw2 = np.linspace(rp["swc"], 1, 200)
    sg2 = 1 - sw2
    krg2, _, krw2 = relperm(sg2, np.zeros_like(sw2), sw2, rp)
    f = go.Figure()
    f.add_trace(go.Scatter(x=sw2, y=krg2, name="Krg", line=dict(color=GAS_COLOR, width=3)))
    f.add_trace(go.Scatter(x=sw2, y=krw2, name="Krw", line=dict(color=WATER_COLOR, width=3)))
    f.update_layout(title="Gas–water relative permeability (with gas trapping)", xaxis_title="Sw",
                    template="plotly_white", height=380, hovermode="x unified")
    c2.plotly_chart(f, width="stretch")
    st.caption("PVT is a synthetic wet-gas (Rv) + live-condensate (Rs) table built from correlations "
               "(Papay z, Lee–Gonzalez–Eakin μg, Sutton pseudo-criticals). Replace by lab CCE/CVD-tuned tables "
               "for any field-calibrated study.")


def tab_production(res):
    s = st.session_state
    U = units(s["units"] == "Field")
    F = res["field"].copy()
    Wd = res["wellsdf"].copy()
    F["yr"] = F.t_days / 365.25
    Wd["yr"] = Wd.t_days / 365.25
    N0 = res["N0"]
    last = F.iloc[-1]
    c = st.columns(6)
    c[0].metric("Cum gas", f"{U['cg'](last.cum_gp):,.1f} {U['cg_u']}")
    c[1].metric("Cum condensate", f"{U['cl'](last.cum_op):,.2f} {U['cl_u']}")
    c[2].metric("Gas RF", f"{100*(last.cum_gp - last.cum_gi)/max(N0[0],1):.1f} %")
    c[3].metric("Condensate RF", f"{100*last.cum_op/max(N0[1],1):.1f} %")
    c[4].metric("Avg HCPV pressure", f"{U['p'](last.p_avg):,.0f} {U['p_u']}")
    c[5].metric("Mass-balance error (gas)", f"{100*last.mb_err_gas:.1e} %")

    def line(fig, x, y, name, color, dash=None):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=3, dash=dash)))

    def lay(fig, title, yt, h=330):
        fig.update_layout(title=title, xaxis_title="Years", yaxis_title=yt, template="plotly_white",
                          height=h, hovermode="x unified", margin=dict(t=50, b=30, l=20, r=20),
                          legend=dict(orientation="h", y=1.12))

    c1, c2, c3 = st.columns(3)
    f = go.Figure(); line(f, F.yr, U["qg"](F.qg), "Gas produced", GAS_COLOR)
    if F.qgi.max() > 0:
        line(f, F.yr, U["qg"](F.qgi), "Gas injected", GAS_COLOR, "dot")
    lay(f, "Field gas rate", U["qg_u"]); c1.plotly_chart(f, width="stretch")
    f = go.Figure(); line(f, F.yr, U["ql"](F.qo), "Condensate", OIL_COLOR)
    line(f, F.yr, U["ql"](F.qw), "Water", WATER_COLOR)
    if F.qwi.max() > 0:
        line(f, F.yr, U["ql"](F.qwi), "Water injected", WATER_COLOR, "dot")
    lay(f, "Field liquid rates", U["ql_u"]); c2.plotly_chart(f, width="stretch")
    f = go.Figure(); line(f, F.yr, U["cgr"](F.qo, F.qg), "Producing CGR", AUX_COLOR)
    cgr0 = res["inputs"]["pvt"]["cgr_stb_mmscf"] * (1 if s["units"] == "Field" else SM3_PER_STB / (1e6 * SM3_PER_SCF) * 1e6)
    f.add_hline(y=cgr0, line_dash="dash", annotation_text="Initial CGR")
    lay(f, "Condensate–gas ratio", U["cgr_u"]); c3.plotly_chart(f, width="stretch")

    c1, c2, c3 = st.columns(3)
    f = go.Figure(); line(f, F.yr, U["p"](F.p_avg), "Avg HCPV pressure", PRESSURE_COLOR)
    f.add_hline(y=U["p"](res["pvt"].pdew), line_dash="dash", annotation_text="Dew point")
    lay(f, "Reservoir pressure", U["p_u"]); c1.plotly_chart(f, width="stretch")
    f = go.Figure(); line(f, F.yr, U["cg"](F.cum_gp), "Cum gas", GAS_COLOR)
    lay(f, "Cumulative gas", U["cg_u"]); c2.plotly_chart(f, width="stretch")
    f = go.Figure(); line(f, F.yr, U["cl"](F.cum_op), "Cum condensate produced", OIL_COLOR)
    line(f, F.yr, U["cl"](F.liq_in_place), "Condensate dropped out in reservoir", COND_COLOR, "dash")
    lay(f, "Condensate: produced vs. left behind", U["cl_u"]); c3.plotly_chart(f, width="stretch")

    st.markdown("#### Per-well performance")
    metric = st.selectbox("Well metric", ["Gas rate", "Condensate rate", "Water rate", "CGR", "BHP",
                                          "Well-block pressure", "Well-block So (bank)",
                                          "Krg impairment (well blocks)", "Cum gas", "Gas injection rate",
                                          "Water injection rate"], key="well_metric")
    f = go.Figure()
    for n, (name, d) in enumerate(Wd.groupby("well", sort=False)):
        col = WELL_PALETTE[n % len(WELL_PALETTE)]
        y = {"Gas rate": U["qg"](d.qg), "Condensate rate": U["ql"](d.qo), "Water rate": U["ql"](d.qw),
             "CGR": U["cgr"](d.qo, d.qg), "BHP": U["p"](d.bhp), "Well-block pressure": U["p"](d.p_wellblock),
             "Well-block So (bank)": d.so_wellblock, "Krg impairment (well blocks)": d.krg_ratio,
             "Cum gas": U["cg"](d.cum_gp), "Gas injection rate": U["qg"](d.qgi),
             "Water injection rate": U["ql"](d.qwi)}[metric]
        f.add_trace(go.Scatter(x=d.yr, y=y, name=name, mode="lines", line=dict(color=col, width=2.5)))
    yt = {"Gas rate": U["qg_u"], "Condensate rate": U["ql_u"], "Water rate": U["ql_u"], "CGR": U["cgr_u"],
          "BHP": U["p_u"], "Well-block pressure": U["p_u"], "Well-block So (bank)": "fraction",
          "Krg impairment (well blocks)": "Σ WI·krg(t) / Σ WI·krg(0)", "Cum gas": U["cg_u"],
          "Gas injection rate": U["qg_u"], "Water injection rate": U["ql_u"]}[metric]
    if metric in ("BHP", "Well-block pressure"):
        f.add_hline(y=U["p"](res["pvt"].pdew), line_dash="dash", annotation_text="Dew point")
    lay(f, f"{metric} by well", yt, 400)
    st.plotly_chart(f, width="stretch")

    c1, c2 = st.columns(2)
    # p/z analysis
    pz = F.p_avg / np.interp(F.p_avg, res["pvt"].p_tab, res["pvt"].z_tab)
    p0 = res["simp"]["p_init_pa"]
    pz0 = p0 / np.interp(p0, res["pvt"].p_tab, res["pvt"].z_tab)
    gp_net = F.cum_gp - F.cum_gi
    x = np.concatenate([[0.0], U["cg"](gp_net)])
    y = np.concatenate([[U["p"](pz0)], U["p"](pz)])
    f = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", marker=dict(size=4), line=dict(color=PRESSURE_COLOR, width=3),
                             name="Simulated p/z"))
    if len(x) > 3:
        coef = np.polyfit(x, y, 1)
        if coef[0] < 0:
            g_app = -coef[1] / coef[0]
            xx = np.linspace(0, g_app, 50)
            f.add_trace(go.Scatter(x=xx, y=np.polyval(coef, xx), line=dict(dash="dash", color="gray"),
                                   name=f"Linear extrapolation → apparent GIIP {g_app:,.0f} {U['cg_u']}"))
    gi = U["cg"](N0[0])
    f.add_vline(x=gi, line_dash="dot", annotation_text=f"Model GIIP {gi:,.0f}")
    f.update_layout(title="p/z vs. cumulative net gas (material-balance diagnostic)", xaxis_title=U["cg_u"],
                    yaxis_title=f"p/z, {U['p_u']}", template="plotly_white", height=400,
                    legend=dict(orientation="h", y=-0.25))
    c1.plotly_chart(f, width="stretch")
    c1.caption("Deviation from a straight line flags aquifer support, compartmentalisation (sealing faults) "
               "or two-phase (condensate) effects — the same diagnostic used on real field data.")
    # compartment pressures
    g = res["grid"]
    blk = g["block"][g["I"], g["J"]]
    gas = res["gas_zone"]
    f = go.Figure()
    ts = [sn["t"] / (365.25 * DAY) for sn in res["snaps"]]
    for n, b in enumerate(np.unique(blk)):
        m = (blk == b) & gas
        if not m.any():
            continue
        f.add_trace(go.Scatter(x=ts, y=[U["p"](np.mean(sn["p"][m])) for sn in res["snaps"]], mode="lines+markers",
                               name=f"Block {b}", line=dict(width=2.5, color=WELL_PALETTE[n % 10])))
    f.add_hline(y=U["p"](res["pvt"].pdew), line_dash="dash", annotation_text="Dew point")
    f.update_layout(title="Average gas-zone pressure per fault block", xaxis_title="Years", yaxis_title=U["p_u"],
                    template="plotly_white", height=400, legend=dict(orientation="h", y=-0.25))
    c2.plotly_chart(f, width="stretch")
    c2.caption("Divergent block pressures indicate low fault transmissibility (compartmentalisation).")


def tab_bank(res):
    s = st.session_state
    U = units(s["units"] == "Field")
    g = res["grid"]
    W = res["wells"]
    snaps = res["snaps"]
    times = [sn["t"] / (365.25 * DAY) for sn in snaps]
    prods = [w for w in W if w["type"] == "Producer" and w.get("active", True) and len(w["cells"])]

    st.markdown("Condensate saturation is not prescribed: it results from component conservation. "
                "**Bank excess = So − So,CCE(p)** isolates liquid accumulated by flow (banking) from the "
                "liquid a static cell would hold at the same pressure.")
    c1, c2, c3, c4 = st.columns(4)
    ti = c1.select_slider("Time", options=list(range(len(snaps))), value=len(snaps) - 1,
                          format_func=lambda i: f"{times[i]:.2f} yr", key="bank_t")
    k = c2.slider("Layer", 1, g["nk"], 1, key="bank_k") - 1
    zoom_w = c3.selectbox("Zoom on well", ["Whole sector"] + [w["name"] for w in prods], key="bank_zoom")
    zr = c4.slider("Zoom half-width, m", 100, 2000, 500, step=50, key="bank_zr")
    thr = st.slider("Bank threshold on excess So", 0.01, 0.20, 0.03, step=0.01, key="bank_thr")
    sn = snaps[ti]
    zoom = None
    if zoom_w != "Whole sector":
        w = next(w for w in prods if w["name"] == zoom_w)
        zoom = (w["x"], w["y"], zr)
    vmax_so = max(0.3, float(np.nanmax([x["So"].max() for x in snaps])))
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
    draw_map(axs[0], g, sn["So"], k, W, f"So — layer {k+1}, {times[ti]:.2f} yr", cmap="YlGn", vmin=0,
             vmax=vmax_so, fig=fig, cbar_label="So", zoom=zoom, show_grid=zoom is not None)
    exc = np.where(sn["excess"] > thr, sn["excess"], np.nan)
    draw_map(axs[1], g, np.nan_to_num(exc, nan=0.0), k, W, f"Bank excess So − So,CCE (> {thr:.2f})", cmap="RdPu",
             vmin=0, vmax=max(0.05, float(np.nanmax([x["excess"].max() for x in snaps]))), fig=fig,
             cbar_label="ΔSo", zoom=zoom, show_grid=zoom is not None)
    krg0 = snaps[0]["krg"]
    ratio = np.where(krg0 > 1e-6, sn["krg"] / np.maximum(krg0, 1e-9), np.nan)
    draw_map(axs[2], g, np.nan_to_num(ratio, nan=1.0), k, W, "Gas relperm ratio krg(t)/krg(0)", cmap="RdYlGn",
             vmin=0, vmax=1, fig=fig, cbar_label="ratio", zoom=zoom, show_grid=zoom is not None)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    bm = bank_metrics(res, thr)
    if not bm.empty:
        c1, c2, c3 = st.columns(3)
        f = go.Figure()
        for n, (name, d) in enumerate(bm.groupby("well", sort=False)):
            f.add_trace(go.Scatter(x=d.t_years, y=d.r_eq, name=name, mode="lines+markers",
                                   line=dict(width=2.5, color=WELL_PALETTE[n % 10])))
        f.update_layout(title="Equivalent bank radius r_eq = √(A_bank/π)", xaxis_title="Years", yaxis_title="m",
                        template="plotly_white", height=360, legend=dict(orientation="h", y=-0.25))
        c1.plotly_chart(f, width="stretch")
        f = go.Figure()
        for n, (name, d) in enumerate(bm.groupby("well", sort=False)):
            f.add_trace(go.Scatter(x=d.t_years, y=d.so_wb, name=name, mode="lines+markers",
                                   line=dict(width=2.5, color=WELL_PALETTE[n % 10])))
        f.add_hline(y=res["rp"]["scc"], line_dash="dash", annotation_text="Scc")
        f.update_layout(title="Well-block condensate saturation", xaxis_title="Years", yaxis_title="So",
                        template="plotly_white", height=360, legend=dict(orientation="h", y=-0.25))
        c2.plotly_chart(f, width="stretch")
        Wd = res["wellsdf"]
        f = go.Figure()
        for n, w in enumerate(prods):
            d = Wd[Wd.well == w["name"]]
            f.add_trace(go.Scatter(x=d.t_days / 365.25, y=d.krg_ratio, name=w["name"], mode="lines",
                                   line=dict(width=2.5, color=WELL_PALETTE[n % 10])))
        f.update_layout(title="Productivity impairment Σ WI·krg(t)/Σ WI·krg(0)", xaxis_title="Years",
                        yaxis=dict(range=[0, 1.05]), template="plotly_white", height=360,
                        legend=dict(orientation="h", y=-0.25))
        c3.plotly_chart(f, width="stretch")
        min_r = min(math.sqrt(g["area"][w["i"], w["j"]] / math.pi) for w in prods)
        st.caption(f"Resolution limit: the smallest well cell corresponds to r ≈ {min_r:.0f} m. A bank thinner "
                   "than this is smeared over the well block — increase the refinement factor to resolve it.")

    st.markdown("#### Near-well radial profiles (sector analogue of your radial model)")
    if prods:
        c1, c2 = st.columns([1, 3])
        wsel = c1.selectbox("Well", [w["name"] for w in prods], key="prof_w")
        rmax = c1.slider("Max distance, m", 100, 3000, 1000, step=50, key="prof_r")
        var = c1.radio("Variable", ["So", "Bank excess", "Pressure"], key="prof_var")
        picks = c1.multiselect("Times", options=list(range(len(snaps))),
                               default=sorted(set([1 if len(snaps) > 1 else 0, len(snaps) // 2, len(snaps) - 1])),
                               format_func=lambda i: f"{times[i]:.2f} yr", key="prof_times")
        w = next(w for w in prods if w["name"] == wsel)
        f = go.Figure()
        for n, i in enumerate(picks):
            r, so, ex, pp, kk = near_well_profile(res, snaps[i], w, rmax)
            y = so if var == "So" else (ex if var == "Bank excess" else U["p"](pp))
            order = np.argsort(r)
            f.add_trace(go.Scatter(x=np.maximum(r[order], 1.0), y=y[order], mode="markers",
                                   marker=dict(size=6, color=WELL_PALETTE[n % 10], opacity=0.75),
                                   name=f"{times[i]:.2f} yr"))
        if var == "Pressure":
            f.add_hline(y=U["p"](res["pvt"].pdew), line_dash="dash", annotation_text="Dew point")
        f.update_layout(title=f"{var} vs distance from {wsel} (completed layers, every cell plotted)",
                        xaxis_title="Distance from well, m (log)", xaxis_type="log",
                        yaxis_title=U["p_u"] if var == "Pressure" else "fraction",
                        template="plotly_white", height=430)
        c2.plotly_chart(f, width="stretch")

    st.markdown("#### Banking animation (for presentations)")
    c1, c2, c3 = st.columns(3)
    an_var = c1.selectbox("Animated variable", ["So", "Bank excess", "Ternary (Sg-So-Sw)"], key="an_var")
    an_zoom = c2.selectbox("Frame", ["Whole sector"] + [w["name"] for w in prods], key="an_zoom")
    fps = c3.slider("Frames per second", 1, 8, 3, key="an_fps")
    if st.button("🎞 Build GIF animation"):
        with st.spinner("Rendering frames…"):
            gif = make_gif(res, an_var, k, an_zoom, zr, thr, fps)
        st.session_state["bank_gif"] = gif
    if st.session_state.get("bank_gif"):
        st.image(st.session_state["bank_gif"])
        st.download_button("⬇ Download GIF", st.session_state["bank_gif"], file_name="condensate_bank.gif",
                           mime="image/gif")


def make_gif(res, var, k, zoom_w, zr, thr, fps):
    g, W, snaps = res["grid"], res["wells"], res["snaps"]
    zoom = None
    if zoom_w != "Whole sector":
        w = next(w for w in W if w["name"] == zoom_w)
        zoom = (w["x"], w["y"], zr)
    vmax_so = max(0.3, float(max(x["So"].max() for x in snaps)))
    vmax_ex = max(0.05, float(max(x["excess"].max() for x in snaps)))
    fig, ax = plt.subplots(figsize=(8, 6))

    def frame(i):
        fig.clf()
        ax = fig.add_subplot(111)
        sn = snaps[i]
        t = sn["t"] / (365.25 * DAY)
        if var == "So":
            draw_map(ax, g, sn["So"], k, W, f"Condensate saturation — {t:.2f} yr", cmap="YlGn", vmin=0,
                     vmax=vmax_so, fig=fig, cbar_label="So", zoom=zoom, show_grid=zoom is not None)
        elif var == "Bank excess":
            draw_map(ax, g, np.where(sn["excess"] > thr, sn["excess"], 0.0), k, W,
                     f"Bank excess So − So,CCE — {t:.2f} yr", cmap="RdPu", vmin=0, vmax=vmax_ex, fig=fig,
                     cbar_label="ΔSo", zoom=zoom, show_grid=zoom is not None)
        else:
            rgb = ternary_rgb(sn["Sg"], sn["So"], sn["Sw"], st.session_state.get("tern_boost", 2.5))
            draw_map(ax, g, None, k, W, f"Ternary saturation — {t:.2f} yr", rgb=rgb, zoom=zoom,
                     show_grid=zoom is not None)
        fig.tight_layout()

    anim = animation.FuncAnimation(fig, frame, frames=len(snaps))
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
        path = tmp.name
    anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    with open(path, "rb") as fh:
        return fh.read()


def tab_ternary(res):
    s = st.session_state
    g, W, snaps = res["grid"], res["wells"], res["snaps"]
    times = [sn["t"] / (365.25 * DAY) for sn in snaps]
    prods = [w for w in W if w["type"] == "Producer" and w.get("active", True) and len(w["cells"])]
    xs = g["xc"][g["I"], g["J"]]
    ys = g["yc"][g["I"], g["J"]]
    dmin = np.min(np.vstack([np.hypot(xs - w["x"], ys - w["y"]) for w in prods]), 0) if prods else np.zeros(g["nact"])

    c1, c2, c3 = st.columns(3)
    zone = c1.radio("Cells", ["Gas zone only", "All active cells"], horizontal=True, key="tern_zone")
    colby = c2.selectbox("Colour points by", ["Distance to nearest producer", "Pressure", "Layer",
                                              "Bank excess"], key="tern_col")
    c3.slider("Condensate colour boost (maps)", 1.0, 5.0, 2.5, step=0.5, key="tern_boost")
    m = res["gas_zone"] if zone.startswith("Gas") else np.ones(g["nact"], bool)
    if m.sum() > 2500:
        rng = np.random.default_rng(0)
        keep = np.zeros_like(m)
        near = m & (dmin < 600)
        far = np.nonzero(m & ~near)[0]
        keep[near] = True
        keep[rng.choice(far, size=min(len(far), max(2500 - near.sum(), 0)), replace=False)] = True
        m = keep

    def colvals(sn):
        if colby.startswith("Distance"):
            return np.log10(np.maximum(dmin[m], 1.0)), "log10 r, m", "Viridis", 0.0, 4.0
        if colby == "Pressure":
            return sn["p"][m] / PSI, "psi", "Turbo", None, None
        if colby == "Layer":
            return g["K"][m] + 1.0, "layer", "Portland", 1, g["nk"]
        return sn["excess"][m], "ΔSo", "RdPu", 0, None

    frames = []
    for i, sn in enumerate(snaps):
        cv, ct, cs, cmn, cmx = colvals(sn)
        frames.append(go.Frame(name=f"{times[i]:.2f}", data=[go.Scatterternary(
            a=sn["Sg"][m], b=sn["So"][m], c=sn["Sw"][m], mode="markers",
            marker=dict(size=5, color=cv, colorscale=cs, cmin=cmn, cmax=cmx, showscale=True,
                        colorbar=dict(title=ct), opacity=0.8),
            hovertemplate="Sg=%{a:.3f}<br>So=%{b:.3f}<br>Sw=%{c:.3f}<extra></extra>")]))
    fig = go.Figure(data=frames[-1].data, frames=frames)
    rp = res["rp"]
    fig.update_layout(
        title="Phase-saturation ternary diagram — animated through the simulation",
        ternary=dict(sum=1, aaxis=dict(title="Sg (gas)", color=GAS_COLOR, min=0),
                     baxis=dict(title="So (condensate)", color=OIL_COLOR, min=0),
                     caxis=dict(title="Sw (water)", color=WATER_COLOR, min=0)),
        height=640, margin=dict(t=60, b=40),
        updatemenus=[dict(type="buttons", x=0.0, y=-0.02, xanchor="left", yanchor="top", direction="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=450, redraw=True),
                                                         fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
        sliders=[dict(active=len(frames) - 1, x=0.12, len=0.85, y=-0.02, currentvalue=dict(prefix="t = ", suffix=" yr"),
                      steps=[dict(label=fr.name, method="animate",
                                  args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for fr in frames])],
    )
    c1, c2 = st.columns([1.15, 1])
    c1.plotly_chart(fig, width="stretch")
    c1.caption(f"Cells migrate from the initial point (Sg≈{1-rp['swc']:.2f}, So=0, Sw={rp['swc']:.2f}) towards "
               "the condensate apex near producers (banking) and towards the water apex where the aquifer "
               "or water injection invades.")
    with c2:
        ti = st.select_slider("Map time", options=list(range(len(snaps))), value=len(snaps) - 1,
                              format_func=lambda i: f"{times[i]:.2f} yr", key="tern_t")
        k = st.slider("Map layer", 1, g["nk"], 1, key="tern_k") - 1
        sn = snaps[ti]
        rgb = ternary_rgb(sn["Sg"], sn["So"], sn["Sw"], s["tern_boost"])
        fig2 = plt.figure(figsize=(7.5, 7.2))
        ax = fig2.add_axes([0.08, 0.30, 0.88, 0.66])
        draw_map(ax, g, None, k, W, f"Ternary saturation map — layer {k+1}, {times[ti]:.2f} yr", rgb=rgb,
                 show_grid=False)
        axl = fig2.add_axes([0.35, 0.01, 0.3, 0.22])
        ternary_legend(axl, s["tern_boost"])
        st.pyplot(fig2, clear_figure=True)
        plt.close(fig2)
        d = "I"
        idx = prods[0]["j"] if prods else g["nj"] // 2
        idx = st.slider("Ternary cross-section (row J)", 0, g["nj"] - 1, int(idx), key="tern_xs")
        fig3, ax3 = plt.subplots(figsize=(7.5, 3.6))
        draw_section(ax3, g, d, idx, None, W, res["simp"]["gwc_m"], None, None, None,
                     f"Ternary section J={idx}", "", rgb=rgb, vex=12.0)
        fig3.tight_layout()
        st.pyplot(fig3, clear_figure=True)
        plt.close(fig3)


def tab_3d(res):
    g, W, snaps = res["grid"], res["wells"], res["snaps"]
    times = [sn["t"] / (365.25 * DAY) for sn in snaps]
    c1, c2, c3, c4 = st.columns(4)
    prop = c1.selectbox("Property", ["Condensate saturation So", "Bank excess (isolated bank)", "Pressure",
                                     "Gas saturation Sg", "Water saturation Sw", "Ternary colour",
                                     "krg ratio"], key="r3_prop")
    ti = c2.select_slider("Time", options=list(range(len(snaps))), value=len(snaps) - 1,
                          format_func=lambda i: f"{times[i]:.2f} yr", key="r3_t")
    vex = c3.slider("Vertical exaggeration", 1.0, 30.0, 8.0, key="r3_vex")
    kr = c4.slider("Layers", 1, g["nk"], (1, g["nk"]), key="r3_k")
    sn = snaps[ti]
    kr0 = (kr[0] - 1, kr[1] - 1)
    if prop == "Bank excess (isolated bank)":
        thr = st.slider("Show cells with excess So above", 0.01, 0.2, 0.03, step=0.01, key="r3_thr")
        mask = sn["excess"] > thr
        fig = mesh3d(g, sn["excess"], kr0, vex, cmap="RdPu", cmin=0, cmax=max(0.05, float(sn["excess"].max())),
                     mask=mask, ghost=True, title=f"Condensate bank (excess > {thr}) at {times[ti]:.2f} yr",
                     wells=W, show_lines=False, colorbar_title="ΔSo")
        st.caption(f"{int(mask.sum())} bank cells. Other cells are drawn as a faint ghost so the bank around each "
                   "well stands out in 3D.")
    elif prop == "Ternary colour":
        rgb = ternary_rgb(sn["Sg"], sn["So"], sn["Sw"], st.session_state.get("tern_boost", 2.5))
        fig = mesh3d(g, None, kr0, vex, rgb=rgb, title=f"Ternary saturation (R=gas, G=condensate, B=water) "
                     f"at {times[ti]:.2f} yr", wells=W)
    else:
        if prop.startswith("Condensate"):
            v, cm, a, b, lab = sn["So"], "YlGn", 0.0, max(0.3, float(sn["So"].max())), "So"
        elif prop == "Pressure":
            v, cm, lab = sn["p"] / PSI, "Turbo", "psi"
            a, b = float(v.min()), float(v.max())
        elif prop.startswith("Gas"):
            v, cm, a, b, lab = sn["Sg"], "Reds", 0.0, 1.0, "Sg"
        elif prop.startswith("Water"):
            v, cm, a, b, lab = sn["Sw"], "Blues", 0.0, 1.0, "Sw"
        else:
            k0 = snaps[0]["krg"]
            v = np.where(k0 > 1e-6, sn["krg"] / np.maximum(k0, 1e-9), 1.0)
            cm, a, b, lab = "RdYlGn", 0.0, 1.0, "krg/krg0"
        fig = mesh3d(g, v, kr0, vex, cmap=cm, cmin=a, cmax=b, title=f"{prop} at {times[ti]:.2f} yr",
                     wells=W, colorbar_title=lab)
    st.plotly_chart(fig, width="stretch")


def tab_scenarios(res):
    s = st.session_state
    U = units(s["units"] == "Field")
    st.markdown("Save the current run under a name, change inputs (e.g. activate GI-1 for gas cycling, "
                "change Krc endpoint, faults' multipliers, rates), run again and compare.")
    c1, c2 = st.columns([3, 1])
    name = c1.text_input("Scenario name", value=f"Run {len(s['scenarios'])+1}", key="scen_name")
    if c2.button("💾 Save current run", width="stretch") and res is not None:
        bm = bank_metrics(res, 0.03)
        s["scenarios"][name] = dict(field=res["field"].copy(), bank=bm, N0=res["N0"])
        st.success(f"Saved '{name}'.")
    if not s["scenarios"]:
        st.info("No saved scenarios yet.")
        return
    picks = st.multiselect("Scenarios to compare", list(s["scenarios"]), default=list(s["scenarios"]),
                           key="scen_picks")
    metric = st.selectbox("Metric", ["Gas rate", "Condensate rate", "Cum gas", "Cum condensate",
                                     "Average pressure", "Condensate left in reservoir", "Mean bank radius"],
                          key="scen_metric")
    f = go.Figure()
    summ = []
    for n, nm in enumerate(picks):
        d = s["scenarios"][nm]
        F = d["field"]
        x = F.t_days / 365.25
        if metric == "Mean bank radius":
            b = d["bank"]
            if b.empty:
                continue
            bb = b.groupby("t_years").r_eq.mean()
            xx, y = bb.index, bb.values
        else:
            xx = x
            y = {"Gas rate": U["qg"](F.qg), "Condensate rate": U["ql"](F.qo), "Cum gas": U["cg"](F.cum_gp),
                 "Cum condensate": U["cl"](F.cum_op), "Average pressure": U["p"](F.p_avg),
                 "Condensate left in reservoir": U["cl"](F.liq_in_place)}[metric]
        f.add_trace(go.Scatter(x=xx, y=y, name=nm, mode="lines", line=dict(width=3, color=WELL_PALETTE[n % 10])))
        L = F.iloc[-1]
        summ.append({"Scenario": nm, f"Cum gas, {U['cg_u']}": round(U["cg"](L.cum_gp), 2),
                     f"Cum cond., {U['cl_u']}": round(U["cl"](L.cum_op), 3),
                     "Gas RF %": round(100 * (L.cum_gp - L.cum_gi) / max(d["N0"][0], 1), 2),
                     "Cond. RF %": round(100 * L.cum_op / max(d["N0"][1], 1), 2),
                     f"Final p, {U['p_u']}": round(U["p"](L.p_avg), 0)})
    f.update_layout(title=metric, xaxis_title="Years", template="plotly_white", height=430, hovermode="x unified")
    st.plotly_chart(f, width="stretch")
    st.dataframe(pd.DataFrame(summ), hide_index=True, width="stretch")
    if st.button("🗑 Clear all scenarios"):
        s["scenarios"] = {}
        st.rerun()


def tab_data(res):
    s = st.session_state
    U = units(s["units"] == "Field")
    F = res["field"].copy()
    out = pd.DataFrame({
        "Years": F.t_days / 365.25,
        f"Gas rate, {U['qg_u']}": U["qg"](F.qg), f"Condensate rate, {U['ql_u']}": U["ql"](F.qo),
        f"Water rate, {U['ql_u']}": U["ql"](F.qw), f"Gas inj, {U['qg_u']}": U["qg"](F.qgi),
        f"Water inj, {U['ql_u']}": U["ql"](F.qwi), f"Avg pressure, {U['p_u']}": U["p"](F.p_avg),
        f"Cum gas, {U['cg_u']}": U["cg"](F.cum_gp), f"Cum condensate, {U['cl_u']}": U["cl"](F.cum_op),
        f"Cum water, {U['cl_u']}": U["cl"](F.cum_wp),
        f"Condensate in reservoir liquid, {U['cl_u']}": U["cl"](F.liq_in_place),
        "MB error gas": F.mb_err_gas, "MB error cond": F.mb_err_cond, "Time steps": F.steps,
    })
    st.markdown("**Field profile**")
    st.dataframe(out, width="stretch", height=300)
    st.download_button("⬇ Field profile CSV", out.to_csv(index=False).encode(), "field_profile.csv", "text/csv")
    Wd = res["wellsdf"].copy()
    wo = pd.DataFrame({
        "Years": Wd.t_days / 365.25, "Well": Wd.well, "Type": Wd.type,
        f"Gas rate, {U['qg_u']}": U["qg"](Wd.qg), f"Condensate rate, {U['ql_u']}": U["ql"](Wd.qo),
        f"Water rate, {U['ql_u']}": U["ql"](Wd.qw), f"Gas inj, {U['qg_u']}": U["qg"](Wd.qgi),
        f"Water inj, {U['ql_u']}": U["ql"](Wd.qwi), f"BHP, {U['p_u']}": U["p"](Wd.bhp),
        f"Well-block p, {U['p_u']}": U["p"](Wd.p_wellblock), "Well-block So": Wd.so_wellblock,
        "Krg ratio": Wd.krg_ratio, f"Cum gas, {U['cg_u']}": U["cg"](Wd.cum_gp),
        f"Cum cond., {U['cl_u']}": U["cl"](Wd.cum_op),
    })
    st.markdown("**Well profiles**")
    st.dataframe(wo, width="stretch", height=300)
    st.download_button("⬇ Well profiles CSV", wo.to_csv(index=False).encode(), "well_profiles.csv", "text/csv")
    g = res["grid"]
    sn = res["snaps"][-1]
    cells = pd.DataFrame({"I": g["I"] + 1, "J": g["J"] + 1, "K": g["K"] + 1, "X": g["xc"][g["I"], g["J"]],
                          "Y": g["yc"][g["I"], g["J"]], "Depth": g["depth"], "kh_mD": g["kh"][g["I"], g["J"], g["K"]],
                          "phi": g["phi"][g["I"], g["J"], g["K"]], "Block": g["block"][g["I"], g["J"]],
                          f"p_{U['p_u']}": U["p"](sn["p"]), "Sg": sn["Sg"], "So": sn["So"], "Sw": sn["Sw"],
                          "Bank_excess": sn["excess"]})
    st.download_button("⬇ Final cell state CSV (I,J,K,X,Y,props)", cells.to_csv(index=False).encode(),
                       "final_cells.csv", "text/csv")


def tab_method():
    st.markdown("### Mathematical formulation (as implemented)")
    st.markdown("**1. Grid.** Curvilinear corner-point grid. Logical coordinates $(u,v)\\in[0,1]^2$ are mapped "
                "to map coordinates through a curved (sagitta $b_s$), sheared and rotated anticline axis; "
                "the top structure is a double-plunging, asymmetric dome with a saddle:")
    st.latex(r"D_{top}(u,v)=D_c+R\left[1-e^{-(s/\sigma_s)^2-(t_\mathrm{eff}/\sigma_t)^2}\right]"
             r"+h_{sad}\,e^{-((s-s_0)/0.16)^2}e^{-(t/0.7)^2}+\varepsilon(u,v),\quad s=2u-1,\;t=2v-1")
    st.markdown("Each fault adds a displacement to its downthrown side with along-strike taper and drag:")
    st.latex(r"\Delta z = T_f\,\left(1-\xi^2\right)^{0.3}\left(0.35+0.65\,e^{-|d_\perp|/L_d}\right),\;"
             r"\xi = 2\,\lambda_\parallel-1")
    st.markdown("Corner depths are computed per cell, so nodes split across faults (corner-point). "
                "Cross-fault non-neighbour connections use layer juxtaposition:")
    st.latex(r"T_{ab}=M_f\,\frac{T_aT_b}{T_a+T_b},\quad T_a=\frac{k_a\,L_e\,\Delta z_{ab}^{ov}}{d_a},\quad"
             r"\Delta z_{ab}^{ov}=\min(z^b_a,z^b_b)-\max(z^t_a,z^t_b)")
    st.markdown("**2. Fluid.** Wet-gas/live-condensate black-oil: surface components gas (g), condensate (o), "
                "water (w). Phase split at pressure $p$ (saturated):")
    st.latex(r"N_g=G+R_sL,\quad N_o=L+R_vG\;\Rightarrow\;G=\frac{N_g-R_sN_o}{1-R_sR_v},\;"
             r"L=\frac{N_o-R_vN_g}{1-R_sR_v},\quad V_g=B_gG,\;V_o=B_oL")
    st.markdown("If $L<0$ the gas is undersaturated (single phase, $r_v=N_o/N_g$).")
    st.markdown("**3. Conservation** for each component $c$ in cell $i$:")
    st.latex(r"\frac{N_{c,i}^{n+1}-N_{c,i}^{n}}{\Delta t}=\sum_j\sum_\alpha "
             r"T_{ij}\lambda_\alpha^{up}\,\xi_{c\alpha}^{up}\left[(p_j-p_i)-\bar\rho_\alpha g(D_j-D_i)\right]+q_{c,i}")
    st.markdown("with $\\xi_{g,gas}=1/B_g$, $\\xi_{o,gas}=r_v/B_g$, $\\xi_{g,oil}=r_s/B_o$, $\\xi_{o,oil}=1/B_o$, "
                "$\\xi_{w,w}=1/B_w$ and phase-potential upwinding.")
    st.markdown("**4. Pressure equation (IMPES, volume balance).** Requiring $V_p(p^{n+1})=V_f(p^{n+1},N^{n+1})$ "
                "and linearising with partial volumes $\\bar v_c=\\partial V_f/\\partial N_c$:")
    st.latex(r"\left(V_{p0}c_r-\frac{\partial V_f}{\partial p}\right)(p_i^{n+1}-p_i^n)"
             r"-\Delta t\sum_c\bar v_{c,i}\Big[\sum_j F_{c,ij}(p^{n+1})+q_{c,i}\Big]=V_{f,i}^n-V_{p,i}^n")
    st.latex(r"\bar v_g=\frac{B_g-B_oR_v}{1-R_sR_v},\qquad \bar v_o=\frac{B_o-B_gR_s}{1-R_sR_v}")
    st.markdown("The right-hand side corrects volume drift every step; component masses are then updated explicitly "
                "(mass-conservative to round-off) and re-flashed. Time steps adapt to Δp, throughput CFL and ΔS.")
    st.markdown("**5. Relative permeability** (Corey, gas trapping by water, optional capillary-number effect):")
    st.latex(r"k_{rg}=k_{rg}^0\left(\frac{S_g-S_{gc}^*}{1-S_{wc}-S_{cc}-S_{gc}}\right)^{n_g},\quad"
             r"k_{rc}=k_{rc}^0\left(\frac{S_o-S_{cc}}{1-S_{wc}-S_{cc}-S_{gc}}\right)^{n_c}")
    st.latex(r"N_c=\frac{\mu_g u_g}{\sigma},\quad X=\frac{1}{1+(N_c/N_{c,b})^{m}},\quad "
             r"S_{cc}\to XS_{cc},\;n\to1+(n-1)X,\;k_r^0\to Xk_r^0+(1-X)")
    st.markdown("**6. Wells.** Peaceman index on the quadrilateral cell, $r_0=0.14\\sqrt{\\Delta x^2+\\Delta y^2}$:")
    st.latex(r"WI=\frac{2\pi k h}{\ln(r_0/r_w)+S},\qquad q_{\alpha}=WI\,\lambda_\alpha\,(p_i-p_{wf}-\rho g\Delta D)")
    st.markdown("Gas-rate control solves $p_{wf}$ explicitly from the current gas productivity, limited by minimum "
                "BHP; injectors are rate-controlled with a maximum BHP.")
    st.markdown("**7. Banking diagnostics.**")
    st.latex(r"\Delta S_o^{bank}=S_o-S_{o,CCE}(p)\,(1-S_w),\qquad r_{eq}=\sqrt{\frac{\sum A_{bank}}{\pi\,n_{layers}}}")
    st.info("Scope: a synthetic, physically consistent screening sector model for method development and "
            "teaching. It is not history-matched to any field. For a field study, replace the correlations with "
            "EOS-tuned PVT tables and the synthetic structure with interpreted surfaces/faults.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Gas-Condensate Sector Simulation Studio", page_icon="🛢️", layout="wide")
    init_state()
    st.title("🛢️ Gas-Condensate Sector Simulation Studio")
    st.caption("Synthetic anticline with faults • curvilinear corner-point grid • multi-well IMPES wet-gas model • "
               "emergent condensate banking • ternary saturation views")
    status_slot = st.empty()
    live_slot = st.empty()
    run, tables = sidebar()

    gp, faults, wells, pvt_args, rp, simp = gather_inputs(tables)
    try:
        g = get_grid(gp, wells, faults)
        pvt = PVT(**pvt_args)
        W = locate_wells(g, wells, st.session_state["rw_m"])
    except Exception as exc:
        st.error(f"Grid / PVT could not be built from the current inputs: {exc}")
        return

    if run:
        launch(tables, status_slot, live_slot)
        live_slot.empty()

    res = st.session_state.get("result")
    tabs = st.tabs(["🗺️ Structure & Grid", "🧪 PVT & Rel-perm", "📈 Production", "💧 Condensate Bank",
                    "🔺 Ternary", "🌐 3D Results", "📊 Scenarios", "📋 Data", "📐 Formulation"])
    with tabs[0]:
        tab_structure(g, W, pvt, simp, wells)
    with tabs[1]:
        tab_pvt(pvt, rp, simp)
    need = "Set the inputs in the sidebar and press **▶ RUN SIMULATION**."
    with tabs[2]:
        tab_production(res) if res else st.info(need)
    with tabs[3]:
        tab_bank(res) if res else st.info(need)
    with tabs[4]:
        tab_ternary(res) if res else st.info(need)
    with tabs[5]:
        tab_3d(res) if res else st.info(need)
    with tabs[6]:
        tab_scenarios(res)
    with tabs[7]:
        tab_data(res) if res else st.info(need)
    with tabs[8]:
        tab_method()
    if res:
        st.caption(f"Results shown are from the last run ({res['grid']['nact']:,} cells, "
                   f"{res['log']['steps']} steps). Changing sidebar inputs does not alter them until you run again.")


if __name__ == "__main__":
    main()
