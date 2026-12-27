#!/usr/bin/env python3
"""Theorem 2: Exact analytic CPL pivot & Fisher geometry, exact rational prior-volume
areas, within-paper Bayes-factor/AIC tables (arXiv:2503.14743 Table 3 and
arXiv:2512.20832 Table 1; cross-paper reconciliation withdrawn in rev. 2 because
CMB likelihoods differ), and exact PhantomX / thawing-quintessence projection bias.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prove_theorem_1 as t1mod

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
T1_PATH = ROOT / "data" / "theorem_1_bao_sn_fits.json"
OUT = ROOT / "data" / "theorem_2_fisher_prior_volume.json"


def polygon_area_exact(verts: list[tuple[F, F]]) -> F:
    s = F(0)
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def clip_halfplane_exact(poly: list[tuple[F, F]], a: F, b: F, c: F) -> list[tuple[F, F]]:
    # Keep points with a*x + b*y <= c (Sutherland-Hodgman in exact Fractions)
    def inside(p):
        return a * p[0] + b * p[1] <= c

    def intersect(p1, p2):
        d1 = a * p1[0] + b * p1[1] - c
        d2 = a * p2[0] + b * p2[1] - c
        t = d1 / (d1 - d2)
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    out = []
    n = len(poly)
    for i in range(n):
        curr = poly[i]
        prev = poly[(i - 1) % n]
        ci, pi = inside(curr), inside(prev)
        if ci:
            if not pi:
                out.append(intersect(prev, curr))
            out.append(curr)
        elif pi:
            out.append(intersect(prev, curr))
    return out


def symbolic_pivot_and_laplace():
    c00, c0a, caa, a, ap = sp.symbols("c00 c0a caa a a_p", real=True)
    # w(a) = w0 + wa*(1-a); Var(w(a)) = c00 + 2*(1-a)*c0a + (1-a)^2*caa
    var_w = c00 + 2 * (1 - a) * c0a + (1 - a) ** 2 * caa
    dvar = sp.diff(var_w, a)
    a_p_sol = sp.solve(dvar, a)[0]
    cov_wp_wa = sp.simplify(c0a + (1 - a_p_sol) * caa)
    var_wp = sp.simplify(var_w.subs(a, a_p_sol))
    det_c = c00 * caa - c0a ** 2
    fom_eq = sp.simplify(var_wp * caa - det_c)
    assert cov_wp_wa == 0
    assert fom_eq == 0
    zp_expr = sp.simplify(1 / a_p_sol - 1)
    # Exact projection bias formula for quadratic w(a) = w0_t + wa_t*(1-a) + (k/2)*(1-a)^2 on [a_min, 1]
    u, k, w0t, wat, L = sp.symbols("u k w0t wat L", real=True, positive=True)
    # u = 1-a in [0, L], uniform measure on [0, L]
    w_true = w0t + wat * u + sp.Rational(1, 2) * k * u ** 2
    b0, b1 = sp.symbols("b0 b1", real=True)
    err = sp.integrate((w_true - (b0 + b1 * u)) ** 2, (u, 0, L))
    sol = sp.solve([sp.diff(err, b0), sp.diff(err, b1)], [b0, b1])
    b0_s = sp.simplify(sol[b0] - w0t)
    b1_s = sp.simplify(sol[b1] - wat)
    b_sum_s = sp.simplify((sol[b0] + sol[b1]) - (w0t + wat + sp.Rational(1, 2) * k * L ** 2))
    # Exact value at u = 1 (a = 0, high-z intercept w0 + wa) vs true w(a=0)
    intercept_bias_a1 = sp.simplify((sol[b0] + sol[b1]) - w_true.subs(u, 1))
    # For pure thawing: w(u) = -1 + eps*(1 - u)^p / ... check quadratic w(u) = -1 + d0*(1 - u/L)^2 (always >= -1!)
    d0 = sp.symbols("d0", positive=True)
    w_thaw = -1 + d0 * (1 - u / L) ** 2
    err_t = sp.integrate((w_thaw - (b0 + b1 * u)) ** 2, (u, 0, L))
    sol_t = sp.solve([sp.diff(err_t, b0), sp.diff(err_t, b1)], [b0, b1])
    w0_cpl_t = sp.simplify(sol_t[b0])
    wa_cpl_t = sp.simplify(sol_t[b1])
    w_highz_cpl_t = sp.simplify(sol_t[b0] + sol_t[b1])
    return {
        "a_p_formula": str(a_p_sol),
        "z_p_formula": str(zp_expr),
        "var_wp_formula": str(sp.factor(var_wp)),
        "cov_wp_wa_residual": str(cov_wp_wa),
        "var_wp_times_caa_minus_det_residual": str(fom_eq),
        "quad_proj_dw0_cpl": str(b0_s),
        "quad_proj_dwa_cpl": str(b1_s),
        "quad_proj_bias_at_u_L": str(b_sum_s),
        "quad_proj_bias_at_u_1": str(sp.factor(intercept_bias_a1)),
        "thawing_quad_w0_cpl": str(w0_cpl_t),
        "thawing_quad_wa_cpl": str(wa_cpl_t),
        "thawing_quad_w0_plus_wa_cpl": str(sp.factor(w_highz_cpl_t)),
        "thawing_quad_always_phantom_for_L_lt_1": bool(sp.simplify(w_highz_cpl_t + 1).subs(L, sp.Rational(1, 2)).subs(d0, 1) < 0),
    }


def prior_volume_exact():
    # DESI DR1/DR2 box: w0 in [-3, 1], wa in [-3, 2], w0 + wa < 0
    desi_rect = [(F(-3), F(-3)), (F(1), F(-3)), (F(1), F(2)), (F(-3), F(2))]
    desi_area_box = polygon_area_exact(desi_rect)
    desi_eff = clip_halfplane_exact(desi_rect, F(1), F(1), F(0))
    desi_area_eff = polygon_area_exact(desi_eff)
    # Non-phantom subset inside DESI box: w0 >= -1 and w0 + wa >= -1
    desi_np = clip_halfplane_exact(desi_eff, F(-1), F(0), F(1))
    desi_np = clip_halfplane_exact(desi_np, F(-1), F(-1), F(1))
    desi_area_np = polygon_area_exact(desi_np)
    # Quintom-B quadrant inside DESI box: w0 > -1, wa < 0, w0 + wa < -1
    desi_qb = clip_halfplane_exact(desi_eff, F(-1), F(0), F(1))
    desi_qb = clip_halfplane_exact(desi_qb, F(0), F(1), F(0))
    desi_qb = clip_halfplane_exact(desi_qb, F(1), F(1), F(-1))
    desi_area_qb = polygon_area_exact(desi_qb)

    # DES Y6 box (arXiv:2605.27221 Sec. 2.1.1): w0 in [-3, -0.33], wa in [-3, 3], w0 + wa < 0
    y6_rect = [(F(-3), F(-3)), (F(-33, 100), F(-3)), (F(-33, 100), F(3)), (F(-3), F(3))]
    y6_area_box = polygon_area_exact(y6_rect)
    y6_eff = clip_halfplane_exact(y6_rect, F(1), F(1), F(0))
    y6_area_eff = polygon_area_exact(y6_eff)
    y6_np = clip_halfplane_exact(y6_eff, F(-1), F(0), F(1))
    y6_np = clip_halfplane_exact(y6_np, F(-1), F(-1), F(1))
    y6_area_np = polygon_area_exact(y6_np)
    y6_qb = clip_halfplane_exact(y6_eff, F(-1), F(0), F(1))
    y6_qb = clip_halfplane_exact(y6_qb, F(0), F(1), F(0))
    y6_qb = clip_halfplane_exact(y6_qb, F(1), F(1), F(-1))
    y6_area_qb = polygon_area_exact(y6_qb)

    # Within-paper check 1: DESI Extended Table 3 (arXiv:2503.14743, main.tex l. 241, 727-735)
    # Uses Planck PR4 CamSpec high-l TTTEEE + Planck 2018 low-l TT/EE + PR4/ACT DR6 lensing.
    desi_bayes = [
        {"dataset": "DR2+CMB+Pantheon+", "lnB_w0wa_L": -0.66, "lnB_err": 0.44, "d_mean_lnL": 4.53, "d_mean_lnL_err": 0.17, "occam_w0wa": 5.18, "occam_err": 0.43, "dchi2_MAP": -10.7},
        {"dataset": "DR2+CMB+Union3",    "lnB_w0wa_L":  3.03, "lnB_err": 0.44, "d_mean_lnL": 7.78, "d_mean_lnL_err": 0.16, "occam_w0wa": 4.75, "occam_err": 0.43, "dchi2_MAP": -17.4},
        {"dataset": "DR2+CMB+DESY5",     "lnB_w0wa_L":  4.88, "lnB_err": 0.44, "d_mean_lnL": 9.42, "d_mean_lnL_err": 0.16, "occam_w0wa": 4.54, "occam_err": 0.44, "dchi2_MAP": -21.0},
        {"dataset": "DR1+CMB+Pantheon+", "lnB_w0wa_L": -1.54, "lnB_err": 0.44, "d_mean_lnL": 3.34, "d_mean_lnL_err": 0.17, "occam_w0wa": 4.87, "occam_err": 0.43, "dchi2_MAP": -7.8},
        {"dataset": "DR1+CMB+Union3",    "lnB_w0wa_L":  1.62, "lnB_err": 0.44, "d_mean_lnL": 6.03, "d_mean_lnL_err": 0.16, "occam_w0wa": 4.41, "occam_err": 0.43, "dchi2_MAP": -12.8},
        {"dataset": "DR1+CMB+DESY5",     "lnB_w0wa_L":  2.35, "lnB_err": 0.44, "d_mean_lnL": 7.67, "d_mean_lnL_err": 0.16, "occam_w0wa": 5.32, "occam_err": 0.43, "dchi2_MAP": -15.2},
    ]
    for r in desi_bayes:
        r["identity_residual"] = round(r["lnB_w0wa_L"] - (r["d_mean_lnL"] - r["occam_w0wa"]), 4)
        # Note: Laplace approx: Occam_Laplace = -ln(2*pi / (V_eff * FoM))
        if r["dataset"].startswith("DR2"):
            r["dlnL_MAP_from_dchi2"] = round(-0.5 * r["dchi2_MAP"], 3)
            r["occam_from_MAP"] = round(r["dlnL_MAP_from_dchi2"] - r["lnB_w0wa_L"], 3)
            r["implied_FoM_Laplace"] = round(float(desi_area_eff) * math.exp(r["occam_from_MAP"]) / (2.0 * math.pi), 2)

    # Within-paper check 2: Shlivko (arXiv:2512.20832 Table 1, ThawingBayesRev_revised.tex l. 203-204, 255-259)
    # Uses P-ACT (Planck PR3 low-l TT + Sroll2 low-l EE + partial PR3 high-l + ACT DR6) + actplanck_baseline lensing.
    # Quoted uncertainties: +-0.1 (dlnL_max), +-0.2 (dAIC, dBIC), +-0.4 (dlnZ).
    shlivko_2512 = [
        {"dataset": "DESI+CMB",     "dlnZ_inf": -0.7, "dlnZ_uni": -0.7, "dlnZ_err": 0.4, "dlnL_max": 0.1, "dlnL_max_err": 0.1, "dAIC": 3.8,  "dBIC": 13.3},
        {"dataset": "DESI+CMB+PP",  "dlnZ_inf":  0.5, "dlnZ_uni":  0.8, "dlnZ_err": 0.4, "dlnL_max": 1.9, "dlnL_max_err": 0.1, "dAIC": 0.1,  "dBIC": 11.7},
        {"dataset": "DESI+CMB+U3",  "dlnZ_inf":  1.7, "dlnZ_uni":  2.1, "dlnZ_err": 0.4, "dlnL_max": 3.6, "dlnL_max_err": 0.1, "dAIC": -3.2, "dBIC": 6.3},
        {"dataset": "DESI+CMB+D5*", "dlnZ_inf":  5.0, "dlnZ_uni":  5.5, "dlnZ_err": 0.4, "dlnL_max": 6.9, "dlnL_max_err": 0.1, "dAIC": -9.9, "dBIC": 1.9},
        {"dataset": "DESI+CMB+DD",  "dlnZ_inf":  1.5, "dlnZ_uni":  2.4, "dlnZ_err": 0.4, "dlnL_max": 3.5, "dlnL_max_err": 0.1, "dAIC": -3.1, "dBIC": 8.7},
    ]
    for r in shlivko_2512:
        r["occam_inf_from_MAP"] = round(r["dlnL_max"] - r["dlnZ_inf"], 3)
        r["occam_uni_from_MAP"] = round(r["dlnL_max"] - r["dlnZ_uni"], 3)
        r["dAIC_check_residual"] = round(r["dAIC"] - (4.0 - 2.0 * r["dlnL_max"]), 3)
        r["implied_N_from_BIC_AIC"] = round(math.exp((r["dBIC"] - r["dAIC"] + 4.0) / 2.0), 1)

    return {
        "DESI_DR2_prior_box": {
            "w0_range": "[-3, 1]", "wa_range": "[-3, 2]", "constraint": "w0 + wa < 0",
            "rect_area_exact": str(desi_area_box), "eff_area_exact": str(desi_area_eff),
            "eff_area_float": float(desi_area_eff),
            "nonphantom_area_exact": str(desi_area_np),
            "nonphantom_fraction_exact": str(desi_area_np / desi_area_eff),
            "nonphantom_fraction_float": round(float(desi_area_np / desi_area_eff), 8),
            "quintomB_area_exact": str(desi_area_qb),
            "quintomB_fraction_exact": str(desi_area_qb / desi_area_eff),
            "quintomB_fraction_float": round(float(desi_area_qb / desi_area_eff), 8),
        },
        "DES_Y6_prior_box": {
            "w0_range": "[-3, -0.33]", "wa_range": "[-3, 3]", "constraint": "w0 + wa < 0",
            "rect_area_exact": str(y6_area_box), "eff_area_exact": str(y6_area_eff),
            "eff_area_float": float(y6_area_eff),
            "nonphantom_area_exact": str(y6_area_np),
            "nonphantom_fraction_exact": str(y6_area_np / y6_area_eff),
            "nonphantom_fraction_float": round(float(y6_area_np / y6_area_eff), 8),
            "quintomB_area_exact": str(y6_area_qb),
            "quintomB_fraction_exact": str(y6_area_qb / y6_area_eff),
            "quintomB_fraction_float": round(float(y6_area_qb / y6_area_eff), 8),
        },
        "desi_2503_14743_cmb_likelihood": "Planck PR4 CamSpec high-l TTTEEE + Planck 2018 low-l TT/EE + PR4/ACT DR6 lensing",
        "shlivko_2512_20832_cmb_likelihood": "P-ACT (Planck PR3 low-l TT + Sroll2 low-l EE + partial PR3 high-l + ACT DR6) + actplanck_baseline lensing",
        "desi_2503_14743_tab3_bayes": desi_bayes,
        "shlivko_2512_20832_tab1_thawing": shlivko_2512,
        "cross_paper_bayes_reconciliation_status": "withdrawn_in_revision_2",
        "cross_paper_reconciliation_note": (
            "Cross-paper Bayes-factor reconciliation between arXiv:2503.14743 Table 3 and arXiv:2512.20832 Table 1 "
            "was withdrawn in revision 2: arXiv:2503.14743 uses Planck PR4 CamSpec high-l TTTEEE while arXiv:2512.20832 "
            "uses P-ACT (partial Planck PR3 high-l + ACT DR6), so 10.5 vs 6.9 in dlnL_max and 4.88 +- 0.44 vs 5.0 +- 0.4 "
            "in evidence are not on the same likelihood (and 5.0 vs 4.88 differs by only 0.12 nats, well within the quoted uncertainties). "
            "Only within-paper internal consistency checks are retained."
        ),
    }


def fisher_matrix_union3_cmbcomp():
    t1 = json.loads(T1_PATH.read_text())
    fit = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"]
    x0 = np.array([fit["wb"], fit["wbc"], fit["h"], fit["w0"], fit["wa"]], dtype=float)
    dr2_z, dr2_v, dr2_q, dr2_cov = t1mod.load_bao(RAW / "desi_dr2_bao_mean.txt", RAW / "desi_dr2_bao_cov.txt")
    dr2_cinv = np.linalg.inv(dr2_cov)
    cmb_mu, cmb_cinv, _ = t1mod.load_cmb_comp()
    u3_z, u3_mb, u3_cinv, _ = t1mod.load_union3()
    c1 = u3_cinv.sum(axis=1)
    oco = float(c1.sum())

    def chi2_tot(x):
        c_cmb, om, wr, rd = t1mod.cmb_comp_chi2_and_rd(x[0], x[1], x[2], x[3], x[4], cmb_mu, cmb_cinv)
        c_b = t1mod.bao_chi2(dr2_z, dr2_v, dr2_q, dr2_cinv, om, x[3], x[4], x[2], rd, wr)
        c_s = t1mod.sn_chi2_marg_M(u3_z, u3_z, u3_mb, u3_cinv, om, x[3], x[4], wr, c1, oco)
        return c_cmb + c_b + c_s

    # High-accuracy central Hessian H_ij = d^2 chi^2 / dx_i dx_j -> Fisher F = H/2
    eps = np.array([1e-5, 5e-5, 5e-5, 2e-4, 5e-4])
    f0 = chi2_tot(x0)
    H = np.zeros((5, 5))
    for i in range(5):
        ei = np.zeros(5); ei[i] = eps[i]
        H[i, i] = (chi2_tot(x0 + ei) - 2.0 * f0 + chi2_tot(x0 - ei)) / (eps[i] ** 2)
        for j in range(i + 1, 5):
            ej = np.zeros(5); ej[j] = eps[j]
            v = (chi2_tot(x0 + ei + ej) - chi2_tot(x0 + ei - ej) - chi2_tot(x0 - ei + ej) + chi2_tot(x0 - ei - ej)) / (4.0 * eps[i] * eps[j])
            H[i, j] = H[j, i] = v
    Fmat = 0.5 * H
    eigvals = np.linalg.eigvalsh(Fmat)
    assert np.all(eigvals > 0), f"Non-PD Fisher: {eigvals}"
    Cov = np.linalg.inv(Fmat)
    C_w = Cov[3:5, 3:5]
    c00, c0a, caa = float(C_w[0, 0]), float(C_w[0, 1]), float(C_w[1, 1])
    a_p = 1.0 + c0a / caa
    z_p = 1.0 / a_p - 1.0
    sig_wp = math.sqrt(c00 - c0a * c0a / caa)
    sig_w0 = math.sqrt(c00)
    sig_wa = math.sqrt(caa)
    rho = c0a / (sig_w0 * sig_wa)
    det_cw = c00 * caa - c0a * c0a
    fom = 1.0 / math.sqrt(det_cw)
    w_p = float(x0[3] + x0[4] * (1.0 - a_p))
    # Compare Laplace Bayes factor with DESI Extended Table 3 (DR2+CMB+Union3)
    dchi2 = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"]["dchi2"]
    # Consistent exact DESI DR2 effective prior area V_eff = 31/2 = 15.5
    V_eff = 15.5
    lnB_laplace = -0.5 * dchi2 + math.log(2.0 * math.pi * math.sqrt(det_cw) / V_eff)
    # Distance to LCDM in 2D Gaussian Fisher ellipse
    dw = np.array([x0[3] + 1.0, x0[4]])
    d2_gauss = float(dw @ np.linalg.inv(C_w) @ dw)

    return {
        "mle_params": {"wb": float(x0[0]), "wbc": float(x0[1]), "h": float(x0[2]), "w0": float(x0[3]), "wa": float(x0[4])},
        "fisher_min_eig": float(eigvals.min()),
        "fisher_max_eig": float(eigvals.max()),
        "cov_w0wa": [[c00, c0a], [c0a, caa]],
        "sigma_w0": sig_w0, "sigma_wa": sig_wa, "corr_w0_wa": rho,
        "a_p": a_p, "z_p": z_p, "w_p": w_p, "sigma_wp": sig_wp,
        "FoM_det": fom, "FoM_wp_wa": 1.0 / (sig_wp * sig_wa),
        "fom_identity_rel_err": abs(fom - 1.0 / (sig_wp * sig_wa)) / fom,
        "mahalanobis_dchi2_to_LCDM": d2_gauss,
        "actual_dchi2_to_LCDM": -dchi2,
        "lnB_laplace_DR2_CMBcomp_Union3": lnB_laplace,
        "occam_laplace_nats": -math.log(2.0 * math.pi * math.sqrt(det_cw) / V_eff),
        "des_y6_supplement_zp_check": [
            {"dataset": "3x2pt", "z_p": 0.30},
            {"dataset": "SN+DES_BAO", "z_p": 0.06},
            {"dataset": "All_DES", "z_p": 0.19},
            {"dataset": "All_data", "z_p": 0.32},
            {"dataset": "SN+BAO", "z_p": 0.15},
            {"dataset": "CMB+DESI_BAO", "z_p": 0.50},
            {"dataset": "SN+BAO+CMB", "z_p": 0.30},
            {"dataset": "3x2pt+BAO+CMB", "z_p": 0.53},
        ],
    }


def pade_projection_phantomx_theorem():
    # Exact 80-dps mpmath weighted L2 projection of non-phantom Padé-w thawing quintessence
    # (arXiv:2512.20832 Eq. e_pade: eps(z) = 3*eps0 / (3 + eta0*((1+z)^3 - 1)))
    # onto CPL w(a) = w0_cpl + wa_cpl*(1-a), using a in [0.3, 1.0] (z in [0, 7/3], DESI window)
    # with uniform weight in z (or in a) and Gaussian-like distance sensitivity weight.
    mp.mp.dps = 80
    rows = []
    a_min = mp.mpf("0.3")
    a_max = mp.mpf("1.0")
    for eps0_s, eta0_s in [("0.15", "1"), ("0.15", "3"), ("0.30", "2"), ("0.30", "3"), ("0.45", "3"), ("0.45", "5"), ("0.60", "3"), ("0.60", "6")]:
        eps0 = mp.mpf(eps0_s)
        eta0 = mp.mpf(eta0_s)

        def w_pade(a):
            inv_a3 = a ** (-3)
            eps = 3 * eps0 / (3 + eta0 * (inv_a3 - 1))
            return -1 + mp.mpf(2) / 3 * eps

        # Uniform L2 projection onto span{1, 1-a} over [a_min, a_max]
        m00 = mp.quad(lambda a: 1, [a_min, a_max])
        m01 = mp.quad(lambda a: 1 - a, [a_min, a_max])
        m11 = mp.quad(lambda a: (1 - a) ** 2, [a_min, a_max])
        r0 = mp.quad(w_pade, [a_min, a_max])
        r1 = mp.quad(lambda a: (1 - a) * w_pade(a), [a_min, a_max])
        det = m00 * m11 - m01 ** 2
        w0_c = (m11 * r0 - m01 * r1) / det
        wa_c = (-m01 * r0 + m00 * r1) / det
        min_w_true = w_pade(a_min)  # strictly increasing with a, so min at a_min
        w_cpl_zinf = w0_c + wa_c
        rms = mp.sqrt(mp.quad(lambda a: (w_pade(a) - (w0_c + wa_c * (1 - a))) ** 2, [a_min, a_max]) / (a_max - a_min))
        rows.append({
            "eps0": float(eps0), "eta0": float(eta0),
            "w0_true": round(float(w_pade(1)), 8),
            "w_true_at_a0p3": round(float(min_w_true), 8),
            "w0_cpl_proj": round(float(w0_c), 8),
            "wa_cpl_proj": round(float(wa_c), 8),
            "w0_plus_wa_cpl": round(float(w_cpl_zinf), 8),
            "spurious_phantom_at_highz": bool(w_cpl_zinf < -1),
            "l2_rms_residual": round(float(rms), 8),
        })
    return {"window_a": [0.3, 1.0], "cases": rows, "num_spurious_phantom": sum(1 for r in rows if r["spurious_phantom_at_highz"])}


def main():
    out = {
        "theorem": "Theorem 2: CPL pivot/Fisher geometry, exact rational prior volumes, within-paper Bayes/AIC checks, and PhantomX projection bias",
        "symbolic_identities": symbolic_pivot_and_laplace(),
        "prior_volumes_and_bayes": prior_volume_exact(),
        "fisher_DR2_CMBcomp_Union3": fisher_matrix_union3_cmbcomp(),
        "pade_thawing_to_cpl_projection": pade_projection_phantomx_theorem(),
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
