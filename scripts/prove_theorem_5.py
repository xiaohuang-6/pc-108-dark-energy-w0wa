#!/usr/bin/env python3
"""Theorem 5: Integrated Trans-Planckian Censorship Conjecture (TCC) bounds for
CPL, BA, EXP, LOG, and JBP dark-energy parametrizations in SymPy + 80-dps mpmath,
evaluated at the early initial-time thresholds of arXiv:2504.07791 Eqs. (14) and (16)
and reporting the a_0 = 1 (N = 138.6818) bound strictly as a weak necessary condition.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "theorem_5_tcc_bounds.json"


def prove_five_f_de_forms():
    a, w0, wa = sp.symbols("a w0 wa", positive=True)
    # Verify d/da ln(f_DE(a)) = -3*(1 + w(a)) / a identically for all 5 parametrizations
    forms = {
        "CPL": (
            w0 + wa * (1 - a),
            -3 * (1 + w0 + wa) * sp.log(a) + 3 * wa * (a - 1),
        ),
        "BA": (
            w0 + wa * (1 - a) / (a ** 2 + (1 - a) ** 2),
            -3 * (1 + w0) * sp.log(a) + sp.Rational(3, 2) * wa * sp.log((a ** 2 + (1 - a) ** 2) / a ** 2),
        ),
        "EXP": (
            w0 - wa + wa * sp.exp(1 - a),
            -3 * (1 + w0 - wa) * sp.log(a) - 3 * wa * sp.exp(1) * (sp.Ei(-a) - sp.Ei(-1)),
        ),
        "LOG": (
            w0 - wa * sp.log(a),
            -3 * (1 + w0) * sp.log(a) + sp.Rational(3, 2) * wa * sp.log(a) ** 2,
        ),
        "JBP": (
            w0 + wa * a * (1 - a),
            -3 * (1 + w0) * sp.log(a) - 3 * wa * ((a - 1) - sp.Rational(1, 2) * (a ** 2 - 1)),
        ),
    }
    res = {}
    for name, (w_expr, lnf_expr) in forms.items():
        diff_res = sp.simplify(sp.diff(lnf_expr, a) + 3 * (1 + w_expr) / a)
        # Note: BA check carefully! d/da[-3/2*wa*ln((a^2+(1-a)^2)/a^2)] = -3/2*wa*[ (4a-2)/(2a^2-2a+1) - 2/a ]
        # = -3/2*wa*[ (4a^2-2a - 4a^2 + 4a - 2)/(a*(2a^2-2a+1)) ] = -3*wa*(a-1)/(a*(a^2+(1-a)^2))!
        assert diff_res == 0, f"{name} failed: {diff_res}"
        # Check f_DE(1) = 1 -> lnf(1) = 0
        lnf_1 = sp.simplify(lnf_expr.subs(a, 1))
        assert lnf_1 == 0, f"{name} lnf(1) = {lnf_1}"
        res[name] = {"w_of_a": str(w_expr), "ln_f_of_a": str(lnf_expr), "ode_residual": str(diff_res), "lnf_at_1": str(lnf_1)}

    # Exact BA extrema: g(a) = (1-a)/(a^2+(1-a)^2)
    g_ba = (1 - a) / (a ** 2 + (1 - a) ** 2)
    sols = sorted(sp.solve(sp.diff(g_ba, a), a), key=lambda s: float(s))
    ba_ext = [
        {"a_ext": str(sp.simplify(s)), "g_ext": str(sp.simplify(g_ba.subs(a, s))), "g_float": round(float(g_ba.subs(a, s)), 10)}
        for s in sols
    ]
    return {"parametrizations": res, "BA_extrema": ba_ext}


def tcc_integrated_bounds_mp80():
    # Integrated TCC bound on the late-time branch a >= 1 (neglecting radiation, as in arXiv:2504.07791 Sec. 2.4):
    #   ln(a_f * H(a_f) / H_0) < N_TCC = ln(a_init * M_Pl / H_0)
    # Note: taking today (a_init = a_0 = 1) gives only a WEAK necessary condition.
    # Tighter bounds follow from early EFT-validity initial times in arXiv:2504.07791:
    #   Eq. (14) (\label{tcconah}): onset of radiation domination a_r = 4.4e-11 -> N ~ 116.4
    #   Eq. (16) (\label{eq:bound}): reheating a_i = T_0/T_rh = 1e-29 -> N ~ 73
    # Using unreduced Planck mass m_Pl = 1.2209e19 GeV reproduces 116.447 and 73.519;
    # reduced Planck mass M_Pl_red = 2.435e18 GeV shifts N by -0.5*ln(8*pi) = -1.6122.
    mp.mp.dps = 80
    M_Pl_red_GeV = mp.mpf("2.435e18")
    M_Pl_full_GeV = mp.mpf("1.2209e19")
    H0_GeV = mp.mpf("1.438e-42")  # H_0 = 67.4 km/s/Mpc
    a_r = mp.mpf("4.4e-11")
    a_i_rh = mp.mpf("1e-29")
    om = mp.mpf("0.311")
    ode = 1 - om

    # Exact maximum of ln(a*E(a)) for CPL with w0 >= -1, wa < 0
    # At maximum: d/da(a^2 E^2) = 0 => om/a + ode*(1+3*w(a))*a^2*f(a) = 0
    def max_ln_aE_cpl(w0, wa):
        a_end = 1 + (w0 + mp.mpf(1) / 3) / wa

        def g(a):
            f = mp.exp(-3 * (1 + w0 + wa) * mp.log(a) + 3 * wa * (a - 1))
            return om / a + ode * (1 + 3 * (w0 + wa * (1 - a))) * a ** 2 * f

        if a_end > 1.001 and g(a_end) < 0:
            a_end = mp.findroot(g, a_end)
        f_end = mp.exp(-3 * (1 + w0 + wa) * mp.log(a_end) + 3 * wa * (a_end - 1))
        E_end = mp.sqrt(om * a_end ** (-3) + ode * f_end)
        return a_end, mp.log(a_end * E_end)

    def solve_threshold(tid, label, role, a_init_label, planck_conv, N_val, asymp_tol):
        log_eps_m1 = mp.findroot(lambda le: max_ln_aE_cpl(mp.mpf(-1), -mp.exp(le))[1] - N_val, -N_val)
        wa_min_m1 = mp.exp(log_eps_m1)
        # Asymptote for w0 = -1: eps = (2/3)*sqrt(Omega_DE)*exp(-1 - N)
        eps_asymp = (mp.mpf(2) / 3) * mp.sqrt(ode) * mp.exp(-1 - N_val)
        rel_err_asymp = abs(wa_min_m1 - eps_asymp) / eps_asymp
        assert rel_err_asymp < asymp_tol, f"Asymptotic mismatch for {tid}: {rel_err_asymp}"

        log_eps_y6 = mp.findroot(lambda le: max_ln_aE_cpl(mp.mpf("-0.82"), -mp.exp(le))[1] - N_val, -N_val)
        wa_min_y6 = mp.exp(log_eps_y6)
        return {
            "id": tid,
            "label": label,
            "role": role,
            "initial_scale_factor": a_init_label,
            "planck_mass_convention": planck_conv,
            "N_tcc_efolds": round(float(N_val), 8),
            "CPL_w0_minus1_log10_abs_wa_min": round(float(mp.log10(wa_min_m1)), 8),
            "CPL_w0_minus1_abs_wa_min_str": mp.nstr(wa_min_m1, 10),
            "CPL_w0_minus1_asymp_rel_err_mp80": mp.nstr(rel_err_asymp, 5),
            "CPL_DES_Y6_w0_log10_abs_wa_min": round(float(mp.log10(wa_min_y6)), 8),
            "CPL_DES_Y6_w0_abs_wa_min_str": mp.nstr(wa_min_y6, 10),
        }

    N_eq16_red = mp.log(a_i_rh * M_Pl_red_GeV / H0_GeV)
    N_eq16_lit = mp.mpf("73")
    N_eq16_full = mp.log(a_i_rh * M_Pl_full_GeV / H0_GeV)
    N_eq14_red = mp.log(a_r * M_Pl_red_GeV / H0_GeV)
    N_eq14_lit = mp.mpf("116.4")
    N_eq14_full = mp.log(a_r * M_Pl_full_GeV / H0_GeV)
    N_today_red = mp.log(M_Pl_red_GeV / H0_GeV)
    N_today_full = mp.log(M_Pl_full_GeV / H0_GeV)

    thresholds = [
        solve_threshold("eq16_reheating_reduced", "Reheating a_i=1e-29 (reduced M_Pl)", "early_initial_time_bound", "1e-29", "reduced_2.435e18_GeV", N_eq16_red, mp.mpf("1e-29")),
        solve_threshold("eq16_eq_literal_73", "arXiv:2504.07791 Eq. (16) literal N=73", "early_initial_time_bound", "1e-29 (rounded)", "paper_eq16_literal", N_eq16_lit, mp.mpf("1e-29")),
        solve_threshold("eq16_reheating_full", "Reheating a_i=1e-29 (unreduced m_Pl)", "early_initial_time_bound", "1e-29", "unreduced_1.2209e19_GeV", N_eq16_full, mp.mpf("1e-29")),
        solve_threshold("eq14_raddom_reduced", "Rad. dom. a_r=4.4e-11 (reduced M_Pl)", "early_initial_time_bound", "4.4e-11", "reduced_2.435e18_GeV", N_eq14_red, mp.mpf("1e-45")),
        solve_threshold("eq14_eq_literal_116p4", "arXiv:2504.07791 Eq. (14) literal N=116.4", "early_initial_time_bound", "4.4e-11 (rounded)", "paper_eq14_literal", N_eq14_lit, mp.mpf("1e-45")),
        solve_threshold("eq14_raddom_full", "Rad. dom. a_r=4.4e-11 (unreduced m_Pl)", "early_initial_time_bound", "4.4e-11", "unreduced_1.2209e19_GeV", N_eq14_full, mp.mpf("1e-45")),
        solve_threshold("today_a0_reduced_weak", "Today a_0=1 (reduced M_Pl, weak necessary only)", "weak_necessary_condition_from_today", "1.0", "reduced_2.435e18_GeV", N_today_red, mp.mpf("1e-55")),
        solve_threshold("today_a0_full_weak", "Today a_0=1 (unreduced m_Pl, weak necessary only)", "weak_necessary_condition_from_today", "1.0", "unreduced_1.2209e19_GeV", N_today_full, mp.mpf("1e-55")),
    ]
    th_map = {r["id"]: r for r in thresholds}
    today_red = th_map["today_a0_reduced_weak"]

    # Evaluate observational fits against Eq. (16) N=73, Eq. (14) N=116.4, and today N=138.6818
    obs_checks = []
    for name, w0s, was in [
        ("DES_Y6_all", "-0.82", "-0.63"),
        ("DR2_tab4_Union3", "-0.667", "-1.09"),
        ("DR2_tab4_DESY5", "-0.752", "-0.86"),
        ("DR2_tab4_PantheonPlus", "-0.838", "-0.62"),
    ]:
        w0, wa = mp.mpf(w0s), mp.mpf(was)
        a_end, ln_aE = max_ln_aE_cpl(w0, wa)
        obs_checks.append({
            "dataset": name,
            "w0": float(w0),
            "wa": float(wa),
            "a_end_accel": round(float(a_end), 8),
            "future_efolds": round(float(mp.log(a_end)), 8),
            "max_ln_aE": round(float(ln_aE), 8),
            "margin_below_N_eq16_lit_73": round(float(N_eq16_lit - ln_aE), 6),
            "margin_below_N_eq14_lit_116p4": round(float(N_eq14_lit - ln_aE), 6),
            "margin_below_N_today_red": round(float(N_today_red - ln_aE), 6),
            "satisfies_tcc_eq16_lit_73": bool(ln_aE < N_eq16_lit),
            "satisfies_tcc_eq14_lit_116p4": bool(ln_aE < N_eq14_lit),
            "satisfies_tcc_today_red": bool(ln_aE < N_today_red),
        })

    return {
        "omega_m": 0.311,
        "omega_de": 0.689,
        "H0_GeV": "1.438e-42",
        "M_Pl_red_GeV": "2.435e18",
        "M_Pl_full_GeV": "1.2209e19",
        "initial_time_note": (
            "N_today_red = ln(M_Pl_red/H_0) = 138.68179908 sets the initial time to today (a_0 = 1) "
            "and therefore gives strictly a weak necessary condition (|w_a| > 1.202219562e-61 at w_0 = -1). "
            "Counting e-folds from early EFT-validity thresholds in arXiv:2504.07791 Eqs. (14) and (16) "
            "(a_r = 4.4e-11 giving N ~ 116.4 and a_i = 1e-29 giving N ~ 73, using unreduced m_Pl = 1.2209e19 GeV) "
            "tightens the w_0 = -1 bound to ~5.4e-52..5.7e-52 and ~2.4e-33..4.0e-33, respectively "
            "(or 2.73e-51 and 1.20e-32 under reduced M_Pl_red = 2.435e18 GeV)."
        ),
        "scope_alignment_2504_07791": (
            "No counterexamples to arXiv:2504.07791 Table 1 are claimed (revision-0 counterexamples were withdrawn "
            "in revision 1): Sec. 3 item 1 explicitly allows the phantom crossing at a > 1 or a < 1, "
            "Secs. 2.4 and 3 explicitly set aside constant w (restricting to w_a != 0), and footnote 4, "
            "Sec. 3.1, and Appendix A already state the very-late-deceleration caveat."
        ),
        "N_tcc_today_red_log10_MPl_over_H0": round(float(N_today_red / mp.log(10)), 6),
        "N_tcc_today_red_efolds": today_red["N_tcc_efolds"],
        "CPL_w0_minus1_today_red_log10_abs_wa_min": today_red["CPL_w0_minus1_log10_abs_wa_min"],
        "CPL_w0_minus1_today_red_abs_wa_min_str": today_red["CPL_w0_minus1_abs_wa_min_str"],
        "CPL_w0_minus1_today_red_asymp_rel_err_mp80": today_red["CPL_w0_minus1_asymp_rel_err_mp80"],
        "CPL_DES_Y6_w0_today_red_log10_abs_wa_min": today_red["CPL_DES_Y6_w0_log10_abs_wa_min"],
        "CPL_DES_Y6_w0_today_red_abs_wa_min_str": today_red["CPL_DES_Y6_w0_abs_wa_min_str"],
        "thresholds": thresholds,
        "observational_fits_vs_tcc": obs_checks,
    }


def main():
    out = {
        "theorem": "Theorem 5: Integrated TCC bounds for CPL/BA/EXP/LOG/JBP across early (arXiv:2504.07791 Eqs. 14, 16) and today initial times",
        "symbolic_density_evolution": prove_five_f_de_forms(),
        "tcc_bounds": tcc_integrated_bounds_mp80(),
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
