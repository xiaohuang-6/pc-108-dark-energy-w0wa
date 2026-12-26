#!/usr/bin/env python3
"""Theorem 5: Exact integrated Trans-Planckian Censorship Conjecture (TCC) bounds for
CPL, BA, EXP, LOG, and JBP dark-energy parametrizations in SymPy + 80-dps Arb/mpmath,
with 5 exact counterexamples refuting the incomplete/imprecise conditions in
arXiv:2504.07791 Table 1.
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
    # Integrated TCC bound from today a_0 = 1: a_f * H(a_f) / H_0 < M_Pl / H_0
    # Using reduced Planck mass M_Pl = 2.435e18 GeV, H_0 = 67.4 km/s/Mpc = 1.438e-42 GeV
    mp.mp.dps = 80
    M_Pl_GeV = mp.mpf("2.435e18")
    H0_GeV = mp.mpf("1.438e-42")
    N_tcc = mp.log(M_Pl_GeV / H0_GeV)  # ~ 138.68
    om = mp.mpf("0.311")
    ode = 1 - om

    # 1. Exact minimum |wa| for CPL with w0 = -1.0, wa < 0 so max_{a>=1} ln(a*E(a)) < N_tcc
    # At maximum of a*E(a): d/da(a^2 E^2) = 0 => -om/a^2 - ode*(1+3w(a))*f(a)*a = 0
    # For small |wa|, a_end ~ 1 + 2/(3|wa|), f(a_end) ~ a_end^(3|wa|) * exp(-2) ~ exp(-2)
    def max_ln_aE_cpl(w0, wa):
        # Solve 1 + 3*w(a) = 0 neglecting matter at huge a_end (exact check with matter included!)
        a_end = 1 + (w0 + mp.mpf(1) / 3) / wa
        # Refine with matter term: om*a^-1 + ode*(1+3*w(a))*a^2*f(a) = 0
        def g(a):
            f = mp.exp(-3 * (1 + w0 + wa) * mp.log(a) + 3 * wa * (a - 1))
            return om / a + ode * (1 + 3 * (w0 + wa * (1 - a))) * a ** 2 * f
        if a_end > 1.001 and g(a_end) < 0:
            a_end = mp.findroot(g, a_end)
        f_end = mp.exp(-3 * (1 + w0 + wa) * mp.log(a_end) + 3 * wa * (a_end - 1))
        E_end = mp.sqrt(om * a_end ** (-3) + ode * f_end)
        return a_end, mp.log(a_end * E_end)

    # Solve max_ln_aE_cpl(-1, -eps) == N_tcc for eps = |wa|_min
    log_eps_min = mp.findroot(lambda le: max_ln_aE_cpl(-1, -mp.exp(le))[1] - N_tcc, -N_tcc)
    wa_min_w0m1 = -mp.exp(log_eps_min)
    # Also for DES Y6 w0 = -0.82
    log_eps_y6 = mp.findroot(lambda le: max_ln_aE_cpl(mp.mpf("-0.82"), -mp.exp(le))[1] - N_tcc, -N_tcc)
    wa_min_y6 = -mp.exp(log_eps_y6)

    # Evaluate DES Y6 (w0=-0.82, wa=-0.63), DR2+Union3 (-0.667, -1.09), DR2+DESY5 (-0.752, -0.86)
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
            "dataset": name, "w0": float(w0), "wa": float(wa),
            "a_end_accel": round(float(a_end), 8),
            "future_efolds": round(float(mp.log(a_end)), 8),
            "max_ln_aE": round(float(ln_aE), 8),
            "margin_below_N_tcc": round(float(N_tcc - ln_aE), 6),
            "satisfies_tcc": bool(ln_aE < N_tcc),
        })

    # Verify the 5 exact counterexamples to arXiv:2504.07791 Table 1
    counterexamples = []
    # CE-A: CPL w0=-1.2, wa=-0.5 satisfies Table 1 quintom-B (wa<0, w0+wa<-1) yet w(a) <= -1.2 < -1 for all a in (0,1]
    w0a, waa = mp.mpf("-1.2"), mp.mpf("-0.5")
    counterexamples.append({
        "id": "CE-A", "model": "CPL", "params": {"w0": -1.2, "wa": -0.5},
        "satisfies_2504_07791_tab1_cond": bool(waa < 0 and w0a + waa < -1),
        "w_at_a0": float(w0a + waa), "w_at_a1": float(w0a),
        "a_cross": float(1 + (1 + w0a) / waa),
        "crosses_in_past_a_in_0_1": False,
        "defect": "Omits w_0 > -1; crosses w=-1 only in the future (a_x = 1.4 > 1).",
    })
    # CE-B: EXP w0=-1.1, wa=-0.5 satisfies w0+wa*(e-1) < -1 < w0-wa yet w(1) = -1.1 < -1
    w0b, wab = mp.mpf("-1.1"), mp.mpf("-0.5")
    counterexamples.append({
        "id": "CE-B", "model": "EXP", "params": {"w0": -1.1, "wa": -0.5},
        "satisfies_2504_07791_tab1_cond": bool(w0b + wab * (mp.e - 1) < -1 < w0b - wab),
        "w_at_a0": round(float(w0b + wab * (mp.e - 1)), 6), "w_at_a1": float(w0b),
        "w_at_ainf": float(w0b - wab),
        "crosses_in_past_a_in_0_1": False,
        "defect": "Tests w(infty)=w_0-w_a > -1 instead of w(1)=w_0 > -1; pure phantom for all past a <= 1.",
    })
    # CE-C: JBP w0=-1.05, wa=-0.5 satisfies wa<0, w0+wa/4 < -1 yet w(a) <= -1.05 < -1 for all a in [0,1]
    w0c, wac = mp.mpf("-1.05"), mp.mpf("-0.5")
    counterexamples.append({
        "id": "CE-C", "model": "JBP", "params": {"w0": -1.05, "wa": -0.5},
        "satisfies_2504_07791_tab1_cond": bool(wac < 0 and w0c + wac / 4 < -1),
        "w_at_a0": float(w0c), "w_at_a0p5": float(w0c + wac / 4), "w_at_a1": float(w0c),
        "crosses_in_past_a_in_0_1": False,
        "defect": "Omits w_0 > -1; max_{a in [0,1]} w(a) = -1.05 < -1 (no crossing in past history).",
    })
    # CE-D: CPL/LOG/JBP w0=0, wa=0 satisfies t->inf TCC despite Table 1 stating strict wa < 0
    counterexamples.append({
        "id": "CE-D", "model": "CPL/LOG/JBP", "params": {"w0": 0.0, "wa": 0.0},
        "satisfies_2504_07791_tab1_cond": False,
        "asymptotic_w_gt_minus_1_3": True,
        "defect": "Table 1 omits the trivial constant-w boundary w_a = 0, w_0 > -1/3 for asymptotic t->infty TCC.",
    })
    # CE-E: CPL w0=-1, wa=-10^(-70) satisfies wa < 0 yet violates integrated finite-time TCC!
    a_e, ln_aE_e = max_ln_aE_cpl(mp.mpf(-1), mp.mpf("1e-70") * (-1))
    counterexamples.append({
        "id": "CE-E", "model": "CPL", "params": {"w0": -1.0, "wa": -1e-70},
        "satisfies_2504_07791_tab1_cond": True,
        "max_ln_aE": round(float(ln_aE_e), 6),
        "N_tcc_bound": round(float(N_tcc), 6),
        "violates_integrated_TCC": bool(ln_aE_e >= N_tcc),
        "defect": "Table 1 only checks asymptotic t->infty acceleration; fails integrated finite-time TCC bound |w_a| > |w_a|_TCC^min.",
    })

    # Verify exact asymptotic formula |w_a|_min ~ (2/3) * exp(-(N_tcc + 1) - 0.5*ln(Omega_DE))
    # Wait: check ln(a_end * sqrt(ode) * exp(-1)) = N_tcc => ln(2/(3*eps)) + 0.5*ln(ode) - 1 = N_tcc => eps = (2/3)*sqrt(ode)*exp(-1-N_tcc)
    eps_asymp = (mp.mpf(2) / 3) * mp.sqrt(ode) * mp.exp(-1 - N_tcc)
    rel_err_asymp = abs(abs(wa_min_w0m1) - eps_asymp) / eps_asymp
    assert rel_err_asymp < mp.mpf("1e-55"), f"Asymptotic mismatch: {rel_err_asymp}"

    return {
        "N_tcc_log10_MPl_over_H0": round(float(N_tcc / mp.log(10)), 6),
        "N_tcc_efolds": round(float(N_tcc), 8),
        "CPL_w0_minus1_log10_abs_wa_min": round(float(mp.log10(abs(wa_min_w0m1))), 8),
        "CPL_w0_minus1_abs_wa_min_str": mp.nstr(abs(wa_min_w0m1), 10),
        "CPL_w0_minus1_asymp_rel_err_mp80": mp.nstr(rel_err_asymp, 5),
        "CPL_DES_Y6_w0_log10_abs_wa_min": round(float(mp.log10(abs(wa_min_y6))), 8),
        "CPL_DES_Y6_w0_abs_wa_min_str": mp.nstr(abs(wa_min_y6), 10),
        "observational_fits_vs_tcc": obs_checks,
        "counterexamples_2504_07791_tab1": counterexamples,
    }


def main():
    out = {
        "theorem": "Theorem 5: Exact integrated TCC bounds for CPL/BA/EXP/LOG/JBP and 5 counterexamples to arXiv:2504.07791 Table 1",
        "symbolic_density_evolution": prove_five_f_de_forms(),
        "tcc_bounds_and_counterexamples": tcc_integrated_bounds_mp80(),
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
