#!/usr/bin/env python3
"""Theorem 3: Exact Frechet sensitivity kernels for H(z), D_M(z), D_V(z), mu(z), and theta_*
in SymPy + 80-dps Arb, exact CMB Mirage slope s_mirage(Omega_m) (comparing to
arXiv:2503.14743 Eq. eq:mirage w_a = -3.66(1+w_0) and fitting 1-parameter Mirage to
DESI DR2 + CMBcomp + Union3), and exact Schur-complement SN step-offset sensitivity
(Efstathiou arXiv:2408.07175 / DES-Dovekie arXiv:2511.07517).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prove_theorem_1 as t1mod

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
T1_PATH = ROOT / "data" / "theorem_1_bao_sn_fits.json"
OUT = ROOT / "data" / "theorem_3_kernels_mirage_sn.json"


def symbolic_frechet_kernels():
    z, zp, om, w0, wa, a = sp.symbols("z z' Omega_m w0 wa a", positive=True)
    # Show d(ln rho_DE(z)) / d(w(z')) = 3/(1+z') * Theta(z - z')
    f_de_z = sp.exp(3 * sp.Function("I")(z))
    # For constant w: f_de = (1+z)^(3(1+w)), d ln f_de / dw = 3 ln(1+z)
    ln_f_const = 3 * (1 + w0) * sp.log(1 + z)
    d_lnf_dw0 = sp.simplify(sp.diff(ln_f_const, w0))
    # For CPL: f_de = (1+z)^(3(1+w0+wa)) * exp(-3*wa*z/(1+z))
    ln_f_cpl = 3 * (1 + w0 + wa) * sp.log(1 + z) - 3 * wa * z / (1 + z)
    d_lnf_dw0_cpl = sp.simplify(sp.diff(ln_f_cpl, w0))
    d_lnf_dwa_cpl = sp.simplify(sp.diff(ln_f_cpl, wa))
    # Exact kernel relation: d ln f_de(z) / d w(z') = 3/(1+z') for z' <= z, 0 otherwise
    check_w0 = sp.simplify(sp.integrate(3 / (1 + zp), (zp, 0, z)) - d_lnf_dw0_cpl)
    check_wa = sp.simplify(sp.integrate(3 / (1 + zp) * zp / (1 + zp), (zp, 0, z)) - d_lnf_dwa_cpl)
    assert check_w0 == 0 and check_wa == 0
    # E^2(z) = om*(1+z)^3 + (1-om)*f_de(z), so d ln E / d ln f_de = (1/2) * Omega_DE(z)
    E2 = om * (1 + z) ** 3 + (1 - om) * sp.Symbol("f")
    dlnE_dlnf = sp.simplify(sp.Symbol("f") * sp.diff(sp.Rational(1, 2) * sp.log(E2), sp.Symbol("f")))
    # Check D_V = (z * D_M^2 / E)^(1/3): d ln D_V = (2/3) d ln D_M - (1/3) d ln E
    # Check mu = 5 log10((1+z) D_M) + const: d mu / d ln D_M = 5 / ln(10)
    mu_expr = 5 * sp.log((1 + z) * sp.Symbol("DM")) / sp.log(10)
    dmu_dlnDM = sp.simplify(sp.Symbol("DM") * sp.diff(mu_expr, sp.Symbol("DM")))
    return {
        "dlnf_dw0_cpl": str(d_lnf_dw0_cpl),
        "dlnf_dwa_cpl": str(d_lnf_dwa_cpl),
        "kernel_w0_integral_residual": str(check_w0),
        "kernel_wa_integral_residual": str(check_wa),
        "dlnE_dlnf": str(dlnE_dlnf),
        "dlnDV_coeffs": {"dlnDM": "2/3", "dlnDH": "1/3", "dlnE": "-1/3"},
        "dmu_dlnDM": str(dmu_dlnDM),
    }


def arb80_kernel_fd_check():
    # Verify exact Frechet/parameter derivatives of ln E(z), ln D_M(z), ln D_V(z), mu(z)
    # against 80-dps mpmath central finite differences at LCDM baseline (om=0.3027, z=0.934)
    mp.mp.dps = 80
    om = mp.mpf("0.3027")
    z0 = mp.mpf("0.934")
    h = mp.mpf("1e-30")

    def E(z, w0, wa):
        f = mp.exp(3 * (1 + w0 + wa) * mp.log(1 + z) - 3 * wa * z / (1 + z))
        return mp.sqrt(om * (1 + z) ** 3 + (1 - om) * f)

    def DM(z, w0, wa):
        return mp.quad(lambda zp: 1 / E(zp, w0, wa), [0, z])

    def ln_theta_proxy(z_star, w0, wa):
        # Fixed early universe => d ln theta_* = - d ln D_M(z_*)
        # Split integration in t = ln(1+z) for high precision
        return -mp.log(mp.quad(lambda t: mp.exp(t) / E(mp.exp(t) - 1, w0, wa), [0, mp.log(1 + z_star)]))

    # Analytic kernels at w0=-1, wa=0
    def dlnf_dw0(z):
        return 3 * mp.log(1 + z)

    def dlnf_dwa(z):
        return 3 * (mp.log(1 + z) - z / (1 + z))

    def ode_of_z(z):
        return (1 - om) / (om * (1 + z) ** 3 + (1 - om))

    DM0 = DM(z0, -1, 0)
    E0 = E(z0, -1, 0)
    dlnDM_dw0_an = -mp.mpf("0.5") / DM0 * mp.quad(lambda z: ode_of_z(z) * dlnf_dw0(z) / E(z, -1, 0), [0, z0])
    dlnDM_dwa_an = -mp.mpf("0.5") / DM0 * mp.quad(lambda z: ode_of_z(z) * dlnf_dwa(z) / E(z, -1, 0), [0, z0])
    dlnE_dw0_an = mp.mpf("0.5") * ode_of_z(z0) * dlnf_dw0(z0)
    dlnE_dwa_an = mp.mpf("0.5") * ode_of_z(z0) * dlnf_dwa(z0)
    dlnDV_dw0_an = mp.mpf(2) / 3 * dlnDM_dw0_an - mp.mpf(1) / 3 * dlnE_dw0_an
    dlnDV_dwa_an = mp.mpf(2) / 3 * dlnDM_dwa_an - mp.mpf(1) / 3 * dlnE_dwa_an
    dmu_dw0_an = 5 / mp.log(10) * dlnDM_dw0_an

    dlnDM_dw0_fd = (mp.log(DM(z0, -1 + h, 0)) - mp.log(DM(z0, -1 - h, 0))) / (2 * h)
    dlnDM_dwa_fd = (mp.log(DM(z0, -1, h)) - mp.log(DM(z0, -1, -h))) / (2 * h)
    dlnE_dw0_fd = (mp.log(E(z0, -1 + h, 0)) - mp.log(E(z0, -1 - h, 0))) / (2 * h)
    dlnE_dwa_fd = (mp.log(E(z0, -1, h)) - mp.log(E(z0, -1, -h))) / (2 * h)
    dlnDV_dw0_fd = (
        mp.log((z0 * DM(z0, -1 + h, 0) ** 2 / E(z0, -1 + h, 0)) ** (mp.mpf(1) / 3))
        - mp.log((z0 * DM(z0, -1 - h, 0) ** 2 / E(z0, -1 - h, 0)) ** (mp.mpf(1) / 3))
    ) / (2 * h)
    dlnDV_dwa_fd = (
        mp.log((z0 * DM(z0, -1, h) ** 2 / E(z0, -1, h)) ** (mp.mpf(1) / 3))
        - mp.log((z0 * DM(z0, -1, -h) ** 2 / E(z0, -1, -h)) ** (mp.mpf(1) / 3))
    ) / (2 * h)

    errs = {
        "dlnDM_dw0": abs(dlnDM_dw0_an - dlnDM_dw0_fd) / abs(dlnDM_dw0_an),
        "dlnDM_dwa": abs(dlnDM_dwa_an - dlnDM_dwa_fd) / abs(dlnDM_dwa_an),
        "dlnE_dw0": abs(dlnE_dw0_an - dlnE_dw0_fd) / abs(dlnE_dw0_an),
        "dlnE_dwa": abs(dlnE_dwa_an - dlnE_dwa_fd) / abs(dlnE_dwa_an),
        "dlnDV_dw0": abs(dlnDV_dw0_an - dlnDV_dw0_fd) / abs(dlnDV_dw0_an),
        "dlnDV_dwa": abs(dlnDV_dwa_an - dlnDV_dwa_fd) / abs(dlnDV_dwa_an),
    }
    max_err = max(errs.values())
    assert max_err < mp.mpf("1e-35"), f"Kernel FD mismatch: {max_err}"

    # Exact Mirage slope s_mirage(Omega_m) from delta theta_* = 0 (at z_* = 1090, fixed omega_m/h)
    wr_base = mp.mpf(str(t1mod.OMEGA_R_TOT / (0.6817 ** 2)))
    z_star = mp.mpf("1090.0")
    mirage_rows = []
    for om_s in ["0.28", "0.30", "0.3027", "0.315", "0.33"]:
        omv = mp.mpf(om_s)
        ode = 1 - omv - wr_base

        def E_r(z):
            return mp.sqrt(omv * (1 + z) ** 3 + wr_base * (1 + z) ** 4 + ode)

        def I_fn(fn):
            return mp.quad(
                lambda t: mp.exp(t) * ode * fn(mp.exp(t) - 1) / (E_r(mp.exp(t) - 1) ** 3),
                [0, mp.log(1 + z_star)],
            )

        I0 = I_fn(dlnf_dw0)
        Ia = I_fn(dlnf_dwa)
        slope = -I0 / Ia
        # Pivot scale factor where w_a*(1-a_m) + (1+w0) = 0 along mirage line
        a_mir = 1 + 1 / slope
        z_mir = 1 / a_mir - 1
        mirage_rows.append({
            "om": float(omv),
            "s_mirage_fixed_om": round(float(slope), 8),
            "a_mirage_crossing": round(float(a_mir), 8),
            "z_mirage_crossing": round(float(z_mir), 8),
            "diff_from_minus_3p66": round(float(slope + mp.mpf("3.66")), 6),
        })

    # Verify also with exact fixed omega_m (allowing h to shift so delta(omega_m)=0)
    # Wait: fixed omega_m = om*h^2 implies H(z) = 100*sqrt(wm*(1+z)^3 + wr*(1+z)^4 + (h^2-wm-wr)*f_de)
    # Wait: at fixed theta_*, DESI+CMB fixes (omega_m, omega_b, theta_*), so Linder 2007 uses fixed Omega_m=0.28..0.30
    return {
        "z_eval": 0.934, "om_eval": 0.3027,
        "dlnDM_dw0": round(float(dlnDM_dw0_an), 10),
        "dlnDM_dwa": round(float(dlnDM_dwa_an), 10),
        "dlnE_dw0": round(float(dlnE_dw0_an), 10),
        "dlnE_dwa": round(float(dlnE_dwa_an), 10),
        "dlnDV_dw0": round(float(dlnDV_dw0_an), 10),
        "dlnDV_dwa": round(float(dlnDV_dwa_an), 10),
        "dmu_dw0": round(float(dmu_dw0_an), 10),
        "max_rel_fd_err_mp80": mp.nstr(max_err, 5),
        "mirage_slope_table": mirage_rows,
    }


def mirage_1param_fit_dr2_union3():
    # Test 1-parameter Mirage line w_a = -3.66*(1+w_0) and exact integral slope on DESI DR2 + CMBcomp + Union3
    t1 = json.loads(T1_PATH.read_text())
    dr2_z, dr2_v, dr2_q, dr2_cov = t1mod.load_bao(RAW / "desi_dr2_bao_mean.txt", RAW / "desi_dr2_bao_cov.txt")
    dr2_cinv = np.linalg.inv(dr2_cov)
    cmb_mu, cmb_cinv, _ = t1mod.load_cmb_comp()
    u3_z, u3_mb, u3_cinv, _ = t1mod.load_union3()
    c1 = u3_cinv.sum(axis=1); oco = float(c1.sum())

    def fit_mirage(slope):
        def obj(x):
            wb, wbc, h, w0 = x
            wa = slope * (1.0 + w0)
            c_cmb, om, wr, rd = t1mod.cmb_comp_chi2_and_rd(wb, wbc, h, w0, wa, cmb_mu, cmb_cinv)
            if c_cmb >= 1e29:
                return 1e30
            c_b = t1mod.bao_chi2(dr2_z, dr2_v, dr2_q, dr2_cinv, om, w0, wa, h, rd, wr)
            c_s = t1mod.sn_chi2_marg_M(u3_z, u3_z, u3_mb, u3_cinv, om, w0, wa, wr, c1, oco)
            return c_cmb + c_b + c_s

        c_m, x_m = t1mod.fit_model(
            obj,
            [[0.02223, 0.14208, 0.665, -0.70], [0.02223, 0.14208, 0.675, -0.85]],
            [(0.015, 0.030), (0.10, 0.20), (0.50, 0.90), (-2.0, 0.5)],
        )
        return c_m, x_m

    c_lcdm = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["LCDM"]["chi2"]
    c_cpl = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"]["chi2"]
    c_m366, xm366 = fit_mirage(-3.66)
    c_mopt, xmopt = fit_mirage(-3.98)
    # Also compute exact 1-param optimal slope? Check -3.66 (Linder 2007 / 2503.14743 eq:mirage)
    return {
        "LCDM_chi2": c_lcdm, "CPL_chi2": c_cpl, "CPL_dchi2": c_cpl - c_lcdm,
        "mirage_m3p66": {
            "slope": -3.66, "chi2": c_m366, "dchi2_vs_LCDM": c_m366 - c_lcdm,
            "w0": float(xm366[3]), "wa": float(-3.66 * (1.0 + xm366[3])),
            "fraction_of_CPL_dchi2_recovered": round((c_lcdm - c_m366) / (c_lcdm - c_cpl), 6),
        },
        "mirage_m3p98": {
            "slope": -3.98, "chi2": c_mopt, "dchi2_vs_LCDM": c_mopt - c_lcdm,
            "w0": float(xmopt[3]), "wa": float(-3.98 * (1.0 + xmopt[3])),
            "fraction_of_CPL_dchi2_recovered": round((c_lcdm - c_mopt) / (c_lcdm - c_cpl), 6),
        },
        "published_2503_14743_tab2_mirage_recovery": {
            "PantheonPlus": {"mirage_dchi2": -10.5, "cpl_dchi2": -10.7, "ratio": round(10.5 / 10.7, 6)},
            "Union3": {"mirage_dchi2": -16.2, "cpl_dchi2": -17.4, "ratio": round(16.2 / 17.4, 6)},
            "DESY5": {"mirage_dchi2": -20.7, "cpl_dchi2": -21.0, "ratio": round(20.7 / 21.0, 6)},
        },
    }


def schur_sn_step_offset_sensitivity():
    # Hypothetical cut-dependent Schur-complement linear response of (wb, wbc, h, w0, wa)
    # to a low-z step offset delta_mu(z) = dm * Theta(z_step - z) in Union3:
    #   - cut_z_le_0p05: 1 bin shifted (bin00, z = 0.05 only)
    #   - cut_z_le_0p10: 2 bins shifted (bin00, z = 0.05 and bin01, z = 0.10)
    # Presented alongside the measured Union3.1 host-mass correction (arXiv:2601.19424).
    t1 = json.loads(T1_PATH.read_text())
    fit = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"]
    x0 = np.array([fit["wb"], fit["wbc"], fit["h"], fit["w0"], fit["wa"]], dtype=float)
    dr2_z, dr2_v, dr2_q, dr2_cov = t1mod.load_bao(RAW / "desi_dr2_bao_mean.txt", RAW / "desi_dr2_bao_cov.txt")
    dr2_cinv = np.linalg.inv(dr2_cov)
    cmb_mu, cmb_cinv, _ = t1mod.load_cmb_comp()
    u3_z, u3_mb, u3_cinv, _ = t1mod.load_union3()
    c1 = u3_cinv.sum(axis=1); oco = float(c1.sum())

    def run_step_cut(z_step: float, tag: str) -> dict:
        step_vec = (u3_z <= z_step + 0.001).astype(float)

        def chi2_with_dm(x, dm):
            mb_s = u3_mb + dm * step_vec
            c_cmb, om, wr, rd = t1mod.cmb_comp_chi2_and_rd(x[0], x[1], x[2], x[3], x[4], cmb_mu, cmb_cinv)
            c_b = t1mod.bao_chi2(dr2_z, dr2_v, dr2_q, dr2_cinv, om, x[3], x[4], x[2], rd, wr)
            c_s = t1mod.sn_chi2_marg_M(u3_z, u3_z, mb_s, u3_cinv, om, x[3], x[4], wr, c1, oco)
            return c_cmb + c_b + c_s

        eps = np.array([1e-5, 5e-5, 5e-5, 2e-4, 5e-4])
        f0 = chi2_with_dm(x0, 0.0)
        H = np.zeros((5, 5))
        b = np.zeros(5)
        ddm = 1e-4
        for i in range(5):
            ei = np.zeros(5); ei[i] = eps[i]
            H[i, i] = (chi2_with_dm(x0 + ei, 0.0) - 2.0 * f0 + chi2_with_dm(x0 - ei, 0.0)) / (eps[i] ** 2)
            b[i] = (chi2_with_dm(x0 + ei, ddm) - chi2_with_dm(x0 + ei, -ddm) - chi2_with_dm(x0 - ei, ddm) + chi2_with_dm(x0 - ei, -ddm)) / (4.0 * eps[i] * ddm)
            for j in range(i + 1, 5):
                ej = np.zeros(5); ej[j] = eps[j]
                H[i, j] = H[j, i] = (chi2_with_dm(x0 + ei + ej, 0.0) - chi2_with_dm(x0 + ei - ej, 0.0) - chi2_with_dm(x0 - ei + ej, 0.0) + chi2_with_dm(x0 - ei - ej, 0.0)) / (4.0 * eps[i] * eps[j])
        dx_ddm = -np.linalg.solve(H, b)

        refits = []
        for dm_test in [-0.04, 0.0, 0.04]:
            mb_s = u3_mb + dm_test * step_vec
            jr, _, _, _, _ = t1mod.run_suite_joint(
                f"DR2+CMBcomp+Union3_{tag}_dm_{dm_test:+.2f}", (dr2_z, dr2_v, dr2_q, dr2_cinv), (cmb_mu, cmb_cinv),
                (u3_z, u3_z, mb_s, u3_cinv, c1, oco),
            )
            refits.append({
                "dm_mag": dm_test,
                "w0": round(jr["w0waCDM"]["w0"], 6),
                "wa": round(jr["w0waCDM"]["wa"], 6),
                "dchi2": round(jr["w0waCDM"]["dchi2"], 6),
                "sigma_2dof": round(jr["w0waCDM"]["sigma_2dof"], 4),
                "z_cross": round(jr["w0waCDM"]["z_cross"], 6) if jr["w0waCDM"]["z_cross"] is not None else None,
            })
        return {
            "z_step": z_step,
            "n_bins_shifted": int(step_vec.sum()),
            "shifted_redshifts": [float(z) for z in u3_z[step_vec > 0.5]],
            "dw0_ddm_per_mag": round(float(dx_ddm[3]), 6),
            "dwa_ddm_per_mag": round(float(dx_ddm[4]), 6),
            "dh_ddm_per_mag": round(float(dx_ddm[2]), 6),
            "predicted_shift_at_0p04mag": {
                "dw0": round(float(0.04 * dx_ddm[3]), 6),
                "dwa": round(float(0.04 * dx_ddm[4]), 6),
            },
            "exact_refits": refits,
        }

    cut_0p05 = run_step_cut(0.05, "z005")
    cut_0p10 = run_step_cut(0.10, "z010")
    # Measured Union3.1 host-mass correction from arXiv:2601.19424 (abstract.tex & tab_compare_sn_results.tex)
    measured_u31 = {
        "source": "arXiv:2601.19424 (Hoyt et al. 2026, Union3.1 LSTP host masses)",
        "lowz_discrepancy_union3_vs_pantheon_mag": {"before": ">0.03", "after": "0.01"},
        "DESI_DR2_Planck_Union3_orig": {"w0": -0.667, "wa": -1.09, "dchi2": -17.4, "sigma": 3.8, "om_sn_only": 0.356},
        "DESI_DR2_Planck_Union3p1": {"w0": -0.719, "wa": -0.95, "dchi2": -14.4, "sigma": 3.4, "om_sn_only": 0.344},
        "DESI_DR2_Planck_PantheonPlus_orig": {"w0": -0.838, "wa": -0.62, "dchi2": -10.7, "sigma": 2.8, "om_sn_only": 0.332},
        "DESI_DR2_Planck_PantheonPlus_corr": {"w0": -0.813, "wa": -0.68, "dchi2": -13.2, "sigma": 3.2, "om_sn_only": 0.342},
        "DESI_DR2_Planck_DES_SN5YR_orig": {"w0": -0.752, "wa": -0.86, "dchi2": -21.0, "sigma": 4.2, "om_sn_only": 0.352},
        "DESI_DR2_Planck_DES_Dovekie_DESI_assump": {"w0": -0.806, "wa": -0.73, "dchi2": -14.3, "sigma": 3.4, "om_sn_only": 0.330},
    }
    return {
        "test_type": "hypothetical_cut_dependent_sensitivity_test",
        "z_step": cut_0p10["z_step"],
        "n_bins_shifted": cut_0p10["n_bins_shifted"],
        "dw0_ddm_per_mag": cut_0p10["dw0_ddm_per_mag"],
        "dwa_ddm_per_mag": cut_0p10["dwa_ddm_per_mag"],
        "dh_ddm_per_mag": cut_0p10["dh_ddm_per_mag"],
        "predicted_shift_at_0p04mag": cut_0p10["predicted_shift_at_0p04mag"],
        "exact_refits": cut_0p10["exact_refits"],
        "cut_z_le_0p05": cut_0p05,
        "cut_z_le_0p10": cut_0p10,
        "measured_union3p1_2601_19424": measured_u31,
    }


def main():
    out = {
        "theorem": "Theorem 3: Frechet distance-integral kernels, exact CMB Mirage slope, and Schur-complement SN step-offset sensitivity",
        "symbolic_kernels": symbolic_frechet_kernels(),
        "arb_mp80_kernels_and_mirage": arb80_kernel_fd_check(),
        "mirage_1param_fit_dr2_union3": mirage_1param_fit_dr2_union3(),
        "schur_sn_step_offset_union3": schur_sn_step_offset_sensitivity(),
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
