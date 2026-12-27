#!/usr/bin/env python3
"""Master deterministic verifier and 18-case adversarial tamper suite for PC-108."""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Refusing to run under Python -O / optimized mode (asserts must stay active).")

import copy
import hashlib
import json
import math
import re
import sys
from fractions import Fraction as F
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prove_theorem_1 as t1mod
import prove_theorem_2 as t2mod

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"

LEAK_PATTERNS = [
    "/" + "pscratch",
    "/" + "global/homes",
    "/" + "global/cfs",
    "m54" + "46",
    "xhu" + "ang6",
    r"login0\d",
    r"nid\d{5,6}",
    "perl" + "mutter",
    r"slurm-\d",
    r"\.sba" + "tch",
    r"pack-\d+",
    r"\.co" + "dex",
    r"\.gem" + "ini",
    "physics-commons/" + "jobs",
    "physics-commons/" + "repairs",
    "physics-commons/" + "gradeA",
]
LEAK_RE = re.compile("|".join(LEAK_PATTERNS), re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle(root: Path) -> dict:
    return {
        "t1": json.loads((root / "data" / "theorem_1_bao_sn_fits.json").read_text()),
        "t2": json.loads((root / "data" / "theorem_2_fisher_prior_volume.json").read_text()),
        "t3": json.loads((root / "data" / "theorem_3_kernels_mirage_sn.json").read_text()),
        "t4": json.loads((root / "data" / "theorem_4_nec_stability_phaseplane.json").read_text()),
        "t5": json.loads((root / "data" / "theorem_5_tcc_bounds.json").read_text()),
        "t6": json.loads((root / "data" / "theorem_6_literature_audit.json").read_text()),
    }


def verify_t1(t1: dict) -> dict:
    # 1. Verify SHA-256 of every bundled official raw file
    actual_sha = {p.name: sha256_file(p) for p in sorted(RAW.iterdir()) if p.is_file()}
    assert t1["raw_file_sha256"] == actual_sha, "raw_file_sha256 mismatch"

    # 2. Directly recompute chi^2 at reported MLEs for DR2_cov+CMBcomp+Union3 and DR2_tab3+CMBcomp+Union3
    dr2_z, dr2_v, dr2_q, dr2_cov = t1mod.load_bao(RAW / "desi_dr2_bao_mean.txt", RAW / "desi_dr2_bao_cov.txt")
    dr2_cinv = np.linalg.inv(dr2_cov)
    dr2t_z, dr2t_v, dr2t_q, dr2t_cov = t1mod.build_dr2_tab3_bao()
    dr2t_cinv = np.linalg.inv(dr2t_cov)
    cmb_mu, cmb_cinv, _ = t1mod.load_cmb_comp()
    u3_z, u3_mb, u3_cinv, _ = t1mod.load_union3()
    c1 = u3_cinv.sum(axis=1); oco = float(c1.sum())

    for key, (bz, bv, bq, bcinv) in [
        ("DESI_DR2_cov+CMBcomp+Union3", (dr2_z, dr2_v, dr2_q, dr2_cinv)),
        ("DESI_DR2_tab3+CMBcomp+Union3", (dr2t_z, dr2t_v, dr2t_q, dr2t_cinv)),
    ]:
        jf = t1["joint_fits_offline"][key]
        fl = jf["LCDM"]
        fc = jf["w0waCDM"]
        fnp = jf["w0wa_nonphantom"]
        c_cmb, om, wr, rd = t1mod.cmb_comp_chi2_and_rd(fl["wb"], fl["wbc"], fl["h"], -1.0, 0.0, cmb_mu, cmb_cinv)
        c_l_re = c_cmb + t1mod.bao_chi2(bz, bv, bq, bcinv, om, -1.0, 0.0, fl["h"], rd, wr) + t1mod.sn_chi2_marg_M(u3_z, u3_z, u3_mb, u3_cinv, om, -1.0, 0.0, wr, c1, oco)
        assert abs(c_l_re - fl["chi2"]) < 1e-6, f"{key} LCDM chi2 mismatch: {c_l_re} vs {fl['chi2']}"

        c_cmb, om, wr, rd = t1mod.cmb_comp_chi2_and_rd(fc["wb"], fc["wbc"], fc["h"], fc["w0"], fc["wa"], cmb_mu, cmb_cinv)
        c_c_re = c_cmb + t1mod.bao_chi2(bz, bv, bq, bcinv, om, fc["w0"], fc["wa"], fc["h"], rd, wr) + t1mod.sn_chi2_marg_M(u3_z, u3_z, u3_mb, u3_cinv, om, fc["w0"], fc["wa"], wr, c1, oco)
        assert abs(c_c_re - fc["chi2"]) < 1e-6, f"{key} CPL chi2 mismatch: {c_c_re} vs {fc['chi2']}"
        assert abs((fc["chi2"] - fl["chi2"]) - fc["dchi2"]) < 1e-6
        assert fc["dchi2"] < -10.0, f"{key} CPL dchi2 expected < -10, got {fc['dchi2']}"
        assert fnp["dchi2_penalty_vs_free_CPL"] >= -1e-9, "Negative non-phantom penalty"
        assert fnp["w0"] >= -1.0 - 1e-7 and fnp["w0"] + fnp["wa"] >= -1.0 - 1e-7

    # 3. Verify DR2 Table 3 vs ALL_GCcomb_cov.txt Jacobian discrepancy for LRG3+ELG1
    rows = {r["tracer"]: r for r in t1["dr2_tab3_vs_cov_audit"]}
    lrg = rows["LRG3+ELG1"]
    DM, DH = float(dr2_v[5]), float(dr2_v[6])
    C2 = dr2_cov[5:7, 5:7]
    z = 0.934
    DV = (z * DM * DM * DH) ** (1.0 / 3.0)
    J = np.array([[(2.0 / 3.0) * DV / DM, (1.0 / 3.0) * DV / DH], [1.0 / DH, -DM / (DH * DH)]])
    sdv_re = math.sqrt((J @ C2 @ J.T)[0, 0])
    r_re = float(C2[0, 1] / math.sqrt(C2[0, 0] * C2[1, 1]))
    assert abs(lrg["cov_DV_err"] - sdv_re) < 1e-5, "LRG3+ELG1 cov_DV_err tampered"
    assert lrg["cov_DV_err"] > 0.099 and lrg["tab3_DV_err"] == 0.091
    assert abs(lrg["cov_r_MH"] - r_re) < 1e-5
    assert abs(lrg["cov_r_MH"] - lrg["tab3_r_MH"]) > 0.06

    # 4. Verify 85-dps Arb unimodality certificates
    flint.ctx.dps = 85
    mp.mp.dps = 80
    max_ub = 0.0
    for key, cert in t1["unimodality_arb85_certs"].items():
        w0 = flint.arb(str(cert["w0"]))
        wa = flint.arb(str(cert["wa"]))
        ax = 1 + (1 + w0) / wa
        fp = (-3 * (1 + w0 + wa) * ax.log() + 3 * wa * (ax - 1)).exp()
        stored_fp = float(cert["rho_peak_over_rho0"])
        assert abs(float(fp.mid()) - stored_fp) < 1e-9, f"Unimodality peak tampered for {key}"
        ub = float(cert["d_lnf_da_at_ax_ub"])
        assert ub < 1e-80
        max_ub = max(max_ub, ub)

    # 5. Verify LOTO completeness and Wilks published audit
    assert len(t1["dr2_loto_union3_cmbcomp"]) == 7
    wa_pub = t1["wilks_published_audit"]
    assert len(wa_pub["desi_dr2_tab5"]) == 12
    for r in wa_pub["desi_dr2_tab5"]:
        p = mp.exp(-mp.mpf(str(-r["dchi2"])) / 2)
        z_re = float(mp.findroot(lambda t: mp.erfc(t / mp.sqrt(2)) - p, mp.mpf(str(max(0.5, r["sigma_published"])))))
        assert abs(z_re - r["sigma_exact"]) < 1e-5, f"Wilks mismatch for {r['dataset']}"
        assert abs(z_re - r["sigma_published"]) < 0.05

    j_u3 = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"]
    return {
        "u3_dchi2": round(j_u3["dchi2"], 3),
        "u3_sigma": round(j_u3["sigma_2dof"], 3),
        "u3_w0": round(j_u3["w0"], 4),
        "u3_wa": round(j_u3["wa"], 4),
        "u3_zx": round(j_u3["z_cross"], 4),
        "lrg_dv_pct": lrg["dv_err_frac_increase_pct"],
        "uni_arb_ub": f"{max_ub:.3e}",
    }


def verify_t2(t2: dict) -> dict:
    si = t2["symbolic_identities"]
    assert si["cov_wp_wa_residual"] == "0"
    assert si["var_wp_times_caa_minus_det_residual"] == "0"
    assert si["thawing_quad_always_phantom_for_L_lt_1"] is True

    # Recompute exact rational prior-box areas independently
    pv = t2["prior_volumes_and_bayes"]
    desi_rect = [(F(-3), F(-3)), (F(1), F(-3)), (F(1), F(2)), (F(-3), F(2))]
    desi_eff = t2mod.clip_halfplane_exact(desi_rect, F(1), F(1), F(0))
    assert str(t2mod.polygon_area_exact(desi_eff)) == pv["DESI_DR2_prior_box"]["eff_area_exact"]
    assert pv["DESI_DR2_prior_box"]["eff_area_exact"] == "31/2"

    y6_rect = [(F(-3), F(-3)), (F(-33, 100), F(-3)), (F(-33, 100), F(3)), (F(-3), F(3))]
    y6_eff = t2mod.clip_halfplane_exact(y6_rect, F(1), F(1), F(0))
    assert str(t2mod.polygon_area_exact(y6_eff)) == pv["DES_Y6_prior_box"]["eff_area_exact"]

    # Within-paper Bayes/AIC consistency checks; cross-paper reconciliation withdrawn in rev. 2
    assert "occam_gap_D5_CPL_minus_thawing_inf_nats" not in pv, "Withdrawn cross-paper Occam gap key must be absent"
    assert "dlnL_gap_D5_CPL_minus_thawing_nats" not in pv, "Withdrawn cross-paper dlnL gap key must be absent"
    assert pv["cross_paper_bayes_reconciliation_status"] == "withdrawn_in_revision_2"
    assert "CamSpec" in pv["desi_2503_14743_cmb_likelihood"]
    assert "P-ACT" in pv["shlivko_2512_20832_cmb_likelihood"]
    for r in pv["desi_2503_14743_tab3_bayes"]:
        assert abs(r["lnB_w0wa_L"] - (r["d_mean_lnL"] - r["occam_w0wa"])) <= 0.02
        assert r["lnB_err"] == 0.44
    for r in pv["shlivko_2512_20832_tab1_thawing"]:
        assert abs(r["dAIC"] - (4.0 - 2.0 * r["dlnL_max"])) <= 0.15
        assert r["dlnZ_err"] == 0.4

    # Fisher identity + V_eff = 31/2 consistency
    fm = t2["fisher_DR2_CMBcomp_Union3"]
    assert fm["fisher_min_eig"] > 0
    assert abs(fm["FoM_det"] - fm["FoM_wp_wa"]) / fm["FoM_det"] < 1e-12
    assert abs(fm["occam_laplace_nats"] - (-math.log(2.0 * math.pi / (15.5 * fm["FoM_det"])))) < 1e-10

    # Spurious phantom crossing from pure non-phantom Padé-w thawing quintessence
    pp = t2["pade_thawing_to_cpl_projection"]
    assert pp["num_spurious_phantom"] >= 1
    assert sum(1 for r in pp["cases"] if r["spurious_phantom_at_highz"]) == pp["num_spurious_phantom"]
    for r in pp["cases"]:
        assert r["w_true_at_a0p3"] >= -1.0
    return {
        "desi_area": pv["DESI_DR2_prior_box"]["eff_area_exact"],
        "y6_area": pv["DES_Y6_prior_box"]["eff_area_exact"],
        "u3_fom": round(fm["FoM_det"], 2),
        "u3_zp": round(fm["z_p"], 4),
        "spurious_cnt": pp["num_spurious_phantom"],
    }


def verify_t3(t3: dict) -> dict:
    sk = t3["symbolic_kernels"]
    assert sk["kernel_w0_integral_residual"] == "0"
    assert sk["kernel_wa_integral_residual"] == "0"
    ak = t3["arb_mp80_kernels_and_mirage"]
    assert float(ak["max_rel_fd_err_mp80"]) < 1e-35
    mf = t3["mirage_1param_fit_dr2_union3"]
    assert mf["mirage_m3p66"]["fraction_of_CPL_dchi2_recovered"] > 0.85
    sc = t3["schur_sn_step_offset_union3"]
    assert sc["test_type"] == "hypothetical_cut_dependent_sensitivity_test"
    # Verify linear Schur prediction agrees in sign with finite refit at +0.04 vs 0.00
    r_map = {r["dm_mag"]: r for r in sc["exact_refits"]}
    dw0_act = r_map[0.04]["w0"] - r_map[0.0]["w0"]
    dw0_pred = sc["predicted_shift_at_0p04mag"]["dw0"]
    assert abs(dw0_pred) > 1e-6 and dw0_act * dw0_pred > 0
    # Verify cut dependence (z=0.05 only vs z<=0.10) and measured Union3.1 reference (arXiv:2601.19424)
    c05 = sc["cut_z_le_0p05"]
    c10 = sc["cut_z_le_0p10"]
    assert c05["n_bins_shifted"] == 1 and c10["n_bins_shifted"] == 2
    s05_m = {r["dm_mag"]: r for r in c05["exact_refits"]}[-0.04]["sigma_2dof"]
    s10_m = {r["dm_mag"]: r for r in c10["exact_refits"]}[-0.04]["sigma_2dof"]
    assert s05_m > s10_m + 0.4, f"Expected cut dependence s05={s05_m} > s10={s10_m}"
    u31 = sc["measured_union3p1_2601_19424"]
    assert u31["DESI_DR2_Planck_Union3_orig"]["sigma"] == 3.8
    assert u31["DESI_DR2_Planck_Union3p1"]["sigma"] == 3.4
    assert u31["DESI_DR2_Planck_Union3p1"]["dchi2"] == -14.4
    s_3027 = [r["s_mirage_fixed_om"] for r in ak["mirage_slope_table"] if r["om"] == 0.3027][0]
    return {
        "fd_err": ak["max_rel_fd_err_mp80"],
        "s_mirage": round(s_3027, 4),
        "mirage_rec": round(mf["mirage_m3p66"]["fraction_of_CPL_dchi2_recovered"], 4),
        "u3_z005_m0p04_sigma": round(s05_m, 4),
        "u3_z010_m0p04_sigma": round(s10_m, 4),
        "u31_sigma": u31["DESI_DR2_Planck_Union3p1"]["sigma"],
    }


def verify_t4(t4: dict) -> dict:
    vn = t4["vikman_nogo"]
    assert vn["vikman_eq_residual"] == "0"
    for c in vn["degenerate_expansion_cases"]:
        assert c["rho_plus_p_crosses_zero"] == (c["m"] % 2 == 1)
    pc = t4["pade_and_coupled_identities"]
    assert pc["pade_ratio_wp_over_1pw"] == "eta0"
    assert pc["shlivko_eta0_eq_3_equals_caldwell_linder_upper_envelope"] is True
    # Re-verify SymPy Padé-w identity independently
    z, eps0, eta0 = sp.symbols("z eps0 eta0", positive=True)
    w = -1 + sp.Rational(2, 3) * (3 * eps0 / (3 + eta0 * (z ** 3 + 3 * z ** 2 + 3 * z)))
    assert sp.simplify((-(1 + z) * sp.diff(w, z)).subs(z, 0) / (1 + w.subs(z, 0)) - eta0) == 0

    kg = t4["canonical_kg_trajectories"]
    thaw = [m for m in kg["models"] if m["class"] == "thawing"]
    assert len(thaw) == 3
    for m in thaw:
        assert m["satisfies_CL_upper_envelope_0_to_3"] is True
        assert float(m["step_halving_dw0"]) < 1e-6
    for c in t4["integrated_nec_violation_certs"]:
        assert float(c["nec_identity_vs_quad_ub"]) < 1e-75
        assert c["integrated_NEC_z3_to_zx_over_rho0"] < 0
    return {"thaw_ok": len(thaw), "nec_cases": len(t4["integrated_nec_violation_certs"])}


def verify_t5(t5: dict) -> dict:
    sd = t5["symbolic_density_evolution"]
    assert set(sd["parametrizations"].keys()) == {"CPL", "BA", "EXP", "LOG", "JBP"}
    for name, p in sd["parametrizations"].items():
        assert p["ode_residual"] == "0", f"{name} ode_residual != 0"
        assert p["lnf_at_1"] == "0", f"{name} lnf_at_1 != 0"
    tb = t5["tcc_bounds"]
    assert "counterexamples_2504_07791_tab1" not in tb, "Withdrawn counterexamples key must be absent"
    assert float(tb["CPL_w0_minus1_today_red_asymp_rel_err_mp80"]) < 1e-55
    for obs in tb["observational_fits_vs_tcc"]:
        assert obs["satisfies_tcc_eq16_lit_73"] is True
        assert obs["satisfies_tcc_eq14_lit_116p4"] is True
        assert obs["satisfies_tcc_today_red"] is True

    mp.mp.dps = 80
    ode = mp.mpf("1") - mp.mpf("0.311")
    expected_ids = [
        "eq16_reheating_reduced",
        "eq16_eq_literal_73",
        "eq16_reheating_full",
        "eq14_raddom_reduced",
        "eq14_eq_literal_116p4",
        "eq14_raddom_full",
        "today_a0_reduced_weak",
        "today_a0_full_weak",
    ]
    th_list = tb["thresholds"]
    assert [r["id"] for r in th_list] == expected_ids, "TCC threshold IDs mismatch"
    prev_wa = None
    for row in th_list:
        N_val = mp.mpf(str(row["N_tcc_efolds"]))
        eps_asymp = (mp.mpf(2) / 3) * mp.sqrt(ode) * mp.exp(-1 - N_val)
        wa_stored = mp.mpf(row["CPL_w0_minus1_abs_wa_min_str"])
        rel = abs(wa_stored - eps_asymp) / eps_asymp
        assert rel < mp.mpf("1e-7"), f"TCC bound mismatch for {row['id']}: rel={rel}"
        log10_re = float(mp.log10(wa_stored))
        assert abs(log10_re - row["CPL_w0_minus1_log10_abs_wa_min"]) < 1e-6, f"log10 mismatch for {row['id']}"
        if row["id"].startswith("today_"):
            assert row["role"] == "weak_necessary_condition_from_today"
        else:
            assert row["role"] == "early_initial_time_bound"
        if prev_wa is not None:
            assert wa_stored < prev_wa, f"Non-monotonic TCC bounds at {row['id']}"
        prev_wa = wa_stored
    th_map = {r["id"]: r for r in th_list}
    return {
        "tcc_log10_wa_min_today_weak": tb["CPL_w0_minus1_today_red_log10_abs_wa_min"],
        "tcc_log10_wa_min_eq14_lit": th_map["eq14_eq_literal_116p4"]["CPL_w0_minus1_log10_abs_wa_min"],
        "tcc_log10_wa_min_eq16_lit": th_map["eq16_eq_literal_73"]["CPL_w0_minus1_log10_abs_wa_min"],
    }


def verify_t6(t6: dict) -> dict:
    assert t6["source_count"] == 22
    assert t6["latex_opened_count"] == 20
    assert t6["catch_count"] == 9
    assert t6["withdrawn_count"] == 1
    assert len(t6["sources"]) == 22
    assert len(t6["catches"]) == 9
    assert len(t6["withdrawn_entries"]) == 1
    ids = [c["id"] for c in t6["catches"]]
    assert ids == ["C1", "C2", "C3", "C4", "C6", "C7", "C8", "C9", "C10"]
    assert t6["withdrawn_entries"][0]["id"] == "C5"
    assert t6["withdrawn_entries"][0]["status"] == "withdrawn (revision 1)"
    return {
        "t6_sources": t6["source_count"],
        "t6_latex": t6["latex_opened_count"],
        "t6_catches": t6["catch_count"],
        "t6_withdrawn": t6["withdrawn_count"],
    }


def verify_bundle(bundle: dict) -> dict:
    s1 = verify_t1(bundle["t1"])
    s2 = verify_t2(bundle["t2"])
    s3 = verify_t3(bundle["t3"])
    s4 = verify_t4(bundle["t4"])
    s5 = verify_t5(bundle["t5"])
    s6 = verify_t6(bundle["t6"])
    return {**s1, **s2, **s3, **s4, **s5, **s6}


def run_tamper_suite(bundle: dict) -> int:
    mutations = [
        ("T1_hide_LRG3_err", lambda b: b["t1"]["dr2_tab3_vs_cov_audit"][3].update({"cov_DV_err": 0.091})),
        ("T1_flip_dchi2", lambda b: b["t1"]["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"].update({"dchi2": 17.0})),
        ("T1_perturb_peak", lambda b: b["t1"]["unimodality_arb85_certs"]["DR2_CMBcomp_Union3_MLE"].update({"rho_peak_over_rho0": "9.999999999999"})),
        ("T1_corrupt_sha", lambda b: b["t1"]["raw_file_sha256"].update({"union3_cov.txt": "0" * 64})),
        ("T1_neg_np_pen", lambda b: b["t1"]["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0wa_nonphantom"].update({"dchi2_penalty_vs_free_CPL": -0.5})),
        ("T1_break_wilks", lambda b: b["t1"]["wilks_published_audit"]["desi_dr2_tab5"][0].update({"sigma_exact": 3.5})),
        ("T2_bad_area", lambda b: b["t2"]["prior_volumes_and_bayes"]["DESI_DR2_prior_box"].update({"eff_area_exact": "17"})),
        ("T2_bad_cov_wp", lambda b: b["t2"]["symbolic_identities"].update({"cov_wp_wa_residual": "1"})),
        ("T2_bad_fom", lambda b: b["t2"]["fisher_DR2_CMBcomp_Union3"].update({"FoM_wp_wa": 1.0})),
        ("T2_zero_spurious", lambda b: b["t2"]["pade_thawing_to_cpl_projection"].update({"num_spurious_phantom": 0})),
        ("T3_bad_kernel", lambda b: b["t3"]["symbolic_kernels"].update({"kernel_w0_integral_residual": "1"})),
        ("T3_bad_fd_err", lambda b: b["t3"]["arb_mp80_kernels_and_mirage"].update({"max_rel_fd_err_mp80": "1e-5"})),
        ("T4_bad_vikman", lambda b: b["t4"]["vikman_nogo"].update({"vikman_eq_residual": "X"})),
        ("T4_flip_eta3", lambda b: b["t4"]["pade_and_coupled_identities"].update({"shlivko_eta0_eq_3_equals_caldwell_linder_upper_envelope": False})),
        ("T5_bad_cpl_ode", lambda b: b["t5"]["symbolic_density_evolution"]["parametrizations"]["CPL"].update({"ode_residual": "1"})),
        ("T5_bad_eq16_wa", lambda b: b["t5"]["tcc_bounds"]["thresholds"][1].update({"CPL_w0_minus1_log10_abs_wa_min": -60.92})),
        ("T2_reinsert_cross_paper_gap", lambda b: b["t2"]["prior_volumes_and_bayes"].update({"occam_gap_D5_CPL_minus_thawing_inf_nats": 3.72})),
        ("T3_corrupt_union3p1_sigma", lambda b: b["t3"]["schur_sn_step_offset_union3"]["measured_union3p1_2601_19424"]["DESI_DR2_Planck_Union3p1"].update({"sigma": 1.92})),
    ]
    assert len(mutations) == 18
    rejected = 0
    for name, fn in mutations:
        mut = copy.deepcopy(bundle)
        fn(mut)
        try:
            verify_bundle(mut)
            raise RuntimeError(f"Tamper case NOT rejected: {name}")
        except AssertionError:
            rejected += 1
    return rejected


def hygiene_checks() -> tuple[int, int]:
    pyc_count = 0
    leak_hits = 0
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or rel == ".git":
            continue
        if p.name.endswith((".pyc", ".pyo")) or "__pycache__" in p.parts:
            pyc_count += 1
        if p.is_file() and p.suffix in {".md", ".py", ".json", ".jsonl", ".sh", ".txt"}:
            if p.name == "check_all.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            hits = LEAK_RE.findall(txt)
            if hits:
                leak_hits += len(hits)
                print(f"LEAK in {rel}: {hits[:3]}", file=sys.stderr)
            if p.suffix == ".md":
                stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
                stripped = re.sub(r"`[^`]*`", "", stripped)
                assert len(re.findall(r"\$\$", stripped)) % 2 == 0, f"Unbalanced $$ in {rel}"
                assert len(re.findall(r"(?<!\\)\$", stripped.replace("$$", ""))) % 2 == 0, f"Unbalanced $ in {rel}"
            if p.name == "proof.md":
                assert "do not yet establish physical NEC-violating or definitively time-varying dark energy" not in txt, "Withdrawn rev-2 overclaim still present in proof.md"
                assert "exact reconciliation is the" not in txt, "Withdrawn rev-2 cross-paper reconciliation still present in proof.md"
                assert "reconciles `Δln Z = 5.0` vs. `4.88`" not in txt, "Withdrawn rev-2 C7 claim still present in proof.md"
    assert pyc_count == 0, f"PYC_COUNT={pyc_count}"
    assert leak_hits == 0, f"LEAK_HITS={leak_hits}"
    return pyc_count, leak_hits


def main():
    bundle = load_bundle(ROOT)
    metrics = verify_bundle(bundle)
    rejected = run_tamper_suite(bundle)
    pyc_count, leak_hits = hygiene_checks()
    summary = {
        "problem": "PC-000108",
        "claim_type": "partial_result",
        "tamper_tests_rejected": f"{rejected}/18",
        "pyc_count": pyc_count,
        "leak_hits": leak_hits,
        **metrics,
    }
    print("PC-108 VERIFICATION PASSED")
    print(f"TAMPER_TESTS_REJECTED={rejected}/18")
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
