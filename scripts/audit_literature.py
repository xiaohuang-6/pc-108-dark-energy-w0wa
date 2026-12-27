#!/usr/bin/env python3
"""Theorem 6: Primary-source direct LaTeX audit catalog of 20 opened arXiv papers
(plus 2 PDFs: astro-ph/0609591 and PDG 2025 Dark Energy Review), recording 9 active
verified catches (C1-C4, C6-C10) and 1 revision-1 withdrawn entry (C5).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T1_PATH = ROOT / "data" / "theorem_1_bao_sn_fits.json"
T2_PATH = ROOT / "data" / "theorem_2_fisher_prior_volume.json"
T3_PATH = ROOT / "data" / "theorem_3_kernels_mirage_sn.json"
T4_PATH = ROOT / "data" / "theorem_4_nec_stability_phaseplane.json"
T5_PATH = ROOT / "data" / "theorem_5_tcc_bounds.json"
OUT = ROOT / "data" / "theorem_6_literature_audit.json"


def main():
    t1 = json.loads(T1_PATH.read_text())
    t2 = json.loads(T2_PATH.read_text())
    t3 = json.loads(T3_PATH.read_text())
    t4 = json.loads(T4_PATH.read_text())
    t5 = json.loads(T5_PATH.read_text())

    # Cross-check exact numbers pulled from Theorems 1-5
    lrg_elg = [r for r in t1["dr2_tab3_vs_cov_audit"] if r["tracer"] == "LRG3+ELG1"][0]
    lya = [r for r in t1["dr2_tab3_vs_cov_audit"] if r["tracer"] == "Lya"][0]
    dr2_tab5_max = t1["wilks_published_audit"]["desi_dr2_tab5_max_abs_diff"]
    dov_open = [r for r in t1["wilks_published_audit"]["des_dovekie_tab9"] if r["model"] == "Open_LCDM"][0]
    j_cov = t1["joint_fits_offline"]["DESI_DR2_cov+CMBcomp+Union3"]["w0waCDM"]
    j_tab = t1["joint_fits_offline"]["DESI_DR2_tab3+CMBcomp+Union3"]["w0waCDM"]

    sources = [
        {"id": "astro-ph/9808133", "authors": "Huterer & Turner (1998/1999)", "mode": "LaTeX source", "role": "Foundational SN dark-energy probe & pivot"},
        {"id": "gr-qc/0009008",    "authors": "Chevallier & Polarski (2001)", "mode": "LaTeX source", "role": "Original CPL parameterization"},
        {"id": "astro-ph/0208512", "authors": "Linder (2003)",                "mode": "LaTeX source", "role": "CPL expansion-history parametrization"},
        {"id": "astro-ph/0407107", "authors": "Vikman (2004)",                "mode": "LaTeX source", "role": "Single-field k-essence phantom-crossing no-go"},
        {"id": "astro-ph/0505494", "authors": "Caldwell & Linder (2005)",     "mode": "LaTeX source", "role": "Thawing vs freezing phase-plane bounds"},
        {"id": "astro-ph/0609591", "authors": "Albrecht et al. (DETF, 2006)", "mode": "PDF fetched",  "role": "DETF Figure of Merit anchor"},
        {"id": "2202.04077",       "authors": "Brout et al. (Pantheon+, 2022)", "mode": "LaTeX source", "role": "Pantheon+ SN Ia catalog & covariance"},
        {"id": "2211.09978",       "authors": "Snowmass Cosmic Frontier (2022)", "mode": "LaTeX source", "role": "Dark energy program context"},
        {"id": "2311.12098",       "authors": "Rubin et al. (Union3, 2023)",  "mode": "LaTeX source", "role": "Union3 UNITY1.5 22-bin SN likelihood"},
        {"id": "2401.02929",       "authors": "DES Collab. (DES-SN5YR, 2024)", "mode": "LaTeX source", "role": "DES 5-year SN Ia sample"},
        {"id": "2404.03002",       "authors": "DESI Collab. (DR1 VI, 2024)",  "mode": "LaTeX source", "role": "DESI DR1 BAO Table 0 & cosmological fits"},
        {"id": "2404.08056",       "authors": "Cortes & Liddle (2024)",       "mode": "LaTeX source", "role": "Pivot & PhantomX coincidence"},
        {"id": "2405.03933",       "authors": "Shlivko & Steinhardt (2024)",  "mode": "LaTeX source", "role": "Thawing quintessence projection onto CPL"},
        {"id": "2408.07175",       "authors": "Efstathiou (2024)",            "mode": "LaTeX source", "role": "Low-z SN ~0.04 mag calibration systematic"},
        {"id": "2503.14738",       "authors": "DESI Collab. (DR2 II, 2025)",  "mode": "LaTeX source", "role": "DESI DR2 BAO, CMBcomp prior, Tables 3-5"},
        {"id": "2503.14743",       "authors": "Lodha et al. (DESI Ext. DE, 2025)", "mode": "LaTeX source", "role": "Extended DE classes, Mirage, Bayes evidence"},
        {"id": "2503.14744",       "authors": "Elbers et al. (DESI nu, 2025)", "mode": "LaTeX source", "role": "Neutrino-mass / w0-wa degeneracy context"},
        {"id": "2504.07791",       "authors": "Li et al. (TCC & DESI, 2025)", "mode": "LaTeX source", "role": "Trans-Planckian Censorship Conjecture bounds"},
        {"id": "2511.07517",       "authors": "Popovic et al. (DES-Dovekie, 2025)", "mode": "LaTeX source", "role": "Recalibrated DES SN sample, Tables 8-9"},
        {"id": "2512.20832",       "authors": "Shlivko (2025)",               "mode": "LaTeX source", "role": "Padé-w thawing quintessence priors & evidence"},
        {"id": "2605.27221",       "authors": "DES Collab. (Y6 Combined, 2026)", "mode": "LaTeX source", "role": "DES Y6 3x2pt+SN+BAO+DESI+CMB Table 1 & S1"},
        {"id": "PDG-2025-DE",      "authors": "PDG 2025 Dark Energy Review",  "mode": "PDF fetched",  "role": "PDG 2025 review anchor"},
    ]

    catches = [
        {
            "id": "C1", "paper": "2605.27221", "location": "supplement.tex line 28 vs y6_combined_submission.tex line 157",
            "category": "Inequality-direction reversal",
            "summary": "Table S1 prints `w_0 < -1.3 (95% CL)` for DES Y6 3x2pt, reversing the main text `w_0 > -1.26 (95% CL)`; with flat prior [-3, -0.33] and w_p = -0.86 (+0.19/-0.14) at z_p = 0.30, the posterior hits the upper edge -0.33, so only a lower bound is valid.",
        },
        {
            "id": "C2", "paper": "2503.14738", "location": "Table 3 (tab:alphas) vs official CobayaSampler ALL_GCcomb_{mean,cov}.txt",
            "category": "Covariance / systematic-inclusion discrepancy + rounding + typo",
            "summary": (
                f"Table 3 caption claims systematic errors are included, yet ALL_GCcomb_cov.txt yields larger D_V/r_d errors across all 7 tracers: "
                f"LRG3+ELG1 sigma(D_V/r_d) = {lrg_elg['cov_DV_err']} vs {lrg_elg['tab3_DV_err']} (+{lrg_elg['dv_err_frac_increase_pct']}%), "
                f"r_(M,H) = {lrg_elg['cov_r_MH']} vs {lrg_elg['tab3_r_MH']} (delta_r = {lrg_elg['delta_r_MH']:+.4f}), "
                f"shifting DR2+CMBcomp+Union3 dchi2 from {j_tab['dchi2']:.3f} (tab3) to {j_cov['dchi2']:.3f} (cov). "
                f"Lya D_M/r_d prints 38.988 vs exact {lya['cov_DM_val']} (rounds to 38.989). Minor prose typo: 'maginalizing'."
            ),
        },
        {
            "id": "C3", "paper": "2511.07517", "location": "Eq. (eq:wilk)",
            "category": "Mathematical formula error",
            "summary": "Prints CDF_{Delta chi^2}(log p | d.o.f.) = int_{-n}^{n} phi(t) dt; the chi^2 CDF takes the positive test statistic Delta chi^2_ML = -2 ln(L_ratio), not log p.",
        },
        {
            "id": "C4", "paper": "2511.07517", "location": "Table 8 & Table 9 (tab:cosmology, tab:tensions)",
            "category": "Nested-chi2 reporting, truncation & typos",
            "summary": (
                f"Table 8 reports Flat-wCDM chi^2 = 2244.5 > Flat-LCDM 2244.0 (posterior-median chi^2 vs Table 9 ML Delta chi^2_ML = 0.0). "
                f"Table 9 prints Open LCDM Delta chi^2 = -5.6 as 2.3 sigma vs exact sqrt(5.6) = {dov_open['sigma_exact']:.4f} (rounds to 2.4 sigma). "
                f"Also prints '-0.0063 +- +0.0037' (stray '+') and 'Wilk's'."
            ),
        },
        {
            "id": "C6", "paper": "2503.14743", "location": "Table 2 & Table 3 (tab:best-fit2, tab:bayes) & Eq. (eq:mirage)",
            "category": "Independent quantitative verification",
            "summary": (
                f"All 6 rows of Table 3 satisfy ln B = Delta<ln L> - Delta<ln(P/pi)> within 0.01 rounding. "
                f"Exact CMB Mirage integral gives s_mirage(Omega_m=0.3027) = {[r for r in t3['arb_mp80_kernels_and_mirage']['mirage_slope_table'] if r['om']==0.3027][0]['s_mirage_fixed_om']:.4f}, "
                f"and 1-parameter w_a=-3.66(1+w_0) recovers {100*t3['mirage_1param_fit_dr2_union3']['mirage_m3p66']['fraction_of_CPL_dchi2_recovered']:.1f}% of CPL Delta chi^2 on DR2+CMBcomp+Union3."
            ),
        },
        {
            "id": "C7", "paper": "2512.20832", "location": "Eqs. (e_pade, e_prioreta), Sec. II.A & Table 1 (t_results)",
            "category": "Structural identification (cross-paper Bayes reconciliation withdrawn in rev. 2)",
            "summary": (
                "Breakpoint eta_0 = 3 in Eq. (e_prioreta) is proved identically equal to the Caldwell-Linder thawing upper envelope w_0' = 3(1+w_0). "
                "The revision-0/1 cross-paper 3.60-nat dlnL_max and 3.72-nat Occam-penalty reconciliation between arXiv:2503.14743 Table 3 "
                "(Planck PR4 CamSpec: ln B = 4.88 +- 0.44, dlnL_MAP = 10.5) and arXiv:2512.20832 Table 1 (P-ACT: Delta ln Z = 5.0 +- 0.4, dlnL_max = 6.9) "
                "was withdrawn in revision 2 because the two analyses use different CMB likelihoods and 5.0 vs 4.88 lies within the quoted uncertainties."
            ),
        },
        {
            "id": "C8", "paper": "2404.03002", "location": "Table 0 (tab:Y1data) vs dr1_mean/cov",
            "category": "Cross-check passed (clean baseline)",
            "summary": "All 7 DESI DR1 BAO tracers (12 observables, 5 correlations) agree with official CobayaSampler ALL_GCcomb files to every printed digit.",
        },
        {
            "id": "C9", "paper": "2503.14738", "location": "Table 5 (tab:dchisq)",
            "category": "Exact Wilks cross-check",
            "summary": f"All 12 rows of Table 5 match exact 80-dps Wilks two-sided significance from chi^2_2 within max |diff| = {dr2_tab5_max:.4f} sigma (rounding to 0.1 sigma).",
        },
        {
            "id": "C10", "paper": "astro-ph/0407107", "location": "Eq. (eq:Csound on W)",
            "category": "Symbolic proof & degenerate extension",
            "summary": "Exact SymPy residual 0 for c_s^2 = (w+1)*rho / (2*X*rho_X); extended to p_X ~ c_m*(X-X_0)^m showing odd m crosses w=-1 with sign-flipping c_s^2 while even m forbids crossing.",
        },
    ]

    th_map = {r["id"]: r for r in t5["tcc_bounds"]["thresholds"]}
    withdrawn_entries = [
        {
            "id": "C5",
            "paper": "2504.07791",
            "status": "withdrawn (revision 1)",
            "location": "Secs. 2.4, 3, 3.1, footnote 4, Table 1, Eqs. (14) & (16), and Appendix A",
            "category": "Withdrawn in revision 1 (aligned with paper's stated scope)",
            "summary": (
                "Revision-0 counterexamples to arXiv:2504.07791 Table 1 were withdrawn in revision 1: "
                "Sec. 3 item 1 explicitly allows the phantom crossing at a > 1 or a < 1 (the three future-crossing test points cross from w < -1 to w > -1 at a ~ 1.40, 1.22, and 1.09), "
                "Secs. 2.4 and 3 explicitly set aside constant w (restricting to w_a != 0), and footnote 4, Sec. 3.1, and Appendix A already state the very-late-deceleration caveat. "
                f"For w_0 = -1, the paper's early-initial-time thresholds give |w_a| > {th_map['eq14_eq_literal_116p4']['CPL_w0_minus1_abs_wa_min_str']} (Eq. 14, N = 116.4) "
                f"and {th_map['eq16_eq_literal_73']['CPL_w0_minus1_abs_wa_min_str']} (Eq. 16, N = 73), whereas {th_map['today_a0_reduced_weak']['CPL_w0_minus1_abs_wa_min_str']} "
                "(N = 138.6818, reduced M_Pl, a_0 = 1) is only a weak necessary condition from today."
            ),
        }
    ]

    supplemental_references = [
        {
            "id": "2601.19424",
            "authors": "Hoyt et al. (Union3.1, 2026)",
            "mode": "LaTeX source",
            "role": "Measured Union3.1 LSTP host-mass correction (3.8 -> 3.4 sigma; Pantheon+ 2.8 -> 3.2 sigma; DES-SN-Dovekie 4.2 -> 3.4 sigma)",
        }
    ]

    out = {
        "theorem": "Theorem 6: Primary-source direct LaTeX audit catalog (20 arXiv e-prints + 2 PDFs; 9 verified catches, 1 withdrawn)",
        "source_count": len(sources),
        "latex_opened_count": sum(1 for s in sources if s["mode"] == "LaTeX source"),
        "sources": sources,
        "catch_count": len(catches),
        "catches": catches,
        "withdrawn_count": len(withdrawn_entries),
        "withdrawn_entries": withdrawn_entries,
        "supplemental_references": supplemental_references,
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
