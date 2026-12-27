# PC-108 — Is the Dark-Energy Density Constant or Time-Dependent?

**Claim type:** `partial result` (exact covariance re-analysis, analytic theorems, stability/swampland proofs, and primary-source direct LaTeX audit; resolving whether physical dark energy truly violates $w = -1$ versus systematics/new physics awaits Stage-IV data and microphysical theory).

## Scope and Relation to Prior Work

`PC-108` (`PC-000108`, founding collection, `Cosmology` / `Dark energy & expansion`, status `open`, verification `V6`, no official checker) asks whether, under general relativity, the dark-energy density $\rho_{\mathrm{DE}}(a)$ is strictly constant across cosmic time ($w = -1$) or evolves across cosmic epochs. It is listed as a special case of `PC-107` (physical origin of late-time cosmic acceleration).

No prior solution issue or duplicate submission exists for `PC-108` / `PC-000108` on the Physics Commons repository (`--state all`). Unrelated cosmology submissions exist on separate cards (`PC-107` on luminal Horndeski fifth-force/growth-slip bounds, `PC-118` on dark-density drawdown ceilings, and `PC-15120` on `LRG2` leverage); the present work is an independent, self-contained synthesis delivering **six rigorously certified components** backed by exact official covariance tables (`DESI DR1`, `DESI DR2`, `Union3`, plus external full-catalog fits of `Pantheon+`, `DES-SN5YR`, and `DES-Dovekie`), `SymPy 1.14.0`, exact rational arithmetic (`fractions.Fraction`), `85`-dps `python-flint` (Arb) ball arithmetic, `80`-dps `mpmath`, and direct LaTeX inspection of `20` arXiv e-prints plus `2` PDFs (`22` primary sources; `9` active catches `C1`–`C4`, `C6`–`C10`, with `C5` withdrawn in revision 1).

---

## Theorem 1 — Official-Covariance Likelihood Re-Analysis, LOTO Leverage, DR2 Table 3 Discrepancy, and Unimodality of $\rho_{\mathrm{DE}}(a)$

### Statement

1. **Exact CPL unimodality theorem.** Under Chevallier–Polarski–Linder (CPL) evolution $w(a) = w_0 + w_a(1-a)$ (`gr-qc/0009008`, `astro-ph/0208512`), exact integration of conservation gives
$$\frac{\rho_{\mathrm{DE}}(a)}{\rho_{\mathrm{DE},0}} = f_{\mathrm{DE}}(a) = a^{-3(1+w_0+w_a)} \exp\!\bigl(3 w_a (a - 1)\bigr).$$
Its logarithmic derivative is $\frac{d\ln f_{\mathrm{DE}}}{da} = -\frac{3(1 + w_0 + w_a(1-a))}{a}$, and at its unique stationary point $a_\times = 1 + (1+w_0)/w_a$ one has $\frac{d^2\ln f_{\mathrm{DE}}}{da^2}\big|_{a_\times} = \frac{3 w_a}{a_\times}$. Hence whenever $w_0 > -1$ and $w_0 + w_a < -1$ (so $w_a < 0$ and $a_\times \in (0, 1)$), $\rho_{\mathrm{DE}}(a)$ is **strictly unimodal** on $(0, \infty)$ with a unique global maximum at redshift $z_\times = -\frac{1+w_0}{1+w_0+w_a} > 0$.

2. **Certified official-covariance fits (`scripts/prove_theorem_1.py`, `data/theorem_1_bao_sn_fits.json`).** All offline likelihoods are computed directly from the bundled official `DESI DR1` (`12` observables, `12x12` covariance), `DESI DR2` (`13` observables, `13x13` covariance), `Union3` (`22` binned magnitudes, `22x22` covariance), and `arXiv:2503.14738` Eqs. (`eq:CMB_compression_mean`–`eq:CMB_compression_cov`) early-Universe `CamSpec` compression $(\theta_*, \omega_b, \omega_{bc})$ with `Brieden et al.` `r_d` (`arXiv:2503.14738` Eq. `eqn:rdformula`), exact SI $\omega_\gamma = 2.47297533 \times 10^{-5}$, and Komatsu et al. massive-neutrino transition ($\sum m_\nu = 0.06\,\mathrm{eV}$, $N_{\mathrm{eff}} = 3.044$). Direct photon-baryon sound-horizon integration at recombination with constant RECFAST offset $z_* = z_*^{\mathrm{HS96}} - 1.93$ reproduces Planck 2018 $r_* = 144.44\,\mathrm{Mpc}$ (vs. $144.43\,\mathrm{Mpc}$) and $100\theta_* = 1.04119$ (vs. $1.04110$).

| Dataset | $w_0$ | $w_a$ | $\Omega_m$ | $H_0$ | $\Delta\chi^2$ vs. $\Lambda$CDM | Wilks $\sigma$ (`2 dof`) | $z_\times$ | Non-phantom penalty $\Delta\chi^2_{\mathrm{NP}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DESI DR1` (BAO only) | $-0.1585$ | $-3.0000$ | $0.3854$ | — | $-3.757$ | $1.43\sigma$ | $0.390$ | $+3.653$ |
| `DESI DR2 (cov)` (BAO only) | $-0.1788$ | $-2.7167$ | $0.3866$ | — | $-4.652$ | $1.66\sigma$ | $0.433$ | $+3.142$ |
| `DESI DR2 (tab3)` (BAO only) | $-0.1833$ | $-2.7055$ | $0.3862$ | — | $-4.727$ | $1.67\sigma$ | $0.432$ | $+3.232$ |
| `DESI DR1 + CMBcomp` | $-0.3627$ | $-1.9924$ | $0.3546$ | $63.49$ | $-5.818$ | $1.92\sigma$ | $0.470$ | $+5.818$ |
| `DESI DR2 (cov) + CMBcomp` | $-0.4478$ | $-1.6439$ | $0.3513$ | $63.71$ | $-8.062$ | $2.37\sigma$ | $0.506$ | $+8.062$ |
| `DESI DR2 (tab3) + CMBcomp` | $-0.4521$ | $-1.6340$ | $0.3509$ | $63.75$ | $-8.253$ | $2.41\sigma$ | $0.504$ | $+8.253$ |
| `DESI DR1 + CMBcomp + Union3` | $-0.6727$ | $-1.1523$ | $0.3240$ | $66.35$ | $-11.536$ | $2.96\sigma$ | $0.397$ | $+9.805$ |
| `DESI DR2 (cov) + CMBcomp + Union3` | $-0.6867$ | $-0.9970$ | $0.3271$ | $65.93$ | $-13.766$ | $3.28\sigma$ | $0.458$ | $+11.702$ |
| `DESI DR2 (tab3) + CMBcomp + Union3` | $-0.6857$ | $-0.9991$ | $0.3271$ | $65.93$ | $-14.017$ | $3.32\sigma$ | $0.459$ | $+11.962$ |
| `DESI DR2 + CMBcomp + Pantheon+` (1590 SNe, ext.) | $-0.8539$ | $-0.5259$ | $0.3114$ | $67.47$ | $-7.556$ | $2.28\sigma$ | $0.385$ | $+5.909$ |
| `DESI DR2 + CMBcomp + DES-SN5YR` (1829 SNe, ext.) | $-0.7668$ | $-0.7821$ | $0.3192$ | $66.71$ | $-17.834$ | $3.82\sigma$ | $0.425$ | $+11.115$ |
| `DESI DR2 + CMBcomp + DES-Dovekie` (1820 SNe, ext.) | $-0.8213$ | $-0.6462$ | $0.3135$ | $67.30$ | $-10.733$ | $2.83\sigma$ | $0.382$ | $+8.057$ |

Our `DESI DR2 (cov) + CMBcomp` MLE matches `arXiv:2503.14738` Tables 4–5 directly: $\Omega_m = 0.3513$ (vs. $0.353 \pm 0.022$), $H_0 = 63.71$ (vs. $63.7^{+1.7}_{-2.2}$), $w_0 = -0.448$ (vs. $-0.43 \pm 0.22$), $w_a = -1.644$ (vs. $-1.72 \pm 0.64$), and $\Delta\chi^2 = -8.062$ (vs. $-8.0$, $2.4\sigma$). Imposing the non-phantom region ($w_0 \ge -1$ and $w_0 + w_a \ge -1$) collapses `DESI DR2 + CMBcomp` identically to $\Lambda$CDM ($\Delta\chi^2_{\mathrm{NP}} = +8.062$), and penalizes `DESI DR2 + CMBcomp + Union3` by $\Delta\chi^2_{\mathrm{NP}} = +11.702$ ($3.42\sigma$ 1-dof equivalent, with the constrained fit hitting $w_0 = -0.9402$, $w_a = -0.0598$, $\Delta\chi^2 = -2.063$ vs. $\Lambda$CDM).

External unbinned supernova runs (`Pantheon+`, `DES-SN5YR`, `DES-Dovekie`, verified `triu` inverse-covariance packing for `DES-Dovekie` giving $\chi^2 = 1631.42$ at $\Omega_m = 0.33$ vs. $-200.95$ for `tril`) are recorded with catalog SHA-256 digests in `data/theorem_1_bao_sn_fits.json`; note the uniform $\sim 0.4\sigma$ offset below full-CMB published significances matches the omission of late-time ISW and CMB lensing in the compressed early-Universe prior (`-8.0` vs. `-12.5` in `arXiv:2503.14738` Table 5).

3. **85-dps Arb unimodality certificates.** Across all five benchmark CPL points (`DR2+CMBcomp+Union3` MLE, `DR2` Table 4 published `Union3`/`DESY5`/`Pantheon+`, and `DES Y6` `arXiv:2605.27221` all-data $w_0=-0.82, w_a=-0.63$), `|d ln f/da|` at $a_\times$ is $\le 9.421 \times 10^{-86}$ and agrees with `80`-dps `mpmath` to $\le 1.546 \times 10^{-85}$:
   - `DR2+CMBcomp+Union3` MLE: $z_\times = 0.458352489232$, $\rho_{\mathrm{peak}}/\rho_0 = 1.180824567919$ (`15.31%` drawdown to $z=0$), $d^2\ln f/da^2 = -4.3618$.
   - `DR2` Table 4 `Union3`: $z_\times = 0.439894319683$, $\rho_{\mathrm{peak}}/\rho_0 = 1.186564505744$.
   - `DR2` Table 4 `DESY5`: $z_\times = 0.405228758170$, $\rho_{\mathrm{peak}}/\rho_0 = 1.126812222482$.
   - `DR2` Table 4 `Pantheon+`: $z_\times = 0.353711790393$, $\rho_{\mathrm{peak}}/\rho_0 = 1.072383451674$.
   - `DES Y6` (`2605.27221`) all data: $z_\times = 0.400000000000$, $\rho_{\mathrm{peak}}/\rho_0 = 1.089547508856$ (`8.22%` drawdown).

4. **Leave-One-Tracer-Out (LOTO) leverage on `DESI DR2 + CMBcomp + Union3`.** Removing `LRG2` ($z_{\mathrm{eff}} = 0.706$) causes by far the largest weakening of the signal ($\Delta\chi^2: -13.766 \to -10.118$, shift $+3.647$, significance $3.28\sigma \to 2.73\sigma$, non-phantom penalty $11.702 \to 8.712$). Removing `LRG3+ELG1` ($z = 0.934$) shifts $\Delta\chi^2$ by $+1.040$ ($3.13\sigma$), `ELG2` ($z = 1.321$) by $+0.388$ ($3.23\sigma$), and `BGS` ($z = 0.295$) by $+0.011$ ($3.28\sigma$). Removing `QSO` ($-0.063$), `LRG1` ($-0.119$), or `Lya` ($-0.588$, raising significance to $3.37\sigma$) *strengthens* the departure from $\Lambda$CDM.

5. **DESI DR2 Table 3 vs. official `ALL_GCcomb_cov.txt` discrepancy.** While `DESI DR1` (`arXiv:2404.03002` Table 0) matches the official DR1 covariance files to every printed digit across all 7 tracers, Jacobian propagation of the official DR2 covariance matrix yields systematically *larger* $\sigma(D_V/r_d)$ than `arXiv:2503.14738` Table 3 (`tab:alphas`) across every tracer — even though Table 3's caption explicitly claims systematic errors are included. The largest mismatch is `LRG3+ELG1` ($z = 0.934$): $\sigma(D_V/r_d) = 0.101006$ vs. $0.091$ (`+10.996%`), $\sigma(D_M/r_d) = 0.161782$ vs. $0.152$, $\sigma(D_H/r_d) = 0.201043$ vs. $0.193$, and $r_{M,H} = -0.347233$ vs. $-0.416$ ($\Delta r = +0.068767$), while $\sigma(D_M/D_H) = 0.019160$ vs. $0.019$ is unchanged — the exact signature of an isotropic systematic error budget present in the covariance matrix file and absent from Table 3. Using Table 3 instead of `ALL_GCcomb_cov.txt` inflates `DR2+CMBcomp+Union3` $|\Delta\chi^2|$ by $+0.252$ (`-14.017` vs. `-13.766`). Separately, `Lya` $D_M/r_d$ is printed as `38.988` vs. `38.988974` (which rounds to `38.989`).

6. **Wilks $\Delta\chi^2 \leftrightarrow \sigma$ audit.** All `12` rows of `arXiv:2503.14738` Table 5 match exact `80`-dps $\chi^2_2$ survival conversion within max $|\Delta\sigma| = 0.0408$ (pure `0.1`-digit rounding). In `arXiv:2511.07517` (`DES-Dovekie`) Table 9, `Flat w0waCDM` ($\Delta\chi^2_{\mathrm{ML}} = -13.5, \nu=2$) gives exact $3.2459\sigma$ (printed `3.2`), while `Open LCDM` ($\Delta\chi^2_{\mathrm{ML}} = -5.6, \nu=1$) gives exact $\sqrt{5.6} = 2.3664\sigma$ (truncated to `2.3` rather than rounded to `2.4`).

---

## Theorem 2 — Exact CPL Pivot/Fisher Geometry, Rational Prior Volumes, Bayes-Factor Reconciliation, and PhantomX Projection Bias

### Statement and Certified Results (`scripts/prove_theorem_2.py`, `data/theorem_2_fisher_prior_volume.json`)

1. **Exact pivot & DETF FoM identity (SymPy residual `0`).** For $\mathrm{Var}(w(a)) = C_{00} + 2(1-a)C_{0a} + (1-a)^2 C_{aa}$, the unique variance-minimizing pivot is $a_p = 1 + C_{0a}/C_{aa}$ ($z_p = -C_{0a}/(C_{0a}+C_{aa})$), which satisfies $\mathrm{Cov}(w_p, w_a) = 0$ identically and $\sigma_{w_p}^2 C_{aa} - \det C_{w_0w_a} = 0$, giving $\mathrm{FoM} \equiv (\det C_{w_0w_a})^{-1/2} = (\sigma_{w_p}\sigma_{w_a})^{-1}$ (`astro-ph/9808133`, `astro-ph/0609591`). Evaluated on the exact positive-definite `5x5` Fisher matrix at the `DESI DR2 (cov) + CMBcomp + Union3` MLE ($\lambda_{\min} = 9.6017$, $\lambda_{\max} = 3.5993 \times 10^8$): $\sigma_{w_0} = 0.0904$, $\sigma_{w_a} = 0.3114$, $\rho_{0a} = -0.9292$, $a_p = 0.7303$ ($z_p = 0.3692$), $w_p = -0.9555 \pm 0.0334$, and $\mathrm{FoM} = 96.1149$ (identity relative error `2.96e-16`), with Mahalanobis $\Delta\chi^2_{\mathrm{Gauss}} = 12.021$ vs. actual $13.766$ and Laplace Bayes factor $\ln B = 1.293$ (Occam penalty `5.590` nats).

2. **Exact rational prior-box volumes (`fractions.Fraction`).**
   - `DESI DR1/DR2` box ($w_0 \in [-3, 1]$, $w_a \in [-3, 2]$, $w_0 + w_a < 0$): rectangle area `20`, effective area **`31/2 = 15.5`**, non-phantom subset ($w_0 \ge -1$, $w_0 + w_a \ge -1$) area **`2`** (**`4/31 = 12.90%`**), quintom-B subset ($w_0 > -1, w_a < 0, w_0 + w_a < -1$) area **`4`** (**`8/31 = 25.81%`**).
   - `DES Y6` box (`arXiv:2605.27221`, $w_0 \in [-3, -0.33]$, $w_a \in [-3, 3]$, $w_0 + w_a < 0$): rectangle area `801/50 = 16.02`, effective area **`249111/20000 = 12.45555`**, non-phantom subset area **`67/100 = 0.67`** (**`13400/249111 = 5.38%`**), quintom-B subset area **`35711/20000`** (**`14.34%`**).

3. **Quantitative Bayes-factor reconciliation (`arXiv:2503.14743` Table 3 vs. `arXiv:2512.20832` Table 1).** All 6 rows of `arXiv:2503.14743` Table 3 satisfy $\ln B_{w_0w_a\Lambda} = \Delta\langle\ln\mathcal{L}\rangle_{\mathcal{P}} - \Delta\langle\ln(\mathcal{P}/\pi)\rangle_{\mathcal{P}}$ within `0.01` rounding, and all 5 rows of `arXiv:2512.20832` Table 1 satisfy $\Delta\mathrm{AIC} = 4 - 2\Delta\ln\mathcal{L}_{\max}$ within `0.1`. On `DESI+CMB+DES-SN5YR`, CPL beats Padé-$w$ thawing quintessence by **`3.60` nats** in $\Delta\ln\mathcal{L}_{\max}$ (`10.5` vs. `6.9`), yet thawing quintessence reports a *higher* Bayes factor ($\Delta\ln Z = 5.0$ vs. $\ln B = 4.88$): the exact reconciliation is the **`3.72`-nat** Occam-penalty gap (`5.62` nats from MAP for CPL vs. `1.90` nats for informed-prior thawing quintessence).

4. **Exact thawing-to-CPL spurious phantom-crossing theorem (`2404.08056`, `2405.03933`).** For quadratic thawing $w(u) = -1 + d_0(1 - u/L)^2$ ($u = 1-a \in [0, L]$, strictly $\ge -1$ everywhere), exact symbolic $L^2$ projection onto CPL yields $w_0^{\mathrm{CPL}} = -1 + \frac{5}{6}d_0$, $w_a^{\mathrm{CPL}} = -\frac{d_0}{L}$, and high-$z$ intercept $w_0^{\mathrm{CPL}} + w_a^{\mathrm{CPL}} = -1 - \frac{d_0(6 - 5L)}{6L} < -1$ for all $L < 6/5$. Evaluated in `80`-dps `mpmath` on the exact Padé-$w$ thawing family (`arXiv:2512.20832` Eq. `e_pade`) over $a \in [0.3, 1.0]$, **8 out of 8** strictly non-phantom models ($w_{\mathrm{true}}(a) \ge -0.9973 > -1$) project onto spurious phantom-crossing CPL lines with $w_0^{\mathrm{CPL}} + w_a^{\mathrm{CPL}} \in [-1.2070, -1.0391]$.

---

## Theorem 3 — Exact Fréchet Sensitivity Kernels, CMB Mirage Slope, and Schur-Complement SN Offset Sensitivity

### Statement and Certified Results (`scripts/prove_theorem_3.py`, `data/theorem_3_kernels_mirage_sn.json`)

1. **Exact kernels (SymPy residual `0`; `80`-dps FD agreement `6.2689e-51`).** With $\frac{\delta\ln\rho_{\mathrm{DE}}(z)}{\delta w(z')} = \frac{3}{1+z'}\Theta(z-z')$ and $\frac{\delta\ln E}{\delta\ln f} = \frac{1}{2}\Omega_{\mathrm{DE}}(z)$, exact integration reproduces $\frac{\partial\ln f}{\partial w_0} = 3\ln(1+z)$ and $\frac{\partial\ln f}{\partial w_a} = 3\bigl[\ln(1+z) - \frac{z}{1+z}\bigr]$ (residual `0`). At $(\Omega_m, z) = (0.3027, 0.934)$: $\partial_{w_0}\ln D_M = -0.1938850239$, $\partial_{w_a}\ln D_M = -0.0334231455$, $\partial_{w_0}\ln E = 0.2389684569$, $\partial_{w_a}\ln E = 0.0640012490$, $\partial_{w_0}\ln D_V = -0.2089128349$, $\partial_{w_a}\ln D_V = -0.0436158467$, and $\partial_{w_0}\mu = -0.4210159800$, matching `80`-dps central finite differences to `6.2689e-51` relative error.

2. **Exact CMB Mirage theorem (`arXiv:2503.14743` Eq. `eq:mirage`).** Setting $\delta\theta_* = 0$ at fixed $\Omega_m$ defines the zero-shift slope $s_{\mathrm{mirage}}(\Omega_m) = -I_{w_0}/I_{w_a}$ computed in `80`-dps `mpmath`: at $\Omega_m = 0.28, 0.30, 0.3027, 0.315, 0.33$ we obtain $s_{\mathrm{mirage}} = -3.6113, -3.6536, \mathbf{-3.6592}, -3.6840, -3.7133$. At $\Omega_m = 0.3027$, $s_{\mathrm{mirage}}$ matches the published `Linder (2007)` / `arXiv:2503.14743` value `-3.66` to **`0.00081`**. Restricted to the 1-parameter line $w_a = -3.66(1+w_0)$, `DESI DR2 (cov) + CMBcomp + Union3` achieves $\Delta\chi^2 = -12.301$ ($w_0 = -0.7190, w_a = -1.0283$), recovering **`89.36%`** of full 2-parameter CPL $\Delta\chi^2 = -13.766$ (published Table 2 full-CMB ratios: `98.1%` `Pantheon+`, `93.1%` `Union3`, `98.6%` `DES-SN5YR`).

3. **Schur-complement SN calibration-step sensitivity (`arXiv:2408.07175`).** For a low-$z$ step $\delta\mu(z) = \Delta m\,\Theta(0.10 - z)$ in `Union3` (`2` bins shifted: $z = 0.05, 0.10$), exact Schur elimination gives $\partial w_0/\partial\Delta m = +3.1808\,\mathrm{mag}^{-1}$, $\partial w_a/\partial\Delta m = -9.4018\,\mathrm{mag}^{-1}$, $\partial h/\partial\Delta m = -0.2688\,\mathrm{mag}^{-1}$ (linear prediction at $+0.04\,\mathrm{mag}$: $\Delta w_0 = +0.1272, \Delta w_a = -0.3761$ vs. exact refit $+0.1316, -0.3963$). Direct exact refits verify that a `-0.04 mag` low-$z$ offset (the scale analyzed by Efstathiou `2408.07175`) slashes `DESI DR2 + CMBcomp + Union3` from **`-13.766` (`3.28σ`)** to **`-5.829` (`1.92σ`)**, while `+0.04 mag` boosts it to `-25.806` (`4.71σ`).

---

## Theorem 4 — Single-Field Stability, Phantom-Crossing No-Go, Caldwell–Linder Phase Plane, and Integrated NEC Violation

### Statement and Certified Results (`scripts/prove_theorem_4.py`, `data/theorem_4_nec_stability_phaseplane.json`)

1. **Vikman (`astro-ph/0407107`) no-go theorem & degenerate extension (SymPy residual `0`).** For any single scalar field $p(\varphi, X)$ with $\rho = 2Xp_X - p$ and $\rho + p = 2Xp_X$, the perturbation sound speed satisfies $c_s^2 = \frac{p_X}{p_X + 2Xp_{XX}} = \frac{(w+1)\rho}{2X\rho_X}$ identically (residual `0`). Expanding near a crossing candidate $p_X = c_m(X - X_0)^m$ ($X_0 > 0, c_m \ne 0$), $c_s^2 \simeq \frac{X - X_0}{2m X_0}$ for every $m \ge 1$: odd $m$ allows crossing $w = -1$ only at the cost of a sign change in $c_s^2$ (gradient instability), whereas even $m$ preserves the sign of $\rho + p$ and forbids crossing $w = -1$.

2. **Padé-$w$ breakpoint identity & coupled dark-sector identity (SymPy residual `0`).** For Shlivko's Padé-$w$ thawing parametrization (`arXiv:2512.20832` Eq. `e_pade`), $\epsilon(z) = \frac{3\epsilon_0}{3 + \eta_0(z^3+3z^2+3z)}$, exact differentiation gives $w_0 = \frac{2}{3}\epsilon_0 - 1$ and $w_0' \equiv \frac{dw}{d\ln a}\big|_{a=1} = \frac{2}{3}\epsilon_0\eta_0 = \eta_0(1+w_0)$. Hence the prior breakpoint $\eta_0 = 3$ in Eq. (`e_prioreta`) is **identically equal** to the Caldwell–Linder thawing upper envelope $w_0' = 3(1+w_0)$ (`astro-ph/0505494`). For coupled dark matter–dark energy ($\dot\rho_m + 3H\rho_m = -Q$, $\dot\rho_\phi + 3H(\rho_\phi+p_\phi) = +Q$), the inferred uncoupled dark energy $\rho_{\mathrm{DE,eff}} = \rho_m + \rho_\phi - \rho_{m,0}a^{-3}$ satisfies $(1+w_{\mathrm{eff}})\rho_{\mathrm{DE,eff}} = (\rho_\phi + p_\phi) + (\rho_m - \rho_{m,0}a^{-3})$ identically, so an *apparent* phantom value $w_{\mathrm{eff}} < -1$ with NEC-obeying $\rho_\phi + p_\phi \ge 0$ requires $\rho_m(a) < \rho_{m,0}a^{-3}$ (effective DM density growing relative to $a^{-3}$ toward $a=1$).

3. **Canonical Klein–Gordon ODE verifications (`step_halving <= 3.412e-13`).** Direct RK4 integrations from $N = -6$ to $0$ tuned to $\Omega_{\mathrm{DE},0} = 0.70$ verify that all three thawing potentials lie strictly inside $1 \le \frac{w'}{1+w} \le 3$ for all $z \le 2$: quadratic ($w_0 = -0.8855$, range `[1.1510, 2.7321]`, $\Delta w_0 = 1.055\times 10^{-13}$), PNGB axion $f = 1.5$ ($w_0 = -0.9773$, range `[1.5332, 2.8135]`, $\Delta w_0 = 2.576\times 10^{-14}$), and exponential $\lambda = 0.7$ ($w_0 = -0.9243$, range `[1.0530, 2.7309]`, $\Delta w_0 = 7.905\times 10^{-14}$). The freezing Ratra–Peebles model ($V \propto \phi^{-2}$) gives $w_0 = -0.6116$, $w_0'/(1+w_0) = -1.2532 < 0$ ($\Delta w_0 = 3.412\times 10^{-13}$).

4. **Exact minimum integrated NEC violation (`85`-dps Arb vs. `80`-dps quadrature $\le 7.327 \times 10^{-86}$).** From $\int_{a_{\mathrm{lo}}}^{a_\times} (\rho+p)\,\frac{da}{a} = -\frac{1}{3}[\rho(a_\times)-\rho(a_{\mathrm{lo}})]$, any single uncoupled fluid matching the unimodal CPL peak over $[z_\times, 3]$ ($a_{\mathrm{lo}} = 0.25$) must sustain integrated NEC violation $I_{\mathrm{NEC}}/\rho_{\mathrm{DE},0} = -0.22929215$ (`DR2` Table 4 `Union3`), $-0.19452994$ (`DESY5`), and $-0.15148771$ (`DES Y6` all data).

---

## Theorem 5 — Integrated TCC Bounds Across Early and Today Initial Times

### Statement and Certified Results (`scripts/prove_theorem_5.py`, `data/theorem_5_tcc_bounds.json`)

1. **Exact closed-form $f_{\mathrm{DE}}(a)$ for all 5 parametrizations (SymPy residual `0`).** `CPL`, `BA`, `EXP`, `LOG`, and `JBP` all satisfy $\frac{d\ln f_{\mathrm{DE}}}{da} + \frac{3(1+w(a))}{a} = 0$ and $\ln f_{\mathrm{DE}}(1) = 0$ identically (for `BA`, the correct sign is $+\frac{3}{2}w_a\ln\frac{a^2+(1-a)^2}{a^2}$, with exact extrema at $a_\pm = 1 \pm 1/\sqrt{2}$, $g(a_\pm) = (1\mp\sqrt{2})/2$).

2. **Integrated finite-time TCC bounds (`80`-dps `mpmath`, $\Omega_m = 0.311$, $\Omega_{\mathrm{DE}} = 0.689$, $H_0 = 67.4\,\mathrm{km/s/Mpc} = 1.438\times 10^{-42}\,\mathrm{GeV}$).** On the late-time branch $a \ge 1$ (neglecting $\Omega_r$, as in `arXiv:2504.07791` Sec. 2.4), requiring $\max_{a \ge 1}\ln(a E(a)) < N_{\mathrm{TCC}} = \ln(a_{\mathrm{init}} M_{\mathrm{Pl}}/H_0)$ for CPL with $w_a < 0$ yields the analytic asymptote at $w_0 = -1$,
$$|w_a| > \frac{2}{3}\sqrt{\Omega_{\mathrm{DE}}}\,e^{-1 - N_{\mathrm{TCC}}}.$$
Because the TCC counts e-folds from the epoch $a_{\mathrm{init}}$ when the gravitational EFT becomes valid rather than from today ($a_0 = 1$), setting $a_{\mathrm{init}} = 1$ yields **only a weak necessary condition** (`1.202219562e-61` for reduced $M_{\mathrm{Pl,red}} = 2.435\times 10^{18}\,\mathrm{GeV}$; `2.397743173e-62` for unreduced $m_{\mathrm{Pl}} = 1.2209\times 10^{19}\,\mathrm{GeV}$). Adopting the early initial times of `arXiv:2504.07791` Eq. (14) (`\label{tcconah}`, onset of radiation domination $a_r = 4.4\times 10^{-11}$, $N \approx 116.4$) and Eq. (16) (`\label{eq:bound}`, reheating $a_i = T_0/T_{\mathrm{rh}} \approx 10^{-29}$, $N \approx 73$) — which use the unreduced Planck mass $m_{\mathrm{Pl}} = 1.2209\times 10^{19}\,\mathrm{GeV}$ (reduced $M_{\mathrm{Pl,red}}$ shifts $N$ by $-\frac{1}{2}\ln(8\pi) = -1.6122$ and raises $|w_a|_{\min}$ by $\sqrt{8\pi} \approx 5.013$) — moves the $w_0 = -1$ lower bound up by $9$–$28$ orders of magnitude:

| Threshold / convention | Role | $N_{\mathrm{TCC}}$ | $\|w_a\|_{\min}$ ($w_0 = -1$) | $\log_{10}\|w_a\|_{\min}$ | $\|w_a\|_{\min}$ (`DES Y6`, $w_0 = -0.82$) |
|---|---|---:|---:|---:|---:|
| Reheating $a_i = 10^{-29}$, reduced $M_{\mathrm{Pl,red}}$ | Early initial time | `71.90683138` | `1.202219562e-32` | `-31.92001621` | `2.306919116e-44` |
| `arXiv:2504.07791` Eq. (16) literal | Early initial time | `73.0` | `4.029272976e-33` | `-32.39477331` | `5.160362098e-45` |
| Reheating $a_i = 10^{-29}$, unreduced $m_{\mathrm{Pl}}$ | Early initial time | `73.51905801` | `2.397743169e-33` | `-32.62019734` | `2.534429047e-45` |
| Rad. dom. $a_r = 4.4\times 10^{-11}$, reduced $M_{\mathrm{Pl,red}}$ | Early initial time | `114.83496759` | `2.732317187e-51` | `-50.56346889` | `6.668929074e-70` |
| `arXiv:2504.07791` Eq. (14) literal | Early initial time | `116.4` | `5.712762595e-52` | `-51.24315382` | `7.815933248e-71` |
| Rad. dom. $a_r = 4.4\times 10^{-11}$, unreduced $m_{\mathrm{Pl}}$ | Early initial time | `116.44719422` | `5.449416292e-52` | `-51.26365001` | `7.326623391e-71` |
| Today $a_0 = 1$, reduced $M_{\mathrm{Pl,red}}$ | **Weak necessary only** | `138.68179908` | `1.202219562e-61` | `-60.92001621` | `4.335158399e-84` |
| Today $a_0 = 1$, unreduced $m_{\mathrm{Pl}}$ | **Weak necessary only** | `140.29402571` | `2.397743169e-62` | `-61.62019734` | `4.762694667e-85` |

   (Using $\Omega_m = 0.30, \Omega_{\mathrm{DE}} = 0.70$ as in `arXiv:2504.07791` Sec. 3.1 rescales the $w_0 = -1$ bounds by $\sqrt{0.70/0.689} = 1.0080$, i.e., $< 1\%$.) All four observational fits (`DES Y6`, `DR2+Union3`, `DR2+DESY5`, `DR2+Pantheon+`) end acceleration within $a_{\mathrm{end}} \in [1.3061, 1.8140]$ (`0.267`–`0.596` future e-folds, $\max \ln(aE) \in [0.0149, 0.1320]$), leaving margins $> 72.8$ e-folds below Eq. (16) (`73`), $> 116.2$ e-folds below Eq. (14) (`116.4`), and $> 138.5$ e-folds below the weak $a_0 = 1$ ceiling (`138.6818`).

3. **Alignment with `arXiv:2504.07791` (revision-1 withdrawal).** The five revision-0 counterexamples to `arXiv:2504.07791` Table 1 are **withdrawn** in revision 1: direct inspection of `main.tex` confirms that Sec. 3 item 1 explicitly allows the phantom crossing at $a > 1$ or $a < 1$ (so the three future-crossing test points, crossing from $w < -1$ to $w > -1$ at $a_\times = 1.40$, $1.2231$, and $1.0916$, lie inside the paper's stated scope), Secs. 2.4 and 3 explicitly set aside constant $w$ (restricting to $w_a \neq 0$), and footnote 4, Sec. 3.1, and Appendix A already state the very-late-deceleration caveat.

---

## Theorem 6 — Primary-Source Direct LaTeX Audit Catalog

Direct inspection of `20` arXiv LaTeX source bundles plus `2` PDFs (`astro-ph/0609591` and PDG 2025 Dark Energy Review) yields **`9` active verified catches** (`C1`–`C4`, `C6`–`C10`; revision-0 entry `C5` withdrawn in revision 1) (`scripts/audit_literature.py`, `data/theorem_6_literature_audit.json`):

| ID | Source | Location | Type | Verified finding |
|---|---|---|---|---|
| `C1` | `2605.27221` | `supplement.tex` l. 28 vs. main l. 157 | Inequality reversal | Table S1 prints `w_0 < -1.3 (95% CL)` for DES Y6 `3x2pt`, reversing main text `w_0 > -1.26 (95% CL)` (flat prior `[-3, -0.33]` hits upper edge). |
| `C2` | `2503.14738` | Table 3 vs. `ALL_GCcomb_{mean,cov}.txt` | Covariance discrepancy + rounding + typo | Table 3 claims systematics included, yet official cov yields `LRG3+ELG1` $\sigma(D_V/r_d)=0.101006$ vs. $0.091$ (`+10.996%`), $r_{M,H}=-0.347233$ vs. $-0.416$ (`+0.0688`), shifting `DR2+CMBcomp+Union3` $\Delta\chi^2$ from `-14.017` to `-13.766`. `Lya` $D_M/r_d$ prints `38.988` vs. `38.988974`. Typo: `maginalizing`. |
| `C3` | `2511.07517` | Eq. (`eq:wilk`) | Formula error | Writes `CDF_{\Delta\chi^2}(\log p | d.o.f.)` instead of `CDF_{\chi^2}(\Delta\chi^2_{ML} | d.o.f.)`. |
| `C4` | `2511.07517` | Tables 8–9 | Nested-$\chi^2$ reporting, truncation, typos | Table 8 lists `Flat-wCDM` $\chi^2 = 2244.5 > 2244.0$ (`Flat-ΛCDM`) vs. Table 9 ML `0.0`; `Open ΛCDM` $\Delta\chi^2=-5.6$ gives $\sqrt{5.6}=2.3664$ truncated to `2.3`; typos `± +0.0037` and `Wilk's`. |
| `C5` | `2504.07791` | Secs. 2.4, 3, 3.1, fn. 4, Eqs. (14), (16), App. A | **Withdrawn (rev. 1)** | Revision-0 counterexamples withdrawn: Sec. 3 allows crossings at $a > 1$ or $a < 1$ ($a_\times \approx 1.40, 1.22, 1.09$), Secs. 2.4/3 set aside constant $w$, and fn. 4, Sec. 3.1, and App. A state the very-late-deceleration caveat; `1.2022e-61` relabeled weak necessary only. |
| `C6` | `2503.14743` | Tables 2–3 & Eq. (`eq:mirage`) | Independent verification | All 6 Table 3 evidence rows satisfy $\ln B = \Delta\langle\ln\mathcal{L}\rangle - \Delta\langle\ln(\mathcal{P}/\pi)\rangle$ ($\le 0.01$); `s_mirage(0.3027) = -3.6592` matches `-3.66` to `0.00081`. |
| `C7` | `2512.20832` | Eqs. (`e_pade`, `e_prioreta`) & Table 1 | Structural proof + Occam gap | $\eta_0 = 3$ equals Caldwell–Linder $w_0' = 3(1+w_0)$ identically; `3.72`-nat Occam gap reconciles `Δln Z = 5.0` vs. `4.88` on `DESY5`. |
| `C8` | `2404.03002` | Table 0 vs. `dr1_{mean,cov}` | Clean baseline check | All 7 DESI DR1 tracers (12 observables, 5 correlations) match official files to every printed digit. |
| `C9` | `2503.14738` | Table 5 (`tab:dchisq`) | Exact Wilks check | All 12 rows match exact `80`-dps $\chi^2_2$ conversion within `0.0408` $\sigma$. |
| `C10` | `astro-ph/0407107` | Eq. (`eq:Csound on W`) | Symbolic proof + extension | SymPy residual `0`; degenerate $p_X \sim c_m(X-X_0)^m$ extension proves odd-$m$ sign flip vs. even-$m$ no-crossing. |

---

## Honest Limits

This work is strictly a **partial result** on `PC-108`. While our exact re-analysis confirms that the `DESI DR2 + CMBcomp + SN` likelihood consistently favors the CPL quadrant ($w_0 > -1, w_a < 0$) at $2.28\sigma$–$3.82\sigma$ (compressed CMB; $2.8\sigma$–$4.2\sigma$ full CMB) and strongly penalizes the uncoupled non-phantom region ($+5.91$ to $+11.70$ in $\Delta\chi^2$), Theorem 2 (`8/8` spurious phantom crossings from thawing Padé-$w$ projection and `3.72`-nat Occam-penalty gaps), Theorem 3 (`-0.04 mag` low-$z$ SN offset reducing `Union3` from `3.28σ` to `1.92σ`, and `89.36%` recovery by the 1-parameter CMB Mirage line), and Theorem 4 (Vikman instability vs. coupled DM–DE apparent $w_{\mathrm{eff}} < -1$) prove why **current data do not yet establish physical NEC-violating or definitively time-varying dark energy**. Settling `PC-108` unconditionally requires Stage-IV geometric and growth probes (Euclid, Rubin, Roman, full DESI DR2/DR3+ full-shape/clustering) with sub-0.01 mag cross-survey SN calibration and direct non-parametric $H(z)$ reconstruction.
