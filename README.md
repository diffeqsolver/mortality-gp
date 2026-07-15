# mortality-gp — GP Modeling of Short-Term Mortality Data

Solution to **Research Project 6: Advanced GP Modeling of Short-Term Mortality
Data** from *An Invitation to Undergraduate Research in Risk Management*
(Springer), which asks for Gaussian-process regression models of weekly
mortality from the [Short-Term Mortality Fluctuations (STMF)
database](https://www.mortality.org/Data/STMF) — including data reshaping,
research-question formulation, kernel design for non-stationary (COVID-era)
data, and comparison against the chapter's annualized GP models (Sect. 3).

## Data

- **Source**: HMD STMF pooled output file (`data/stmf_wide.csv`), vintage
  2025-07-28. mortality.org now requires a (free) account for downloads, so
  the file was recovered from the Internet Archive's capture of the official
  URL; registering at mortality.org and re-downloading `stmf.csv` yields the
  same file, newer.
- **Metadata**: `data/STMFmetadata.pdf` (variable definitions reviewed; USA
  notes on p. 79). Points that shape the analysis:
  - USA coverage 2015w02–2025w25; **2015–2023 are final**, 2024–25
    preliminary → analysis window ends 2023.
  - Sex-specific counts before 2018w02 are **model-split** from both-sex
    totals (`SplitSex=1`) — a caveat on pre-2018 male/female contrasts.
  - 2015 and 2020 are 53-week years; rates `R<age>` are annualized weekly
    central death rates, directly comparable to annual m_x.
- **Reshape** (`src/stmf_prep.py`): the official file is *wide* — death
  counts `D0_14 … DTotal` and rates `R0_14 … RTotal` spread across columns.
  It is melted to *long* format (one row per year × week × sex × age group)
  with a decimal-year time index `t` and `log_rate` response.
- **Age treated categorically** (one GP per sex × age-group series): STMF
  has five coarse, unevenly spaced groups whose log-rates differ by whole
  units; a single numeric age input through one shared stationary kernel
  would impose a common smoothness on a dimension observed at five points.

## Research questions

1. **Seasonality**: how large is intra-year mortality seasonality in the US,
   and how does its amplitude vary with age?
2. **Sex differences**: do men and women share the same seasonal amplitude
   and long-term trend?
3. **COVID non-stationarity**: how does a stationary seasonal GP trained on
   2015–2019 fail in 2020, and what kernel structure restores a clean
   decomposition?
4. **Weekly vs annual**: what do weekly GPs see that Sect. 3-style
   annualized GPs cannot, and do their long-term trend hyperparameters agree?

## Models (`src/gp_models.py`, GPyTorch exact GPs)

All on y = log annualized weekly death rate, x = decimal year, linear prior
mean, Gaussian likelihood:

| Name | Kernel | Idea |
|---|---|---|
| `annual` | Matérn-5/2 on annual data | Sect. 3-style baseline (9 points) |
| `trend` | Matérn-5/2 | smooth trend only |
| `seasonal` | Matérn-5/2 + Periodic (period ≡ 1 yr) | stationary seasonality |
| `quasi` | Matérn-5/2 (lengthscale ≥ 1 yr) + Periodic×Matérn + Matérn-1/2 (lengthscale ≤ 0.25 yr) | slow trend + drifting seasonality + fast COVID shocks |

The `quasi` model's constraints are the point: without them the smooth trend
kernel shrinks its lengthscale to chase COVID waves (non-stationarity leaking
into the wrong component). Forcing the trend to stay slow and giving the
model an explicit short-lengthscale shock channel restores an interpretable
decomposition.

## Reproduce

```bash
pip install -r requirements.txt
python src/stmf_prep.py        # wide -> long (data/usa_stmf_long.csv)
python src/eda_plots.py        # figures/eda_*.png
python src/run_experiments.py  # ~20 min CPU: fits all models & splits
python src/result_plots.py     # figures/gp_*.png
```

## Results

_Numbers below are from `results/model_metrics.csv` and
`results/hyperparams.csv` (regenerate via the commands above)._

**Q1 — Seasonality rises steeply with age.** The quasi-periodic GP's fitted
seasonal SD grows from ≈0.06 log units at ages 15–64 to ≈0.10 at 85+ —
roughly a ±10% swing in the death rate for the oldest group (peak winter
weeks run 15–20% above trend, matching the EDA profile). The 0–14 series is
dominated by observation noise (fitted noise SD ≈0.05 vs ≈0.006 for adults)
and its "seasonal" component degenerates into a slow drift — with weekly
death counts this small, the GP correctly reports that there is little
seasonal signal to find.

**Q2 — COVID breaks a stationary GP exactly as expected.** A
trend+periodic GP trained on 2015–2019 and extrapolated into 2020 collapses:
empirical 95%-interval coverage falls to **19–26%** for ages 65–84 (nominal
95%), with test RMSE ≈0.2 log units (~20%+ average rate error). More subtly,
when the same stationary kernel is fit to the *full* 2015–2023 window, it
"explains" COVID by shrinking its trend lengthscale to ≈0.1 yr — the smooth
trend degenerates into a wiggly interpolator. Constraining the trend to stay
slow (lengthscale ≥ 1 yr) and adding a short-lengthscale Matérn-1/2 shock
channel restores the decomposition: fitted trend lengthscales come back to
3.7–6.5 yr and the COVID waves land in the shock component (lengthscale
0.07–0.2 yr ≈ 4–10 weeks).

**Q3 — Sexes differ in level, barely in seasonality.** Male log-rates sit
uniformly above female, but fitted seasonal amplitudes are nearly identical
(males marginally higher at 75+). Both sexes show improving (negative) mean
trends at 65+ of roughly 1.5–2.5%/yr over this window — dominated by the
post-COVID normalization.

**Q4 — Weekly and annual GPs agree on the long run; the annual model is
blind below it.** The Sect. 3-style annual GP fits trend lengthscales of
3.7–5.7 yr on adult series, matching the weekly quasi-GP's 3.7–6.5 yr — the
two granularities see the same long-term structure. But the annual model's
noise term (0.02–0.04) must absorb *everything* sub-annual: seasonality,
flu winters, and the timing of COVID waves are invisible at annual
granularity (`figures/gp_annual_vs_weekly.png`).

**Model comparison (85+ female, full window 2015–2023):**

| Model | log ML | BIC | in-RMSE | 2023 hold-out RMSE | 2023 coverage |
|---|---|---|---|---|---|
| annual | 11.2 | -11.4 | 0.030 | — | — |
| trend | 1065.8 | -2100.9 | 0.010 | — | — |
| seasonal | 1081.0 | -2119.0 | 0.010 | 0.141* | 0.76* |
| quasi | 1066.1 | -2070.7 | 0.002 | 0.083* | 0.89* |

\* mean over all ten series, trained through 2022.

BIC prefers the unconstrained `seasonal` model — its trend kernel is free to
chase the COVID waves, which buys in-sample likelihood. But on the 2023
hold-out the `quasi` model is much better calibrated (mean coverage 0.89 vs
0.76, RMSE 0.083 vs 0.141, and a far better NLPD of −0.75 vs −0.06): the
interpretability constraints also turn out to be the better forecasting
prior. This is the step 4–6 refinement cycle of the project brief in
miniature — likelihood alone rewards the wrong model.

## Figures

| | |
|---|---|
| `figures/eda_log_rates.png` | weekly log rates, all series |
| `figures/eda_seasonal_profile.png` | intra-year profile by age |
| `figures/eda_heatmap_85p.png` | year × week heatmap, 85+ |
| `figures/gp_decomposition_85p_f.png` | quasi-GP fit + components |
| `figures/gp_covid_break.png` | 2020 extrapolation failure |
| `figures/gp_post2023.png` | 2023 hold-out, calibrated |
| `figures/gp_annual_vs_weekly.png` | annual GP vs weekly data |
| `figures/gp_seasonal_amplitude.png` | seasonal amplitude by age & sex |
| `figures/gp_residuals.png` | residuals vs week / year / age |

Stack: Python · GPyTorch · PyTorch · pandas · matplotlib
