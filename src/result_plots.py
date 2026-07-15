"""
Figures from the fitted GP results (run after run_experiments.py).

  gp_decomposition_85p_f.png -- quasi-periodic GP fit + additive components
  gp_covid_break.png         -- train<=2019, extrapolate 2020: the COVID break
  gp_post2023.png            -- train<=2022, predict 2023: calibrated again
  gp_annual_vs_weekly.png    -- Sect.3-style annual GP vs the weekly data
  gp_seasonal_amplitude.png  -- fitted seasonal amplitude by age group & sex
  gp_residuals.png           -- residual diagnostics vs week / year / age
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from stmf_prep import analysis_frame

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGS = ROOT / "results", ROOT / "figures"
AGE_ORDER = ["0-14", "15-64", "65-74", "75-84", "85+"]

BAND = dict(color="#2a78d6", alpha=0.18, linewidth=0)


def load_series(ana, ag, sex):
    s = ana[(ana.age_group == ag) & (ana.sex == sex)]
    return s["t"].values, s["log_rate"].values


def fig_decomposition(ana):
    z = np.load(RESULTS / "showcase_85+_f.npz")
    t, y = load_series(ana, "85+", "f")
    fig, axes = ps.new_fig(figsize=(11, 9), nrows=3, sharex=True,
                           height_ratios=[2, 1, 1])

    ax = axes[0]
    ax.plot(t, y, ".", color=ps.INK_MUTED, markersize=3, label="Weekly data")
    ax.plot(z["t"], z["mu"], color="#2a78d6", linewidth=1.4,
            label="Quasi-periodic GP posterior mean")
    ax.fill_between(z["t"], z["mu"] - 1.96 * z["sd"],
                    z["mu"] + 1.96 * z["sd"], **BAND)
    trend = z["comp_mean"] + z["comp_trend"]
    ax.plot(z["t"], trend, color="#e34948", linewidth=1.4, linestyle="--",
            label="Mean + trend component")
    ps.style_ax(ax, "Ages 85+ (female): log weekly death rate and GP fit")
    ax.legend(loc="upper left", frameon=False, fontsize=9,
              labelcolor=ps.INK_SECONDARY)

    ax = axes[1]
    ax.plot(z["t"], z["comp_seasonal"], color="#4a3aa7", linewidth=1.2)
    ax.axhline(0, color=ps.GRIDLINE, linewidth=1)
    ps.style_ax(ax, "Seasonal component (periodic x Matern, period = 1 yr)")

    ax = axes[2]
    ax.plot(z["t"], z["comp_shock"], color="#eb6834", linewidth=1.2)
    ax.axhline(0, color=ps.GRIDLINE, linewidth=1)
    ps.style_ax(ax, "Shock component (Matern-1/2, short lengthscale)")
    ax.set_xlabel("Year", color=ps.INK_SECONDARY)
    ps.save(fig, FIGS / "gp_decomposition_85p_f.png")


def fig_covid_break(ana):
    fig, axes = ps.new_fig(figsize=(11, 8), nrows=2, sharex=True)
    for ax, (ag, sex) in zip(axes, [("85+", "f"), ("15-64", "m")]):
        z = np.load(RESULTS / f"covid_pred_{ag}_{sex}.npz")
        t, y = load_series(ana, ag, sex)
        m = z["t"] <= 2021.0
        ax.plot(t[t < 2021], y[t < 2021], ".", color=ps.INK_MUTED,
                markersize=3.5, label="Weekly data")
        ax.plot(z["t"][m], z["mu"][m], color="#2a78d6", linewidth=1.4,
                label="Seasonal GP (trained through 2019)")
        ax.fill_between(z["t"][m], (z["mu"] - 1.96 * z["sd"])[m],
                        (z["mu"] + 1.96 * z["sd"])[m], **BAND)
        ax.axvline(2020.0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
        sx = {"m": "male", "f": "female"}[sex]
        ps.style_ax(ax, f"Ages {ag} ({sx}): 2020 extrapolation vs reality")
        ax.set_xlim(2018.0, 2021.02)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9,
                   labelcolor=ps.INK_SECONDARY)
    axes[1].set_xlabel("Year", color=ps.INK_SECONDARY)
    ps.save(fig, FIGS / "gp_covid_break.png")


def fig_post2023(ana):
    z = np.load(RESULTS / "post_pred_85+_f.npz")
    t, y = load_series(ana, "85+", "f")
    fig, ax = ps.new_fig(figsize=(11, 4.5))
    m = z["t"] >= 2021.0
    ax.plot(t[t >= 2021], y[t >= 2021], ".", color=ps.INK_MUTED,
            markersize=3.5, label="Weekly data")
    ax.plot(z["t"][m], z["mu"][m], color="#2a78d6", linewidth=1.4,
            label="Quasi-periodic GP (trained through 2022)")
    ax.fill_between(z["t"][m], (z["mu"] - 1.96 * z["sd"])[m],
                    (z["mu"] + 1.96 * z["sd"])[m], **BAND)
    ax.axvline(2023.0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
    ps.style_ax(ax, "Ages 85+ (female): 2023 hold-out prediction")
    ax.set_xlabel("Year", color=ps.INK_SECONDARY)
    ax.legend(loc="upper right", frameon=False, fontsize=9,
              labelcolor=ps.INK_SECONDARY)
    ps.save(fig, FIGS / "gp_post2023.png")


def fig_annual_vs_weekly(ana):
    z = np.load(RESULTS / "annual_pred_85+_f.npz")
    t, y = load_series(ana, "85+", "f")
    fig, ax = ps.new_fig(figsize=(11, 4.5))
    ax.plot(t, y, ".", color=ps.INK_MUTED, markersize=3,
            label="Weekly data")
    ax.plot(z["ta"], z["ya"], "o", color="#e34948", markersize=6,
            label="Annual mean (Sect. 3 granularity)")
    ax.plot(z["t"], z["mu"], color="#e34948", linewidth=1.4)
    ax.fill_between(z["t"], z["mu"] - 1.96 * z["sd"],
                    z["mu"] + 1.96 * z["sd"], color="#e34948", alpha=0.15,
                    linewidth=0)
    ps.style_ax(ax, "Ages 85+ (female): annualized GP vs weekly reality")
    ax.set_xlabel("Year", color=ps.INK_SECONDARY)
    ax.legend(loc="upper right", frameon=False, fontsize=9,
              labelcolor=ps.INK_SECONDARY)
    ps.save(fig, FIGS / "gp_annual_vs_weekly.png")


def fig_seasonal_amplitude():
    hyp = pd.read_csv(RESULTS / "hyperparams.csv")
    q = hyp[hyp.model == "quasi"].copy()
    q[["age_group", "sex"]] = q["series"].str.rsplit("_", n=1, expand=True)
    # Convert the seasonal component's SD in log space to a peak-ish swing in
    # percent: a +/-1.5 SD seasonal wave moves rates by ~e^(1.5 sd) - 1.
    q["amp_pct"] = 100 * (np.exp(1.5 * q["seas_sd"]) - 1)

    fig, ax = ps.new_fig(figsize=(9, 4.5))
    xpos = np.arange(len(AGE_ORDER))
    w = 0.36
    for i, sex in enumerate(["m", "f"]):
        vals = [q[(q.age_group == ag) & (q.sex == sex)]["amp_pct"].iloc[0]
                for ag in AGE_ORDER]
        ax.bar(xpos + (i - 0.5) * w, vals, width=w - 0.04,
               color=ps.SEX_COLORS[sex], label=ps.SEX_LABELS[sex])
        for xp, v in zip(xpos + (i - 0.5) * w, vals):
            ax.text(xp, v + 0.15, f"{v:.1f}", ha="center", fontsize=8,
                    color=ps.INK_SECONDARY)
    ax.set_xticks(xpos, AGE_ORDER)
    ps.style_ax(ax, "Fitted seasonal amplitude by age group "
                    "(quasi-periodic GP, ~peak % swing in the death rate)")
    ax.set_ylabel("% swing", color=ps.INK_SECONDARY)
    ax.legend(loc="upper left", frameon=False, fontsize=9,
              labelcolor=ps.INK_SECONDARY)
    ps.save(fig, FIGS / "gp_seasonal_amplitude.png")


def fig_residuals():
    res = pd.read_csv(RESULTS / "residuals.csv")
    q = res[res.model == "quasi"]
    fig, axes = ps.new_fig(figsize=(12, 8), nrows=2, ncols=2)

    ax = axes[0, 0]
    for ag in AGE_ORDER:
        s = (q[q.age_group == ag].groupby("week")["resid"].mean())
        ax.plot(s.index, s.values, color=ps.AGE_COLORS[ag], linewidth=1.3,
                label=ag)
    ax.axhline(0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
    ps.style_ax(ax, "Mean residual vs week of year (x_wk)")
    ax.set_xlabel("Week", color=ps.INK_SECONDARY)
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncols=3,
              labelcolor=ps.INK_SECONDARY)

    ax = axes[0, 1]
    byyr = q.groupby(["age_group", "year"])["resid"].mean().reset_index()
    for ag in AGE_ORDER:
        s = byyr[byyr.age_group == ag]
        ax.plot(s["year"], s["resid"], color=ps.AGE_COLORS[ag],
                linewidth=1.3, marker="o", markersize=3)
    ax.axhline(0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
    ps.style_ax(ax, "Mean residual vs year (x_yr)")
    ax.set_xlabel("Year", color=ps.INK_SECONDARY)

    ax = axes[1, 0]
    data = [q[q.age_group == ag]["resid"].values for ag in AGE_ORDER]
    bp = ax.boxplot(data, tick_labels=AGE_ORDER, patch_artist=True,
                    showfliers=False, medianprops={"color": ps.INK_PRIMARY})
    for patch, ag in zip(bp["boxes"], AGE_ORDER):
        patch.set_facecolor(ps.AGE_COLORS[ag])
        patch.set_alpha(0.5)
        patch.set_edgecolor(ps.INK_MUTED)
    ax.axhline(0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
    ps.style_ax(ax, "Residual spread by age group (x_ag)")

    ax = axes[1, 1]
    s = q[q.series == "85+_f"]
    ax.plot(s["t"], s["resid"], ".", color="#2a78d6", markersize=3)
    ax.axhline(0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
    ps.style_ax(ax, "Residuals over time, ages 85+ (female)")
    ax.set_xlabel("Year", color=ps.INK_SECONDARY)

    fig.suptitle("Residual diagnostics, quasi-periodic GP (log-rate units)",
                 color=ps.INK_PRIMARY, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    ps.save(fig, FIGS / "gp_residuals.png")


def main():
    FIGS.mkdir(exist_ok=True)
    long = pd.read_csv(ROOT / "data" / "usa_stmf_long.csv")
    ana = analysis_frame(long)
    fig_decomposition(ana)
    fig_covid_break(ana)
    fig_post2023(ana)
    fig_annual_vs_weekly(ana)
    fig_seasonal_amplitude()
    fig_residuals()


if __name__ == "__main__":
    main()
