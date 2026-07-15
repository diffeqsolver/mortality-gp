"""
Exploratory figures for the USA STMF weekly mortality data.

Produces (in figures/):
  eda_log_rates.png        -- weekly log death rate, small multiples by age, m/f
  eda_seasonal_profile.png -- average week-of-year seasonal shape by age group
                              (COVID years excluded), as % deviation from the
                              year's mean
  eda_heatmap_85p.png      -- year x week heatmap of % deviation for ages 85+,
                              which shows both regular winters and COVID waves
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from stmf_prep import analysis_frame

DATA = Path(__file__).resolve().parent.parent / "data" / "usa_stmf_long.csv"
FIGS = Path(__file__).resolve().parent.parent / "figures"

AGE_ORDER = ["0-14", "15-64", "65-74", "75-84", "85+"]
COVID_YEARS = {2020, 2021, 2022}


def pct_dev_from_year_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Rate as % deviation from that (sex, age, year)'s mean rate."""
    df = df.copy()
    year_mean = df.groupby(["sex", "age_group", "year"])["rate"].transform("mean")
    df["pct_dev"] = 100 * (df["rate"] / year_mean - 1)
    return df


def fig_log_rates(ana: pd.DataFrame):
    fig, axes = ps.new_fig(figsize=(11, 10), nrows=5, sharex=True)
    for ax, ag in zip(axes, AGE_ORDER):
        for sex in ("m", "f"):
            s = ana[(ana.age_group == ag) & (ana.sex == sex)]
            ax.plot(pd.to_datetime(s["date"]), s["log_rate"],
                    color=ps.SEX_COLORS[sex], linewidth=1.1,
                    label=ps.SEX_LABELS[sex])
        ps.style_ax(ax, f"Ages {ag}")
        ax.margins(x=0.01)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=10,
               labelcolor=ps.INK_SECONDARY, ncols=2, bbox_to_anchor=(0.99, 0.995))
    axes[-1].set_xlabel("")
    fig.suptitle("USA weekly log death rate (annualized), STMF 2015-2023",
                 color=ps.INK_PRIMARY, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    ps.save(fig, FIGS / "eda_log_rates.png")


def fig_seasonal_profile(ana: pd.DataFrame):
    pre = pct_dev_from_year_mean(ana[~ana.year.isin(COVID_YEARS)])
    pre = pre[pre.week <= 52]
    prof = (pre.groupby(["age_group", "week"])["pct_dev"].mean()
            .reset_index())
    fig, ax = ps.new_fig(figsize=(10, 5))
    for ag in AGE_ORDER:
        s = prof[prof.age_group == ag]
        ax.plot(s["week"], s["pct_dev"], color=ps.AGE_COLORS[ag],
                linewidth=1.8, label=ag)
    ax.axhline(0, color=ps.INK_MUTED, linewidth=1, linestyle="--")
    ps.style_ax(ax, "Average intra-year mortality profile by age group "
                    "(2015-2019 & 2023, COVID years excluded)")
    ax.set_xlabel("Week of year", color=ps.INK_SECONDARY)
    ax.set_ylabel("% deviation from the year's mean rate",
                  color=ps.INK_SECONDARY)
    ax.legend(loc="upper center", frameon=False, ncols=5, fontsize=9,
              labelcolor=ps.INK_SECONDARY, title="Age group",
              title_fontproperties={"size": 9})
    ax.get_legend().get_title().set_color(ps.INK_SECONDARY)
    ps.save(fig, FIGS / "eda_seasonal_profile.png")


def fig_heatmap_85p(ana: pd.DataFrame):
    dev = pct_dev_from_year_mean(ana)
    s = dev[(dev.age_group == "85+") & (dev.sex == "f")]
    grid = s.pivot_table(index="year", columns="week", values="pct_dev")
    fig, ax = ps.new_fig(figsize=(11, 4.2))
    vmax = np.nanmax(np.abs(grid.values))
    im = ax.pcolormesh(grid.columns, grid.index, grid.values,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_facecolor(ps.SURFACE)
    ax.invert_yaxis()
    ax.set_title("Ages 85+ (female): weekly rate as % deviation from the "
                 "year's mean", color=ps.INK_PRIMARY, fontsize=11, loc="left")
    ax.set_xlabel("Week of year", color=ps.INK_SECONDARY)
    ax.tick_params(colors=ps.INK_SECONDARY, labelsize=9)
    ax.set_yticks(grid.index)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.ax.tick_params(colors=ps.INK_SECONDARY, labelsize=8)
    cbar.set_label("% deviation", color=ps.INK_SECONDARY, fontsize=9)
    ps.save(fig, FIGS / "eda_heatmap_85p.png")


def main():
    FIGS.mkdir(exist_ok=True)
    long = pd.read_csv(DATA)
    ana = analysis_frame(long)
    fig_log_rates(ana)
    fig_seasonal_profile(ana)
    fig_heatmap_85p(ana)


if __name__ == "__main__":
    main()
