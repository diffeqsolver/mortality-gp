"""
Preprocess the HMD Short-Term Mortality Fluctuations (STMF) pooled output file.

Input:  data/stmf_wide.csv -- the official pooled STMF output (wide format).
        One row per (country, year, week, sex) with death counts D<age> and
        annualized weekly death rates R<age> spread across columns.
Output: data/usa_stmf_long.csv -- long/tidy format, one row per
        (year, week, sex, age_group) with columns: date, t (decimal year),
        deaths, rate, log_rate, plus the STMF quality flags.

Metadata notes that matter here (STMFmetadata.pdf, USA section, 23.07.2025):
  - Coverage 2015w02 - 2025w25. Weeks are Sunday-Saturday; 2015 and 2020 are
    53-week years.
  - Sex-specific counts before 2018w02 are model-split from both-sex data
    (SplitSex=1); from 2018w02 male/female are native.
  - 2015-2023 data are final; 2024-2025 are preliminary (and the last weeks
    are scaled up for registration delay when Forecast=1).
  - Rates R<age> are annualized weekly death rates (52 x weekly deaths /
    year-end population exposure), so they are directly comparable to
    ordinary annual central death rates m_x.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WIDE_CSV = DATA_DIR / "stmf_wide.csv"
LONG_CSV = DATA_DIR / "usa_stmf_long.csv"

AGE_GROUPS = ["0_14", "15_64", "65_74", "75_84", "85p"]
AGE_LABELS = {"0_14": "0-14", "15_64": "15-64", "65_74": "65-74",
              "75_84": "75-84", "85p": "85+"}
# Rough midpoints if age is treated numerically (85+ gets an actuarial
# "center of mass" near 90 rather than an open-ended value).
AGE_MIDPOINTS = {"0-14": 7.0, "15-64": 40.0, "65-74": 70.0,
                 "75-84": 80.0, "85+": 90.0}

COUNTRY = "USA"
LAST_FINAL_YEAR = 2023  # per metadata: 2024-2025 preliminary


def load_wide(path: Path = WIDE_CSV) -> pd.DataFrame:
    # First line of the official file is a "#HMD STMF pooled file..." banner.
    df = pd.read_csv(path, skiprows=2)
    return df


def weeks_in_year(year: int) -> int:
    # USA series: 2015 and 2020 are 53-week years (metadata 3.4).
    return 53 if year in (2015, 2020) else 52


def wide_to_long(wide: pd.DataFrame, country: str = COUNTRY) -> pd.DataFrame:
    """Melt the D<age>/R<age> columns into rows keyed by age group."""
    sub = wide[wide["CountryCode"] == country].copy()

    pieces = []
    for ag in AGE_GROUPS:
        piece = sub[["Year", "Week", "Sex", f"D{ag}", f"R{ag}",
                     "Split", "SplitSex", "Forecast"]].rename(
            columns={f"D{ag}": "deaths", f"R{ag}": "rate"})
        piece["age_group"] = AGE_LABELS[ag]
        pieces.append(piece)
    long = pd.concat(pieces, ignore_index=True)

    long = long.rename(columns={"Year": "year", "Week": "week", "Sex": "sex"})
    long["age_mid"] = long["age_group"].map(AGE_MIDPOINTS)
    # Decimal-year time index: week w covers [ (w-1)/W, w/W ) of the year.
    W = long["year"].map(weeks_in_year)
    long["t"] = long["year"] + (long["week"] - 0.5) / W
    # Approximate calendar date of the week's midpoint (Wednesday-ish).
    long["date"] = pd.to_datetime(long["year"].astype(str), format="%Y") \
        + pd.to_timedelta((long["week"] - 1) * 7 + 3, unit="D")
    long["log_rate"] = np.log(long["rate"])

    long = long.sort_values(["sex", "age_group", "year", "week"])
    cols = ["date", "year", "week", "t", "sex", "age_group", "age_mid",
            "deaths", "rate", "log_rate", "Split", "SplitSex", "Forecast"]
    return long[cols].reset_index(drop=True)


def analysis_frame(long: pd.DataFrame,
                   sexes=("m", "f"),
                   last_year: int = LAST_FINAL_YEAR) -> pd.DataFrame:
    """Final-data analysis window: drop preliminary years and forecast rows."""
    out = long[(long["sex"].isin(sexes))
               & (long["year"] <= last_year)
               & (long["Forecast"] == 0)].copy()
    return out.reset_index(drop=True)


def main():
    wide = load_wide()
    long = wide_to_long(wide)
    long.to_csv(LONG_CSV, index=False)

    print(f"Wide rows (USA): {(wide['CountryCode'] == COUNTRY).sum()}")
    print(f"Long rows:       {len(long)}  -> {LONG_CSV.name}")
    print(f"Coverage: {long['year'].min()}w{long[long['year'] == long['year'].min()]['week'].min()}"
          f" - {long['year'].max()}w{long[long['year'] == long['year'].max()]['week'].max()}")

    qa = long.groupby("year").agg(
        weeks=("week", "nunique"),
        split_sex=("SplitSex", "max"),
        forecast=("Forecast", "max"))
    print("\nPer-year QA (weeks present, SplitSex flag, Forecast flag):")
    print(qa.to_string())

    ana = analysis_frame(long)
    n_series = ana.groupby(["sex", "age_group"]).size()
    print(f"\nAnalysis window (m/f, <= {LAST_FINAL_YEAR}, no forecast rows): "
          f"{len(ana)} rows")
    print(n_series.to_string())
    print("\nAny non-positive rates (would break log):",
          int((ana['rate'] <= 0).sum()))


if __name__ == "__main__":
    main()
