"""
Fit all GP models across series and save metrics/hyperparameters/predictions.

Series: sex in {m, f} x age group in {0-14, 15-64, 65-74, 75-84, 85+},
treated CATEGORICALLY (one GP per series). Rationale: STMF has only five
coarse, unevenly spaced age groups whose log-rates differ by whole units;
forcing a single numeric age input through one shared stationary kernel
would impose a common smoothness on a dimension observed at five points.

Experiments per series:
  full     -- fit annual/trend/seasonal/quasi on 2015-2023; in-sample fit,
              logML/BIC, hyperparameters, residuals (seasonal & quasi).
  covid    -- train on 2015-2019, predict all of 2020 (extrapolation into
              the COVID shock; expected to fail in an instructive way).
  post     -- train on 2015-2022, predict 2023 (post-shock hold-out).

Outputs in results/:
  model_metrics.csv, hyperparams.csv, residuals.csv,
  showcase_85+_f.npz (grid predictions + component decomposition),
  covid_pred_{85+_f,15-64_m}.npz, post_pred_85+_f.npz,
  annual_pred_85+_f.npz
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stmf_prep import analysis_frame
import gp_models as g

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

AGE_ORDER = ["0-14", "15-64", "65-74", "75-84", "85+"]
SEXES = ["m", "f"]
WEEKLY_MODELS = ["trend", "seasonal", "quasi"]
ITERS = 1000


def annual_series(s: pd.DataFrame):
    """Annualized baseline data: log of the year's mean weekly rate."""
    a = s.groupby("year")["rate"].mean()
    return a.index.values + 0.5, np.log(a.values)


def run():
    RESULTS.mkdir(exist_ok=True)
    long = pd.read_csv(ROOT / "data" / "usa_stmf_long.csv")
    ana = analysis_frame(long)

    metrics_rows, hyper_rows, resid_rows = [], [], []
    t_grid = np.arange(2015.0, 2024.0, 1 / 104)  # twice-weekly grid

    for sex in SEXES:
        for ag in AGE_ORDER:
            s = ana[(ana.sex == sex) & (ana.age_group == ag)]
            t, y = s["t"].values, s["log_rate"].values
            tag = f"{ag}_{sex}"
            t0 = time.time()

            # ---- annual baseline ------------------------------------------
            ta, ya = annual_series(s)
            m, lik, info = g.fit_gp(ta, ya, "annual", iters=ITERS)
            mu_in, sd_in = g.predict(m, lik, ta)
            metrics_rows.append({"series": tag, "model": "annual",
                                 "split": "full", **info,
                                 **{f"in_{k}": v for k, v in
                                    g.test_metrics(ya, mu_in, sd_in).items()}})
            hyper_rows.append({"series": tag, "model": "annual",
                               **g.extract_hyperparams(m, "annual")})
            if tag == "85+_f":
                mu_g, sd_g = g.predict(m, lik, t_grid)
                np.savez(RESULTS / "annual_pred_85+_f.npz",
                         t=t_grid, mu=mu_g, sd=sd_g, ta=ta, ya=ya)

            # ---- weekly models, full window -------------------------------
            for name in WEEKLY_MODELS:
                m, lik, info = g.fit_gp(t, y, name, iters=ITERS)
                mu_in, sd_in = g.predict(m, lik, t)
                mets = g.test_metrics(y, mu_in, sd_in)
                metrics_rows.append({"series": tag, "model": name,
                                     "split": "full", **info,
                                     **{f"in_{k}": v for k, v in mets.items()}})
                hyper_rows.append({"series": tag, "model": name,
                                   **g.extract_hyperparams(m, name)})
                if name in ("seasonal", "quasi"):
                    resid = y - mu_in
                    resid_rows.extend(
                        {"series": tag, "sex": sex, "age_group": ag,
                         "model": name, "t": tt, "year": yr, "week": wk,
                         "resid": rr}
                        for tt, yr, wk, rr in zip(t, s["year"], s["week"],
                                                  resid))
                if tag == "85+_f" and name == "quasi":
                    mu_g, sd_g = g.predict(m, lik, t_grid)
                    comps = g.component_means(m, t_grid)
                    np.savez(RESULTS / "showcase_85+_f.npz",
                             t=t_grid, mu=mu_g, sd=sd_g,
                             **{f"comp_{k}": v for k, v in comps.items()})

            # ---- covid split: train <=2019, test 2020 ----------------------
            tr, te = s[s.year <= 2019], s[s.year == 2020]
            for name in ("trend", "seasonal"):
                m, lik, info = g.fit_gp(tr["t"].values, tr["log_rate"].values,
                                        name, iters=ITERS)
                mu, sd = g.predict(m, lik, te["t"].values)
                metrics_rows.append({"series": tag, "model": name,
                                     "split": "covid2020", **info,
                                     **{f"test_{k}": v for k, v in
                                        g.test_metrics(te["log_rate"].values,
                                                       mu, sd).items()}})
                if tag in ("85+_f", "15-64_m") and name == "seasonal":
                    mu_g, sd_g = g.predict(m, lik, t_grid)
                    np.savez(RESULTS / f"covid_pred_{tag}.npz",
                             t=t_grid, mu=mu_g, sd=sd_g)

            # ---- post split: train <=2022, test 2023 -----------------------
            tr, te = s[s.year <= 2022], s[s.year == 2023]
            for name in ("seasonal", "quasi"):
                m, lik, info = g.fit_gp(tr["t"].values, tr["log_rate"].values,
                                        name, iters=ITERS)
                mu, sd = g.predict(m, lik, te["t"].values)
                metrics_rows.append({"series": tag, "model": name,
                                     "split": "post2023", **info,
                                     **{f"test_{k}": v for k, v in
                                        g.test_metrics(te["log_rate"].values,
                                                       mu, sd).items()}})
                if tag == "85+_f" and name == "quasi":
                    mu_g, sd_g = g.predict(m, lik, t_grid)
                    np.savez(RESULTS / "post_pred_85+_f.npz",
                             t=t_grid, mu=mu_g, sd=sd_g)

            print(f"{tag}: done in {time.time() - t0:.0f}s")

    pd.DataFrame(metrics_rows).to_csv(RESULTS / "model_metrics.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(RESULTS / "hyperparams.csv", index=False)
    pd.DataFrame(resid_rows).to_csv(RESULTS / "residuals.csv", index=False)
    print("wrote model_metrics.csv, hyperparams.csv, residuals.csv")


if __name__ == "__main__":
    run()
