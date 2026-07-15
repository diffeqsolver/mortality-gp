"""
GPyTorch models for weekly log mortality rates.

All models are exact GPs on y = log(annualized weekly death rate) with input
x = t (calendar time in decimal years, centered at T0 for conditioning).
Because t stays in year units, fitted lengthscales read directly in years and
the periodic kernel's period can be fixed at exactly 1.0 (one year).

Model zoo (per sex x age-group series):
  annual    -- "Sect. 3 style" baseline on annual data: linear mean +
               Matern-5/2 on year. Nine data points for 2015-2023.
  trend     -- weekly data, linear mean + Matern-5/2. No seasonal structure;
               whatever the smooth kernel cannot bend around lands in noise.
  seasonal  -- trend + PeriodicKernel (period fixed at 1 year). Stationary
               seasonality: same winter shape every year.
  quasi     -- linear mean + Matern-5/2 (slow trend)
                        + Periodic * Matern (seasonality whose shape can
                          drift across years -- "quasi-periodic")
                        + Matern-1/2 with a short lengthscale (fast shock
                          component for COVID-type excursions).

The shock component is what buys back stationarity: COVID waves are wildly
non-periodic, and without a fast component the periodic kernel gets dragged
into explaining them.
"""
import math

import gpytorch
import numpy as np
import torch

T0 = 2019.5  # center of the 2015-2023 window; inputs are t - T0

JITTER = 1e-6


def to_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


class _Base(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, kernel):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.LinearMean(input_size=1)
        self.covar_module = kernel

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


def _scaled(base_kernel):
    return gpytorch.kernels.ScaleKernel(base_kernel)


def make_kernel(name: str):
    """Return (kernel, n_hyperparams) for a model name."""
    if name in ("annual", "trend"):
        k = _scaled(gpytorch.kernels.MaternKernel(nu=2.5))
        return k, 2  # lengthscale, outputscale
    if name == "seasonal":
        trend = _scaled(gpytorch.kernels.MaternKernel(nu=2.5))
        per = gpytorch.kernels.PeriodicKernel()
        per.raw_period_length.requires_grad_(False)  # fix period = 1 year
        per.period_length = 1.0
        seas = _scaled(per)
        return trend + seas, 4  # 2 + periodic lengthscale + outputscale
    if name == "quasi":
        trend = _scaled(gpytorch.kernels.MaternKernel(
            nu=2.5,
            lengthscale_constraint=gpytorch.constraints.GreaterThan(1.0)))
        per = gpytorch.kernels.PeriodicKernel()
        per.raw_period_length.requires_grad_(False)
        per.period_length = 1.0
        drift = gpytorch.kernels.MaternKernel(nu=2.5)
        seas = _scaled(per * drift)
        shock = _scaled(gpytorch.kernels.MaternKernel(
            nu=0.5,
            lengthscale_constraint=gpytorch.constraints.Interval(0.005, 0.25)))
        return trend + seas + shock, 7
    raise ValueError(name)


def _init_model(model, name):
    """Reasonable starting values (in year / log-rate units)."""
    ls = {"annual": 4.0, "trend": 2.0}
    with torch.no_grad():
        model.likelihood.noise = 1e-3
        ks = model.covar_module
        if name in ("annual", "trend"):
            ks.base_kernel.lengthscale = ls[name]
            ks.outputscale = 0.05
        elif name == "seasonal":
            ks.kernels[0].base_kernel.lengthscale = 2.0
            ks.kernels[0].outputscale = 0.05
            ks.kernels[1].base_kernel.lengthscale = 1.0
            ks.kernels[1].outputscale = 0.01
        elif name == "quasi":
            ks.kernels[0].base_kernel.lengthscale = 3.0
            ks.kernels[0].outputscale = 0.05
            ks.kernels[1].base_kernel.kernels[0].lengthscale = 1.0
            ks.kernels[1].base_kernel.kernels[1].lengthscale = 5.0
            ks.kernels[1].outputscale = 0.01
            ks.kernels[2].base_kernel.lengthscale = 0.05
            ks.kernels[2].outputscale = 0.005


def fit_gp(t, y, name, iters=1200, lr=0.05, seed=0):
    """Fit one exact GP; returns (model, likelihood, info dict)."""
    torch.manual_seed(seed)
    train_x = (to_tensor(t) - T0).unsqueeze(-1)
    train_y = to_tensor(y)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-6))
    kernel, n_hyp = make_kernel(name)
    model = _Base(train_x, train_y, likelihood, kernel).double()
    _init_model(model, name)

    model.train(); likelihood.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    last = None
    for i in range(iters):
        opt.zero_grad()
        loss = -mll(model(train_x), train_y)
        loss.backward()
        opt.step()
        last = loss.item()

    n = len(train_y)
    k = n_hyp + 3  # + noise + linear-mean slope & intercept
    log_ml = -last * n  # gpytorch's ExactMLL is averaged over data points
    info = {"log_ml": log_ml, "n": n, "k": k,
            "bic": -2 * log_ml + k * math.log(n)}
    return model, likelihood, info


@torch.no_grad()
def predict(model, likelihood, t_new):
    model.eval(); likelihood.eval()
    x = (to_tensor(t_new) - T0).unsqueeze(-1)
    with gpytorch.settings.fast_pred_var():
        pred = likelihood(model(x))
    return pred.mean.numpy(), pred.variance.sqrt().numpy()


@torch.no_grad()
def component_means(model, t_new):
    """Posterior mean of each additive kernel component at t_new.

    For an additive kernel K = sum_c K_c, the posterior mean decomposes as
    mean_c(x*) = K_c(x*, X) @ K(X,X)^{-1} (y - m(X)); the prior mean m(x*) is
    reported as its own component.
    """
    model.eval()
    X = model.train_inputs[0]
    y = model.train_targets
    x = (to_tensor(t_new) - T0).unsqueeze(-1)

    mean_X = model.mean_module(X)
    K = model.covar_module(X).to_dense() \
        + model.likelihood.noise * torch.eye(len(y), dtype=torch.float64)
    alpha = torch.linalg.solve(K, (y - mean_X))

    comps = {"mean": model.mean_module(x).numpy()}
    kernel = model.covar_module
    kernels = kernel.kernels if hasattr(kernel, "kernels") else [kernel]
    names = {0: "trend", 1: "seasonal", 2: "shock"}
    for i, kc in enumerate(kernels):
        Kc = kc(x, X).to_dense()
        comps[names.get(i, f"k{i}")] = (Kc @ alpha).numpy()
    return comps


def extract_hyperparams(model, name):
    """Flatten fitted hyperparameters into a plain dict (year units)."""
    def f(x):
        return float(torch.as_tensor(x).squeeze())

    out = {"noise_sd": math.sqrt(f(model.likelihood.noise)),
           "mean_slope": f(model.mean_module.weights),
           "mean_intercept": f(model.mean_module.bias)}
    ks = model.covar_module
    if name in ("annual", "trend"):
        out["trend_ls"] = f(ks.base_kernel.lengthscale)
        out["trend_sd"] = math.sqrt(f(ks.outputscale))
    elif name == "seasonal":
        out["trend_ls"] = f(ks.kernels[0].base_kernel.lengthscale)
        out["trend_sd"] = math.sqrt(f(ks.kernels[0].outputscale))
        out["seas_ls"] = f(ks.kernels[1].base_kernel.lengthscale)
        out["seas_sd"] = math.sqrt(f(ks.kernels[1].outputscale))
    elif name == "quasi":
        out["trend_ls"] = f(ks.kernels[0].base_kernel.lengthscale)
        out["trend_sd"] = math.sqrt(f(ks.kernels[0].outputscale))
        out["seas_ls"] = f(ks.kernels[1].base_kernel.kernels[0].lengthscale)
        out["seas_drift_ls"] = f(ks.kernels[1].base_kernel.kernels[1].lengthscale)
        out["seas_sd"] = math.sqrt(f(ks.kernels[1].outputscale))
        out["shock_ls"] = f(ks.kernels[2].base_kernel.lengthscale)
        out["shock_sd"] = math.sqrt(f(ks.kernels[2].outputscale))
    return out


def test_metrics(y_true, mu, sd):
    """RMSE / MAE / 95% coverage / mean NLPD on held-out data."""
    y_true, mu, sd = map(np.asarray, (y_true, mu, sd))
    resid = y_true - mu
    cover = np.mean(np.abs(resid) <= 1.96 * sd)
    nlpd = np.mean(0.5 * np.log(2 * np.pi * sd**2) + resid**2 / (2 * sd**2))
    return {"rmse": float(np.sqrt(np.mean(resid**2))),
            "mae": float(np.mean(np.abs(resid))),
            "cover95": float(cover),
            "nlpd": float(nlpd)}
