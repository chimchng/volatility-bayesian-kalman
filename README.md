# Equity Volatility Modeling, Bayesian MCMC & State-Space Filtering

This repository implements an end-to-end econometric and state-space pipeline for daily equity market time series (`^GSPC` via Yahoo Finance):

1. **Frequentist GARCH(1,1) Comparison:** Compares Gaussian vs. Student-$t$ innovations using Likelihood-Ratio (LR) testing and quantifies volatility persistence via shock half-life:
   $$h = \frac{\ln(0.5)}{\ln(\alpha_1 + \beta_1)}$$
2. **Bayesian GARCH(1,1) via Numba MCMC:** Implements a JIT-compiled (`@njit`) random-walk Metropolis-Hastings sampler running parallel chains with Gelman-Rubin ($\hat{R}$) convergence diagnostics.
3. **Local-Level Kalman Filter:** Decomposes observed log-prices ($y_t = x_t + v_t$) into an underlying random-walk state ($x_t = x_{t-1} + w_t$) and observation noise via maximum-likelihood prediction-error decomposition.

## How to Run

```bash
pip install -r requirements.txt
python volatility_and_state_space.py
```

## Outputs

- `garch_volatility_and_posteriors.png` — Estimated Student-$t$ conditional volatility and MCMC posterior density of persistence ($\alpha_1 + \beta_1$).
- `kalman_price_level.png` — Observed log-prices vs. Kalman-filtered latent trend.

## Data Source

Historical daily index prices are retrieved via the open-source `yfinance` library from Yahoo Finance.
