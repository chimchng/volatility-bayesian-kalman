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

- ## Why These Algorithms Matter in Practice

Standard constant-variance models fail to capture key stylized facts of financial time series. Each component in this pipeline addresses a specific limitation:

- **Student-$t$ GARCH(1,1) vs. Gaussian Models:** Financial returns exhibit volatility clustering and heavy tails (extreme crashes and rallies occur far more often than a Normal distribution predicts). Switching to Student-$t$ innovations captures tail risk accurately, while persistence ($\alpha_1 + \beta_1$) and shock half-life quantify how long turbulence lingers in the market.
- **Bayesian MCMC with Numba (`@njit`):** Maximum Likelihood returns single point estimates without revealing parameter uncertainty. Sampling the full posterior via Metropolis-Hastings provides credible intervals for risk parameters and incorporates prior regularization—while Numba JIT compilation makes thousands of sequential likelihood evaluations run in milliseconds instead of minutes.
- **Local-Level Kalman Filter:** Observed market prices blend fundamental trend movements ($W$) with transient microstructure noise ($V$). The Kalman filter recursively updates the latent price level in real time and adapts its gain ($K_t$) automatically based on the signal-to-noise ratio.


## Data Source

Historical daily index prices are retrieved via the open-source `yfinance` library from Yahoo Finance.
