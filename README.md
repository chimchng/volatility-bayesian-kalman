#  Financial Volatility & Latent Trend Modeling: GARCH(1,1), Bayesian MCMC & Kalman Filter

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)]([AGREGAR_HTTPS]www.python.org/downloads/)
[![Numba Accelerated](https://img.shields.io/badge/Numba-Accelerated-00A3E0.svg)]([AGREGAR_HTTPS]numba.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]([AGREGAR_HTTPS]opensource.org/licenses/MIT)
[![Data: yfinance](https://img.shields.io/badge/Data-yfinance-720e9e.svg)](https://github.com)



An end-to-end **quantitative finance and econometrics** pipeline in Python for modeling time-varying market risk (conditional volatility) and extracting latent price trends from financial time series (defaulting to the S&P 500 index, `^GSPC`, from 2016 to 2025).

Rather than relying on a single paradigm, this repository bridges **Frequentist Econometrics**, **Bayesian Inference**, and **State-Space Modeling** to provide a complete toolkit for analyzing financial series.

---


## Key Results & Visualizations

### Conditional Volatility & Bayesian Persistence Posterior
![GARCH Volatility and Posteriors](garch_volatility_and_posteriors.png)
*Left: Daily conditional volatility (%) estimated via Student-t GARCH(1,1). Right: Bayesian posterior histogram of volatility persistence ($\alpha_1 + \beta_1$).*

### Latent Price Trend Extraction (Kalman Filter)
![Kalman Price Level](kalman_price_level.png)
*Observed log-prices vs. the smoothed latent state $m_t$ extracted by the Kalman Filter over the most recent 400 trading days.*



##  Why This Stack? (Methodological & Technical Rationale)

### 1. Why Student-*t* over Normal Innovations in GARCH(1,1)?
Financial returns exhibit **volatility clustering** (calm periods followed by turbulent periods) and **leptokurtosis** (fat tails—extreme crashes happen far more often than a Gaussian distribution predicts). 
* By fitting both models and running a **Likelihood Ratio (LR) Test**, this pipeline empirically demonstrates why a heavy-tailed **Student-*t*** distribution captures market tail risk significantly better than a standard Normal assumption.
* It also computes **volatility persistence** ($\alpha_1 + \beta_1$) and the **shock half-life**—telling us exactly how many trading days it takes for a market shock's impact on volatility to decay by 50%.

### 2. What Makes Bayesian MCMC So Valuable Here?
Standard Maximum Likelihood Estimation (MLE) only gives **point estimates** for parameters ($\omega, \alpha_1, \beta_1$) and relies on asymptotic approximations for confidence intervals—which can break down near stationarity boundaries ($\alpha_1 + \beta_1 \approx 1$).
* **Full Uncertainty Quantification:** Using a Random-Walk **Metropolis-Hastings (MCMC)** sampler, we obtain the entire **posterior distribution** of the parameters and derived risk metrics (like persistence).
* **Rigorous Convergence Checks:** Running multiple chains from dispersed starting points allows us to compute the **Gelman-Rubin statistic ($\hat{R}$)**, verifying mathematically that the chains have mixed and converged to the true stationary distribution ($\hat{R} \approx 1.00$).

### 3. Why Use Numba (`@njit`) for MCMC?
Recursive likelihood evaluations—like GARCH variance updates where $\sigma_t^2$ depends sequentially on $\sigma_{t-1}^2$—cannot be easily vectorized in standard NumPy. Running 5,000+ MCMC iterations across ~2,500 daily returns in pure Python loops is notoriously slow due to interpreter overhead.
* **C-Speed Execution in Python:** Decorating the log-likelihood and Metropolis-Hastings loop with Numba's `@njit` compiles the Python code directly into optimized machine code via LLVM.
* **Zero External Complexity:** You get near-C/C++ performance (running thousands of recursive iterations in milliseconds) without writing Cython extensions or external C++ wrappers.

### 4. Why a Local-Level Kalman Filter for Prices?
Observed market prices are a mix of fundamental trend movements and short-term microstructure noise. 
* The **Kalman Filter** treats the true underlying price level ($\mu_t$) as an unobserved **latent state** evolving over time, recursively updating its estimate as new prices arrive.
* By estimating observation noise ($V$) and state innovation variance ($W$) via MLE, the filter dynamically adjusts the **Kalman Gain ($K_t$)** to separate genuine trend shifts from transient market noise.

---

##  Mathematical Formulation

### GARCH(1,1) Conditional Variance
For percentage log-returns $r_t = 100 \cdot \ln(P_t / P_{t-1})$:

$$\sigma_t^2 = \omega + \alpha_1 r_{t-1}^2 + \beta_1 \sigma_{t-1}^2$$

Subject to positivity ($\omega, \alpha_1, \beta_1 > 0$) and covariance stationarity ($\alpha_1 + \beta_1 < 1$).

### Local-Level State-Space Model
For log-prices $y_t = \ln(P_t)$:

$$\begin{aligned}
y_t &= \mu_t + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, V) \quad \text{(Observation Equation)} \\
\mu_t &= \mu_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, W) \quad \text{(State Transition Equation)}
\end{aligned}$$

---

##  Outputs & Diagnostics

Running the script outputs summary statistics to the console (LR test statistic, degrees of freedom $\nu$, shock half-life in days, maximum MCMC $\hat{R}$, and Kalman Gain $K_{\text{final}}$) and saves two figures:

1. **`garch_volatility_and_posteriors.png`**:
   * *Left:* Daily conditional volatility (%) estimated via Student-$t$ GARCH(1,1), highlighting crisis spikes (e.g., 2020 COVID-19 crash, 2022 rate hikes).
   * *Right:* Bayesian posterior histogram of volatility persistence ($\alpha_1 + \beta_1$) with its posterior mean.
2. **`kalman_price_level.png`**:
   * Observed log-prices vs. the smoothed latent state $m_t$ extracted by the Kalman Filter over the most recent 400 trading days.

---

##  Quickstart

### Option 1: Run in Google Colab (Recommended)
Click the **Open In Colab** badge at the top of this README to launch and execute the notebook directly in your browser.

### Option 2: Run Locally
```bash
# 1. Clone the repository
git clone https://github.com
cd YOUR_REPO_NAME

# 2. Install dependencies
pip install numpy pandas matplotlib yfinance arch scipy numba

# 3. Run the script
python main.py
```

> **Tip:** Change `ticker="^GSPC"` in `main.py` to test the pipeline on individual equities (`"NVDA"`, `"AAPL"`), cryptocurrencies (`"BTC-USD"`), or FX pairs (`"EURUSD=X"`).

---

##  Tech Stack

* **`arch`**: Frequentist GARCH(1,1) MLE & statistical diagnostics
* **`numba`**: Just-In-Time (JIT) compilation for high-speed MCMC sampling
* **`scipy`**: Nelder-Mead numerical optimization for Kalman Filter MLE
* **`yfinance`**: Automated historical market data ingestion
* **`numpy` & `pandas`**: Array operations and time-series alignment
* **`matplotlib`**: Publication-style statistical plotting
