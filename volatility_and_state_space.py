"""
Volatility Modeling, Bayesian MCMC & Kalman Filtering for Equity Returns
------------------------------------------------------------------------
1. Conditional Heteroskedasticity: GARCH(1,1) with Normal vs. Student-t innovations
   (Likelihood-Ratio test & volatility shock half-life).
2. Bayesian Inference: Numba-accelerated Random-Walk Metropolis-Hastings with
   Gelman-Rubin (R-hat) convergence diagnostics.
3. State-Space Filtering: Local-Level Kalman Filter separating latent price level
   from daily market microstructure noise.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from arch import arch_model
from scipy.optimize import minimize
from numba import njit

# ---------------------------------------------------------------------------
# 1. Load open financial market data
# ---------------------------------------------------------------------------
def load_market_data(ticker="^GSPC", start="2016-01-01", end="2025-12-31"):
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"][ticker].dropna()
    else:
        close = df["Close"].dropna()

    log_prices = np.log(close.to_numpy(dtype=float))
    r_pct = np.diff(log_prices) * 100.0
    dates_prices = close.index.to_numpy()
    dates_returns = close.index[1:].to_numpy()
    return dates_prices, log_prices, dates_returns, r_pct

# ---------------------------------------------------------------------------
# 2. Frequentist GARCH(1,1): Normal vs. Student-t
# ---------------------------------------------------------------------------
def compare_garch_models(r_pct):
    res_norm = arch_model(
        r_pct, vol="GARCH", p=1, q=1, mean="Constant", dist="Normal", rescale=False
    ).fit(disp="off")

    res_t = arch_model(
        r_pct, vol="GARCH", p=1, q=1, mean="Constant", dist="StudentsT", rescale=False
    ).fit(disp="off")

    lr_stat = 2.0 * (float(res_t.loglikelihood) - float(res_norm.loglikelihood))
    pers_t = float(res_t.params["alpha[1]"] + res_t.params["beta[1]"])
    half_life = float(np.log(0.5) / np.log(pers_t))

    return {
        "omega_norm": float(res_norm.params["omega"]),
        "alpha1_norm": float(res_norm.params["alpha[1]"]),
        "beta1_norm": float(res_norm.params["beta[1]"]),
        "aic_norm": float(res_norm.aic),
        "omega_t": float(res_t.params["omega"]),
        "alpha1_t": float(res_t.params["alpha[1]"]),
        "beta1_t": float(res_t.params["beta[1]"]),
        "nu_t": float(res_t.params["nu"]),
        "aic_t": float(res_t.aic),
        "lr_stat": lr_stat,
        "persistence_t": pers_t,
        "half_life_days": half_life,
        "cond_vol_t": np.asarray(res_t.conditional_volatility, dtype=float),
    }

# ---------------------------------------------------------------------------
# 3. Bayesian GARCH(1,1) via Numba Metropolis-Hastings + Gelman-Rubin R-hat
# ---------------------------------------------------------------------------
@njit
def _garch_loglik_nb(omega, alpha1, beta1, r):
    if omega <= 0.0 or alpha1 <= 0.0 or beta1 <= 0.0 or alpha1 + beta1 >= 0.999:
        return -1e38
    T = len(r)
    s2 = np.mean(r * r)
    ll = -0.5 * (1.8378770664093453 + np.log(s2) + (r[0] * r[0]) / s2)
    for t in range(1, T):
        s2 = omega + alpha1 * (r[t - 1] * r[t - 1]) + beta1 * s2
        if s2 <= 0.0:
            return -1e38
        ll -= 0.5 * (1.8378770664093453 + np.log(s2) + (r[t] * r[t]) / s2)
    return ll

@njit
def _log_prior_nb(omega, alpha1, beta1):
    if omega <= 0.0 or alpha1 <= 0.0 or beta1 <= 0.0 or alpha1 + beta1 >= 0.999:
        return -1e38
    return -0.5 * ((omega / 10.0) ** 2)

@njit
def _run_chain_nb(r, init, n_iter, prop_sd, seed):
    np.random.seed(seed)
    chain = np.zeros((n_iter, 3))
    chain[0] = init
    cur_lp = _garch_loglik_nb(init[0], init[1], init[2], r) + _log_prior_nb(init[0], init[1], init[2])
    for i in range(1, n_iter):
        p0 = chain[i - 1, 0] + np.random.normal() * prop_sd[0]
        p1 = chain[i - 1, 1] + np.random.normal() * prop_sd[1]
        p2 = chain[i - 1, 2] + np.random.normal() * prop_sd[2]
        prop_lp = _garch_loglik_nb(p0, p1, p2, r) + _log_prior_nb(p0, p1, p2)
        if np.log(np.random.uniform()) < prop_lp - cur_lp:
            chain[i, 0], chain[i, 1], chain[i, 2] = p0, p1, p2
            cur_lp = prop_lp
        else:
            chain[i] = chain[i - 1]
    return chain

def gelman_rubin_rhat(chains):
    chains_arr = np.asarray(chains, dtype=float)
    M, N, P = chains_arr.shape
    rhats = np.zeros(P)
    for j in range(P):
        per_chain = chains_arr[:, :, j]
        chain_means = np.mean(per_chain, axis=1)
        grand_mean = np.mean(chain_means)
        B = (N / (M - 1)) * np.sum((chain_means - grand_mean) ** 2)
        W = np.mean(np.var(per_chain, axis=1, ddof=1))
        var_hat = ((N - 1) / N) * W + (B / N)
        rhats[j] = np.sqrt(var_hat / W)
    return rhats

def run_bayesian_garch(r_pct, garch_mle):
    w0, a0, b0 = garch_mle["omega_norm"], garch_mle["alpha1_norm"], garch_mle["beta1_norm"]
    prop_sd = np.array([w0 * 0.10, 0.015, 0.015])

    init1 = np.array([w0, a0, b0])
    a2 = min(max(a0 * 1.15, 1e-4), 0.98)
    b2 = min(max(b0 * 0.85, 1e-4), 0.998 - a2)
    init2 = np.array([w0 * 1.2, a2, b2])

    post1 = _run_chain_nb(r_pct, init1, 2500, prop_sd, seed=42)[500:]
    post2 = _run_chain_nb(r_pct, init2, 2500, prop_sd, seed=84)[500:]
    combined = np.vstack([post1, post2])
    rhats = gelman_rubin_rhat([post1, post2])
    return combined, rhats

# ---------------------------------------------------------------------------
# 4. Local-Level Kalman Filter on Log-Prices
# ---------------------------------------------------------------------------
def kalman_filter_local_level(y, V, W, m0=None, C0=1e6):
    y = np.asarray(y, dtype=float)
    T = len(y)
    if m0 is None:
        m0 = float(y[0])
    m = np.zeros(T)
    C = np.zeros(T)
    K = np.zeros(T)
    ll = 0.0

    R = C0 + W
    Q = R + V
    e = y[0] - m0
    K[0] = R / Q
    m[0] = m0 + K[0] * e
    C[0] = R - K[0] * R
    ll += -0.5 * (np.log(2.0 * np.pi * Q) + (e ** 2) / Q)

    for t in range(1, T):
        R = C[t - 1] + W
        Q = R + V
        e = y[t] - m[t - 1]
        K[t] = R / Q
        m[t] = m[t - 1] + K[t] * e
        C[t] = R - K[t] * R
        ll += -0.5 * (np.log(2.0 * np.pi * Q) + (e ** 2) / Q)

    return {"m": m, "C": C, "K": K, "loglik": float(ll)}

def fit_kalman_mle(y):
    res = minimize(
        lambda p: -kalman_filter_local_level(y, np.exp(p[0]), np.exp(p[1]))["loglik"],
        x0=np.log([1e-4, 1e-4]),
        method="Nelder-Mead",
    )
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))

# ---------------------------------------------------------------------------
# 5. Main execution & visualization
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ticker = "^GSPC"
    dates_p, log_p, dates_r, r_pct = load_market_data(ticker=ticker)

    garch_res = compare_garch_models(r_pct)
    posterior, rhats = run_bayesian_garch(r_pct, garch_res)

    y_sub = log_p[-400:]
    dates_sub = dates_p[-400:]
    V_hat, W_hat = fit_kalman_mle(y_sub)
    kf_res = kalman_filter_local_level(y_sub, V_hat, W_hat)

    print(f"Ticker            : {ticker} (T={len(r_pct)} returns)")
    print(f"LR Test (t vs N)  : {garch_res['lr_stat']:.2f} (nu = {garch_res['nu_t']:.2f})")
    print(f"Shock Half-Life   : {garch_res['half_life_days']:.1f} trading days")
    print(f"MCMC Max R-hat    : {np.max(rhats):.4f}")
    print(f"Kalman V / W      : V = {V_hat:.6f}, W = {W_hat:.6f} (K_final = {kf_res['K'][-1]:.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(dates_r, garch_res["cond_vol_t"], color="#1d3557", linewidth=0.9)
    axes[0].set_title(f"{ticker} Conditional Daily Volatility — Student-t GARCH(1,1)")
    axes[0].set_ylabel("Daily Volatility (%)")

    pers_draws = posterior[:, 1] + posterior[:, 2]
    axes[1].hist(pers_draws, bins=40, density=True, color="#457b9d", alpha=0.85, edgecolor="white")
    axes[1].axvline(np.mean(pers_draws), color="#e63946", linestyle="--", linewidth=1.8,
                    label=f"Posterior mean ({np.mean(pers_draws):.4f})")
    axes[1].set_title("Posterior Distribution of Volatility Persistence ($\\alpha_1 + \\beta_1$)")
    axes[1].set_xlabel("$\\alpha_1 + \\beta_1$")
    axes[1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig("garch_volatility_and_posteriors.png", dpi=160)
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates_sub, y_sub, color="#8d99ae", alpha=0.75, linewidth=1.2, label="Observed log-price")
    ax.plot(dates_sub, kf_res["m"], color="#2b2d42", linewidth=2.0, label="Kalman filtered level ($m_t$)")
    ax.set_title(f"{ticker} Latent Price Trend Extraction (Local-Level Kalman Filter, Last 400 Days)")
    ax.set_ylabel("Log Price")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("kalman_price_level.png", dpi=160)
    plt.show()
