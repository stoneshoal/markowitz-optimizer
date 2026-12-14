"""Markowitz mean-variance portfolio optimizer.

Finds the minimum-variance portfolio for a target return, the maximum-Sharpe
(tangency) portfolio, and traces the efficient frontier.

Usage:
    python optimizer.py                     # demo with simulated data
    python optimizer.py prices.csv          # your own prices (Date column + one column per asset)
    python optimizer.py prices.csv --rf 0.04 --allow-short
"""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def estimate_inputs(prices: pd.DataFrame):
    """Annualized expected returns and covariance from daily prices."""
    returns = prices.pct_change().dropna()
    mu = returns.mean() * TRADING_DAYS
    cov = returns.cov() * TRADING_DAYS
    return mu, cov


def optimize(mu, cov, target=None, rf=0.0, long_only=True):
    """Return optimal weights.

    target=None -> maximum Sharpe ratio (tangency) portfolio
    target=x    -> minimum variance portfolio with expected return x
    """
    mu, cov = np.asarray(mu), np.asarray(cov)
    n = len(mu)
    bounds = [(0, 1)] * n if long_only else [(-1, 1)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ mu - target})
        obj = lambda w: w @ cov @ w
    else:
        obj = lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w)
    res = minimize(obj, np.ones(n) / n, method="SLSQP",
                   bounds=bounds, constraints=cons)
    if not res.success:
        raise RuntimeError(f"Optimization failed: {res.message}")
    return res.x


def min_variance(cov, long_only=True):
    """Global minimum-variance portfolio weights."""
    cov = np.asarray(cov)
    n = len(cov)
    bounds = [(0, 1)] * n if long_only else [(-1, 1)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    res = minimize(lambda w: w @ cov @ w, np.ones(n) / n, method="SLSQP",
                   bounds=bounds, constraints=cons)
    return res.x


def portfolio_stats(w, mu, cov, rf=0.0):
    ret = float(w @ np.asarray(mu))
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    return ret, vol, (ret - rf) / vol


def efficient_frontier(mu, cov, points=50, long_only=True):
    """List of (return, volatility) pairs along the efficient frontier."""
    mu_arr = np.asarray(mu)
    low = float(min_variance(cov, long_only) @ mu_arr)
    frontier = []
    for t in np.linspace(low, mu_arr.max(), points):
        try:
            w = optimize(mu, cov, target=t, long_only=long_only)
        except RuntimeError:
            continue
        frontier.append((t, float(np.sqrt(w @ np.asarray(cov) @ w))))
    return frontier


def simulated_prices(seed=28, days=1250):
    rng = np.random.default_rng(seed)
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    drift = np.array([0.08, 0.10, 0.12, 0.06, 0.15]) / TRADING_DAYS
    vol = np.array([0.15, 0.20, 0.25, 0.10, 0.30]) / np.sqrt(TRADING_DAYS)
    corr = 0.3 * np.ones((5, 5)) + 0.7 * np.eye(5)
    chol = np.linalg.cholesky(corr)
    shocks = rng.standard_normal((days, 5)) @ chol.T
    rets = drift + vol * shocks
    prices = 100 * np.cumprod(1 + rets, axis=0)
    dates = pd.bdate_range("2023-01-02", periods=days)
    return pd.DataFrame(prices, index=dates, columns=tickers)


def main():
    p = argparse.ArgumentParser(description="Markowitz portfolio optimizer")
    p.add_argument("prices", nargs="?", help="CSV of daily prices (first column = dates)")
    p.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate, e.g. 0.04")
    p.add_argument("--allow-short", action="store_true", help="allow negative weights")
    p.add_argument("--plot", default="frontier.png", help="output image for the frontier")
    args = p.parse_args()

    if args.prices:
        prices = pd.read_csv(args.prices, index_col=0, parse_dates=True)
    else:
        print("No CSV given, using simulated prices for 5 assets.\n")
        prices = simulated_prices()

    mu, cov = estimate_inputs(prices)
    long_only = not args.allow_short

    w = optimize(mu, cov, rf=args.rf, long_only=long_only)
    ret, vol, sharpe = portfolio_stats(w, mu, cov, args.rf)

    print("Max-Sharpe portfolio")
    for ticker, weight in zip(mu.index, w):
        print(f"  {ticker:>8}: {weight:7.2%}")
    print(f"\n  Expected return: {ret:.2%}")
    print(f"  Volatility:      {vol:.2%}")
    print(f"  Sharpe ratio:    {sharpe:.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nInstall matplotlib to plot the efficient frontier.")
        return

    frontier = efficient_frontier(mu, cov, long_only=long_only)
    fr, fv = zip(*frontier)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(fv, fr, label="Efficient frontier")
    ax.scatter(np.sqrt(np.diag(cov)), mu, color="gray", label="Individual assets")
    for t, x, y in zip(mu.index, np.sqrt(np.diag(cov)), mu):
        ax.annotate(t, (x, y), textcoords="offset points", xytext=(5, 5))
    ax.scatter([vol], [ret], color="red", marker="*", s=200, label="Max Sharpe")
    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("Annualized expected return")
    ax.set_title("Markowitz efficient frontier")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.plot, dpi=120)
    print(f"\nFrontier saved to {args.plot}")


if __name__ == "__main__":
    main()
