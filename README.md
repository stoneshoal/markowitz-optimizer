# Markowitz Portfolio Optimizer

A small Python implementation of Markowitz mean-variance portfolio optimization. Given daily prices for a set of assets, it:

- estimates annualized expected returns and the covariance matrix
- finds the **maximum-Sharpe (tangency) portfolio**
- finds the **minimum-variance portfolio** for any target return
- plots the **efficient frontier**

## How it works

For expected returns μ and covariance matrix Σ, the optimizer chooses weights *w* (summing to 1) that either

- minimize portfolio variance *wᵀΣw* subject to *wᵀμ* = target return, or
- maximize the Sharpe ratio (*wᵀμ − r_f*) / √(*wᵀΣw*).

Solving the first problem across a range of target returns traces the efficient frontier. Optimization uses SciPy's SLSQP solver. Portfolios are long-only by default.

## Installation

```bash
git clone https://github.com/stoneshoal/markowitz-optimizer.git
cd markowitz-optimizer
pip install -r requirements.txt
```

## Usage

Run a demo on simulated data for five assets:

```bash
python optimizer.py
```

This prints the max-Sharpe weights and saves the efficient frontier chart to `frontier.png`.

Use your own data: a CSV with dates in the first column and one column of daily prices per asset.

```bash
python optimizer.py prices.csv --rf 0.04
```

| Option | Description |
|---|---|
| `--rf` | Annual risk-free rate (default `0.0`) |
| `--allow-short` | Allow short selling (each weight between -100% and 100%) |
| `--plot` | Output file for the frontier chart (default `frontier.png`) |

You can also import the functions:

```python
from optimizer import estimate_inputs, optimize, efficient_frontier

mu, cov = estimate_inputs(prices)       # prices: pandas DataFrame
weights = optimize(mu, cov, rf=0.04)    # max-Sharpe weights
```

## Limitations

- Historical mean returns are noisy forecasts, and mean-variance optimization amplifies their errors, which can produce extreme or unstable weights. Covariance shrinkage (e.g. Ledoit-Wolf), weight caps or Black-Litterman are common fixes.
- SLSQP is fine for a handful of assets. For large universes, a dedicated quadratic solver such as `cvxpy` is more robust.

## License

MIT
