import numpy as np
import pandas as pd
import yfinance as yf
import scipy.optimize as sco
import plotly.graph_objects as go

# 1. Fetch Historical Data for Top Nifty Commodities Constituents
tickers = ['RELIANCE.NS', 'TATASTEEL.NS', 'NTPC.NS', 'HINDALCO.NS', 'ULTRACEMCO.NS']
print("Downloading historical data...")
df = yf.download(tickers, start='2021-01-01', end='2026-01-01')['Adj Close']

# 2. Calculate Returns, Covariance, and Annualize
returns = df.pct_change().dropna()
mean_returns = returns.mean() * 252       # Annualized Return
cov_matrix = returns.cov() * 252          # Annualized Covariance
risk_free_rate = 0.06                     # 6% Risk-Free Rate (approx. Indian G-Sec)

# 3. Define Optimization Functions
def portfolio_performance(weights, mean_returns, cov_matrix):
    returns = np.sum(mean_returns * weights)
    std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return returns, std_dev

def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(p_ret - risk_free_rate) / p_std

def portfolio_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]

# Constraints (weights sum to 1) and Bounds (no short selling)
num_assets = len(tickers)
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0.0, 1.0) for _ in range(num_assets))
init_guess = num_assets * [1. / num_assets]

# 4. Optimize Portfolios
# Markowitz Max Sharpe Portfolio
opt_sharpe = sco.minimize(negative_sharpe, init_guess, args=(mean_returns, cov_matrix, risk_free_rate),
                          method='SLSQP', bounds=bounds, constraints=constraints)
sharpe_weights = opt_sharpe.x
sharpe_ret, sharpe_vol = portfolio_performance(sharpe_weights, mean_returns, cov_matrix)

# Minimum Variance Portfolio
opt_var = sco.minimize(portfolio_volatility, init_guess, args=(mean_returns, cov_matrix),
                       method='SLSQP', bounds=bounds, constraints=constraints)
min_var_weights = opt_var.x
min_var_ret, min_var_vol = portfolio_performance(min_var_weights, mean_returns, cov_matrix)

# 5. Simulate Random Portfolios for the Efficient Frontier Cloud
num_portfolios = 5000
sim_vols, sim_rets, sim_sharpes = [], [], []

for _ in range(num_portfolios):
    weights = np.random.random(num_assets)
    weights /= np.sum(weights)
    p_ret, p_vol = portfolio_performance(weights, mean_returns, cov_matrix)
    sim_vols.append(p_vol)
    sim_rets.append(p_ret)
    sim_sharpes.append((p_ret - risk_free_rate) / p_vol)

# 6. Build the Plotly Visualization
fig = go.Figure()

# Scatter plot of random portfolios
fig.add_trace(go.Scatter(x=sim_vols, y=sim_rets, mode='markers',
                         marker=dict(color=sim_sharpes, colorscale='Viridis', showscale=True, size=5, 
                                     colorbar=dict(title='Sharpe Ratio')),
                         name='Simulated Portfolios'))

# Max Sharpe Point
fig.add_trace(go.Scatter(x=[sharpe_vol], y=[sharpe_ret], mode='markers+text',
                         marker=dict(color='red', size=14, symbol='star'),
                         text=['Max Sharpe (Optimal)'], textposition="top center", name='Max Sharpe'))

# Min Variance Point
fig.add_trace(go.Scatter(x=[min_var_vol], y=[min_var_ret], mode='markers+text',
                         marker=dict(color='blue', size=14, symbol='star'),
                         text=['Min Variance (Lowest Risk)'], textposition="bottom center", name='Min Variance'))

# Indifference Curve Calculation
A = 4 # Assumed Risk Aversion Coefficient
U = sharpe_ret - 0.5 * A * (sharpe_vol ** 2)
indiff_vols = np.linspace(min(sim_vols) * 0.8, max(sim_vols) * 1.1, 100)
indiff_rets = U + 0.5 * A * (indiff_vols ** 2)

# Plot Indifference Curve
fig.add_trace(go.Scatter(x=indiff_vols, y=indiff_rets, mode='lines',
                         line=dict(dash='dash', color='purple', width=2),
                         name=f'Indifference Curve (A={A})'))

fig.update_layout(title='Nifty Commodities Portfolio Optimization & Efficient Frontier',
                  xaxis_title='Annualized Volatility (Risk)',
                  yaxis_title='Annualized Expected Return',
                  template='plotly_white',
                  legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
fig.show()

# Output Results
print("\n--- OPTIMIZATION RESULTS ---")
print(f"Max Sharpe Portfolio Expected Return: {sharpe_ret*100:.2f}% | Volatility: {sharpe_vol*100:.2f}%")
print(f"Min Variance Portfolio Expected Return: {min_var_ret*100:.2f}% | Volatility: {min_var_vol*100:.2f}%")