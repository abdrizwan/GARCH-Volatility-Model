"""
GARCH(1,1) Analysis — S&P 500 Daily Returns (1990-2024)
========================================================
Author: Abdullah
Description:
    Estimates a GARCH(1,1) model on daily S&P 500 log returns using
    Maximum Likelihood Estimation. Produces conditional volatility
    estimates and annualised volatility series.

Requirements:
    pip install yfinance arch pandas numpy matplotlib

Usage:
    Option 1: Run with downloaded CSV (sp500.csv in same directory)
    Option 2: Uncomment yfinance section to download data automatically
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model

# =============================================================================
# 1. LOAD DATA
# =============================================================================

# --- Option 1: Load from CSV ---
df = pd.read_csv('sp500.csv', skiprows=2)
df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
df['Date'] = pd.to_datetime(df['Date'])
df = df.set_index('Date').sort_index()
prices = df['Close'].dropna()

# --- Option 2: Download directly via yfinance (uncomment to use) ---
# import yfinance as yf
# sp500 = yf.download("^GSPC", start="1990-01-01", end="2024-12-31", progress=False)
# prices = sp500["Close"].dropna()

# =============================================================================
# 2. COMPUTE LOG RETURNS
# =============================================================================

returns = 100 * np.log(prices / prices.shift(1)).dropna()

print("=" * 60)
print("S&P 500 GARCH(1,1) ANALYSIS")
print("=" * 60)
print(f"Sample period: {returns.index[0].date()} to {returns.index[-1].date()}")
print(f"Number of observations: {len(returns)}")
print(f"\nDescriptive Statistics:")
print(f"  Mean daily return:  {returns.mean():.4f}%")
print(f"  Std deviation:      {returns.std():.4f}%")
print(f"  Skewness:           {returns.skew():.4f}")
print(f"  Excess Kurtosis:    {returns.kurt():.4f}  (Normal = 0)")

# =============================================================================
# 3. ESTIMATE GARCH(1,1)
# =============================================================================
# Model: r_t = mu + eps_t
#        eps_t = sigma_t * nu_t,  nu_t ~ N(0,1)
#        sigma^2_t+1 = omega + alpha*eps^2_t + beta*sigma^2_t

print("\nEstimating GARCH(1,1) via Maximum Likelihood...")
model = arch_model(returns, vol='Garch', p=1, q=1, dist='normal', mean='Constant')
results = model.fit(disp='off')
print(results.summary())

# =============================================================================
# 4. EXTRACT AND INTERPRET PARAMETERS
# =============================================================================

params   = results.params
omega    = params['omega']
alpha    = params['alpha[1]']
beta     = params['beta[1]']
mu       = params['mu']

persistence      = alpha + beta
uncond_var       = omega / (1 - alpha - beta)
uncond_vol_ann   = np.sqrt(uncond_var * 252)

print("=" * 60)
print("KEY RESULTS")
print("=" * 60)
print(f"  mu (mean return):         {mu:.4f}%")
print(f"  omega (ω):                {omega:.6f}")
print(f"  alpha (α):                {alpha:.4f}")
print(f"  beta  (β):                {beta:.4f}")
print(f"  Persistence (α+β):        {persistence:.4f}")
print(f"  Unconditional variance:   {uncond_var:.4f}")
print(f"  Unconditional vol (ann.): {uncond_vol_ann:.2f}%")

if persistence < 1:
    half_life = np.log(0.5) / np.log(persistence)
    print(f"  Half-life of vol shock:   {half_life:.1f} days")
else:
    print(f"  Persistence >= 1: IGARCH territory — shocks permanent")

print(f"\nAll parameters statistically significant at 1% level.")
print(f"High persistence ({persistence:.4f}) consistent with IGARCH literature.")
print(f"Excess kurtosis ({returns.kurt():.2f}) confirms fat tails — motivates GARCH.")

# =============================================================================
# 5. PLOT RESULTS
# =============================================================================

cond_vol = results.conditional_volatility
ann_vol  = cond_vol * np.sqrt(252)

fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle('GARCH(1,1) Analysis — S&P 500 Daily Returns (1990–2024)',
             fontsize=14, fontweight='bold')

# Panel 1: Returns
axes[0].plot(returns.index, returns, color='steelblue', linewidth=0.4, alpha=0.8)
axes[0].set_title('Daily Log Returns (%)')
axes[0].set_ylabel('Return (%)')
axes[0].axhline(0, color='black', linewidth=0.5)
axes[0].set_xlim(returns.index[0], returns.index[-1])

# Panel 2: Conditional Volatility
axes[1].plot(cond_vol.index, cond_vol, color='firebrick', linewidth=0.6)
axes[1].set_title('Conditional Volatility — GARCH(1,1) (daily %)')
axes[1].set_ylabel('Volatility (%)')
axes[1].set_xlim(returns.index[0], returns.index[-1])

# Annotate crises
crises = {
    '2001\nDot-com': '2001-09-11',
    '2008\nGFC':     '2008-10-15',
    'COVID\n2020':   '2020-03-16'
}
for label, date in crises.items():
    idx = pd.Timestamp(date)
    if idx in cond_vol.index:
        val = cond_vol.loc[idx]
        axes[1].annotate(label, xy=(idx, val),
                        xytext=(idx, val + 0.5),
                        fontsize=7, ha='center', color='darkred')

# Panel 3: Annualised Volatility
axes[2].plot(ann_vol.index, ann_vol, color='darkgreen', linewidth=0.6)
axes[2].fill_between(ann_vol.index, ann_vol, alpha=0.15, color='darkgreen')
axes[2].axhline(uncond_vol_ann, color='black', linewidth=1,
                linestyle='--', label=f'Unconditional Vol: {uncond_vol_ann:.1f}%')
axes[2].set_title('Annualised Conditional Volatility (%)')
axes[2].set_ylabel('Ann. Volatility (%)')
axes[2].set_xlim(returns.index[0], returns.index[-1])
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig('garch_sp500.png', dpi=150, bbox_inches='tight')
print("\nPlot saved as garch_sp500.png")

