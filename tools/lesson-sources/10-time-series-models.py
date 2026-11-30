# %% [markdown]
# # Lesson 10: Time series analysis and stochastic models
# ## What you will learn
# - Autocorrelation (ACF) and partial autocorrelation (PACF), and what they say about catchment memory
# - Stationarity, and the ADF and KPSS tests
# - Separating trend, seasonal cycle and noise with STL decomposition
# - AR, ARMA and seasonal ARIMA (SARIMA) models with `statsmodels`, and forecasting monthly rainfall
# - The **Thomas–Fiering** model: generating synthetic monthly series for reservoir studies
#
# **Data:** 40 years of monthly rainfall at De Bilt, and daily streamflow.

# %%
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
mr = k["Rain"].resample("MS").sum()
fv = pd.read_csv(DATA + "camels-us/basin-02064000.csv", index_col="Date", parse_dates=True).loc["2000":"2002", "Flow"]

# %% [markdown]
# ## 1. Autocorrelation: how long does a catchment remember?
# The **autocorrelation function** (ACF) is the correlation of a series with itself shifted by k steps. Daily flow has a slowly decaying ACF
# (groundwater memory); daily rainfall has almost none. The shaded band shows the 95 % limits for "no correlation".

# %%
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.4), layout="constrained")
plot_acf(k["Rain"].values, lags=30, ax=axes[0], title="Daily rainfall")
plot_acf(fv.values, lags=30, ax=axes[1], title="Daily flow")
plot_acf(np.log(fv.values), lags=30, ax=axes[2], title="log of daily flow")
for ax in axes: ax.set_xlabel("Lag (days)"); ax.title.set_fontsize(10)
axes[0].set_ylabel("Autocorrelation (-)")
plt.show()

# %% [markdown]
# ## 2. Stationarity
# A **stationary** series has a constant mean, variance and autocorrelation over time. Most time-series models assume it.
# - **ADF test**: H0 = "not stationary" (has a unit root). Small p → stationary.
# - **KPSS test**: H0 = "stationary". Small p → not stationary.
# Use both: if they agree, you can be confident.

# %%
import warnings; warnings.simplefilter("ignore")     # hide statsmodels' technical warnings in this lesson
def stationarity(x, name):
    adf_p = adfuller(x, autolag="AIC")[1]
    kpss_p = kpss(x, regression="c", nlags="auto")[1]
    print(f"{name:28s} ADF p = {adf_p:.3f} | KPSS p = {kpss_p:.3f}")

stationarity(mr.values, "Monthly rainfall")
stationarity(k["Evaporation"].resample("YS").sum().values, "Annual evaporation (trend)")

# %% [markdown]
# Monthly rainfall is stationary; annual evaporation, which has a trend (Lesson 9), is not according to KPSS.
#
# ## 3. Decomposition: trend + seasonal cycle + remainder
# **STL** (seasonal-trend decomposition using LOESS) splits a series into a smooth trend, a repeating seasonal pattern and the rest.

# %%
from statsmodels.tsa.seasonal import STL
me = k["Evaporation"].resample("MS").sum()
stl = STL(me, period=12, robust=True).fit()
fig, axes = plt.subplots(4, 1, figsize=(7.48, 5), sharex=True, layout="constrained")
for ax, (series, lab) in zip(axes, [(me, "Observed"), (stl.trend, "Trend"), (stl.seasonal, "Seasonal"), (stl.resid, "Remainder")]):
    ax.plot(series.index, series.values, lw=0.8, color=COLOURS[0]); ax.set_ylabel(lab, fontsize=9)
axes[-1].set_xlabel("Year"); fig.supylabel("Monthly evaporation (mm)", fontsize=10)
plt.show()

# %% [markdown]
# ## 4. AR models and the PACF
# An **autoregressive** model AR(p) says today's value is a weighted sum of the last p values plus noise: x_t = φ1 x_(t−1) + ... + ε_t.
# The **PACF** helps choose p: it cuts off after lag p for an AR(p) process.

# %%
annual_e = k["Evaporation"].resample("YS").sum()
fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.4), layout="constrained")
plot_acf(np.log(fv.values), lags=20, ax=axes[0], title="ACF, log daily flow")
plot_pacf(np.log(fv.values), lags=20, ax=axes[1], title="PACF, log daily flow", method="ywm")
for ax in axes: ax.set_xlabel("Lag (days)"); ax.title.set_fontsize(10)
plt.show()
ar = sm.tsa.AutoReg(np.log(fv.values), lags=2).fit()
print(ar.summary().tables[1])

# %% [markdown]
# ## 5. Seasonal ARIMA: forecasting monthly rainfall
# SARIMA(p,d,q)(P,D,Q,s) combines autoregression (p), differencing (d) and moving-average terms (q), and the same at the seasonal lag s = 12.
# We fit it on 1980–2016 and forecast 2017–2019, then compare with a simple benchmark: the **monthly climatology** (the average of each month).

# %%
train, test = mr.loc[:"2016"], mr.loc["2017":]
sar = sm.tsa.SARIMAX(train, order=(1, 0, 0), seasonal_order=(1, 0, 1, 12), trend="c").fit(disp=False)
fc = sar.get_forecast(len(test)); mean_fc = fc.predicted_mean; ci = fc.conf_int(alpha=0.05)
clim = train.groupby(train.index.month).mean(); clim_fc = test.index.month.map(clim)
rmse = lambda a, b: np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2))
print(f"Forecast error (RMSE): SARIMA {rmse(mean_fc, test):.1f} mm, monthly climatology {rmse(clim_fc, test):.1f} mm")
fig, ax = plt.subplots(figsize=(7.48, 2.6), layout="constrained")
ax.plot(mr.loc["2013":].index, mr.loc["2013":].values, color="black", lw=0.9, label="Observed")
ax.plot(mean_fc.index, mean_fc.values, color=COLOURS[3], label="SARIMA forecast")
ax.fill_between(mean_fc.index, ci.iloc[:, 0].clip(lower=0), ci.iloc[:, 1], color=COLOURS[3], alpha=0.2, lw=0, label="95% interval")
ax.set_xlabel("Date"); ax.set_ylabel("Monthly rainfall (mm)"); ax.legend(fontsize=8, ncols=3, loc="upper left")
plt.show()

# %% [markdown]
# Monthly rainfall in a maritime climate is hard to predict: SARIMA is no better than climatology, and the interval is wide. That is an honest,
# common result: **always compare a model with a simple benchmark**. For streamflow (with memory) these models do much better at short lead times.
#
# ## 6. The Thomas–Fiering model: synthetic monthly series
# Reservoir design needs many possible sequences of inflows, not just the one observed. The **Thomas–Fiering** model (1962) generates them,
# keeping each month's mean, standard deviation and the correlation between consecutive months:
#
# Q(j+1) = Q̄(j+1) + b(j) · (Q(j) − Q̄(j)) + t · s(j+1) · √(1 − r(j)²),  with b(j) = r(j) · s(j+1) / s(j)
#
# where t is a standard normal random number. Here we apply it to monthly rainfall; for reservoirs, apply it to monthly inflows (often after a log transform).

# %%
X = mr.values.reshape(-1, 12)                        # years × months
mu, sd = X.mean(axis=0), X.std(axis=0, ddof=1)
r = np.array([np.corrcoef(X[:, j], X[:, j + 1])[0, 1] for j in range(11)] + [np.corrcoef(X[:-1, 11], X[1:, 0])[0, 1]])
def thomas_fiering(n_years, seed=0):
    rng = np.random.default_rng(seed); out = np.zeros(n_years * 12); q = mu[0]
    for i in range(n_years * 12):
        j, jn = (i - 1) % 12, i % 12
        b = r[j] * sd[jn] / sd[j]
        q = mu[jn] + b * (q - mu[j]) + rng.standard_normal() * sd[jn] * np.sqrt(1 - r[j] ** 2) if i else mu[0]
        out[i] = max(q, 0)                             # rainfall cannot be negative
    return out.reshape(-1, 12)
S = thomas_fiering(1000)
check = pd.DataFrame({"Observed mean": mu, "Synthetic mean": S.mean(axis=0), "Observed std": sd, "Synthetic std": S.std(axis=0)},
                     index=list("JFMAMJJASOND")).round(1)
check.T

# %% [markdown]
# The synthetic series keeps the monthly statistics, and gives 1000 years of possible sequences to test a reservoir's reliability.
#
# ## Exercises
# 1. Fit AR(1), AR(2) and AR(3) to the log of daily flow and compare their AIC. Which order would you choose?
# 2. Try SARIMA with `order=(0,0,0)` and the seasonal part only. Is it better or worse?
# 3. From the Thomas–Fiering output, estimate the probability that the June–August total is below 150 mm, and compare with the observed share of years.
