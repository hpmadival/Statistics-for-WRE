# %% [markdown]
# # Lesson 4: Frequency analysis of extremes (floods and extreme rainfall)
# ## What you will learn
# - Two ways to sample extremes: **annual maximum series (AMS)** and **peaks over threshold (POT)**
# - Plotting positions (Weibull, Gringorten, Cunnane) and empirical return periods
# - Fitting Gumbel, GEV and Log-Pearson III to the AMS (by L-moments and maximum likelihood)
# - The **generalised Pareto distribution (GPD)** for POT, and choosing a threshold
# - Confidence intervals for design values by the **bootstrap**
# - A frequency table ready for a report
#
# **Data:** 40 years (1980–2019) of daily rainfall at De Bilt. The same steps apply to annual peak floods from a CWC gauge or CAMELS-IND.

# %%
from scipy import stats
from lmoments3 import distr
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
rain = k["Rain"]
ams = rain.resample("YS").max(); ams.index = ams.index.year
n = len(ams)
print(f"{n} annual maxima, from {ams.min():.1f} to {ams.max():.1f} mm")

# %% [markdown]
# ## 1. Before fitting: check the assumptions
# Frequency analysis assumes the annual maxima are **independent** and **identically distributed** (no trend, no change).
# Quick checks: the lag-1 autocorrelation should be near 0, and there should be no clear trend (Lesson 9 tests trends properly).

# %%
r1 = np.corrcoef(ams.values[:-1], ams.values[1:])[0, 1]
print(f"Lag-1 autocorrelation of the AMS: {r1:.2f} (values within about ±{2 / np.sqrt(n):.2f} are not significant)")

# %% [markdown]
# ## 2. Plotting positions
# Rank the AMS from largest (m = 1) to smallest. The exceedance probability of rank m is estimated by a **plotting position**:
#
# | Name | Formula | Use |
# |---|---|---|
# | Weibull | m / (n + 1) | simple, unbiased for any distribution's probabilities |
# | Gringorten | (m − 0.44) / (n + 0.12) | recommended for Gumbel and GEV |
# | Cunnane | (m − 0.4) / (n + 0.2) | a good general compromise |

# %%
srt = np.sort(ams.values)[::-1]; m = np.arange(1, n + 1)
pp = pd.DataFrame({"Rank": m, "Rainfall (mm)": srt,
                   "Weibull T (years)": (n + 1) / m, "Gringorten T (years)": (n + 0.12) / (m - 0.44), "Cunnane T (years)": (n + 0.2) / (m - 0.4)})
pp.head(6).round(1)

# %% [markdown]
# The largest value is a "41-year" event by Weibull but a "72-year" event by Gringorten: for the largest values, the choice matters.
#
# ## 3. Fitting the AMS
# We fit three distributions by **L-moments** (robust, recommended for short records) and compare with **maximum likelihood**.
# For Log-Pearson III we fit a Pearson III to log10 of the data.

# %%
T = np.array([2, 5, 10, 25, 50, 100, 200])
P = 1 - 1 / T
fits = {}
g = distr.gum.lmom_fit(ams.values); fits["Gumbel (L-moments)"] = stats.gumbel_r.ppf(P, g["loc"], g["scale"])
v = distr.gev.lmom_fit(ams.values); fits["GEV (L-moments)"] = stats.genextreme.ppf(P, v["c"], v["loc"], v["scale"])
v_ml = stats.genextreme.fit(ams.values, v["c"], loc=v["loc"], scale=v["scale"]); fits["GEV (max. likelihood)"] = stats.genextreme.ppf(P, *v_ml)
lp = distr.pe3.lmom_fit(np.log10(ams.values)); fits["Log-Pearson III (L-moments)"] = 10 ** stats.pearson3.ppf(P, lp["skew"], lp["loc"], lp["scale"])
table = pd.DataFrame(fits, index=pd.Index(T, name="Return period (years)")).round(1)
print(f"GEV shape (SciPy c) by L-moments: {v['c']:.3f}  (c < 0 means a heavy upper tail)")
table

# %% [markdown]
# ## 4. The frequency plot
# The x-axis is the Gumbel reduced variate y = −ln(−ln(1 − 1/T)); return periods are written on top.

# %%
yv = lambda Tr: -np.log(-np.log(1 - 1 / Tr))
Tl = np.logspace(np.log10(1.05), np.log10(300), 200); Pl = 1 - 1 / Tl
Tg = (n + 0.12) / (m - 0.44)
fig, ax = plt.subplots(figsize=(4.5, 3.4), layout="constrained")
ax.plot(yv(Tg), srt, "o", mfc="white", mec="black", ms=4, label="Observed (Gringorten)")
ax.plot(yv(Tl), stats.gumbel_r.ppf(Pl, g["loc"], g["scale"]), "--", label="Gumbel")
ax.plot(yv(Tl), stats.genextreme.ppf(Pl, v["c"], v["loc"], v["scale"]), label="GEV")
ax.plot(yv(Tl), 10 ** stats.pearson3.ppf(Pl, lp["skew"], lp["loc"], lp["scale"]), ":", lw=1.8, label="Log-Pearson III")
top = ax.secondary_xaxis("top", functions=(lambda a: a, lambda a: a))
top.set_xticks(yv(np.array([2, 5, 10, 25, 50, 100, 200])), ["2", "5", "10", "25", "50", "100", "200"]); top.set_xlabel("Return period (years)")
ax.set_xlabel("Gumbel reduced variate (-)"); ax.set_ylabel("Annual maximum daily rainfall (mm)"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 5. How uncertain is the 100-year value? The bootstrap
# Resample the 40 values **with replacement** many times, refit, and look at the spread of the 100-year value.
# The 2.5 % and 97.5 % percentiles give a 95 % confidence interval. It is usually wide: this is the honest message to give a designer.

# %%
rng = np.random.default_rng(42)
boot = []
for _ in range(1000):
    s = rng.choice(ams.values, n, replace=True)
    pb = distr.gev.lmom_fit(s)
    boot.append(stats.genextreme.ppf(0.99, pb["c"], pb["loc"], pb["scale"]))
boot = np.array(boot)
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"GEV 100-year daily rainfall: {table.loc[100, 'GEV (L-moments)']:.1f} mm, 95% confidence interval {lo:.1f} to {hi:.1f} mm")

# %% [markdown]
# ## 6. Peaks over threshold (POT) and the generalised Pareto distribution
# The AMS keeps only one value per year and throws away the second-largest storm of a wet year. **POT** keeps every independent
# event above a high threshold u, so it uses more information. The excesses (x − u) follow a **generalised Pareto distribution (GPD)**.
#
# Steps:
# 1. Choose a threshold (here we try several and check that the GPD shape is stable).
# 2. Keep only **independent** peaks: at least 3 days apart.
# 3. Fit the GPD to the excesses; with λ = average number of events per year, the T-year value is
#    x_T = u + GPD quantile at probability 1 − 1/(λT).

# %%
def decluster(series, u, gap=3):
    exc = series[series > u]
    peaks, last = [], None
    for t, val in exc.items():
        if last is None or (t - last).days > gap:
            peaks.append((t, val))
        elif val > peaks[-1][1]:
            peaks[-1] = (t, val)
        last = t
    return pd.Series(dict(peaks))

rows = []
for u in [15, 18, 20, 22, 25]:
    pk = decluster(rain, u)
    c, loc, scale = stats.genpareto.fit(pk.values - u, floc=0)
    lam = len(pk) / n
    rows.append({"Threshold (mm)": u, "Events": len(pk), "Events per year": lam, "GPD shape": c,
                 "100-year value (mm)": u + stats.genpareto.ppf(1 - 1 / (lam * 100), c, 0, scale)})
pot = pd.DataFrame(rows).round(2)
pot

# %% [markdown]
# A good threshold is one above which the shape parameter and the 100-year value stay about the same, with enough events (about 2–5 per year).
#
# ## 7. Reporting
# Report: the data and period, how extremes were sampled (AMS or POT and threshold), the distribution and fitting method,
# the goodness of fit, and the **design value with its confidence interval**. For example:
#
# > The 100-year daily rainfall at De Bilt, from a GEV distribution fitted by L-moments to 40 annual maxima (1980–2019),
# > is X mm (95 % bootstrap confidence interval Y–Z mm).
#
# ## Exercises
# 1. Add the log-normal distribution (fit `stats.lognorm` with `floc=0`) to the table and plot.
# 2. Make the AMS of **2-day** rainfall (`rain.rolling(2).sum()`) and compare its 100-year value with the 1-day value.
# 3. Repeat the bootstrap with the Gumbel distribution. Is its interval narrower? Why can a 2-parameter distribution look "more certain" but be wrong?
