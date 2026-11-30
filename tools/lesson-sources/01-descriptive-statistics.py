# %% [markdown]
# # Lesson 1: Descriptive statistics
# ## What you will learn
# - Measures of the centre: mean, median, mode
# - Measures of spread: range, variance, standard deviation, coefficient of variation, interquartile range
# - Measures of shape: skewness and kurtosis
# - Percentiles and quantiles (Q95, Q5 and why the names confuse people)
# - Robust statistics that are not fooled by one extreme value
# - Writing a summary table for a report
#
# **Data:** 40 years of daily rainfall at De Bilt and three years of daily streamflow.

# %%
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
fv = pd.read_csv(DATA + "camels-us/basin-02064000.csv", index_col="Date", parse_dates=True).loc["2000":"2002"]
annual = k["Rain"].resample("YS").sum(); annual.index = annual.index.year
print(annual.head())

# %% [markdown]
# ## 1. The centre
# - **Mean** x̄ = Σx / n: the balance point. Sensitive to extreme values.
# - **Median**: the middle value when sorted. Half the values are below it. Not affected by extremes.
# - **Mode**: the most common value (for continuous data, the peak of the histogram).
#
# Let us calculate them by hand first, then with numpy/pandas.

# %%
x = annual.values
n = len(x)
mean_hand = x.sum() / n
srt = np.sort(x)
median_hand = (srt[n // 2 - 1] + srt[n // 2]) / 2 if n % 2 == 0 else srt[n // 2]
print(f"Mean:   by hand {mean_hand:.1f} mm   numpy {np.mean(x):.1f} mm")
print(f"Median: by hand {median_hand:.1f} mm   numpy {np.median(x):.1f} mm")

# %% [markdown]
# For **annual** rainfall the mean and median are close: annual totals are nearly symmetric.
# For **daily** flow they are very different:

# %%
q = fv["Flow"]
print(f"Daily flow: mean {q.mean():.3f}, median {q.median():.3f} mm/day  →  mean is {q.mean() / q.median():.1f} times the median")

# %% [markdown]
# A few floods pull the mean up. For skewed data **report the median** (or both).
#
# ## 2. The spread
# - **Variance** s² = Σ(x − x̄)² / (n − 1). We divide by n − 1 (not n) for a sample, because the sample mean is itself estimated.
# - **Standard deviation** s = √s², in the same units as the data.
# - **Coefficient of variation** CV = s / x̄ (no units). Lets you compare variability of rivers of different size.
# - **Interquartile range** IQR = Q75 − Q25: the spread of the middle half. Robust.

# %%
var_hand = ((x - x.mean()) ** 2).sum() / (n - 1)
print(f"Variance: by hand {var_hand:.0f}, numpy {np.var(x, ddof=1):.0f} mm²   (ddof=1 means divide by n − 1)")
print(f"Standard deviation: {np.std(x, ddof=1):.1f} mm")
print(f"CV of annual rainfall: {np.std(x, ddof=1) / x.mean():.3f}")
print(f"CV of daily flow:      {q.std() / q.mean():.3f}")
q25, q75 = np.percentile(x, [25, 75])
print(f"IQR of annual rainfall: {q75 - q25:.0f} mm  (from {q25:.0f} to {q75:.0f})")

# %% [markdown]
# **Careful:** `pandas.Series.std()` uses n − 1 by default, but `numpy.std()` uses n unless you write `ddof=1`.
#
# ## 3. The shape: skewness and kurtosis
# - **Skewness** g = (1/n) Σ((x − x̄)/s)³ (with a small-sample correction). 0 = symmetric, > 0 = long right tail (typical for rainfall and floods).
# - **Kurtosis**: how heavy the tails are. `scipy` reports **excess** kurtosis (0 for a normal distribution).
#
# Skewness is central in flood frequency analysis: the Log-Pearson III method (used by CWC and in the USA) needs the skewness of log flows.

# %%
from scipy import stats
for name, data in [("Annual rainfall", x), ("Daily rainfall (wet days)", k.loc[k["Rain"] >= 1, "Rain"].values), ("Daily flow", q.values)]:
    print(f"{name:27s} skewness {stats.skew(data, bias=False):5.2f}   excess kurtosis {stats.kurtosis(data, bias=False):6.2f}")

# %% [markdown]
# ## 4. Percentiles and flow quantiles
# The p-th **percentile** is the value below which p % of the data fall. Hydrologists name flows by the **exceedance** percentage:
# - **Q95** = flow exceeded 95 % of the time = the **5th percentile** (a low flow)
# - **Q5** = flow exceeded 5 % of the time = the **95th percentile** (a high flow)
#
# This naming confuses everyone. Always define it in your report.

# %%
for name, p in [("Q95 (low flow)", 5), ("Q50 (median)", 50), ("Q5 (high flow)", 95)]:
    print(f"{name:16s} = {np.percentile(q, p):.3f} mm/day  (the {p}th percentile)")

# %% [markdown]
# There are several ways to compute a percentile from a sample (`method=` in numpy). For large samples they agree; for small ones they
# differ a little. Hydrology uses plotting positions for this (Lesson 4).
#
# ## 5. Robust statistics
# One wrong value (for example a typing error of 9999) can ruin the mean and standard deviation. Robust measures do not care:
# - median instead of mean
# - IQR or **MAD** (median absolute deviation) instead of standard deviation
# - L-moments (Lesson 3) instead of ordinary moments

# %%
bad = x.copy(); bad[5] = 9999
for label, data in [("Clean", x), ("One error", bad)]:
    mad = stats.median_abs_deviation(data, scale="normal")
    print(f"{label:10s} mean {data.mean():7.1f}  std {data.std(ddof=1):7.1f}  |  median {np.median(data):6.1f}  MAD {mad:6.1f}")

# %% [markdown]
# ## 6. The five-number summary and the box plot
# Minimum, Q25, median, Q75, maximum. A box plot draws exactly this (with whiskers to 1.5 × IQR, and points beyond as outliers).

# %%
monthly = k["Rain"].resample("MS").sum()
by_month = [monthly[monthly.index.month == m].values for m in range(1, 13)]
fig, ax = plt.subplots(figsize=(5.5, 3), layout="constrained")
ax.boxplot(by_month, tick_labels=list("JFMAMJJASOND"), medianprops=dict(color="black"))
ax.set_xlabel("Month"); ax.set_ylabel("Monthly rainfall (mm)")
plt.show()

# %% [markdown]
# ## 7. A summary table for a report
# `describe()` gives most of it; we add the statistics hydrologists expect and give clean names.

# %%
def summary(s, unit):
    s = s.dropna()
    return pd.Series({"Number of values": len(s), f"Mean ({unit})": s.mean(), f"Median ({unit})": s.median(),
                      f"Standard deviation ({unit})": s.std(), "Coefficient of variation (-)": s.std() / s.mean(),
                      "Skewness (-)": stats.skew(s, bias=False), f"Minimum ({unit})": s.min(), f"Maximum ({unit})": s.max(),
                      f"25th percentile ({unit})": s.quantile(0.25), f"75th percentile ({unit})": s.quantile(0.75)})

table = pd.concat({"Annual rainfall": summary(annual, "mm"), "Annual evaporation":
                   summary(k["Evaporation"].resample("YS").sum(), "mm")}, axis=1)
table.index = [i.replace("(mm)", "").strip() for i in table.index]
table.round(2)

# %% [markdown]
# ## Exercises
# 1. Compute the CV of daily flow for all four CAMELS catchments. Which is the most variable? Does it match the flashiness you see in a hydrograph?
# 2. Compute the median and MAD of monthly rainfall for each month. Which month is the most variable relative to its median?
# 3. Show that the skewness of the **log** of daily flow is much smaller than that of the flow itself. Why does this matter for fitting distributions?
#
# <details><summary>Show the answers</summary>
#
# ```python
# for g in ["01022500", "01547700", "02064000", "03015500"]:
#     f = pd.read_csv(DATA + f"camels-us/basin-{g}.csv", index_col="Date", parse_dates=True)["Flow"].dropna()
#     print(g, round(f.std() / f.mean(), 2))
#
# mm = monthly.groupby(monthly.index.month).agg(["median", lambda v: stats.median_abs_deviation(v, scale="normal")])
# mm.columns = ["Median", "MAD"]; mm["MAD / median"] = mm["MAD"] / mm["Median"]; print(mm.round(2))
#
# print(stats.skew(q), stats.skew(np.log(q)))
# # Log-transforming makes skewed data closer to normal, so simpler distributions fit better.
# ```
# </details>
