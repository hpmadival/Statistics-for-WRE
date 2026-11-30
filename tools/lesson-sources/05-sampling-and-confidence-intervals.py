# %% [markdown]
# # Lesson 5: Sampling, the central limit theorem and confidence intervals
# ## What you will learn
# - Why a statistic computed from a sample (a mean, a Q95) is uncertain: the **sampling distribution**
# - The **central limit theorem**: why means are close to normal even when data are skewed
# - The standard error and the 95 % confidence interval of a mean (with the t distribution)
# - **Bootstrap** confidence intervals for anything (median, Q95, BFI)
# - Why autocorrelated data have fewer **effective** independent values than you think
# - How many years of data do I need?

# %%
from scipy import stats
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
annual = k["Rain"].resample("YS").sum().values
fv = pd.read_csv(DATA + "camels-us/basin-02064000.csv", index_col="Date", parse_dates=True).loc["2000":"2002"]["Flow"]

# %% [markdown]
# ## 1. The sampling distribution: an experiment
# Pretend the 40 annual totals are the whole "population". Draw many random samples of 5, 10 or 20 years (with replacement), compute the mean annual
# rainfall of each, and look at how the means spread. That spread is the **sampling distribution of the mean**.

# %%
rng = np.random.default_rng(0)
for size in [5, 10, 20]:
    means = [rng.choice(annual, size, replace=True).mean() for _ in range(2000)]
    print(f"Samples of {size:2d} years: means spread with standard deviation {np.std(means):5.1f} mm "
          f"(theory: s/√n = {annual.std(ddof=1) / np.sqrt(size):5.1f} mm)")

# %% [markdown]
# The spread shrinks like 1/√n: four times more data halves the uncertainty. This spread is the **standard error** SE = s / √n.
#
# ## 2. The central limit theorem (CLT)
# Daily rainfall is very skewed. But the **mean** of many days is close to normal. That is the CLT, and it is why normal-based
# confidence intervals work for means, even of skewed data, once n is large enough.

# %%
daily = k["Rain"].values
fig, axes = plt.subplots(1, 4, figsize=(7.48, 2.0), layout="constrained")
for ax, size in zip(axes, [1, 5, 30, 365]):
    means = [rng.choice(daily, size).mean() for _ in range(3000)]
    ax.hist(means, bins=40, color=COLOURS[0], density=True)
    ax.set_title(f"Mean of {size} day{'s' if size > 1 else ''}", fontsize=9); ax.set_yticks([])
    ax.set_xlabel("Rainfall (mm/day)", fontsize=8)
plt.show()

# %% [markdown]
# ## 3. Confidence interval of a mean
# 95 % CI = x̄ ± t(0.975, n−1) · s / √n. We use the **t distribution** (not 1.96 from the normal) because s is itself estimated;
# for small n the t value is larger, so the interval is wider.
#
# **Meaning:** if we repeated the whole study many times, 95 % of such intervals would contain the true mean.

# %%
n = len(annual); xbar = annual.mean(); se = annual.std(ddof=1) / np.sqrt(n)
tcrit = stats.t.ppf(0.975, n - 1)
print(f"Mean annual rainfall {xbar:.0f} mm, SE {se:.1f} mm, t = {tcrit:.3f}")
print(f"95% CI by hand: {xbar - tcrit * se:.0f} to {xbar + tcrit * se:.0f} mm")
print("95% CI by scipy:", np.round(stats.t.interval(0.95, n - 1, loc=xbar, scale=se)))

# %% [markdown]
# ## 4. The bootstrap: confidence intervals for anything
# There is no simple formula for the CI of a median, a Q95 or a baseflow index. The bootstrap needs none:
# resample the data with replacement, recompute the statistic many times, and take percentiles. `scipy.stats.bootstrap` does it.

# %%
res = stats.bootstrap((annual,), np.median, confidence_level=0.95, n_resamples=5000, random_state=1, method="BCa")
print(f"Median annual rainfall {np.median(annual):.0f} mm, 95% bootstrap CI {res.confidence_interval.low:.0f} to {res.confidence_interval.high:.0f} mm")

# %% [markdown]
# ## 5. Careful: autocorrelated data (the block bootstrap)
# Daily flows are strongly autocorrelated, so 1096 days do **not** carry 1096 independent pieces of information.
# Resampling single days would make the interval far too narrow. Resample **blocks** (for example whole months) instead.

# %%
q95 = lambda a: np.percentile(a, 5)
naive = stats.bootstrap((fv.values,), q95, n_resamples=2000, random_state=1, method="percentile").confidence_interval
blocks = [g.values for _, g in fv.groupby(fv.index.to_period("M"))]
bs = []
for _ in range(2000):
    pick = rng.integers(0, len(blocks), len(blocks))
    bs.append(q95(np.concatenate([blocks[i] for i in pick])))
print(f"Q95 low flow {q95(fv.values):.3f} mm/day")
print(f"  95% CI, resampling single days (wrong): {naive.low:.3f} to {naive.high:.3f}")
print(f"  95% CI, resampling whole months:        {np.percentile(bs, 2.5):.3f} to {np.percentile(bs, 97.5):.3f}")

# %% [markdown]
# ## 6. Effective sample size
# With lag-1 autocorrelation r1, the number of effectively independent values is roughly n_eff = n (1 − r1) / (1 + r1).

# %%
r1 = fv.autocorr(1)
print(f"Daily flow: n = {len(fv)}, lag-1 autocorrelation {r1:.2f}, effective n ≈ {len(fv) * (1 - r1) / (1 + r1):.0f}")

# %% [markdown]
# ## 7. How many years do I need?
# To estimate the mean within ±E with 95 % confidence: n ≈ (1.96 · s / E)². With the CV of annual rainfall:

# %%
s = annual.std(ddof=1)
for E in [100, 50, 25]:
    print(f"To know mean annual rainfall within ±{E} mm: about {(1.96 * s / E) ** 2:.0f} years")

# %% [markdown]
# For extremes (the 100-year flood) far more data are needed. This is why **regional** frequency analysis pools several stations.
#
# ## Exercises
# 1. Bootstrap a 95 % CI for the **coefficient of variation** of annual rainfall.
# 2. Use the block bootstrap with blocks of 7 days and of 90 days. How does the interval for Q95 change?
# 3. Compute the 95 % CI of mean annual **evaporation** for 1980–1999 and for 2000–2019. Do the intervals overlap? (Lesson 6 tests this properly.)
