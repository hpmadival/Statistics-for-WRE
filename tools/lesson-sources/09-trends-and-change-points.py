# %% [markdown]
# # Lesson 9: Trends and change points
# ## What you will learn
# - The difference between a gradual **trend** and a sudden **change point**
# - The Mann–Kendall test and Sen's slope with `pymannkendall`
# - Why autocorrelation gives false trends, and the corrections (Hamed–Rao, Yue–Wang, pre-whitening)
# - The seasonal Mann–Kendall test for monthly data
# - Change-point tests with `pyhomogeneity`: Pettitt, standard normal homogeneity test (SNHT), Buishand
# - The classic example: the River Nile at Aswan, 1871–1970
#
# Trend and change-point analysis appear in almost every Indian rainfall and streamflow paper. Doing it carefully matters.

# %%
import pymannkendall as mk
import pyhomogeneity as hg
import statsmodels.api as sm
nile = sm.datasets.nile.load_pandas().data.astype({"year": int}).set_index("year")["volume"]      # 10⁸ m³ per year
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
ann = k[["Rain", "Evaporation"]].resample("YS").sum(); ann.index = ann.index.year

fig, ax = plt.subplots(figsize=(7.48, 2.4), layout="constrained")
ax.plot(nile.index, nile.values, "-o", ms=2.5, lw=0.8, color=COLOURS[0])
ax.set_xlabel("Year"); ax.set_ylabel("Annual flow (10⁸ m³)")
plt.show()

# %% [markdown]
# ## 1. The Mann–Kendall test, in plain words
# Compare every pair of years: +1 if the later value is larger, −1 if smaller. Sum them all: **S**. If there is no trend, S is near 0.
# The test uses only the **order** of values, so it works for skewed data and is not upset by outliers.
# **Sen's slope** is the median of the slopes between all pairs: a robust size of the trend.

# %%
for name, series in [("De Bilt rainfall", ann["Rain"]), ("De Bilt evaporation", ann["Evaporation"]), ("Nile flow", nile)]:
    r = mk.original_test(series.values)
    print(f"{name:20s} trend: {r.trend:11s} p = {r.p:.4f}  Sen's slope = {r.slope:+.2f} per year  Kendall's tau = {r.Tau:+.2f}")

# %% [markdown]
# ## 2. Autocorrelation creates false trends
# The Mann–Kendall test assumes **independent** values. If wet years tend to follow wet years (positive autocorrelation), the test finds
# "significant" trends too often. Check the lag-1 autocorrelation and use a corrected test when it is clearly positive.

# %%
from statsmodels.tsa.stattools import acf
for name, series in [("Evaporation", ann["Evaporation"]), ("Nile flow", nile)]:
    print(f"{name:12s} lag-1 autocorrelation = {acf(series.values, nlags=1)[1]:.2f}")
rows = []
for test in ["original_test", "hamed_rao_modification_test", "yue_wang_modification_test", "pre_whitening_modification_test", "trend_free_pre_whitening_modification_test"]:
    r = getattr(mk, test)(nile.values)
    rows.append({"Test": test.replace("_", " ").replace("test", "").strip().capitalize(), "Trend": r.trend, "p-value": round(r.p, 4),
                 "Sen's slope": round(r.slope, 2)})
pd.DataFrame(rows)

# %% [markdown]
# Here the conclusion holds for every version. When the original test and the corrected tests disagree, **report the corrected one**.
#
# ## 3. Monthly data: the seasonal Mann–Kendall test
# Monthly data have a strong seasonal cycle. The seasonal test runs Mann–Kendall **within each month** (January with January...) and
# combines the results, so the seasonal cycle does not hide or fake a trend.

# %%
monthly_e = k["Evaporation"].resample("MS").sum()
r = mk.seasonal_test(monthly_e.values, period=12)
print(f"Seasonal Mann–Kendall on monthly evaporation: {r.trend}, p = {r.p:.2e}, Sen's slope = {r.slope:.2f} mm/month per year")
per_month = pd.DataFrame([{"Month": m_, "Sen's slope (mm per year)": mk.original_test(monthly_e[monthly_e.index.month == m_].values).slope,
                           "p-value": mk.original_test(monthly_e[monthly_e.index.month == m_].values).p} for m_ in range(1, 13)]).set_index("Month")
per_month.round(3).T

# %% [markdown]
# ## 4. Change points: a sudden shift
# A **change point** is a year after which the mean jumps (a new dam, a change of gauge, a land-use change, or a climate shift).
# The Nile is the textbook case: the flow dropped around 1898 (the start of the Aswan dam works and a drier period).
#
# - **Pettitt test**: rank-based (non-parametric), finds the most likely single change point.
# - **SNHT** (standard normal homogeneity test): sensitive to shifts near the start or end of a record.
# - **Buishand range test**: sensitive to shifts in the middle.
# Agreement between tests makes the result convincing.

# %%
res = {"Pettitt": hg.pettitt_test(nile.values), "SNHT": hg.snht_test(nile.values), "Buishand range": hg.buishand_range_test(nile.values)}
for name, r in res.items():
    print(f"{name:15s} change: {bool(r.h)}  year: {nile.index[r.cp]}  p = {r.p:.4f}  mean before {r.avg.mu1:.0f}, after {r.avg.mu2:.0f}")

# %%
cp = res["Pettitt"].cp
fig, ax = plt.subplots(figsize=(7.48, 2.6), layout="constrained")
ax.plot(nile.index, nile.values, "-o", ms=2.5, lw=0.8, color="0.4", label="Annual flow")
ax.hlines(res["Pettitt"].avg.mu1, nile.index[0], nile.index[cp], color=COLOURS[3], lw=2, label="Mean before and after")
ax.hlines(res["Pettitt"].avg.mu2, nile.index[cp], nile.index[-1], color=COLOURS[3], lw=2)
ax.axvline(nile.index[cp], color="black", ls="--", lw=0.8); ax.text(nile.index[cp] + 1, nile.max(), f"Change point {nile.index[cp]}", va="top", fontsize=9)
ax.set_xlabel("Year"); ax.set_ylabel("Annual flow (10⁸ m³)"); ax.legend(loc="lower left", fontsize=8)
plt.show()

# %% [markdown]
# ## 5. Trend or change point?
# A step change can make Mann–Kendall report a "trend". Test the parts separately: is there still a trend **before** and **after** the change?

# %%
for label, part in [("1871–" + str(nile.index[cp]), nile.iloc[:cp + 1]), (str(nile.index[cp] + 1) + "–1970", nile.iloc[cp + 1:])]:
    r = mk.original_test(part.values)
    print(f"Nile {label}: trend {r.trend}, p = {r.p:.3f}")

# %% [markdown]
# No trend within either part: the Nile record is better described as a **step change**, not a steady decline. Reporting a "trend" would be wrong.
#
# ## 6. A reporting checklist
# 1. Plot the series first.
# 2. Check autocorrelation; use a corrected Mann–Kendall test when it is positive.
# 3. Give Sen's slope with units and the p-value, and say which test version you used.
# 4. Test for change points too; check whether a "trend" is really a step.
# 5. Remember record length: 30 years cannot separate a trend from a multi-decadal cycle.
# 6. With many stations, account for multiple testing (Lesson 6) and for spatial correlation between stations.
#
# ## Exercises
# 1. Run Pettitt and Mann–Kendall on the annual **evaporation** at De Bilt. Is it a step or a trend?
# 2. Apply the seasonal Mann–Kendall test to monthly **rainfall**. Which months show the largest Sen's slope?
# 3. Simulate 1000 random series of 40 values with lag-1 autocorrelation 0.4 (`x[t] = 0.4 x[t−1] + noise`) and no trend. How often does the
#    original Mann–Kendall test find a trend? And the Hamed–Rao test?
