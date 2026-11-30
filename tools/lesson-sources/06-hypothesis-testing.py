# %% [markdown]
# # Lesson 6: Hypothesis testing
# ## What you will learn
# - The logic of a test: null hypothesis, test statistic, p-value, significance level
# - Type I and type II errors, and statistical power
# - Comparing two periods: the t-test (parametric) and the Mann–Whitney U test (non-parametric)
# - Paired tests: comparing two values measured on the same units (here, the same years)
# - Comparing variability (Levene) and distributions (two-sample KS)
# - Categories: the chi-square test of independence
# - Many tests at once: the multiple-testing problem
#
# **Data:** 40 years at De Bilt split into 1980–1999 and 2000–2019; CAMELS catchments.

# %%
from scipy import stats
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
ann = k[["Rain", "Evaporation"]].resample("YS").sum(); ann.index = ann.index.year
early, late = ann.loc[1980:1999], ann.loc[2000:2019]
ann.groupby(ann.index >= 2000).mean().rename(index={False: "1980–1999", True: "2000–2019"}).round(0)

# %% [markdown]
# ## 1. The logic of a test, in plain words
# 1. **Null hypothesis H0**: nothing special is going on (for example, mean evaporation is the same in both periods).
# 2. Compute a **test statistic** that measures how far the data are from H0.
# 3. The **p-value** is the probability of a result at least this extreme **if H0 were true**.
# 4. If p < α (usually 0.05) we **reject** H0. If not, we **fail to reject** it, which is not the same as proving it true.
#
# | | H0 true | H0 false |
# |---|---|---|
# | Reject H0 | **Type I error** (false alarm), probability α | correct (probability = **power**) |
# | Do not reject | correct | **Type II error** (missed effect) |

# %% [markdown]
# ## 2. Two-sample t-test (Welch)
# Compares two means, assuming roughly normal data. Welch's version (`equal_var=False`) does not assume equal variances: use it by default.

# %%
for var in ["Rain", "Evaporation"]:
    t, p = stats.ttest_ind(late[var], early[var], equal_var=False)
    print(f"{var:12s} difference {late[var].mean() - early[var].mean():+6.1f} mm/year,  t = {t:5.2f},  p = {p:.4f}")

# %% [markdown]
# ## 3. Mann–Whitney U test (non-parametric)
# Uses **ranks**, so it needs no normality and is not upset by outliers. It tests whether values from one group tend to be larger.
# For skewed hydrological data (floods, low flows) prefer it.

# %%
for var in ["Rain", "Evaporation"]:
    u, p = stats.mannwhitneyu(late[var], early[var], alternative="two-sided")
    print(f"{var:12s} Mann–Whitney U = {u:.0f}, p = {p:.4f}")

# %% [markdown]
# **Conclusion:** evaporation is significantly higher in 2000–2019 (both tests agree); rainfall shows no significant change.
#
# ## 4. Effect size: significant is not the same as important
# Always report **how big** the difference is, with a confidence interval, not only the p-value.

# %%
diff = late["Evaporation"].mean() - early["Evaporation"].mean()
se = np.sqrt(late["Evaporation"].var() / 20 + early["Evaporation"].var() / 20)
tc = stats.t.ppf(0.975, 38)
print(f"Evaporation increased by {diff:.0f} mm/year (95% CI {diff - tc * se:.0f} to {diff + tc * se:.0f}), "
      f"that is {diff / early['Evaporation'].mean():.1%} of the 1980–1999 mean")

# %% [markdown]
# ## 5. Paired test: two values measured in the same year
# Is summer (June–August) a water-deficit season at De Bilt, that is, is evaporation larger than rainfall? Each year gives **both**
# values, so we compare the **differences** year by year with a paired t-test, or the **Wilcoxon signed-rank** test (non-parametric).

# %%
summer = k[k.index.month.isin([6, 7, 8])].groupby(k[k.index.month.isin([6, 7, 8])].index.year)[["Rain", "Evaporation"]].sum()
diff_s = summer["Evaporation"] - summer["Rain"]
print(f"Summer evaporation minus rainfall: mean {diff_s.mean():.0f} mm, positive in {(diff_s > 0).sum()} of {len(diff_s)} years")
print(f"Paired t-test p = {stats.ttest_rel(summer['Evaporation'], summer['Rain']).pvalue:.2e}")
print(f"Wilcoxon signed-rank p = {stats.wilcoxon(summer['Evaporation'], summer['Rain']).pvalue:.2e}")
att = pd.read_csv(DATA + "camels-us/camels-us-attributes-671-basins.csv", dtype={"gauge_id": str}).dropna(subset=["baseflow_index", "aridity"])

# %% [markdown]
# ## 6. Did the variability change? Levene's test. Did the whole distribution change? Two-sample KS.

# %%
print(f"Levene test (rainfall variance): p = {stats.levene(early['Rain'], late['Rain']).pvalue:.3f}")
d1 = k.loc["1980":"1999", "Rain"]; d2 = k.loc["2000":"2019", "Rain"]
print(f"Two-sample KS on daily rainfall of wet days: p = {stats.ks_2samp(d1[d1 >= 1], d2[d2 >= 1]).pvalue:.3f}")

# %% [markdown]
# ## 7. Categories: the chi-square test of independence
# Is a catchment's flow regime (groundwater-fed or flashy) related to its climate (humid or dry)? Count catchments in each combination
# (a **contingency table**) and test whether the two are independent.

# %%
att["Climate"] = np.where(att["aridity"] < 1, "Humid", "Dry")
att["Regime"] = np.where(att["baseflow_index"] > 0.5, "Groundwater fed", "Flashy")
tab = pd.crosstab(att["Climate"], att["Regime"])
chi2, p, dof, expected = stats.chi2_contingency(tab)
print(tab, f"\nChi-square = {chi2:.1f}, degrees of freedom = {dof}, p = {p:.2e}")

# %% [markdown]
# ## 8. Power: how likely am I to detect a real change?
# With only 20 years per period, a small change is easy to miss. Simulation shows the power of the t-test for different true changes.

# %%
rng = np.random.default_rng(0); sd = ann["Rain"].std()
for change in [25, 50, 100, 150]:
    hits = sum(stats.ttest_ind(rng.normal(800, sd, 20), rng.normal(800 + change, sd, 20)).pvalue < 0.05 for _ in range(2000))
    print(f"True change {change:3d} mm/year → detected in {hits / 2000:.0%} of studies")

# %% [markdown]
# "No significant change" in annual rainfall may simply mean the record is too short to see one.
#
# ## 9. Many tests at once
# Test 100 stations at α = 0.05 and you expect about 5 "significant" results **by chance alone**. Corrections:
# Bonferroni (α / number of tests, strict) or the **false discovery rate** (Benjamini–Hochberg, often better in hydrology).

# %%
from statsmodels.stats.multitest import multipletests
p_random = np.array([stats.ttest_ind(rng.normal(0, 1, 20), rng.normal(0, 1, 20)).pvalue for _ in range(100)])
print("Significant before correction:", (p_random < 0.05).sum(), "of 100 (all are false: there is no real effect)")
print("After Benjamini–Hochberg:", multipletests(p_random, method="fdr_bh")[0].sum())

# %% [markdown]
# ## Choosing a test
# | Question | Normal data | Any data (non-parametric) |
# |---|---|---|
# | Two independent groups differ? | Welch t-test | Mann–Whitney U |
# | Same units measured twice (paired)? | paired t-test | Wilcoxon signed-rank |
# | More than two groups? | one-way ANOVA (`stats.f_oneway`) | Kruskal–Wallis (`stats.kruskal`) |
# | Variances differ? | F-test | Levene |
# | Distributions differ? | – | two-sample KS |
# | Categories related? | chi-square | Fisher's exact (small counts) |
#
# **Remember:** all these tests assume **independent** values. Daily hydrological data are not independent; use annual values,
# or the corrections in Lessons 5 and 9.
#
# ## Exercises
# 1. Test whether summer (June–August) rainfall differs between the two periods, with both the t-test and Mann–Whitney.
# 2. Use Kruskal–Wallis to test whether baseflow index differs between three aridity classes (< 0.75, 0.75–1.5, > 1.5).
# 3. Repeat the power simulation with 40 years per period. How much does the power improve for a 50 mm change?
