# %% [markdown]
# # Lesson 7: Correlation and simple regression
# ## What you will learn
# - Pearson, Spearman and Kendall correlation, and when to use each
# - Testing whether a correlation is significant
# - Simple linear regression with `statsmodels`: reading the full output table
# - The assumptions of regression, and residual diagnostics
# - Transformations (log–log) for power laws, and non-linear fitting with `curve_fit`
# - The recession relationship −dQ/dt = a·Qᵇ fitted three ways
#
# **Data:** 671 CAMELS catchments and daily streamflow.

# %%
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
att = pd.read_csv(DATA + "camels-us/camels-us-attributes-671-basins.csv", dtype={"gauge_id": str})
att = att.rename(columns={"p_mean": "Rain", "q_mean": "Flow", "aridity": "Aridity", "baseflow_index": "BFI", "runoff_ratio": "RunoffRatio",
                          "frac_snow": "Snow", "elev_mean": "Elevation"}).dropna(subset=["Rain", "Flow", "BFI"])
print(len(att), "catchments")

# %% [markdown]
# ## 1. Three correlation coefficients
# - **Pearson r**: strength of a **straight-line** relation. Sensitive to outliers.
# - **Spearman ρ**: Pearson on the **ranks**. Measures any monotonic (always rising or always falling) relation.
# - **Kendall τ**: based on agreeing pairs; robust, used in the Mann–Kendall trend test.

# %%
x, y = att["Rain"], att["Flow"]
for name, f in [("Pearson", stats.pearsonr), ("Spearman", stats.spearmanr), ("Kendall", stats.kendalltau)]:
    r, p = f(x, y)
    print(f"{name:9s} {r:.3f}   p = {p:.1e}")

# %% [markdown]
# ## 2. Is a correlation significant?
# For Pearson: t = r √(n − 2) / √(1 − r²) with n − 2 degrees of freedom. With 671 catchments even r = 0.08 is "significant",
# so also judge the **size**: r² is the share of variance explained.

# %%
n = len(att); r = np.corrcoef(att["Elevation"], att["BFI"])[0, 1]
t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
print(f"Elevation and BFI: r = {r:.3f}, t = {t:.2f}, p = {2 * stats.t.sf(abs(t), n - 2):.4f}, r² = {r**2:.3f}")

# %% [markdown]
# ## 3. Simple linear regression with statsmodels
# Model: Flow = β0 + β1 · Rain + error. `statsmodels` gives the full table: coefficients, standard errors, t, p, confidence intervals, R².

# %%
model = smf.ols("Flow ~ Rain", data=att).fit()
print(model.summary().tables[1])
print(f"R² = {model.rsquared:.3f}, residual standard error = {np.sqrt(model.scale):.3f} mm/day")

# %% [markdown]
# **Reading it:** each extra 1 mm/day of mean rainfall gives β1 mm/day more mean flow (the slope); the 95 % interval is in the last columns.
# The intercept is negative: below some rainfall, flow is near zero (evaporation takes it all), so a straight line is only an approximation.
#
# ## 4. Check the assumptions with residual plots
# Regression assumes: (1) a straight-line relation, (2) constant spread of residuals, (3) independent residuals, (4) roughly normal residuals.

# %%
res = model.resid; fit = model.fittedvalues
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.4), layout="constrained")
axes[0].scatter(att["Rain"], att["Flow"], s=4, color="0.5"); xs = np.linspace(att["Rain"].min(), att["Rain"].max(), 50)
axes[0].plot(xs, model.params["Intercept"] + model.params["Rain"] * xs, color=COLOURS[3]); axes[0].set_xlabel("Rain (mm/day)"); axes[0].set_ylabel("Flow (mm/day)")
axes[1].scatter(fit, res, s=4, color="0.5"); axes[1].axhline(0, color="black", lw=0.7); axes[1].set_xlabel("Fitted flow (mm/day)"); axes[1].set_ylabel("Residual (mm/day)")
sm.qqplot(res, line="s", ax=axes[2], markersize=2); axes[2].set_xlabel("Normal quantiles"); axes[2].set_ylabel("Residual quantiles")
for i, ax in enumerate(axes): ax.text(0.03, 0.95, f"({chr(97+i)})", transform=ax.transAxes, fontweight="bold", va="top")
plt.show()

# %% [markdown]
# (b) The spread grows with the fitted value (a funnel): **heteroscedasticity**. (c) The tails depart from the line.
# Formal tests: Breusch–Pagan for constant variance, Jarque–Bera for normality.

# %%
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
print(f"Breusch–Pagan p = {het_breuschpagan(res, model.model.exog)[1]:.1e} (small p: variance not constant)")
print(f"Jarque–Bera p = {jarque_bera(res)[1]:.1e} (small p: residuals not normal)")

# %% [markdown]
# ## 5. A transformation often helps: log–log regression
# Many hydrological relations are **power laws** (y = a·xᵇ). Taking logs makes them straight: log y = log a + b·log x.

# %%
d = att[(att["Flow"] > 0)].copy()
loglog = smf.ols("np.log(Flow) ~ np.log(Rain)", data=d).fit()
print(f"log–log: b = {loglog.params.iloc[1]:.2f} (95% CI {loglog.conf_int().iloc[1, 0]:.2f} to {loglog.conf_int().iloc[1, 1]:.2f}), R² = {loglog.rsquared:.3f}")
print(f"Breusch–Pagan p after log transform = {het_breuschpagan(loglog.resid, loglog.model.exog)[1]:.3f}")

# %% [markdown]
# The log transform reduces the funnel shape (plot the residuals to see it), but with 670 catchments the test still finds some
# non-constant spread: with large samples, tests detect even small departures. Judge with the plots as well as the p-values.
# Robust standard errors (`.fit(cov_type="HC3")`) give trustworthy confidence intervals when the spread is not constant.
#
# **Interpretation:** b is an **elasticity**: a 1 % rise in rainfall gives about b % more flow. Values above 1 are typical
# (streamflow amplifies rainfall changes).
#
# ## 6. Non-linear fitting: the recession curve three ways
# For −dQ/dt = a·Qᵇ we can (1) fit a line to log values, (2) fit the curve directly with non-linear least squares (`curve_fit`),
# or (3) fit a line to **binned medians**. They give different answers because they weight the points differently. Always say which you used.

# %%
from scipy.optimize import curve_fit
q = pd.read_csv(DATA + "camels-us/basin-01022500.csv", index_col="Date", parse_dates=True).loc["2000":"2002", "Flow"].values
X, Y = [], []
for t_ in range(3, len(q)):
    if q[t_] < q[t_ - 1] < q[t_ - 2] < q[t_ - 3] and q[t_] > 0:
        X.append((q[t_] + q[t_ - 1]) / 2); Y.append(q[t_ - 1] - q[t_])
X, Y = np.array(X), np.array(Y)
b1, la1 = np.polyfit(np.log(X), np.log(Y), 1)
(a2, b2), cov = curve_fit(lambda xx, a, b: a * xx ** b, X, Y, p0=[np.exp(la1), b1], maxfev=10000)
edges = np.logspace(np.log10(X.min()), np.log10(X.max()), 12); idx = np.digitize(X, edges)
bx = np.array([np.median(X[idx == i]) for i in range(1, 12) if (idx == i).sum() >= 4]); by = np.array([np.median(Y[idx == i]) for i in range(1, 12) if (idx == i).sum() >= 4])
b3, la3 = np.polyfit(np.log(bx), np.log(by), 1)
print(pd.DataFrame({"a": [np.exp(la1), a2, np.exp(la3)], "b": [b1, b2, b3]},
                   index=["Log–log least squares", "Non-linear least squares", "Binned medians"]).round(3))

# %% [markdown]
# Non-linear least squares is dominated by the largest values; log–log treats all scales equally; binned medians reduce the influence of
# the many noisy low-flow points.
#
# ## Exercises
# 1. Regress runoff ratio on log(aridity). Plot the residuals against snow fraction: is there a pattern? (That is a hint for Lesson 8.)
# 2. Use `model.get_prediction(...).summary_frame(alpha=0.05)` to get the confidence and prediction intervals for a catchment with 3 mm/day of rainfall.
# 3. Compute Spearman's ρ between all pairs of five attributes and show it as a table.
