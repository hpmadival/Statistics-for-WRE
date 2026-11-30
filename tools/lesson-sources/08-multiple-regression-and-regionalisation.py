# %% [markdown]
# # Lesson 8: Multiple regression and regionalisation
# ## What you will learn
# - Regression with several predictors, and how to read each coefficient
# - Standardised coefficients: which predictor matters most?
# - **Multicollinearity** and the variance inflation factor (VIF)
# - Choosing predictors: adjusted R², AIC and stepwise selection
# - Testing on catchments the model has not seen: **cross-validation**
# - Regionalisation: predicting a flow signature for an ungauged catchment, with a prediction interval
#
# **Data:** attributes and signatures of 671 CAMELS catchments. The same workflow is used for CAMELS-IND regionalisation studies.

# %%
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
att = pd.read_csv(DATA + "camels-us/camels-us-attributes-671-basins.csv", dtype={"gauge_id": str})
names = {"p_mean": "Rain", "pet_mean": "PET", "aridity": "Aridity", "p_seasonality": "Seasonality", "frac_snow": "Snow",
         "high_prec_freq": "HeavyRainFreq", "elev_mean": "Elevation", "slope_mean": "Slope", "frac_forest": "Forest",
         "soil_depth_pelletier": "SoilDepth", "soil_porosity": "Porosity", "geol_permeability": "Permeability",
         "baseflow_index": "BFI"}
d = att[list(names)].rename(columns=names).dropna()
d["logAridity"] = np.log(d["Aridity"])
print(len(d), "catchments")

# %% [markdown]
# ## 1. A first multiple regression
# BFI = β0 + β1·log(Aridity) + β2·Snow + β3·Permeability + β4·SoilDepth + β5·Slope + error.
#
# Each coefficient is the change in BFI for one unit of that predictor **while the others are held constant**.

# %%
m1 = smf.ols("BFI ~ logAridity + Snow + Permeability + SoilDepth + Slope", data=d).fit()
print(m1.summary().tables[1])
print(f"R² = {m1.rsquared:.3f}, adjusted R² = {m1.rsquared_adj:.3f}, AIC = {m1.aic:.1f}")

# %% [markdown]
# ## 2. Which predictor matters most? Standardised coefficients
# Raw coefficients cannot be compared, because the predictors have different units. Standardise every variable
# (subtract the mean, divide by the standard deviation) and refit: the coefficients are then in "standard deviations of BFI per standard deviation of the predictor".

# %%
cols = ["logAridity", "Snow", "Permeability", "SoilDepth", "Slope"]
z = (d[cols + ["BFI"]] - d[cols + ["BFI"]].mean()) / d[cols + ["BFI"]].std()
ms = smf.ols("BFI ~ " + " + ".join(cols), data=z).fit()
std_coef = ms.params.drop("Intercept").sort_values(key=abs)
fig, ax = plt.subplots(figsize=(3.54, 2.4), layout="constrained")
ax.barh(std_coef.index, std_coef.values, xerr=1.96 * ms.bse[std_coef.index], color=[COLOURS[3] if v < 0 else COLOURS[0] for v in std_coef])
ax.axvline(0, color="black", lw=0.7); ax.set_xlabel("Standardised coefficient (-)")
plt.show()

# %% [markdown]
# ## 3. Multicollinearity: when predictors tell the same story
# Rain, PET and aridity are strongly related (aridity = PET / rain). Putting all of them in one model makes the coefficients unstable:
# their standard errors grow and their signs can flip. The **variance inflation factor** measures it: VIF > 5 (some say 10) is a warning.

# %%
def vif_table(df, cols):
    X = sm.add_constant(df[cols])
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=cols, name="VIF").round(1)

print(vif_table(d, ["Rain", "PET", "logAridity", "Snow", "Elevation", "Slope"]))
print()
print(vif_table(d, cols))

# %% [markdown]
# The first set has high VIFs (rain, PET and aridity overlap; elevation and snow overlap). The second set is fine. Fix collinearity by
# dropping one of the related predictors, combining them (as aridity does), or using PCA (Lesson 11).
#
# ## 4. Choosing predictors with AIC (forward stepwise selection)
# Start with no predictors; at each step add the one that lowers AIC most; stop when nothing lowers it. Simple and transparent, but use it
# as a guide, not as truth: always ask whether the chosen predictors make **hydrological** sense.

# %%
candidates = ["logAridity", "Seasonality", "Snow", "HeavyRainFreq", "Elevation", "Slope", "Forest", "SoilDepth", "Porosity", "Permeability"]
chosen, best_aic = [], smf.ols("BFI ~ 1", data=d).fit().aic
while True:
    trials = {c: smf.ols("BFI ~ " + " + ".join(chosen + [c]), data=d).fit().aic for c in candidates if c not in chosen}
    if not trials: break
    c, a = min(trials.items(), key=lambda kv: kv[1])
    if a >= best_aic - 2: break                         # stop when AIC improves by less than 2
    chosen.append(c); best_aic = a
    print(f"Add {c:14s} AIC = {a:8.1f}")
m2 = smf.ols("BFI ~ " + " + ".join(chosen), data=d).fit()
print(f"\nFinal model: {len(chosen)} predictors, adjusted R² = {m2.rsquared_adj:.3f}")

# %% [markdown]
# ## 5. Cross-validation: the honest score for regionalisation
# R² on the fitting data is optimistic. For regionalisation the real question is: how well do we predict a catchment the model has **not** seen?
# **k-fold cross-validation**: split the catchments into 10 groups; fit on 9, predict the 10th; repeat.

# %%
from sklearn.model_selection import KFold
def cv_r2(formula, data, k=10):
    pred = pd.Series(index=data.index, dtype=float)
    for tr, te in KFold(k, shuffle=True, random_state=0).split(data):
        fit = smf.ols(formula, data=data.iloc[tr]).fit()
        pred.iloc[te] = fit.predict(data.iloc[te])
    o = data["BFI"]
    return 1 - ((o - pred) ** 2).sum() / ((o - o.mean()) ** 2).sum(), pred

for label, f in [("5 chosen by hand", "BFI ~ " + " + ".join(cols)), ("Stepwise AIC", "BFI ~ " + " + ".join(chosen)),
                 ("All 10 candidates", "BFI ~ " + " + ".join(candidates))]:
    fit_r2 = smf.ols(f, data=d).fit().rsquared
    cv, _ = cv_r2(f, d)
    print(f"{label:18s} R² on fitting data {fit_r2:.3f} | cross-validated {cv:.3f}")

# %% [markdown]
# ## 6. Predicting an ungauged catchment, with a prediction interval
# A **confidence interval** is for the average BFI of all catchments like this one; a **prediction interval** is for **one** catchment
# and is much wider. For an ungauged site, report the prediction interval.

# %%
new = pd.DataFrame([d[chosen].median()])
pr = m2.get_prediction(new).summary_frame(alpha=0.05)
print(f"Predicted BFI {pr['mean'].iloc[0]:.2f}; 95% confidence interval {pr['mean_ci_lower'].iloc[0]:.2f}–{pr['mean_ci_upper'].iloc[0]:.2f}; "
      f"95% prediction interval {pr['obs_ci_lower'].iloc[0]:.2f}–{pr['obs_ci_upper'].iloc[0]:.2f}")

# %% [markdown]
# ## 7. Influential catchments
# One unusual catchment can pull a regression. **Cook's distance** measures each point's influence; values above 4/n deserve a look.

# %%
infl = m2.get_influence(); cook = infl.cooks_distance[0]
top = np.argsort(cook)[-5:][::-1]
print("Most influential catchments:", list(att.loc[d.index[top], "gauge_id"]), "Cook's distance", np.round(cook[top], 3))
print(f"Number above 4/n = {4/len(d):.4f}: {(cook > 4/len(d)).sum()}")

# %% [markdown]
# ## Exercises
# 1. Regress **runoff ratio** on the same candidates with stepwise AIC. Are the chosen predictors the same as for BFI? Why might that be?
# 2. Add an **interaction** `logAridity:Snow` to the model. Is it significant? What would it mean physically?
# 3. Compare the cross-validated R² of the stepwise model with the Random Forest of the Python-ML-for-WRE course (Lesson 8). What does the linear model offer that the forest does not?
