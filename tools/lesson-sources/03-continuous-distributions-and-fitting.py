# %% [markdown]
# # Lesson 3: Continuous distributions and how to fit them
# ## What you will learn
# - Probability density (PDF), cumulative distribution (CDF) and quantile (inverse CDF) functions
# - The distributions used most in hydrology: normal, log-normal, gamma, exponential, Gumbel, GEV, Pearson III
# - Three ways to fit them: method of moments, maximum likelihood, **L-moments**
# - Checking the fit: Q–Q plots, Kolmogorov–Smirnov and Anderson–Darling tests, and AIC
#
# **Data:** annual rainfall totals and wet-day rainfall at De Bilt.

# %%
from scipy import stats
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
annual = k["Rain"].resample("YS").sum().values
wetdays = k.loc[k["Rain"] >= 1, "Rain"].values

# %% [markdown]
# ## 1. PDF, CDF and quantile function
# - **PDF** f(x): how dense the probability is around x. The area under it between a and b is P(a < X < b).
# - **CDF** F(x) = P(X ≤ x): goes from 0 to 1.
# - **Quantile function** F⁻¹(p): the value with non-exceedance probability p. **This gives design values**: the 100-year value is F⁻¹(0.99).
#
# In `scipy.stats` every distribution has `.pdf`, `.cdf`, `.ppf` (quantile), `.fit` and `.rvs` (random numbers).

# %%
d = stats.norm(loc=annual.mean(), scale=annual.std(ddof=1))
xs = np.linspace(400, 1300, 300)
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.7), layout="constrained")
axes[0].plot(xs, d.pdf(xs)); axes[0].set_ylabel("Density (1/mm)"); axes[0].set_title("PDF", fontsize=10)
axes[1].plot(xs, d.cdf(xs)); axes[1].set_ylabel("Probability (-)"); axes[1].set_title("CDF", fontsize=10)
p = np.linspace(0.01, 0.99, 100)
axes[2].plot(p, d.ppf(p)); axes[2].set_xlabel("Probability (-)"); axes[2].set_ylabel("Rainfall (mm)"); axes[2].set_title("Quantile function", fontsize=10)
for ax in axes[:2]: ax.set_xlabel("Annual rainfall (mm)")
plt.show()
print(f"P(annual rainfall < 700 mm) = {d.cdf(700):.3f};  the 'dry 1-in-10-year' total = {d.ppf(0.1):.0f} mm")

# %% [markdown]
# ## 2. A gallery of hydrological distributions
# | Distribution | Typical use |
# |---|---|
# | Normal | annual totals (rainfall, runoff), errors |
# | Log-normal | annual peak flows, hydraulic conductivity |
# | Gamma, Pearson III | daily or monthly rainfall; SPI drought index |
# | Exponential | rainfall depths above a threshold, inter-event times |
# | Gumbel (EV1), GEV | annual maxima (floods, extreme rainfall) |
# | Log-Pearson III | annual peak floods (USA Bulletin 17C; widely used in India) |
#
# ## 3. Fitting method 1: method of moments
# Set the distribution's mean and variance equal to the sample's. For the **gamma** distribution: shape α = x̄²/s², scale β = s²/x̄.

# %%
m, s2 = wetdays.mean(), wetdays.var(ddof=1)
alpha_mom, beta_mom = m ** 2 / s2, s2 / m
print(f"Gamma by moments: shape {alpha_mom:.3f}, scale {beta_mom:.3f}")

# %% [markdown]
# ## 4. Fitting method 2: maximum likelihood (MLE)
# Choose the parameters that make the observed data **most probable**. `scipy.stats.<dist>.fit` does this.
# Fix the location at 0 (`floc=0`) when the variable cannot be negative.

# %%
alpha_mle, loc_mle, beta_mle = stats.gamma.fit(wetdays, floc=0)
print(f"Gamma by MLE:     shape {alpha_mle:.3f}, scale {beta_mle:.3f}")
xs = np.linspace(1, 40, 200)
fig, ax = plt.subplots(figsize=(3.54, 2.8), layout="constrained")
ax.hist(wetdays, bins=np.arange(1, 41, 1), density=True, color="0.8", label="Wet days")
ax.plot(xs, stats.gamma.pdf(xs, alpha_mom, scale=beta_mom), "--", label="Gamma, moments")
ax.plot(xs, stats.gamma.pdf(xs, alpha_mle, scale=beta_mle), label="Gamma, likelihood")
ax.set_yscale("log"); ax.set_xlabel("Daily rainfall (mm)"); ax.set_ylabel("Density (1/mm)"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 5. Fitting method 3: L-moments
# L-moments are built from **ordered** data (linear combinations of sorted values), so one extreme value has much less effect than on ordinary
# moments. For short records of floods they give more reliable parameters, and they are the standard in regional frequency analysis
# (Hosking and Wallis, 1997).
#
# - λ1 = L-mean (same as the mean), λ2 = L-scale (like a standard deviation)
# - τ3 = L-skewness, τ4 = L-kurtosis (both between −1 and 1, easy to compare between stations)

# %%
from lmoments3 import distr
import lmoments3 as lm
l1, l2, t3, t4 = lm.lmom_ratios(annual, nmom=4)
print(f"Annual rainfall L-moments: L-mean {l1:.1f}, L-scale {l2:.1f}, L-skewness {t3:.3f}, L-kurtosis {t4:.3f}")
gev_l = distr.gev.lmom_fit(annual)
print("GEV parameters by L-moments:", {kk: round(float(v), 3) for kk, v in gev_l.items()})

# %% [markdown]
# > **A warning about maximum likelihood.** The optimiser needs starting values. For 3-parameter distributions like the GEV, SciPy's
> default start can be far off, and the "fit" can be very bad without any error message. **Always check a fit with a plot.**
> A safe habit: start the maximum-likelihood fit from the L-moment estimates (Lesson 4 does this). Also note that the GEV fitted to
> annual **totals** here has a positive shape (an upper bound), a sign that the GEV, a distribution for **extremes**, is not the right
> model for totals. Choose distributions by what the data are, not only by a test.
#
# ## 6. Is the fit good? The Q–Q plot
# Plot sorted observations against the quantiles the fitted distribution predicts for them. A good fit lies on the 1:1 line.
# It shows **where** the fit fails (usually in the tails, which is exactly where design values come from).

# %%
cands = {"Normal": stats.norm, "Log-normal": stats.lognorm, "Gamma": stats.gamma, "Gumbel": stats.gumbel_r}
fits = {nm: d.fit(annual) for nm, d in cands.items()}
srt = np.sort(annual); pp = (np.arange(1, len(srt) + 1) - 0.44) / (len(srt) + 0.12)       # Gringorten plotting positions
fig, axes = plt.subplots(1, 4, figsize=(7.48, 2.2), sharey=True, layout="constrained")
for ax, (nm, par) in zip(axes, fits.items()):
    th = cands[nm].ppf(pp, *par)
    ax.plot(th, srt, "o", ms=3); lo, hi = srt.min(), srt.max(); ax.plot([lo, hi], [lo, hi], "--", color="grey")
    ax.set_title(nm, fontsize=9); ax.set_xlabel("Fitted (mm)")
axes[0].set_ylabel("Observed (mm)")
plt.show()

# %% [markdown]
# ## 7. Goodness-of-fit tests and information criteria
# - **Kolmogorov–Smirnov (KS):** largest gap between the observed and fitted CDF. Weak in the tails.
# - **Anderson–Darling (AD):** gives more weight to the tails, so it is better for extremes.
# - **AIC** = 2k − 2 ln L: lower is better; it penalises extra parameters (k), so a 3-parameter GEV must fit clearly better to win.
#
# A high p-value means "we cannot reject this distribution", **not** "this distribution is correct". With 40 values several
# distributions usually pass; then choose by AIC, the Q–Q plot, and what is standard in your field.

# %%
rows = []
for nm, par in fits.items():
    ks = stats.kstest(annual, cands[nm].cdf, args=par)
    ll = np.sum(cands[nm].logpdf(annual, *par)); kpar = len(par)
    rows.append({"Distribution": nm, "Parameters": kpar, "KS statistic": ks.statistic, "KS p-value": ks.pvalue,
                 "Log-likelihood": ll, "AIC": 2 * kpar - 2 * ll})
gof = pd.DataFrame(rows).set_index("Distribution").round(3).sort_values("AIC")
gof

# %%
ad = stats.anderson(annual, dist="norm")
print(f"Anderson–Darling for normality: statistic {ad.statistic:.3f}; critical value at 5%: {ad.critical_values[2]:.3f}")
print("Normal is", "rejected" if ad.statistic > ad.critical_values[2] else "not rejected", "at the 5% level.")
print(f"Shapiro–Wilk normality test p-value: {stats.shapiro(annual).pvalue:.3f}")

# %% [markdown]
# ## Exercises
# 1. Fit a Pearson III distribution (`stats.pearson3`) to the wet-day rainfall and add it to the Q–Q plots.
# 2. Fit the gamma distribution to the **monthly** rainfall of July only, then compute the Standardised Precipitation Index (SPI) of each July:
#    SPI = `stats.norm.ppf(gamma.cdf(x))`. Which July was the driest?
# 3. Is daily flow log-normal? Apply the Shapiro–Wilk test to the log of the Falling River daily flow. Why might the test reject even if the
#    histogram looks fine? (Hint: very large samples and autocorrelation.)
