# %% [markdown]
# # Lesson 12: Uncertainty – Monte Carlo simulation and Bayesian thinking
# ## What you will learn
# - Propagating uncertainty through a formula by **Monte Carlo simulation** (Rational Method peak flow)
# - Sensitivity: which input causes most of the output uncertainty?
# - A Monte Carlo reservoir study: the reliability of a water supply
# - **Bayes' theorem** with a flood-warning example
# - Bayesian estimation of a parameter: prior, likelihood and posterior (a grid approximation, no special software)
# - Credible intervals, and how they differ from confidence intervals

# %%
from scipy import stats
rng = np.random.default_rng(1)
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]

# %% [markdown]
# ## 1. Monte Carlo: uncertainty in, uncertainty out
# The Rational Method Q = C·i·A/360 needs a runoff coefficient C, an intensity i and an area A. Each is uncertain.
# Instead of one answer, draw thousands of possible input values from their distributions, compute Q for each, and look at the spread.

# %%
N = 20000
C = rng.uniform(0.35, 0.65, N)                      # runoff coefficient: anywhere between 0.35 and 0.65
i = rng.lognormal(np.log(60), 0.15, N)              # intensity (mm/h): about 60, ±15 %
A = rng.normal(250, 10, N)                          # area (ha): surveyed, small error
Q = C * i * A / 360
print(f"Single best guess: {0.5 * 60 * 250 / 360:.1f} m³/s")
print(f"Monte Carlo: median {np.median(Q):.1f} m³/s, 90% interval {np.percentile(Q, 5):.1f} to {np.percentile(Q, 95):.1f} m³/s")
fig, ax = plt.subplots(figsize=(3.54, 2.5), layout="constrained")
ax.hist(Q, bins=60, color=COLOURS[0], density=True)
ax.axvline(np.percentile(Q, 95), color=COLOURS[3], ls="--", label="95th percentile")
ax.set_xlabel("Peak flow (m³/s)"); ax.set_ylabel("Density"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 2. Which input matters most? A simple sensitivity analysis
# Correlate each input with the output (Spearman). The largest |ρ| is the input worth measuring better.

# %%
for name, v in [("Runoff coefficient", C), ("Intensity", i), ("Area", A)]:
    print(f"{name:20s} Spearman ρ with Q = {stats.spearmanr(v, Q)[0]:.2f}")

# %% [markdown]
# Here the runoff coefficient dominates: better land-use information would reduce the uncertainty more than a better survey of the area.
#
# ## 3. Monte Carlo for a reservoir: how reliable is the supply?
# Use the observed monthly "rain minus evaporation" surplus at De Bilt as a stand-in for inflow to a small reservoir (in mm over its catchment).
# Simulate many 40-year sequences by **resampling whole years** (keeps the seasonal pattern), run the reservoir, and count failures.

# %%
surplus = (k["Rain"] - k["Evaporation"]).resample("MS").sum()
years = surplus.values.reshape(-1, 12)
def reliability(capacity, demand, n_sims=500):
    fails = 0; months = 0
    for _ in range(n_sims):
        seq = years[rng.integers(0, len(years), len(years))].ravel()
        S = capacity / 2
        for q in seq:
            S = min(S + q - demand, capacity)
            if S < 0:
                fails += 1; S = 0
            months += 1
    return 1 - fails / months
for cap in [50, 100, 200, 400]:
    print(f"Storage {cap:3d} mm, demand 20 mm/month → reliability {reliability(cap, 20):.1%}")

# %% [markdown]
# Monte Carlo turns a single observed record into many possible futures, so we can estimate the reliability of a design and how it improves with storage.
#
# ## 4. Bayes' theorem: updating belief with evidence
# P(H | E) = P(E | H) · P(H) / P(E)
#
# **Example:** a flood-warning model says "flood" on 90 % of days that really flood, but also on 5 % of days that do not. Floods happen on 1 % of days.
# The model says "flood" today. What is the probability of a real flood?

# %%
p_flood, p_alarm_if_flood, p_alarm_if_not = 0.01, 0.90, 0.05
p_alarm = p_alarm_if_flood * p_flood + p_alarm_if_not * (1 - p_flood)
print(f"P(flood | alarm) = {p_alarm_if_flood * p_flood / p_alarm:.1%}")

# %% [markdown]
# Only about 15 %! Because floods are rare, most alarms are false. This is the **base-rate** effect, and it explains why warning systems must
# balance missed floods against false alarms.
#
# ## 5. Bayesian estimation of a parameter
# Estimate p = P(wet day) in June from a **short** record of one June (30 days), with prior knowledge from a nearby long record.
# - **Prior**: what we believe before the data (here: about 0.35, but uncertain).
# - **Likelihood**: how probable the data are for each value of p (binomial).
# - **Posterior** ∝ likelihood × prior: our updated belief.
# A grid of p values is enough to do this exactly.

# %%
june = k[(k.index.month == 6) & (k.index.year == 2016)]["Rain"]
wet, n = int((june >= 1).sum()), len(june)
p = np.linspace(0.001, 0.999, 999)
prior = stats.beta.pdf(p, 7, 13)                    # centred on 0.35
like = stats.binom.pmf(wet, n, p)
post = prior * like; post /= np.trapezoid(post, p)
cdf = np.cumsum(post) * (p[1] - p[0])
lo, hi = p[np.searchsorted(cdf, 0.025)], p[np.searchsorted(cdf, 0.975)]
print(f"Data: {wet} wet days out of {n}  (simple estimate {wet / n:.2f})")
print(f"Posterior mean {np.trapezoid(p * post, p):.3f}, 95% credible interval {lo:.3f} to {hi:.3f}")
fig, ax = plt.subplots(figsize=(3.54, 2.5), layout="constrained")
ax.plot(p, prior / np.trapezoid(prior, p), "--", label="Prior"); ax.plot(p, like / np.trapezoid(like, p), ":", label="Likelihood (data only)")
ax.plot(p, post, lw=2, label="Posterior"); ax.set_xlim(0, 1)
ax.set_xlabel("Probability of a wet day in June, p (-)"); ax.set_ylabel("Density"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The posterior lies between the prior and the data, and is narrower than either: the prior information and the new data have been combined.
# With more data the likelihood dominates and the prior matters less.
#
# **Credible versus confidence interval:** a 95 % **credible** interval means "given the data and the prior, p is in this range with 95 % probability".
# A 95 % **confidence** interval (Lesson 5) is a statement about the long-run behaviour of the method. In practice they are often similar.
#
# For larger Bayesian models (for example Bayesian flood frequency analysis with GEV parameters), use a sampling library such as `PyMC` or `emcee`.
#
# ## Exercises
# 1. In Section 1, make the area uncertain by ±20 % instead. Does the ranking of the inputs change?
# 2. In Section 4, what false-alarm rate would be needed for P(flood | alarm) to reach 50 %?
# 3. Repeat Section 5 with a flat prior (`prior = np.ones_like(p)`). How much does the credible interval widen?
