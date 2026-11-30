# %% [markdown]
# # Lesson 2: Probability and discrete distributions
# ## What you will learn
# - Probability from data (relative frequency) and the basic rules (and, or, not)
# - Conditional probability: is a wet day more likely after a wet day?
# - A two-state Markov chain for wet and dry days, and simulating rainfall occurrence
# - The **binomial** distribution: how many floods bigger than the 25-year flood in 50 years?
# - The **Poisson** distribution: the number of heavy rain days per year
# - Return period and the risk of failure

# %%
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
wet = (k["Rain"] >= 1.0).astype(int)            # a "wet day" here: 1 mm or more
print(f"{len(wet)} days, {wet.sum()} wet")

# %% [markdown]
# ## 1. Probability as relative frequency
# P(A) = (number of times A happened) / (number of trials). With 40 years of data this is a good estimate.
#
# Rules:
# - P(not A) = 1 − P(A)
# - P(A or B) = P(A) + P(B) − P(A and B)
# - If A and B are **independent**: P(A and B) = P(A) × P(B)

# %%
p_wet = wet.mean()
p_heavy = (k["Rain"] >= 20).mean()
print(f"P(wet day) = {p_wet:.3f};  P(dry day) = {1 - p_wet:.3f};  P(20 mm or more) = {p_heavy:.4f}")

# %% [markdown]
# ## 2. Conditional probability
# P(A | B) = P(A and B) / P(B): the probability of A **when we know** B happened.
# If days were independent, P(wet today | wet yesterday) would equal P(wet). Let us check.

# %%
today, yesterday = wet.values[1:], wet.values[:-1]
p_ww = (today[yesterday == 1] == 1).mean()          # wet after wet
p_wd = (today[yesterday == 0] == 1).mean()          # wet after dry
print(f"P(wet | yesterday wet) = {p_ww:.3f}")
print(f"P(wet | yesterday dry) = {p_wd:.3f}")
print(f"P(wet)                 = {p_wet:.3f}")

# %% [markdown]
# A wet day is much more likely after a wet day: rainfall **persists**. Days are not independent, which matters for every test that assumes independence.
#
# ## 3. A Markov chain for wet and dry days
# A **first-order Markov chain** says: tomorrow depends only on today. Two probabilities describe it completely:
# P(wet | wet) and P(wet | dry). This is the occurrence part of most **stochastic weather generators**.

# %%
def simulate_markov(n_days, p_ww, p_wd, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(n_days, dtype=int); s[0] = 1
    u = rng.random(n_days)
    for t in range(1, n_days):
        s[t] = u[t] < (p_ww if s[t - 1] == 1 else p_wd)
    return s

def spell_lengths(s, value):
    runs, count = [], 0
    for v in s:
        if v == value: count += 1
        elif count: runs.append(count); count = 0
    if count: runs.append(count)
    return np.array(runs)

sim = simulate_markov(len(wet), p_ww, p_wd)
fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.6), layout="constrained")
for ax, val, name in zip(axes, [1, 0], ["Wet spells", "Dry spells"]):
    bins = np.arange(1, 25)
    ax.hist(spell_lengths(wet.values, val), bins=bins, density=True, histtype="step", lw=1.5, color="black", label="Observed")
    ax.hist(spell_lengths(sim, val), bins=bins, density=True, histtype="step", lw=1.5, ls="--", color=COLOURS[3], label="Markov chain")
    ax.set_yscale("log"); ax.set_xlabel(f"{name[:-1]} length (days)"); ax.set_ylabel("Probability (-)")
axes[0].legend()
plt.show()

# %% [markdown]
# The simple Markov chain reproduces the spell lengths well. The spell length follows a **geometric** distribution:
# P(spell = k) = (1 − p)·p^(k−1), where p = P(wet | wet) for wet spells.
#
# ## 4. The binomial distribution: how many floods?
# If each year is independent and the chance of exceeding the T-year flood in one year is p = 1/T, then the number of exceedances X
# in n years follows a **binomial** distribution: P(X = k) = C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ.

# %%
from scipy import stats
n, T = 50, 25
X = stats.binom(n, 1 / T)
for kk in range(0, 6):
    print(f"P(exactly {kk} floods larger than the 25-year flood in 50 years) = {X.pmf(kk):.3f}")
print(f"P(at least one) = {1 - X.pmf(0):.3f}")
fig, ax = plt.subplots(figsize=(3.54, 2.6), layout="constrained")
ax.bar(range(0, 8), X.pmf(range(0, 8)), color=COLOURS[0])
ax.set_xlabel("Number of exceedances in 50 years"); ax.set_ylabel("Probability (-)")
plt.show()

# %% [markdown]
# ## 5. Return period and risk
# - **Return period** T: the *average* time between exceedances. It is **not** a schedule: a 100-year flood can happen two years in a row.
# - **Risk** that the T-year event happens at least once in a design life of n years: R = 1 − (1 − 1/T)ⁿ.
# - Turn it round: for an acceptable risk R over n years, the design return period is T = 1 / (1 − (1 − R)^(1/n)).

# %%
for T in [10, 50, 100, 500]:
    print(f"T = {T:4d} years: risk over a 50-year design life = {1 - (1 - 1/T)**50:.1%}")
R, life = 0.10, 50
print(f"For 10% risk over 50 years you must design for T = {1 / (1 - (1 - R)**(1/life)):.0f} years")

# %% [markdown]
# ## 6. The Poisson distribution: counts of rare events
# The number of rare events in a fixed time (heavy rain days per year) often follows a **Poisson** distribution with mean λ:
# P(X = k) = λᵏ e^(−λ) / k!. Its mean and variance are both λ, which gives a quick check.

# %%
heavy = (k["Rain"] >= 20).groupby(k.index.year).sum()
lam = heavy.mean()
print(f"Heavy rain days per year: mean {lam:.2f}, variance {heavy.var():.2f}  (Poisson needs them about equal)")
kk = np.arange(0, heavy.max() + 2)
fig, ax = plt.subplots(figsize=(3.54, 2.6), layout="constrained")
obs = heavy.value_counts().reindex(kk, fill_value=0) / len(heavy)
ax.bar(kk - 0.2, obs.values, width=0.4, color="0.6", label="Observed")
ax.bar(kk + 0.2, stats.poisson(lam).pmf(kk), width=0.4, color=COLOURS[0], label=f"Poisson, λ = {lam:.2f}")
ax.set_xlabel("Days with 20 mm or more in a year"); ax.set_ylabel("Probability (-)"); ax.legend()
ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
plt.show()

# %% [markdown]
# ## Exercises
# 1. Repeat Section 2 for a threshold of 10 mm. Is persistence stronger or weaker for heavier rain?
# 2. A cofferdam is needed for 3 years. What return period must it be designed for so that the risk of overtopping is at most 5 %?
# 3. Using the Poisson model, what is the probability of a year with no heavy rain day at all? Compare with the observed share.
#
# <details><summary>Show the answers</summary>
#
# ```python
# w10 = (k["Rain"] >= 10).astype(int).values
# print((w10[1:][w10[:-1] == 1] == 1).mean(), w10.mean())
#
# print(1 / (1 - (1 - 0.05) ** (1 / 3)))      # about 59 years
#
# print(stats.poisson(lam).pmf(0), (heavy == 0).mean())
# ```
# </details>
