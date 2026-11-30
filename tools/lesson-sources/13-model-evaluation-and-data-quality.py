# %% [markdown]
# # Lesson 13: Model evaluation statistics and data quality
# ## What you will learn
# - The performance measures used in hydrology: NSE, log-NSE, KGE and its parts, PBIAS, RMSE, RSR and R²
# - Rating a model with the Moriasi et al. (2007, 2015) guidelines
# - Confidence intervals for NSE and KGE by block bootstrap
# - Data quality: detecting outliers (Grubbs test, Grubbs–Beck low outliers in flood series)
# - Filling gaps: linear interpolation and regression from a neighbouring record, and checking the filling honestly
#
# **Data:** daily streamflow and a simple model; 40 years of daily rainfall.

# %%
from scipy import stats
import hydroeval as he
fv = pd.read_csv(DATA + "camels-us/basin-02064000.csv", index_col="Date", parse_dates=True).loc["2000":"2002"]
obs = fv["Flow"].values
# A simple "model" for this lesson: a linear reservoir driven by rainfall (S += P·c; Q = S/k). Any model output can be used instead.
def linear_reservoir(p, c=0.17, kres=2.0):
    S, q = 5.0, np.zeros(len(p))
    for t in range(len(p)):
        S += c * p[t]; q[t] = S / kres; S -= q[t]
    return q
sim = linear_reservoir(fv["Rain"].values)

# %% [markdown]
# ## 1. The measures, in plain words
# | Measure | Formula | Perfect | Meaning |
# |---|---|---|---|
# | NSE | 1 − Σ(s − o)² / Σ(o − ō)² | 1 | better than the mean? (≤ 0 means no) |
# | log-NSE | NSE on log values | 1 | the same, but focused on low flows |
# | KGE | 1 − √((r−1)² + (α−1)² + (β−1)²) | 1 | combines timing (r), variability (α = σs/σo) and bias (β = μs/μo) |
# | PBIAS | 100 · Σ(s − o) / Σo | 0 % | overall over- (+) or under-estimation (−) |
# | RMSE | √(mean (s − o)²) | 0 | typical error, in the units of flow |
# | RSR | RMSE / σo | 0 | RMSE scaled by the variability of the observations |

# %%
def metrics(s, o):
    nse = he.evaluator(he.nse, s, o)[0]
    kge, r, alpha, beta = he.evaluator(he.kge, s, o).ravel()
    pbias = he.evaluator(he.pbias, s, o)[0]
    rmse = np.sqrt(np.mean((s - o) ** 2))
    lognse = he.evaluator(he.nse, np.log(s + 0.01), np.log(o + 0.01))[0]
    return {"NSE": nse, "log-NSE": lognse, "KGE": kge, "r": r, "alpha": alpha, "beta": beta, "PBIAS (%)": pbias,
            "RMSE (mm/day)": rmse, "RSR": rmse / o.std(), "R²": np.corrcoef(s, o)[0, 1] ** 2}

m = pd.Series(metrics(sim, obs)).round(3)
m

# %% [markdown]
# **Note on PBIAS signs:** `hydroeval` defines PBIAS as 100·Σ(o − s)/Σo, so a **positive** value means the model **under**-estimates.
# Other software uses the opposite sign. Always state the definition you used.
#
# **NSE and KGE can disagree:** here KGE is "acceptable" (above −0.41 the model beats the mean flow benchmark) while NSE is low.
# NSE punishes timing errors in big floods heavily; KGE balances correlation, variability and bias. Report both, and say why you chose one.
#
# **R² is not enough:** it measures only correlation. A model that is always twice the observed flow has R² = 1 but is badly wrong.

# %%
print(f"R² of 2 × observed: {np.corrcoef(2 * obs, obs)[0, 1] ** 2:.2f};  NSE: {he.evaluator(he.nse, 2 * obs, obs)[0]:.2f}")

# %% [markdown]
# ## 2. Rating the model (Moriasi et al., 2007; daily or monthly streamflow)
# | Rating | NSE | RSR | PBIAS |
# |---|---|---|---|
# | Very good | > 0.75 | ≤ 0.50 | < ±10 % |
# | Good | 0.65–0.75 | 0.50–0.60 | ±10–15 % |
# | Satisfactory | 0.50–0.65 | 0.60–0.70 | ±15–25 % |
# | Unsatisfactory | ≤ 0.50 | > 0.70 | ≥ ±25 % |
#
# These thresholds were made for **monthly** values; daily scores are usually lower. Say which time step you used.

# %%
def rating_nse(v): return "Very good" if v > 0.75 else "Good" if v > 0.65 else "Satisfactory" if v > 0.5 else "Unsatisfactory"
mo = fv.assign(sim=sim)[["Flow", "sim"]].resample("MS").sum()
mm = metrics(mo["sim"].values, mo["Flow"].values)
print(f"Daily NSE {m['NSE']:.2f} ({rating_nse(m['NSE'])});  monthly NSE {mm['NSE']:.2f} ({rating_nse(mm['NSE'])})")

# %% [markdown]
# ## 3. How sure are we about the NSE? A block bootstrap
# Scores from 3 years of data are uncertain. Resample whole months (to respect autocorrelation, Lesson 5) and recompute.

# %%
rng = np.random.default_rng(0)
months = fv.index.to_period("M"); groups = [np.where(months == p_)[0] for p_ in months.unique()]
bs = []
for _ in range(1000):
    idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    bs.append([he.evaluator(he.nse, sim[idx], obs[idx])[0], he.evaluator(he.kge, sim[idx], obs[idx])[0][0]])
bs = np.array(bs)
print(f"NSE {m['NSE']:.2f} (95% interval {np.percentile(bs[:, 0], 2.5):.2f} to {np.percentile(bs[:, 0], 97.5):.2f})")
print(f"KGE {m['KGE']:.2f} (95% interval {np.percentile(bs[:, 1], 2.5):.2f} to {np.percentile(bs[:, 1], 97.5):.2f})")

# %% [markdown]
# When two models differ by 0.05 in NSE but the intervals are ±0.15, the difference may not be meaningful.
#
# ## 4. Data quality: outliers
# **Grubbs test** for one outlier in roughly normal data: G = max|x − x̄| / s, compared with a critical value.
# For **flood series** (skewed), work on log values, and also check for **low outliers** (unusually small annual peaks, for example in dry years)
# with the **Grubbs–Beck** test, as in the USA Bulletin 17B/17C flood guidelines.

# %%
def grubbs(x, alpha=0.05):
    x = np.asarray(x); n = len(x); G = np.max(np.abs(x - x.mean())) / x.std(ddof=1)
    t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    Gcrit = (n - 1) / np.sqrt(n) * np.sqrt(t ** 2 / (n - 2 + t ** 2))
    return G, Gcrit, x[np.argmax(np.abs(x - x.mean()))]

k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
ams = k["Rain"].resample("YS").max().values
G, Gc, val = grubbs(np.log10(ams))
print(f"Grubbs test on log10 annual maxima: G = {G:.2f}, critical {Gc:.2f} → {'outlier: ' + f'{val:.2f}' if G > Gc else 'no outlier'}")
# Grubbs–Beck low-outlier threshold (Bulletin 17B): x_L = 10^(mean − K_N · s) on log10 values, K_N ≈ −0.9043 + 3.345 √log10(n) − 0.4046 log10(n)
lg = np.log10(ams); n = len(lg)
KN = -0.9043 + 3.345 * np.sqrt(np.log10(n)) - 0.4046 * np.log10(n)
xl = 10 ** (lg.mean() - KN * lg.std(ddof=1))
print(f"Grubbs–Beck low-outlier threshold: {xl:.1f} mm → {(ams < xl).sum()} low outliers")

# %% [markdown]
# **Never delete an outlier just because a test flags it.** Check the original record: is it a typing error, a gauge failure, or a real extreme
# event? Real extremes are the most valuable data in a flood study.
#
# ## 5. Filling gaps, and checking the filling honestly
# To test a gap-filling method, **remove values you know**, fill them, and compare. Here we hide 60 days of flow and fill them with
# (a) linear interpolation and (b) a regression on another catchment's flow (Marsh Creek, Pennsylvania). Marsh Creek is far from Virginia, so this is only to show the method; in practice use the nearest similar gauge, which gives much better results.

# %%
nb = pd.read_csv(DATA + "camels-us/basin-01547700.csv", index_col="Date", parse_dates=True).loc["2000":"2002", "Flow"]
gap = fv["Flow"].copy(); hide = gap.loc["2001-03-01":"2001-04-29"].index; truth = gap.loc[hide].copy(); gap.loc[hide] = np.nan
fill_interp = gap.interpolate().loc[hide]
ok = gap.notna()
b, a = np.polyfit(np.log(nb[ok] + 0.01), np.log(gap[ok] + 0.01), 1)
fill_reg = np.exp(a + b * np.log(nb.loc[hide] + 0.01)) - 0.01
for name, f in [("Linear interpolation", fill_interp), ("Regression on other gauge", fill_reg)]:
    print(f"{name:24s} NSE on the hidden days {he.evaluator(he.nse, f.values, truth.values)[0]:6.2f}   "
          f"volume error {100 * (f.sum() - truth.sum()) / truth.sum():+6.1f} %")
fig, ax = plt.subplots(figsize=(7.48, 2.5), layout="constrained")
ax.plot(truth.index, truth.values, color="black", lw=1.2, label="Hidden observations")
ax.plot(hide, fill_interp.values, "--", label="Linear interpolation"); ax.plot(hide, fill_reg.values, ":", lw=1.6, label="Regression on other gauge")
ax.set_xlabel("Date"); ax.set_ylabel("Flow (mm/day)"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Linear interpolation misses every storm inside the gap. A **nearby** gauge can bring the events back, because nearby catchments respond to the same storms; a distant one (like here) cannot.
# Always report how many values were filled, and how.
#
# ## Exercises
# 1. Compute all the measures for the **monthly** series and rate each with the Moriasi table.
# 2. Change the linear reservoir parameters `c` and `kres` to improve KGE. Which of r, α and β improved?
# 3. Hide a 10-day gap instead of 60 days. Is linear interpolation good enough for short gaps?
