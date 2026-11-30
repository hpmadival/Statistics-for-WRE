# %% [markdown]
# # Lesson 0: Why statistics in water resources engineering?
# **Statistics for Water Resources Engineering and Hydrology – an A to Z course in Python**
#
# ## What you will learn
# - Why almost every water resources decision is a statistical decision
# - Population and sample, variable types, and the shape of hydrological data
# - The datasets used in this course
# - The Python libraries we use, and what each is for
#
# Run the setup cell first.

# %% [markdown]
# ## 1. Hydrology is full of uncertainty
# - How big a flood should a bridge be designed for? We need the **100-year flood**, but we have only 30 years of data.
# - Is rainfall decreasing in the Western Ghats? We need to tell a real **trend** from natural ups and downs.
# - How good is my model? A single number (NSE = 0.7) means little without knowing its **uncertainty**.
# - How much water can a reservoir supply reliably? We need the **probability** of low inflows.
#
# Statistics gives us tools to answer these questions honestly: with numbers **and** with a statement of how sure we are.
#
# ## 2. Population and sample
# - **Population:** every value that could ever happen (all future annual floods of the Sharavati).
# - **Sample:** the values we actually have (the 40 annual floods recorded so far).
#
# We study the sample to learn about the population. Because the sample is only a small piece, every number we compute from it
# (a mean, a 100-year flood, a trend) has **sampling uncertainty**. Lesson 5 shows how to measure it.

# %% [markdown]
# ## 3. Our datasets

# %%
k = pd.read_csv(DATA + "knmi-debilt/debilt-rain-evaporation-1980-2020.csv", index_col="Date", parse_dates=True).loc[:"2019"]
fv = pd.read_csv(DATA + "camels-us/basin-02064000.csv", index_col="Date", parse_dates=True).loc["2000":"2002"]
att = pd.read_csv(DATA + "camels-us/camels-us-attributes-671-basins.csv", dtype={"gauge_id": str})
gw = pd.read_csv(DATA + "groundwater/groundwater-head-rain-evaporation.csv", index_col="Date", parse_dates=True)
import statsmodels.api as sm
nile = sm.datasets.nile.load_pandas().data.astype({"year": int}).set_index("year")["volume"]
summary = pd.DataFrame({
    "Dataset": ["KNMI De Bilt (Netherlands)", "CAMELS (USA), 4 catchments", "CAMELS attributes", "Groundwater well (Netherlands)", "River Nile at Aswan"],
    "What": ["daily rainfall and evaporation", "daily rainfall, temperature, streamflow", "climate, soil, geology, flow signatures",
             "groundwater level every 2 weeks", "annual flow volume"],
    "Period": ["1980–2019", "2000–2002", "671 catchments", "1985–2015", "1871–1970"],
    "Used for": ["distributions, extremes, trends, time series", "regression, model evaluation", "regression, PCA, clustering",
                 "regression with time series", "trend and change point tests"]})
summary

# %% [markdown]
# CAMELS-IND (India) has the same format as CAMELS (USA). Every method here works on your Indian data with almost no change.
#
# ## 4. Types of variables
# | Type | Example | What you can do |
# |---|---|---|
# | **Continuous** | rainfall (mm), discharge (m³/s), temperature (°C) | means, distributions, regression |
# | **Discrete (counts)** | number of rainy days, number of floods in 10 years | binomial and Poisson models |
# | **Categorical** | land cover class, climate zone, "flood / no flood" | counts, chi-square tests, classification |
# | **Time series** | daily flow at a gauge | everything above, plus autocorrelation, trends, seasonality |
#
# ## 5. Hydrological data have a typical shape
# Daily rainfall and streamflow are **not** bell-shaped: most days are small, a few are very large. They are **skewed**, bounded
# at zero, often **seasonal** and **autocorrelated** (today's flow is similar to yesterday's). Many textbook methods assume
# normal, independent data, so we must always check. That idea runs through the whole course.

# %%
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.4), layout="constrained")
axes[0].hist(k["Rain"], bins=60, color=COLOURS[0]); axes[0].set_xlabel("Daily rainfall (mm)"); axes[0].set_ylabel("Number of days")
axes[1].hist(fv["Flow"], bins=60, color=COLOURS[2]); axes[1].set_xlabel("Daily flow (mm/day)")
axes[2].plot(fv["Flow"].values[:-1], fv["Flow"].values[1:], ".", ms=2, color=COLOURS[3])
axes[2].set_xlabel("Flow today (mm/day)"); axes[2].set_ylabel("Flow tomorrow (mm/day)")
for i, ax in enumerate(axes): ax.text(0.03, 0.95, f"({chr(97+i)})", transform=ax.transAxes, fontweight="bold", va="top")
plt.show()

# %% [markdown]
# (a) and (b): strongly skewed. (c): today and tomorrow are almost on a line, so days are **not independent**.
#
# ## 6. The Python libraries
# | Library | Used for |
# |---|---|
# | `numpy`, `pandas` | numbers and tables |
# | `scipy.stats` | distributions, fitting, classic tests (t-test, Mann–Whitney, KS...) |
# | `statsmodels` | regression with full output, time series (ACF, ARIMA, STL), diagnostic tests |
# | `lmoments3` | L-moments: robust fitting of extreme value distributions |
# | `pymannkendall` | Mann–Kendall trend tests (with corrections for autocorrelation) and Sen's slope |
# | `pyhomogeneity` | change point tests: Pettitt, SNHT, Buishand |
# | `hydroeval` | model performance: NSE, KGE, PBIAS |
# | `scikit-learn` | PCA, clustering, cross-validation |
#
# ## 7. How to use this course
# Each lesson: **the idea in plain words → the formula → a small hand calculation → the library function → a hydrology example
# → how to report it**. Exercises with answers are at the end of each lesson.
#
# ## Exercise
# Load the groundwater data (`gw`). What type of variable is `Head`? Is it measured every day? Plot it, and describe its shape and its seasonality in two sentences.
