# Statistics-for-WRE: Statistics for Water Resources Engineering and Hydrology

An A-to-Z course in Google Colab. Every statistical idea is explained in plain English, written as a formula, worked by hand on a small example,
then done with the right Python library and applied to **real hydrological data**: rainfall, streamflow, groundwater levels and catchment attributes.

The course covers what a WRE or hydrology student needs for a thesis and for practice: descriptive statistics, probability, fitting distributions,
flood and rainfall frequency analysis, confidence intervals, hypothesis tests, regression and regionalisation, trend and change-point tests,
time-series models, PCA and clustering, uncertainty analysis, and model performance statistics.

## Lessons

| No. | Lesson | Main ideas | Open |
|---|---|---|---|
| 00 | Why statistics in water resources? | population and sample, variable types, the shape of hydrological data, the libraries | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/00-why-statistics-in-water-resources.ipynb) |
| 01 | Descriptive statistics | mean, median, variance, CV, skewness, percentiles (Q95, Q5), robust statistics, summary tables | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/01-descriptive-statistics.ipynb) |
| 02 | Probability and discrete distributions | conditional probability, wet–dry Markov chains, binomial, Poisson, return period and risk | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/02-probability-and-discrete-distributions.ipynb) |
| 03 | Continuous distributions and fitting | PDF, CDF, quantiles, method of moments, maximum likelihood, L-moments, Q–Q plots, KS, Anderson–Darling, AIC | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/03-continuous-distributions-and-fitting.ipynb) |
| 04 | Frequency analysis of extremes | AMS and POT, plotting positions, Gumbel, GEV, Log-Pearson III, generalised Pareto, bootstrap confidence intervals | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/04-frequency-analysis-of-extremes.ipynb) |
| 05 | Sampling and confidence intervals | sampling distributions, central limit theorem, t intervals, bootstrap and block bootstrap, effective sample size | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/05-sampling-and-confidence-intervals.ipynb) |
| 06 | Hypothesis testing | p-values, errors and power, t-test, Mann–Whitney, paired tests, Levene, KS, chi-square, multiple testing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/06-hypothesis-testing.ipynb) |
| 07 | Correlation and simple regression | Pearson, Spearman, Kendall, OLS with statsmodels, residual diagnostics, log–log and non-linear fits | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/07-correlation-and-simple-regression.ipynb) |
| 08 | Multiple regression and regionalisation | standardised coefficients, VIF, stepwise AIC, cross-validation, prediction intervals, Cook's distance | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/08-multiple-regression-and-regionalisation.ipynb) |
| 09 | Trends and change points | Mann–Kendall and its corrections, Sen's slope, seasonal test, Pettitt, SNHT, Buishand, the River Nile | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/09-trends-and-change-points.ipynb) |
| 10 | Time series and stochastic models | ACF, PACF, ADF and KPSS, STL decomposition, AR and SARIMA forecasting, Thomas–Fiering synthetic series | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/10-time-series-models.ipynb) |
| 11 | Multivariate: PCA and clustering | eigenvalues, loadings, biplots, principal component regression, dendrograms, k-means, silhouette | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/11-multivariate-pca-and-clustering.ipynb) |
| 12 | Uncertainty: Monte Carlo and Bayes | uncertainty propagation, sensitivity, reservoir reliability, Bayes' theorem, priors and posteriors | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/12-uncertainty-monte-carlo-and-bayes.ipynb) |
| 13 | Model evaluation and data quality | NSE, KGE, PBIAS, RSR, Moriasi ratings, bootstrap of scores, Grubbs and Grubbs–Beck outliers, gap filling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hpmadival/Statistics-for-WRE/blob/main/notebooks/13-model-evaluation-and-data-quality.ipynb) |

## How each lesson works

1. **The idea in plain words**, with a hydrology question that needs it.
2. **The formula**, and a small calculation by hand so you see what the library does.
3. **The library function** (`scipy.stats`, `statsmodels`, `lmoments3`, `pymannkendall`, `pyhomogeneity`, `hydroeval`, `scikit-learn`).
4. **How to report it** in a thesis or paper, and the common mistakes.
5. **Exercises**, some with answers.

Run the setup cell first: in Colab it installs the few libraries Colab lacks and loads the data from this repository.

## Data

| Dataset | Used for |
|---|---|
| KNMI De Bilt, daily rainfall and evaporation, 1980–2019 | descriptive statistics, distributions, extremes, tests, trends, time series |
| CAMELS (USA), 4 catchments, daily data, 2000–2002 | autocorrelation, model evaluation, gap filling |
| CAMELS (USA), attributes of 671 catchments | correlation, regression, regionalisation, PCA, clustering |
| Groundwater well (Netherlands), 1985–2015 | examples and exercises |
| River Nile at Aswan, annual flow 1871–1970 (bundled with statsmodels) | trend and change-point tests |

CAMELS-IND (India) has the same format as CAMELS (USA), so every method applies directly to Indian catchments. Sources and licences are in [data/README.md](data/README.md).

## Tested

All 14 notebooks were run from top to bottom (Python 3.13, SciPy 1.18, statsmodels 0.15, lmoments3, pymannkendall 1.4, pyhomogeneity, hydroeval), and the results were checked for sense.

## The course series

Five free, A-to-Z courses for Water Resources Engineering and Hydrology students, all on real data:

| Repository | Course | Runs in |
|---|---|---|
| [Excel-for-WRE](https://github.com/hpmadival/Excel-for-WRE) | Microsoft Excel for hydrology (12 workbooks) | Excel |
| [Python-ML-for-WRE](https://github.com/hpmadival/Python-ML-for-WRE) | Python and Machine Learning for hydrology (14 notebooks) | Google Colab |
| [Statistics-for-WRE](https://github.com/hpmadival/Statistics-for-WRE) | Statistics for hydrology, explained and applied in Python (14 notebooks) | Google Colab |
| [GEE-for-WRE](https://github.com/hpmadival/GEE-for-WRE) | JavaScript for Google Earth Engine (16 scripts) | Earth Engine Code Editor |
| [Publication-Figures-for-WRE](https://github.com/hpmadival/Publication-Figures-for-WRE) | Publication-ready charts, plots and maps (14 notebooks) | Google Colab |

## Author

Harshit Prakash Madival, M.Tech. (Water Resources Engineering and Management), Department of Water Resources and Ocean Engineering, NITK Surathkal.
Suggestions and corrections are welcome as GitHub issues.

## Licence

Code and teaching text: MIT (see LICENSE). The data keep their original licences, listed in `data/README.md`.
