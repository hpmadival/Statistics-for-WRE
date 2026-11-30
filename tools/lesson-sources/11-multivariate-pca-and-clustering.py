# %% [markdown]
# # Lesson 11: Multivariate statistics – PCA and cluster analysis
# ## What you will learn
# - Principal component analysis (PCA): reducing many correlated attributes to a few independent components
# - Reading eigenvalues, explained variance, loadings and a biplot; how many components to keep
# - Hierarchical cluster analysis with a dendrogram, and k-means
# - Checking clusters with the silhouette score, and describing them
# - Using components in regression to remove multicollinearity
#
# These are the tools for **hydrological regions**: grouping catchments that behave alike, the first step of regional frequency analysis.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
att = pd.read_csv(DATA + "camels-us/camels-us-attributes-671-basins.csv", dtype={"gauge_id": str})
names = {"p_mean": "Rainfall", "pet_mean": "PET", "aridity": "Aridity", "p_seasonality": "Seasonality", "frac_snow": "Snow fraction",
         "high_prec_freq": "Heavy rain freq.", "elev_mean": "Elevation", "slope_mean": "Slope", "frac_forest": "Forest",
         "soil_depth_pelletier": "Soil depth", "geol_permeability": "Permeability"}
d = att[list(names) + ["gauge_lat", "gauge_lon", "baseflow_index", "runoff_ratio"]].rename(columns=names).dropna()
X = d[list(names.values())]
Z = StandardScaler().fit_transform(X)                # always standardise: attributes have different units
print(Z.shape)

# %% [markdown]
# ## 1. PCA in plain words
# PCA rotates the axes of the data so that the first new axis (PC1) points in the direction of greatest spread, PC2 in the next (at right angles), and so on.
# Correlated attributes collapse onto a few components. Each component is a weighted sum of the original attributes; the weights are the **loadings**.

# %%
pca = PCA().fit(Z)
ev = pca.explained_variance_ratio_
fig, ax = plt.subplots(figsize=(3.54, 2.6), layout="constrained")
ax.bar(range(1, len(ev) + 1), ev * 100, color=COLOURS[0], label="Each component")
ax.plot(range(1, len(ev) + 1), np.cumsum(ev) * 100, "-o", ms=3, color=COLOURS[3], label="Cumulative")
ax.axhline(100 / len(ev), color="grey", ls=":", lw=0.8)
ax.set_xlabel("Principal component"); ax.set_ylabel("Variance explained (%)"); ax.legend(fontsize=8)
plt.show()
print("Eigenvalues:", np.round(pca.explained_variance_, 2))

# %% [markdown]
# **How many to keep?** Common rules: eigenvalue > 1 (Kaiser), the "elbow" of the bar chart (scree plot), or enough to explain about 80 % of the variance.

# %%
n_keep = int((pca.explained_variance_ > 1).sum())
load = pd.DataFrame(pca.components_[:n_keep].T, index=X.columns, columns=[f"PC{i+1}" for i in range(n_keep)])
print(f"Keep {n_keep} components (eigenvalue > 1), explaining {np.cumsum(ev)[n_keep-1]:.0%} of the variance")
load.round(2)

# %% [markdown]
# **Naming components** from the loadings is where hydrology comes in: a component with large loadings on aridity and rainfall (opposite signs)
# is a "wetness" axis; one with snow and elevation is a "cold mountain" axis.
#
# ## 2. A biplot
# Points are catchments; arrows are attributes. Arrows in the same direction are positively correlated.

# %%
sc = pca.transform(Z)[:, :2]
fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
ax.scatter(sc[:, 0], sc[:, 1], c=d["baseflow_index"], s=6, cmap="viridis")
for i, nm in enumerate(X.columns):
    lx, ly = pca.components_[0, i], pca.components_[1, i]
    ax.arrow(0, 0, lx * 4, ly * 4, color="black", width=0.02, head_width=0.15)
    if np.hypot(lx, ly) > 0.35:                          # label only the longer arrows, so labels do not pile up in the middle
        ax.text(lx * 5, ly * 5, nm, fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
ax.set_xlabel(f"PC1 ({ev[0]:.0%})"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
plt.show()
print("Short arrows (not labelled):", [nm for i, nm in enumerate(X.columns) if np.hypot(pca.components_[0, i], pca.components_[1, i]) <= 0.35])

# %% [markdown]
# ## 3. Principal component regression: an answer to multicollinearity
# Regress BFI on the uncorrelated components instead of the correlated attributes (Lesson 8). The components have VIF = 1 by construction.

# %%
import statsmodels.api as sm
pcs = pd.DataFrame(pca.transform(Z)[:, :n_keep], columns=load.columns, index=d.index)
pcr = sm.OLS(d["baseflow_index"], sm.add_constant(pcs)).fit()
print(pcr.summary().tables[1]); print(f"R² = {pcr.rsquared:.3f}")

# %% [markdown]
# ## 4. Hierarchical clustering and the dendrogram
# Start with every catchment as its own group; repeatedly join the two most similar groups (Ward's method keeps groups compact).
# The **dendrogram** shows the joins; cutting it at a height gives the clusters. We cluster on the retained components.

# %%
Lk = linkage(pcs.values, method="ward")
fig, ax = plt.subplots(figsize=(7.48, 2.6), layout="constrained")
dendrogram(Lk, truncate_mode="lastp", p=30, ax=ax, color_threshold=Lk[-4, 2], no_labels=True)
ax.set_xlabel("Catchments (joined into 30 groups for display)"); ax.set_ylabel("Ward distance")
plt.show()
d["Hierarchical"] = fcluster(Lk, 4, criterion="maxclust")

# %% [markdown]
# ## 5. k-means and the silhouette score
# k-means puts each catchment in the cluster with the nearest centre. The **silhouette** (−1 to 1) measures how well each catchment fits its own
# cluster compared with the next one; choose the k with a high average silhouette that also makes hydrological sense.

# %%
sil = {kk: silhouette_score(pcs, KMeans(kk, n_init=20, random_state=0).fit_predict(pcs)) for kk in range(2, 9)}
print({kk: round(v, 3) for kk, v in sil.items()})
d["k-means"] = KMeans(4, n_init=20, random_state=0).fit_predict(pcs) + 1
print("Agreement between the two methods (adjusted Rand index):",
      round(__import__("sklearn.metrics", fromlist=["adjusted_rand_score"]).adjusted_rand_score(d["Hierarchical"], d["k-means"]), 2))

# %% [markdown]
# ## 6. Describe the clusters
# Clusters are only useful if you can describe them in hydrological words. Compare means and map them.

# %%
prof = d.groupby("k-means")[["Rainfall", "Aridity", "Snow fraction", "Elevation", "Permeability", "baseflow_index", "runoff_ratio"]].mean()
prof.insert(0, "Catchments", d.groupby("k-means").size())
display(prof.rename(columns={"baseflow_index": "Baseflow index", "runoff_ratio": "Runoff ratio"}).round(2))
fig, ax = plt.subplots(figsize=(5.5, 3), layout="constrained")
for c, mk_ in zip(sorted(d["k-means"].unique()), "osD^"):
    s = d[d["k-means"] == c]
    ax.scatter(s["gauge_lon"], s["gauge_lat"], s=8, marker=mk_, color=COLOURS[c - 1], label=f"Cluster {c}")
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)"); ax.set_aspect(1.25)
fig.legend(*ax.get_legend_handles_labels(), fontsize=8, ncols=4, loc="outside lower center")
plt.show()

# %% [markdown]
# ## Exercises
# 1. Repeat the PCA without standardising. Which attribute dominates PC1, and why is that wrong?
# 2. Cluster with average linkage instead of Ward. How do the clusters change?
# 3. For each k-means cluster, compute the L-moment ratios (L-CV, L-skewness) of runoff ratio. Are the clusters homogeneous enough for regional analysis?
