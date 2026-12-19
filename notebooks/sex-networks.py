# %% [markdown]
# # Male and female networks
#
# The baseline notebook (`co-expression.py`) builds one network from all 120 samples together. Its hubs turned out to be testis genes: they look connected because they are all high in testis and low everywhere else, not necessarily because they work together. Pooling very different samples creates a big jump between "all off" and "all on", which inflates the correlation (R²).
#
# This notebook follows a suggestion our client gave us and builds separate networks for **males** and **females**, using only the **tissues measured in both sexes**:
#
# 1. Load the data (same as the baseline notebook).
# 2. Before building networks: which genes differ between the sexes, and which genes are **tissue-specific**?
# 3. Split the samples into males and females
# 4. Correlate every pair of genes inside each sex.
# 5. Build the male-specific and the female-specific network.
# 6. Find the hub genes and compare the two networks.
 
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats
from sqlalchemy import create_engine
 
DB_URL = "mysql+pymysql://fly:atlas@127.0.0.1:3307/FlyAtlas2"
 
MIN_FPKM = 1  # A gene counts as expressed in a sample at this FPKM or higher
MIN_SAMPLES = 6  # Kept for a sex if expressed in at least this many of its samples
MIN_CORRELATION = (
    0.8  # Two genes are connected if |r| is at least this (as in the baseline)
)
MIN_FOLD = 1  # Sex difference: at least this log2 difference (= 2x) ...
MAX_FDR = 0.05  # ... and at most this false discovery rate
TISSUE_SPECIFIC = 0.85  # A gene is tissue-specific if its tau is at least this
 
engine = create_engine(DB_URL)
 
# %% [markdown]
# ## 1. Load the data
#
# The same steps as in the baseline notebook: one column per replicate, named stage_sex_tissue_replicate.
 
# %%
tissues = pd.read_sql("SELECT * FROM Tissue", engine)
expression = pd.read_sql("SELECT * FROM GeneFPKM", engine)
gene_names = pd.read_sql("SELECT FBgn, Symbol, Name FROM Gene", engine).set_index(
    "FBgn"
)
 
replicate_columns = ["Replicate1", "Replicate2", "Replicate3"]
condition_names = (
    tissues.set_index("TissueID")[["Stage", "Sex", "TissueName"]]
    .agg("_".join, axis="columns")
    .str.lower()
    .str.replace(" ", "_")
)
samples = expression.melt(
    id_vars=["FBgn", "TissueID"],
    value_vars=replicate_columns,
    var_name="replicate",
    value_name="fpkm",
).dropna(subset="fpkm")
samples["sample"] = (
    samples["TissueID"].map(condition_names)
    + "_"
    + samples["replicate"].str.replace("Replicate", "r")
)
fpkm = samples.pivot(index="FBgn", columns="sample", values="fpkm")
log_fpkm = np.log2(fpkm + 1)
 
# One row per sample: its stage, sex and tissue
info = pd.DataFrame(index=fpkm.columns)
info["condition"] = info.index.str.replace(r"_r\d$", "", regex=True)
info[["stage", "sex", "tissue"]] = info["condition"].str.extract(
    r"^(adult|larval)_(male|female|both)_(.+)$"
)
print(f"Genes: {fpkm.shape[0]:,}, samples: {fpkm.shape[1]}")
 
# %% [markdown]
# ### Which samples are needed ?
#
# Only adults, because larvae are not split by sex. Of the adult tissues, we keep those **measured in both sexes**, so the two networks are built from the same tissues. This leaves out testis and accessory glands (male only) and ovary and spermatheca (female only), the organs that dominate the baseline network.
#
# **Whole body** is also left out because it is a mix of all tissues, including the sex organs(Maybe needs to be included later???)
 
# %%
adult = info[info["stage"] == "adult"]
per_sex = adult.groupby(["tissue", "sex"]).size().unstack(fill_value=0)
shared_tissues = per_sex[(per_sex > 0).all(axis="columns")].index.drop("whole_body")
 
used = adult[adult["tissue"].isin(shared_tissues)]
male_samples = used.index[used["sex"] == "male"]
female_samples = used.index[used["sex"] == "female"]
 
print(f"Tissues in both sexes: {len(shared_tissues)}")
print(", ".join(t.replace("_", " ") for t in shared_tissues))
print(f"Male samples: {len(male_samples)}, female samples: {len(female_samples)}")
per_sex.loc[shared_tissues]
 
# %% [markdown]
# ### Filter genes per sex
#
# As in the baseline, a gene that is almost never expressed gives untrusthy correlations. A gene is only **kept ** if its FPKM is at least `MIN_FPKM` in at least `MIN_SAMPLES` of that sex's samples (6 samples is about 2 tissues).
 
# %%
expressed_male = (fpkm[male_samples] >= MIN_FPKM).sum(axis="columns") >= MIN_SAMPLES
expressed_female = (fpkm[female_samples] >= MIN_FPKM).sum(axis="columns") >= MIN_SAMPLES
 
kept = pd.crosstab(
    expressed_male.rename("kept in males"), expressed_female.rename("kept in females")
)
kept
 
# %% [markdown]
# Most genes are kept in both sexes. A few hundred are kept in only one sex: they are switched on in one sex and (almost) off in the other.
 
# %% [markdown]
# ## 2. Building networks
#
# ### 2a. Which genes differ between males and females?
#
# Some genes are simply higher in one sex. Teesting this for every gene with a linear model on the shared tissues:
#
# `log2(FPKM + 1) ~ tissue + sex`
#
# The tissue term takes care of differences between tissues, so the sex term measures the difference between males and females **within the same tissues**. It is the log2 fold change: +1 means twice as high in males, -1 twice as high in females. The p-values are corrected for testing many genes (Benjamini-Hochberg, false discovery rate).
 
# %%
de_genes = expressed_male | expressed_female
y = log_fpkm.loc[de_genes, used.index].to_numpy().T  # samples x genes
 
design = pd.get_dummies(used["tissue"]).astype(float)
design["male"] = (used["sex"] == "male").astype(float)
X = design.to_numpy()
 
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
residuals = y - X @ beta
dof = X.shape[0] - X.shape[1]
variance = (residuals**2).sum(axis=0) / dof
xtx_inv = np.linalg.inv(X.T @ X)
standard_error = np.sqrt(variance * xtx_inv[-1, -1])
 
sex_difference = pd.DataFrame(
    {"log2_male_vs_female": beta[-1]}, index=log_fpkm.index[de_genes]
)
t_value = sex_difference["log2_male_vs_female"] / standard_error
sex_difference["p_value"] = 2 * stats.t.sf(np.abs(t_value), dof)
sex_difference["fdr"] = stats.false_discovery_control(sex_difference["p_value"])
sex_difference = sex_difference.join(gene_names)
 
significant = (sex_difference["fdr"] <= MAX_FDR) & (
    sex_difference["log2_male_vs_female"].abs() >= MIN_FOLD
)
higher_male = significant & (sex_difference["log2_male_vs_female"] > 0)
higher_female = significant & (sex_difference["log2_male_vs_female"] < 0)
 
print(f"Genes tested: {len(sex_difference):,}")
print(f"Higher in males (≥ 2x, FDR ≤ {MAX_FDR}): {higher_male.sum():,}")
print(f"Higher in females (≥ 2x, FDR ≤ {MAX_FDR}): {higher_female.sum():,}")
 
# %% [markdown]
# Each dot is a gene. Right: higher in males, left: higher in females. Up: more certain. Coloured genes pass both thresholds (dashed lines).
 
# %%
fold = sex_difference["log2_male_vs_female"]
certainty = -np.log10(sex_difference["fdr"].clip(lower=1e-300))
 
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(fold, certainty, s=3, color="lightgray")
ax.scatter(
    fold[higher_male],
    certainty[higher_male],
    s=5,
    color="tab:blue",
    label="higher in males",
)
ax.scatter(
    fold[higher_female],
    certainty[higher_female],
    s=5,
    color="tab:red",
    label="higher in females",
)
for x in (-MIN_FOLD, MIN_FOLD):
    ax.axvline(x, color="black", linestyle="--", linewidth=1)
ax.axhline(-np.log10(MAX_FDR), color="black", linestyle="--", linewidth=1)
top = pd.concat(
    [
        sex_difference[higher_male].nsmallest(4, "fdr"),
        sex_difference[higher_female].nsmallest(4, "fdr"),
    ]
)
for gene, row in top.iterrows():
    ax.annotate(row["Symbol"], (fold[gene], certainty[gene]), fontsize=8)
ax.set(xlabel="log2 fold change (male vs female)", ylabel="-log10(FDR)")
ax.legend()
plt.show()
 
# %% [markdown]
# The genes with the largest differences:
 
# %%
columns = ["Symbol", "Name", "log2_male_vs_female", "fdr"]
pd.concat(
    [
        sex_difference[higher_male].nlargest(8, "log2_male_vs_female")[columns],
        sex_difference[higher_female].nsmallest(8, "log2_male_vs_female")[columns],
    ]
).round({"log2_male_vs_female": 1})
 
# %% [markdown]
# ### 2b. Which genes are tissue-specific?
#
# A tissue-specific gene is switched on in one tissue and off everywhere else. We measure this with **tau** (Yanai et al., 2005), computed from the mean expression of a gene in each condition (all tissues, sexes and stages, without whole body):
#
# - **tau close to 0**: about equally high everywhere (housekeeping genes)
# - **tau close to 1**: high in one condition only
#
# A gene counts as tissue-specific if tau ≥ `TISSUE_SPECIFIC`.
 
# %%
condition_means = log_fpkm.T.groupby(info["condition"]).mean().T
condition_means = condition_means.loc[
    :, ~condition_means.columns.str.contains("whole_body")
]
condition_means = condition_means[
    condition_means.max(axis="columns") >= np.log2(MIN_FPKM + 1)
]
 
relative = condition_means.div(condition_means.max(axis="columns"), axis="index")
tau = (1 - relative).sum(axis="columns") / (condition_means.shape[1] - 1)
peak_condition = condition_means.idxmax(axis="columns")
is_specific = tau >= TISSUE_SPECIFIC
 
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(tau, bins=50)
ax.axvline(TISSUE_SPECIFIC, color="black", linestyle="--")
ax.set(xlabel="tau (0 = everywhere, 1 = one condition only)", ylabel="Genes")
plt.show()
 
print(
    f"Genes: {len(tau):,}, tissue-specific: {is_specific.sum():,} ({is_specific.mean():.0%})"
)
 
# %% [markdown]
# In which condition are the tissue-specific genes switched on?
 
# %%
specific_where = peak_condition[is_specific].value_counts()
 
fig, ax = plt.subplots(figsize=(9, 5))
specific_where.head(15)[::-1].plot.barh(ax=ax)
ax.set(xlabel="Tissue-specific genes", ylabel="")
plt.show()
 
# %% [markdown]
# ## 3. Split the samples
#
# The two most connected genes of the baseline network, correlated over **all 120 samples** (left) and over the **male samples of the shared tissues** only (right). The orange points are the testis samples.
 
# %%
pooled_genes = fpkm.index[(fpkm >= MIN_FPKM).sum(axis="columns") >= 12]
pooled = log_fpkm.loc[pooled_genes]
 
pooled_correlation = np.corrcoef(pooled, dtype=np.float32)
pooled_degree = pd.Series(
    (np.abs(pooled_correlation) >= MIN_CORRELATION).sum(axis=1) - 1, index=pooled_genes
)
del pooled_correlation
 
gene_x, gene_y = pooled_degree.nlargest(2).index
is_testis = info["tissue"] == "testis"
 
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, columns, title in [
    (axes[0], info.index, "All 120 samples (pooled)"),
    (axes[1], male_samples, "Males, shared tissues only"),
]:
    x, y_ = log_fpkm.loc[gene_x, columns], log_fpkm.loc[gene_y, columns]
    ax.scatter(x, y_, s=15, c=np.where(is_testis[columns], "tab:orange", "tab:blue"))
    r = np.corrcoef(x, y_)[0, 1]
    ax.set(
        title=f"{title}: r = {r:.2f}",
        xlabel=f"{gene_names.loc[gene_x, 'Symbol']} log2(FPKM + 1)",
        ylabel=f"{gene_names.loc[gene_y, 'Symbol']} log2(FPKM + 1)",
    )
plt.show()
 
# %% [markdown]
# ### Splitting does not remove all tissue effects
#
# The male network still contains 13 different tissues, so two genes can still correlate just because they are both high in the same tissue. To see how much of a connection is "within" tissues, we remove the tissue differences: for each gene we subtract its mean in each tissue, and correlate what is left (the differences between replicates of the same tissue). We do this in step 5.
 
# %% [markdown]
# ## 4. Correlate inside each sex m vs f
#
# Using the genes kept in **both** sexes, so both networks have the same genes and can be compared directly. Genes kept in one sex only cannot be correlated in the other sex; they are the on/off genes from step 2.
 
# %%
network_genes = fpkm.index[expressed_male & expressed_female]
male = log_fpkm.loc[network_genes, male_samples]
female = log_fpkm.loc[network_genes, female_samples]
 
male_correlation = np.corrcoef(male, dtype=np.float32)
female_correlation = np.corrcoef(female, dtype=np.float32)
upper = np.triu(np.ones_like(male_correlation, dtype=bool), k=1)
male_pairs = male_correlation[upper]
female_pairs = female_correlation[upper]
 
print(f"Genes: {len(network_genes):,}, gene pairs: {len(male_pairs):,}")
 
# %% [markdown]
# The distribution of all correlations in each sex, with the pooled correlations of the same gene pairs for comparison:
 
# %%
pooled_same = np.corrcoef(log_fpkm.loc[network_genes], dtype=np.float32)[upper]
 
fig, ax = plt.subplots(figsize=(9, 4))
bins = np.linspace(-1, 1, 101)
for values, label in [
    (pooled_same, "pooled (all 120 samples)"),
    (male_pairs, "males"),
    (female_pairs, "females"),
]:
    ax.hist(values, bins=bins, histtype="step", linewidth=1.5, label=label)
for cutoff in (-MIN_CORRELATION, MIN_CORRELATION):
    ax.axvline(cutoff, color="black", linestyle="--")
ax.set(xlabel="Pearson correlation (r)", ylabel="Gene pairs")
ax.legend()
plt.show()
 
for name, values in [
    ("pooled", pooled_same),
    ("males", male_pairs),
    ("females", female_pairs),
]:
    print(
        f"{name:8} positive (r ≥ {MIN_CORRELATION}): {(values >= MIN_CORRELATION).sum():>9,}"
        f"   negative (r ≤ -{MIN_CORRELATION}): {(values <= -MIN_CORRELATION).sum():>7,}"
    )
del pooled_same
 
# %% [markdown]
# - **Positive** correlation: the two genes rise and fall together.
# - **Negative** correlation: one is on when the other is off. These are much more common inside each sex than in the pooled data: when the sex organs are gone, opposite tissue programmes (for example gut genes vs brain genes) become visible.
# - A correlation near 0 means no relation inside that sex.
 
# %% [markdown]
# ## 5. Building the male and female networks
#
# As in the baseline, a pair with |r| ≥ `MIN_CORRELATION` becomes a connection, and we keep the sign. With 34-35 samples, r = 0.8 is far beyond chance (p < 1e-7).
 
 
# %%
def edge_list(correlation, genes):
    a, b = np.nonzero(upper & (np.abs(correlation) >= MIN_CORRELATION))
    return pd.DataFrame(
        {"gene_a": genes[a], "gene_b": genes[b], "correlation": correlation[a, b]}
    )
 
 
genes = network_genes.to_numpy()
male_edges = edge_list(male_correlation, genes)
female_edges = edge_list(female_correlation, genes)
 
r_cutoff_p = 2 * stats.t.sf(
    MIN_CORRELATION * np.sqrt((len(female_samples) - 2) / (1 - MIN_CORRELATION**2)),
    len(female_samples) - 2,
)
print(
    f"p-value of r = {MIN_CORRELATION} with {len(female_samples)} samples: {r_cutoff_p:.1e}"
)
 
summary = pd.DataFrame(
    {
        name: {
            "connections": len(edges),
            "positive": (edges["correlation"] > 0).sum(),
            "negative": (edges["correlation"] < 0).sum(),
            "connected genes": pd.concat([edges["gene_a"], edges["gene_b"]]).nunique(),
        }
        for name, edges in [("male", male_edges), ("female", female_edges)]
    }
)
summary
 
# %% [markdown]
# ### How much of a connection is within tissues?
# Substracting each gene's mean per tissue and correlate the rest. A connection that is still positive here also holds **between replicates of the same tissue**, not only between tissues.
 
 
# %%
def within_tissue(data):
    tissue = info.loc[data.columns, "tissue"]
    centred = data - data.T.groupby(tissue).transform("mean").T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(np.corrcoef(centred, dtype=np.float32))
 
 
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, data, correlation) in zip(
    axes,
    [("Males", male, male_correlation), ("Females", female, female_correlation)],
):
    within = within_tissue(data)
    connected = upper & (correlation >= MIN_CORRELATION)
    edge_values = within[connected]
    random_values = within[upper][rng.choice(upper.sum(), 200_000, replace=False)]
    ax.hist(
        random_values,
        bins=bins,
        density=True,
        histtype="step",
        label="random gene pairs",
    )
    ax.hist(
        edge_values,
        bins=bins,
        density=True,
        histtype="step",
        label="positive connections",
    )
    ax.set(title=name, xlabel="Correlation within tissues")
    print(
        f"{name}: positive connections with within-tissue r ≥ 0.5: "
        f"{(edge_values >= 0.5).mean():.0%} (random pairs: {(random_values >= 0.5).mean():.1%})"
    )
    del within
axes[0].set_ylabel("Share of gene pairs")
axes[0].legend()
plt.show()
 
# %% [markdown]
# Conclusions:
#
# - The connections are clearly shifted to the right compared with random gene pairs, so many of them also hold within tissues.
# - But a large part does not: those connections only exist because the two genes share a tissue pattern. Splitting by sex removes the sex organs, but the network is still built across 13 tissues.
# - With only 2-3 replicates per tissue, the within-tissue correlations rest on very few samples, so they are noisy. We use them as a check, not to build the network.
 
# %% [markdown]
# ## 6. Hub genes and the comparison
#
# ### Hubs or tissue-specific genes?
#
# The **degree** of a gene is its number of connections. Here we plot the degree of every gene against its tau, in the pooled baseline network (left) and in the male network (right). If hubs are only tissue-specific genes, they sit on the right.
 
# %%
male_degree = pd.Series(
    (np.abs(male_correlation) >= MIN_CORRELATION).sum(axis=1) - 1, index=network_genes
)
female_degree = pd.Series(
    (np.abs(female_correlation) >= MIN_CORRELATION).sum(axis=1) - 1, index=network_genes
)
 
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
for ax, degree, title in [
    (axes[0], pooled_degree, "Pooled network (all 120 samples)"),
    (axes[1], male_degree, "Male network (shared tissues)"),
]:
    common = degree.index.intersection(tau.index)
    ax.scatter(tau[common], degree[common], s=2, alpha=0.3)
    top100 = degree[common].nlargest(100).index
    ax.scatter(tau[top100], degree[top100], s=8, color="tab:red", label="top 100 hubs")
    ax.axvline(TISSUE_SPECIFIC, color="black", linestyle="--", linewidth=1)
    ax.set(title=title, xlabel="tau (tissue specificity)", ylabel="Connections")
    print(
        f"{title}: top 100 hubs that are tissue-specific: {(tau[top100] >= TISSUE_SPECIFIC).mean():.0%}, "
        f"peak in testis: {peak_condition[top100].str.contains('testis').mean():.0%}"
    )
axes[0].legend()
plt.show()
 
# %% [markdown]
# In the pooled network, the top hubs are all tissue-specific genes peaking in testis. In the male network, without the sex organs, the top hubs are different genes: most of them are highest in the **brain** (for example *FoxP*, *Syt14*, *Nlg3*), with tau around 0.77-0.85, just under the cutoff. So they are not testis artefacts any more, but they are still driven by one group of tissues (the nervous system): they are connected because they are all high in brain and low elsewhere.
 
# %% [markdown]
# ### Do the two networks agree?
 
# %%
male_set = set(zip(male_edges["gene_a"], male_edges["gene_b"]))
female_set = set(zip(female_edges["gene_a"], female_edges["gene_b"]))
shared = male_set & female_set
 
print(f"Connections in males: {len(male_set):,}")
print(f"Connections in females: {len(female_set):,}")
print(
    f"In both: {len(shared):,} (Jaccard index {len(shared) / len(male_set | female_set):.2f})"
)
print(
    f"Agreement of all gene-pair correlations: r = {np.corrcoef(male_pairs, female_pairs)[0, 1]:.2f}"
)
 
# %% [markdown]
# ### Hubs in one sex but not in the other
#
# Each dot is a gene: its number of connections in males (x) and in females (y). Genes on the diagonal are equally connected in both sexes. Genes far from it are hubs in one sex that lose their connections in the other.
 
# %%
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(male_degree, female_degree, s=2, alpha=0.3)
limit = max(male_degree.max(), female_degree.max())
ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=1)
 
difference = male_degree - female_degree
labelled = pd.concat([difference.nlargest(5), difference.nsmallest(5)]).index
for gene in labelled:
    ax.annotate(
        gene_names.Symbol.get(gene, gene),
        (male_degree[gene], female_degree[gene]),
        fontsize=8,
    )
ax.set(xlabel="Connections in males", ylabel="Connections in females")
plt.show()
 
print(
    f"Correlation of degree between the sexes: r = {np.corrcoef(male_degree, female_degree)[0, 1]:.2f}"
)
 
# %% [markdown]
# The top hubs of each sex, with their degree in the other sex, their tissue specificity, and their sex difference in expression level (step 2a):
 
# %%
hubs = pd.DataFrame(
    {
        "male connections": male_degree,
        "female connections": female_degree,
        "tau": tau.reindex(network_genes),
        "peak": peak_condition.reindex(network_genes),
        "log2 male vs female": sex_difference["log2_male_vs_female"].reindex(
            network_genes
        ),
    }
).join(gene_names["Symbol"])
 
columns = [
    "Symbol",
    "male connections",
    "female connections",
    "tau",
    "peak",
    "log2 male vs female",
]
print("Top 10 male hubs")
display(hubs.nlargest(10, "male connections")[columns].round(2))
print("Top 10 female hubs")
display(hubs.nlargest(10, "female connections")[columns].round(2))
 
# %% [markdown]
# And the genes that lose most of their connections in the other sex (at least 200 connections in one sex):
 
# %%
hubs["ratio"] = (hubs["male connections"] + 1) / (hubs["female connections"] + 1)
big = hubs[(hubs["male connections"] >= 200) | (hubs["female connections"] >= 200)]
print("Hub in males, not in females")
display(big.nlargest(8, "ratio")[columns].round(2))
print("Hub in females, not in males")
display(big.nsmallest(8, "ratio")[columns].round(2))
 
# %% [markdown]
# Many of these genes peak in ovary or testis, tissues that are not in the networks. A gene that is low or noisy in one sex has weaker correlations there and loses connections, without any biological change in its partners.