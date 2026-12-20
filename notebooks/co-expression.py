# %% [markdown]
# # Baseline co-expression network
#
# This notebook builds the baseline gene co-expression network for *Drosophila melanogaster* from the full FlyAtlas2 dataset. Two genes are connected when their expression rises and falls together across samples.
#
# Steps:
#
# 1. Extract the individual repllicate FPKM values from the FlyAtlas2 database.
# 2. Clean the data: filter out lowly expressed genes and apply log2(FPKM + 1).
# 3. Build the network from pairwise gene correlations.
# 4. Describe the network: connections, most connected genes, influence of tissues.
# 5. Find groups of co-expressed genes (modules) and their function (GO enrichment)
# 6. Check the modules with a second method (WGCNA).
# 7. Result: the gene modules of FlyAtlas2, where they are active and what they do

# %%
import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
import numpy as np
import networkx as nx
import igraph as ig
import leidenalg
from scipy.stats import hypergeom, false_discovery_control, linregress
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

DB_URL = "mysql+pymysql://fly:atlas@127.0.0.1:3307/FlyAtlas2"

SEED = 1 # Random seed for the layout, sampling and clustering, so every run gives the same result

MIN_FPKM = 1 # A gene counts as expressed in a sample at this FPKM or higher
MIN_SAMPLES = 12 # A gene is kept if it is expressed in at least this many samples
MIN_CORRELATION = 0.8 # Two genes are connected if their absolute correlation is at least this

RESOLUTION = 1.0 # Leiden resolution: higher gives more, smaller modules
MIN_MODULE_SIZE = 30 # Modules with fewer genes are marked as unassigned

engine = create_engine(DB_URL)

# %% [markdown]
# ## 1. Extract the data
#
# The FlyAtlas2 website only offers average expression per tissue. To compute correlations between genes we need the individual replicates, so we use the full SQL database. First: which tables does it contain?

# %%
from sqlalchemy import inspect

database = inspect(engine)

tables = pd.DataFrame(
    [
        {
            "table": name,
            "rows": pd.read_sql(f"SELECT COUNT(*) FROM `{name}`", engine).iat[0, 0],
            "columns": ", ".join(col["name"] for col in database.get_columns(name)),
        }
        for name in database.get_table_names()
    ]
).set_index("table")
tables

# %% [markdown]
# The tables we need:
#
# - **`Tissue`**: one row per condition (tissue, life stage and sex), with the number of replicates.
# - **`GeneFPKM`**: the expression of everty gene in every condition, with the seperate replicates (`Replicate1`-`Replicate3`) next to their average (`FPKM`).
# We need the replicates, not the average, because correlations need as many measureasments as possible.
#
# Useful later, for step 5 (modules and GO enrichment):
#
# - **`Gene`**: gene symbols and names, to translate IDs like `FBgn0000003`.
# - **`GeneWithOntol`** and **`Ontology`**: the Gene Ontology terms of each gene.
#
# We work at the gene level, so we skip the transcript tables (`Transcript*`).

# %% [markdown]
# ### Samples
#
# FlyAtlas2 measured gene expression in many tissues of adult males, adult females and larvae. Each combination of tissue, stage and sex is a **condition**, and each condition was measured 2 or 3 times (**replicates**). Every replicate is one sample.
#
# The `Tissue` table has one row per condition:

# %%
tissues = pd.read_sql("SELECT * FROM Tissue", engine)
tissues[["TissueID", "Stage", "Sex", "TissueName", "Replicates"]]

# %% [markdown]
# Number of replicates per tissue, split by stage and sex. A 0 means the tissue was not measured in that stage/sex:

# %%
tissues.pivot_table(
    index="TissueName",
    columns=["Stage", "Sex"],
    values="Replicates",
    aggfunc="sum",
    fill_value=0,
)

# %% [markdown]
# In total:

# %%
print(f"Conditions: {len(tissues)}")
print(f"Samples (all replicates): {tissues['Replicates'].sum()}")

# %% [markdown]
# What this means for the analysis:
#
# - **43 conditions, 120 samples.** With only 2-3 replicates per condition, we cannot build a seperate network per tissue: a correlation over 3 points means nothing. The baseline network therefore uses all samples together.
# - **Larvae are not split by sex** (`Both`). Differences between males and females can only be studied in adults.
# - **Only some tissues were measured in both stages**: midgut, hindgut, Malpighian tubules, fat body, salivary gland and carcass. These are the tissues we can use to compare larva with adult.
# - **Some tissues exist in only one sex**: testis and accessory glands (male), ovary and spermatheca (female).
# - **"Whole body" is not a tissue** but a mix of all tissues. We keep it in the network; in section 5 we check that the modules do not depend on it.

# %% [markdown]
# ### Expression values
#
# The `GeneFPKM` table has one row per gene per condition. `FBgn` is the gene ID and `TissueID` refers to the `Tissue` table. `Replicate1`-`Replicate3` are the seperate measurements, and `FPKM` is their average.
#
# **FPKM** (Fragments Per Kilobase of transcript per Million mapped reads) is how strongly a gene is expressed, corrected for the gene's length and for the total amount of RNA sequenced in the sample. 0 means no RNA of tha gene was found.

# %%
expression = pd.read_sql("SELECT * FROM GeneFPKM", engine)
expression.head()

# %% [markdown]
# Size of the table:

# %%
print(f"Rows: {len(expression):,}")
print(f"Genes: {expression['FBgn'].nunique():,}")
print(f"Conditions: {expression['TissueID'].nunique()}")

# %% [markdown]
# ### Checks
#
# Conditions with 2 replicates should have an empty `Replicate3`. We count how many replicate values each row has and compare that with the `Replicates` column of the `Tissue` table:

# %%
replicate_columns = ["Replicate1", "Replicate2", "Replicate3"]
measured = expression[replicate_columns].notna().sum(axis="columns")
expected = expression["TissueID"].map(tissues.set_index("TissueID")["Replicates"])

pd.crosstab(measured, expected, rownames=["measured"], colnames=["expected"])

# %% [markdown]
# How many measurements are 0, meaning the gene was not detected in that sample?

# %%
replicates = expression[replicate_columns]
zeros = (replicates == 0).sum().sum() / replicates.notna().sum().sum()
print(f"Measurements that are 0: {zeros:.0%}")

# %% [markdown]
# The `Status` column labels each row:

# %%
expression["Status"].value_counts()

# %% [markdown]
# Conclusions:
#
# - The data is complete: every gene has a value in every sample. The empty `Replicate3` values belong to the conditions with only 2 replicates.
# - A quarter of all measurements are 0. We deal with that in step 2.
# - A few rows have the status `FAIL` or `HIDATA` (0.03% of all rows, 57 genes). FlyAtlas2 calculated its values with Cuffdiff, and these are Cuffdiff's quality flags: `HIDATA` means "too many fragments in locus" (extremely abundant RNAs, such as the 7SL RNAs), `FAIL` means a numerical problem prevented a reliable estimate (Cufflinks documentation). The FlyAtlas2 website shows such values as "not available". We remove these genes in step 2.

# %%
flagged = expression[expression["Status"] != "OK"]
flagged.groupby("Status").agg(rows=("FBgn", "size"), genes=("FBgn", "nunique"))

# %% [markdown]
# ### From table to matrix
#
# To correlate genes we need a matrix with one row per gene and one column per sample. Each sample gets a readable name: stage, sex, tissue and replicate, for example `adult_male_midgut_r1`.

# %%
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

print(f"Genes: {fpkm.shape[0]:,}")
print(f"Samples: {fpkm.shape[1]}")
print(f"Missing values: {fpkm.isna().sum().sum()}")

# %% [markdown]
# A preview of the matrix (first 5 genes and samples). Each value is the FPKM of one gene in one sample:

# %%
fpkm.iloc[:5, :5]

# %% [markdown]
# ## 2. Clean the data
#
# We remove two kinds of genes before building the network:
#
# 1. **Genes with unreliable values:** genes with at least one value flagged `FAIL` or `HIDATA` (see section 1).
# 2. **Genes that are barely expressed:** they give unreliable correlations, because if a gene is 0 in almost every sample its pattern is mostly noise. We use two thresholds:
#    - `MIN_FPKM`: from which FPKM do we count a gene as *expressed* in a sample?
#    - `MIN_SAMPLES`: in how many samples must a gene be expressed to keep it?
#
# ### Unreliable values
#
# The flagged values are not usable. In the `HIDATA` rows 62% of all values are 0 and the replicates often disagree completely: the 7SL RNAs, which are highly expressed in every cell, are 0 in half of the tissues and high in only one or two replicates in the rest. Most `FAIL` values look normal, but some are up to 30 times higher than in any other tissue of the same gene. We follow FlyAtlas2, which treats these values as "not available", and remove every gene with a flagged value.

# %%
unreliable = flagged["FBgn"].unique()
fpkm = fpkm[~fpkm.index.isin(unreliable)]

print(f"Removed: {len(unreliable)} genes with an unreliable value")
print(f"Left: {len(fpkm):,} genes")

# %% [markdown]
# ### How strongly are genes expressed?
#
# This plot shows **every single measurement**: each gene in each sample (about 2 million values). The x-axis is the expression, the y-axis how many measurements have the expression.
#
# FPKM ranges from 0 to tens of thousands, so we use a log2 scale: log2(FPKM + 1). The `+ 1` keeps 0 at 0. Measurements of exactly 0 (26%) are left out, otherwise they would hide the rest. The dashed line is `MIN_FPKM`: everything to the right of it counts as expressed.

# %%
values = fpkm.to_numpy().ravel()

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(np.log2(values[values > 0] + 1), bins=121)
ax.axvline(np.log2(MIN_FPKM + 1), color="black", linestyle="--")
ax.set(xlabel="log2(FPKM + 1)", ylabel="Measurements")
plt.show()

# %% [markdown]
# ### In how many samples is each gene expressed?
#
# This plot shows **every gene once**. For each we count in how many of the 120 samples it is expressed (FPKM >= `MIN_FPKM`). The x-axis is that number (0-120), the y-axis how many genes have it.
#
# Genes on the left are expressed almost nowhere; genes on the far right are expressed in every sample. The dashed line is `MIN_SAMPLES`: genes to the left of it are removed.

# %%
samples_expressed = (fpkm >= MIN_FPKM).sum(axis="columns")

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(samples_expressed, bins=121)
ax.axvline(MIN_SAMPLES, color="black", linestyle="--")
ax.set(xlabel=f"Samples with FPKM ≥ {MIN_FPKM}", ylabel="Genes")
plt.show()

print(f"Kept: {(samples_expressed >= MIN_SAMPLES).sum():,} genes")
print(f"Removed: {(samples_expressed < MIN_SAMPLES).sum():,} genes")

# %% [markdown]
# What does the filter remove? Each row is a gene (`1,000` random genes), each column a sample, and the colour is the expression. The genes are sorted by the number of samples they are expressed in. Genes above the red line are removed: they are almost white (not expressed) with only a few spots. The colour scale stops at 8, so differences at lower values stay visible.

# %%
example = fpkm.sample(1000, random_state=0)
order = samples_expressed[example.index].sort_values().index
n_removed = (samples_expressed[order] < MIN_SAMPLES).sum()

fig, ax = plt.subplots(figsize=(11, 6))
image = ax.imshow(
    np.log2(example.loc[order] + 1),
    aspect="auto",
    cmap="Blues",
    interpolation="none",
    vmax=8,
)
ax.axhline(n_removed - 0.5, color="red")
ax.text(-2, n_removed / 2, "removed", ha="right", va="center", color="red")
ax.text(-2, (n_removed + 1000) / 2, "kept", ha="right", va="center")
ax.set(xticks=[], yticks=[], xlabel="Samples", ylabel="")
fig.colorbar(image, label="log2(FPKM + 1)")
plt.show()

# %% [markdown]
# Conclusions:
#
# - The expression values have two peaks: a tall, narrow one of very low values (noise or barely active genes) and a wider one of clearly expressed genes around log2(FPKM + 1) ≈ 3. `MIN_FPKM` cuts off the low peak.
# - Genes are split as well: many are expressed almost nowhere, and many in every sample (housekeeping genes, which every cell needs). With `MIN_SAMPLES` (about 4 conditions with 3 replicates) a gene has to be active in at least a few tissues.
#
# ### Filtering and log transform
#
# We keep the genes that pass the filter and convert their expression to log2(FPKM + 1). Without the log, a few genes with extremely high values would dominate the correlations; on a log scale, a doubling counts the same at any expression level.

# %%
log_expression = np.log2(fpkm[samples_expressed >= MIN_SAMPLES] + 1)

log_expression.iloc[:5, :5]

# %% [markdown]
# ## 3. Build the network
#
# For every pair of genes we compute the **Pearson correlation** (r) of their expression across the 120 samples. r runs from -1 to 1:
#
# - **r close to 1**: the genes go up and down together (co-expressed)
# - **r close to 0**: no relation
# - **r close to -1**: when one goes up, the other goes down.
#
# With `12918` genes that is about 83 million pairs.

# %%
correlation = np.corrcoef(log_expression, dtype=np.float32)
correlation.shape

# %% [markdown]
# ### How strongly are genes correlated?
#
# This plot shows **every gene pair once**: the x-axis is the correlation, the y-axis how many pairs have it. The dashed lines are `-MIN_CORRELATION` and `MIN_CORRELATION`: pairs outside them become connections in the network.

# %%
upper = np.triu(np.ones_like(correlation, dtype=bool), k=1)
pairs = correlation[upper]

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(pairs, bins=200, range=(-1, 1))
for cutoff in (-MIN_CORRELATION, MIN_CORRELATION):
    ax.axvline(cutoff, color="black", linestyle="--")
ax.set(xlabel="Pearson correlation (r)", ylabel="Gene pairs")
plt.show()

print(f"Gene pairs: {len(pairs):,}")
print(f"Positive (r ≥ {MIN_CORRELATION}): {(pairs >= MIN_CORRELATION).sum():,}")
print(f"Negative (r ≤ -{MIN_CORRELATION}): {(pairs <= -MIN_CORRELATION).sum():,}")

# %% [markdown]
# Almost all strong correlations are positive: genes that rise and fall together. Strong negative correlations (one gene up, the other down) are rare. Both count as a connection in the network, but they mean something different biologically, so we keep the sign (+ or -) of each connection.

# %% [markdown]
# ### The network
#
# Every pair with |r| >= `MIN_CORRELATION` becomes a **connection** (an edge) between two genes. We store the network as a list of connections: the two genes and their correlation. Because we keep r itself, we can always see whether a connection is positive or negative.

# %%
genes = log_expression.index.to_numpy()
gene_a, gene_b = np.nonzero(upper & (np.abs(correlation) >= MIN_CORRELATION))

edges = pd.DataFrame(
    {
        "gene_a": genes[gene_a],
        "gene_b": genes[gene_b],
        "correlation": correlation[gene_a, gene_b],
    }
)
edges.head()

# %% [markdown]
# How many genes are part of the network? A gene without any connection is **isolated**: its expression pattern is not strongly similar to any other gene.

# %%
connected_genes = pd.concat([edges["gene_a"], edges["gene_b"]]).nunique()

print(f"Connections: {len(edges):,}")
print(f"Connected genes: {connected_genes:,}")
print(f"Isolated genes: {len(genes) - connected_genes:,}")

# %% [markdown]
# ## 4. Describe the network
#
# First we look at the network as a whole, then at its most connected genes, and why they are so connected.
#
# ### What does the network look like?
#
# All `9,012` connected genes and their `1,101,970` connections. Each dot is a gene, coloured by the tissue where it is most strongly expressed. Genes that are connected are pulled towards each other, so groups of connected genes end up close together. The lines are nearly transparent, otherwise the picture would be black. Computing might take some time.

# %%
conditions = log_expression.columns.str.replace(r"_r\d$", "", regex=True)
peak_tissue = (
    log_expression.T.groupby(conditions).mean().T
    .idxmax(axis="columns")
    .str.replace(r"^(adult|larval)_(male|female|both)_", "", regex=True)
)

network = nx.from_pandas_edgelist(edges, "gene_a", "gene_b")
layout = nx.spring_layout(network, seed=SEED, iterations=50)

nodes = list(network.nodes)
xy = np.array([layout[gene] for gene in nodes])
index = {gene: i for i, gene in enumerate(nodes)}
lines = np.stack(
    [xy[edges["gene_a"].map(index)], xy[edges["gene_b"].map(index)]], axis=1
)

top_tissues = peak_tissue[nodes].value_counts().index[:8]
colors = dict(zip(top_tissues, plt.cm.tab10.colors))

fig, ax = plt.subplots(figsize=(10, 10))
ax.add_collection(LineCollection(lines, colors="black", linewidths=0.1, alpha=0.01))
ax.scatter(
    xy[:, 0], xy[:, 1], s=2,
    c=[colors.get(peak_tissue[gene], "lightgray") for gene in nodes],
)
for tissue, color in colors.items():
    ax.scatter([], [], color=color, s=20, label=tissue)
ax.legend()
ax.axis("off")
plt.show()

# %% [markdown]
# ### The network as a matrix
#
# In the drawing, a group where every gene is connected to every other gene collapses into a single point, so its size is hard to see. This matrix shows it better. Each row and column is a gene (a random sample of `2,000` connected genes, sorted by the tissue where they are highest). A black dot means the two genes are connected. Groups of genes that are all connected appear as black squares.

# %%
degree = pd.concat([edges["gene_a"], edges["gene_b"]]).value_counts()

sample = np.random.default_rng(SEED).choice(degree.index, 2000, replace=False)
order = peak_tissue[sample].sort_values()
positions = log_expression.index.get_indexer(order.index)
connected = np.abs(correlation[np.ix_(positions, positions)]) >= MIN_CORRELATION

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(connected, cmap="Greys", interpolation="none")
blocks = pd.Series(range(len(order)), index=order.to_numpy()).groupby(level=0)
large = blocks.size()[blocks.size() > 40].index
ax.set_yticks(blocks.mean()[large], large, fontsize=7)
ax.set_xticks([])
plt.show()

# %% [markdown]
# ### Connections per gene
#
# The number of connections of a gene is its **degree**. This plot shows **every connected gene once**: the x-axis is its number of connections, the y-axis how many genes have that many. The y-axis is logarithmic, because a few genes have far more connections than the rest.

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(degree, bins=121)
ax.set(xlabel="Connections", ylabel="Genes", yscale="log")
plt.show()

degree.describe()

# %% [markdown]
# ### The most connected genes
#
# Genes with many connections are called **hubs**. The `Gene` table gives their symbol and name:

# %%
gene_names = pd.read_sql("SELECT FBgn, Symbol, Name FROM Gene", engine).set_index("FBgn")

hubs = degree.head(15).to_frame("connections").join(gene_names)
hubs

# %% [markdown]
# ### Why are these genes hubs?
#
# The expression of the 5 most connected genes in every condition (mean of the replicates). Each row is a gene, each column a condition, and the colour is the expression (darker = higher).

# %%
top_hubs = degree.index[:5]
hub_profiles = log_expression.loc[top_hubs].T.groupby(conditions).mean().T

fig, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
image = ax.imshow(hub_profiles, aspect="auto", cmap="Blues", interpolation="none")
ax.set_xticks(range(len(hub_profiles.columns)), hub_profiles.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(top_hubs)), hubs.loc[top_hubs, "Symbol"])
fig.colorbar(image, label="log2(FPKM + 1)")
plt.show()

# %% [markdown]
# The same for the `1,000` most connected genes at once: each row is a gene, each column a sample, and the colour is the expression (darker = higher). The box marks the testis samples.

# %%
is_testis = log_expression.columns.str.contains("testis")
testis_positions = np.flatnonzero(is_testis)

fig, ax = plt.subplots(figsize=(11, 5))
image = ax.imshow(
    log_expression.loc[degree.index[:1000]],
    aspect="auto",
    cmap="Blues",
    interpolation="none",
)
ax.axvspan(testis_positions.min() - 0.5, testis_positions.max() + 0.5, fill=False)
ax.set(xlabel="Samples (alphabetical)", ylabel="Top 1,000 hubs", xticks=[], yticks=[])
fig.colorbar(image, label="log2(FPKM + 1)")
plt.show()

# %% [markdown]
# ## 5. Gene modules
#
# A **module** is a group of genes that are more strongly connected to each other than to the rest of the network. Genes in one module rise and fall together, which suggests they are regulated together or work in the same process.
#
# We find modules with the **Leiden** algorithm. It splits the network so that there are as many connections as possible *inside* modules and as few as possible *between* them (this score is called **modularity**). `RESOLUTION` sets the scale: higher values give more, smaller modules.
#
# **Why Leiden?**
#
# - It works directly on the network we built in section 3, so the modules follow from the same connections we described in section 4.
# - It finds the number of modules by itself. Methods like k-means need the number of groups in advance, and we don't know it.
# - It is fast enough for 1.1 million connections.
# - It improves on the older, widely used Louvain algorithm: Louvain can produce modules whose genes are not actually connected to each other, Leiden guarantees that every module is connected (Traag, Waltman & van Eck, 2019).
#
# The standard method for co-expression modules is **WGCNA**, which uses a different kind of network and hierarchical clustering. In section 6 we run a WGCNA-style analysis as an independent check, and compare the modules of both methods.
#
# We only use the positive connections: a module should contain genes that rise together. Each connection is weighted by its correlation.

# %%
positive = edges[edges["correlation"] > 0]
gene_index = pd.Series(np.arange(len(genes)), index=genes)

graph = ig.Graph(
    n=len(genes),
    edges=np.column_stack([
        gene_index[positive["gene_a"]].to_numpy(),
        gene_index[positive["gene_b"]].to_numpy(),
    ]),
)
graph.es["weight"] = positive["correlation"].to_numpy()

print(f"Negative connections left out: {len(edges) - len(positive):,}")
print(f"Graph: {graph.vcount():,} genes, {graph.ecount():,} connections")

# %%
partition = leidenalg.find_partition(
    graph,
    leidenalg.RBConfigurationVertexPartition,
    weights="weight",
    resolution_parameter=RESOLUTION,
    seed=SEED,
)
modules = pd.Series(partition.membership, index=genes, name="module")

print(f"Modularity: {partition.modularity:.3f}")
print(f"Groups found: {modules.nunique():,}")
modules.value_counts().head(15)

# %% [markdown]
# Every gene without connections ends up in a "module" of its own, and some genes form very small groups. Small groups are not useful: there are too few genes to say what they do (GO enrichment, below). Modules smaller than `MIN_MODULE_SIZE` are marked as **unassigned** (`-1`).

# %%
membership = pd.Series(partition.membership, index=genes)
sizes = membership.map(membership.value_counts())
modules = membership.where(sizes >= MIN_MODULE_SIZE, -1).rename("module")

isolated = np.array(graph.degree()) == 0
unassigned = modules == -1

print(f"Modules: {modules[~unassigned].nunique()}")
print(f"Genes in a module: {(~unassigned).sum():,}")
print(f"Unassigned: {unassigned.sum():,} "
      f"({isolated.sum():,} without connections, "
      f"{unassigned.sum() - isolated.sum():,} in groups smaller than {MIN_MODULE_SIZE})")

# %% [markdown]
# ### Choosing the resolution
#
# `RESOLUTION` is a choice we make, so we check how much the modules depend on it. We run Leiden at several resolutions and compare the modularity, the number of modules (of at least `MIN_MODULE_SIZE` genes), and how many genes are in a module. The dashed line is the resolution we use.
#
# A good resolution lies in a range where the result barely changes: then the modules are a property of the data, not of our setting.

# %%
rows = []
for resolution in [0.1, 0.2, 0.5, 0.75, 1, 1.25, 1.5, 2, 5, 10]:
    result = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=SEED,
    )
    group_sizes = np.array(result.sizes())
    kept = group_sizes[group_sizes >= MIN_MODULE_SIZE]
    rows.append({
        "resolution": resolution,
        "modules": len(kept),
        "largest": kept.max(initial=0),
        "genes in a module": kept.sum(),
        "modularity": round(result.modularity, 3),
    })
resolution_results = pd.DataFrame(rows).set_index("resolution")

fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
for ax, column in zip(axes, ["modularity", "modules", "genes in a module"]):
    ax.plot(resolution_results.index, resolution_results[column], marker="o")
    ax.axvline(RESOLUTION, color="black", linestyle="--")
    ax.set(xscale="log", xlabel="Resolution", ylabel=column.capitalize())
plt.show()

resolution_results

# %%
check = leidenalg.find_partition(
    graph,
    leidenalg.RBConfigurationVertexPartition,
    weights="weight",
    resolution_parameter=1.25,
    seed=SEED,
)
assigned = modules[modules >= 0]
other = pd.Series(check.membership, index=genes)[assigned.index]
same = pd.crosstab(assigned, other).max(axis="columns").sum() / len(assigned)
print(f"Genes that stay together with most of their module at resolution 1.25: {same:.0%}")


# %% [markdown]
# From 0.1 to 1.25 the modularity stays at 0.51 and almost every connected gene stays in a module: a higher resolution only splits large modules into smaller ones. Resolutions 1.0 and 1.25 both give 15 modules, and 95% of the genes stay in the same module; at 0.75 a few of them merge (12 modules). In this range about 8,635 genes are in a module. Above 1.25 the structure breaks down: modularity drops to 0.41 at 1.5 and 0.30 at 2, and from 2 onwards 1,000 to 2,000 genes fall into groups that are too small to count as a module.
#
# We keep `RESOLUTION = 1.0`: it has the highest modularity and lies in the stable range.

# %% [markdown]
# ### Does the result depend on the whole-body samples?
#
# The 9 whole-body samples are not a tissue but a mix of all tissus (section 1). Genes could be connected because they are high in the tissue that dominates that mix. To check whether these samples shape the modules, we repeat the steps above without them (filter, log2, correlation, Leiden with the same settings) and compare the modules with the **Adjusted Rand Index (ARI)**: 1 means identical, 0 means no more similar than chance. Per module we also show which share of its genes end up together in one module without whole body.

# %%
def adjusted_rand_index(table):
    """Similarity of two splits of the same genes, from their crosstab: 1 = identical, 0 = chance."""
    def pairs(n):
        return n * (n - 1) / 2

    counts = np.asarray(table)
    together = pairs(counts).sum()
    rows = pairs(counts.sum(axis=1)).sum()
    columns = pairs(counts.sum(axis=0)).sum()
    expected = rows * columns / pairs(counts.sum())
    return (together - expected) / ((rows + columns) / 2 - expected)


no_whole_body = fpkm.loc[:, ~fpkm.columns.str.contains("whole_body")]
expressed = (no_whole_body >= MIN_FPKM).sum(axis="columns") >= MIN_SAMPLES
log_no_whole_body = np.log2(no_whole_body[expressed] + 1)

r = np.corrcoef(log_no_whole_body, dtype=np.float32)
source, target = np.nonzero(np.triu(r >= MIN_CORRELATION, k=1))
graph_no_whole_body = ig.Graph(n=len(r), edges=np.column_stack([source, target]))
graph_no_whole_body.es["weight"] = r[source, target]
del r

result = leidenalg.find_partition(
    graph_no_whole_body,
    leidenalg.RBConfigurationVertexPartition,
    weights="weight",
    resolution_parameter=RESOLUTION,
    seed=SEED,
)
membership_no_whole_body = pd.Series(result.membership, index=log_no_whole_body.index)
sizes_no_whole_body = membership_no_whole_body.map(membership_no_whole_body.value_counts())
modules_no_whole_body = membership_no_whole_body.where(sizes_no_whole_body >= MIN_MODULE_SIZE, -1)

shared = modules.index.intersection(modules_no_whole_body.index)
with_wb, without_wb = modules[shared], modules_no_whole_body[shared]
in_both = (with_wb >= 0) & (without_wb >= 0)
table = pd.crosstab(with_wb[in_both], without_wb[in_both])

print(f"Samples: {log_no_whole_body.shape[1]} (without the {fpkm.shape[1] - log_no_whole_body.shape[1]} whole-body samples)")
print(f"Genes: {len(log_no_whole_body):,} (with whole body: {len(genes):,})")
print(f"Positive connections: {len(source):,} (with whole body: {graph.ecount():,})")
print(f"Modules: {modules_no_whole_body[modules_no_whole_body >= 0].nunique()} (with whole body: {modules[modules >= 0].nunique()})")
print(f"Adjusted Rand Index: {adjusted_rand_index(table):.2f}")

(table.max(axis="columns") / table.sum(axis="columns")).round(2).rename(lambda module: f"M{module}").rename("share inside best match")

# %% [markdown]
# Without the whole-body samples the modules are almost the same: the ARI is 0.81, and 13 of the 15 modules lie for 85% or more inside one module of the new network. Only M2 and M4 are split more. The whole-body samples do add many connections (about 50% more), because a whole-body sample contains every tissue: genes of one tissue program are high together in the whole body as well. They strengthen the existing tissue patterns, but no module depends on them, so we keep them.

# %% [markdown]
# ### Modules in the matrix
#
# The same matrix as in section 4, but now the genes are sorted by module instead of by tissue (a random sample of `2,000` genes that are in a module). A black dot means two genes are connected; each red box is one module. If Leiden found real groups, every box is filled with dots, with few dots outside the boxes.
#
# The coloured strip on the left shows the tissue where each gene is highest (same colours as the network drawing in section 4, other tissues in grey). This shows how modules relate to tissues: a module with one colour belongs to one tissue, a module with several colours is shared between tissues.

# %%
sample = modules[modules >= 0].sample(2000, random_state=SEED).sort_values()
positions = log_expression.index.get_indexer(sample.index)
connected = correlation[np.ix_(positions, positions)] >= MIN_CORRELATION

n = len(sample)
strip_width = n / 30
strip = np.array([to_rgb(colors.get(peak_tissue[gene], "lightgray")) for gene in sample.index])
blocks = pd.Series(np.arange(n)).groupby(sample.to_numpy()).agg(["min", "max", "mean"])

fig, ax = plt.subplots(figsize=(9, 8))
ax.imshow(connected, cmap="Greys", interpolation="none", extent=(-0.5, n - 0.5, n - 0.5, -0.5))
ax.imshow(strip[:, None, :], interpolation="none", extent=(-2 * strip_width, -strip_width / 2, n - 0.5, -0.5))
for start, end in blocks[["min", "max"]].itertuples(index=False):
    ax.add_patch(Rectangle(
        (start - 0.5, start - 0.5), end - start + 1, end - start + 1,
        fill=False, edgecolor="red", linewidth=0.8,
    ))
ax.set(xlim=(-2 * strip_width, n - 0.5), ylim=(n - 0.5, -0.5), aspect="equal", xticks=[])
ax.set_yticks(blocks["mean"], [f"M{module}" for module in blocks.index], fontsize=7)
for tissue, color in colors.items():
    ax.scatter([], [], color=color, s=20, label=tissue)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
plt.show()

# %% [markdown]
# ### Eigengenes: one profile per module
#
# To see in which tissues, stages and sexes a module is active, we summarise each module with one expression profile: its **eigengene**. This is the first principle component of the module's genes: the pattern across the 120 samples that best describees all of them at once.
#
# - Each gene is first standardised (mean 0, standard deviation 1), so highly expressed genes do not dominate.
# - The sign of a principal component is arbitrary, so we flip it where needed: a high eigengene means the module's genes are high.
# - `explained` is how much of the module's variation the eigengene explains: a high value means the genes really move together.
#
# The eigengenes are averaged per condition and shown in the final figure (section 7).

# %%
scaled = log_expression.sub(log_expression.mean(axis="columns"), axis="rows")
scaled = scaled.div(log_expression.std(axis="columns"), axis="rows")
in_module = modules[modules >= 0]

eigengenes, explained = {}, {}
for module, members in in_module.groupby(in_module):
    values = scaled.loc[members.index].to_numpy()
    _, singular, components = np.linalg.svd(values, full_matrices=False)
    first = components[0]
    eigengenes[module] = first * np.sign(np.corrcoef(first, values.mean(axis=0))[0, 1])
    explained[module] = singular[0] ** 2 / (singular ** 2).sum()

eigengenes = pd.DataFrame(eigengenes, index=log_expression.columns)
explained = pd.Series(explained)

per_condition = eigengenes.groupby(conditions).mean()
limit = per_condition.abs().max().max()

# %% [markdown]
# ### What do the modules do?
#
# The **Gene Ontology (GO)** describes what genes do, with terms such as "spermatogenesis" or "cell division". FlyAtlas2 stores the GO terms of each gene in `GeneWithOntol` and the names of the terms in `Ontology`.
#
# We only use **biological process** terms: they describe which process a gene takes part in, which is the question for a module. We keep only the annotations of the 12,918 genes that passed filtering (section 2), because those are the genes a module can contain.
#
# > Note: the database only contains the terms a gene is directly annotated with, not the broader terms above them (a gene annotated with "meiotic cell cycle" is not also listed under "cell cycle"). We can therefore find specific processes, but may miss general ones.

# %%
go = pd.read_sql(
    """
    SELECT g.FBgn, o.GOid, o.GOname
    FROM GeneWithOntol AS g
    JOIN Ontology AS o ON o.GOid = g.GOid
    WHERE o.GOtype = 'biological process'
      AND o.GOid <> '0008150'
    """,
    engine,
)
go = go[go["FBgn"].isin(genes)]

print(f"Annotations: {len(go):,}")
print(f"Terms: {go['GOid'].nunique():,}")
annotated = go["FBgn"].nunique()
print(f"Genes with at least one term: {annotated:,} of {len(genes):,} ({annotated / len(genes):.0%})")

# %% [markdown]
# Most genes have at least one biological process term, enough to test the modules.

# %% [markdown]
# ### GO enrichment
#
# For each module and each GO term we ask: does the module contain **more genes with this term than expected by chance**? Example: if 2% of all genes have the term "spermatogenesis", a random module of 500 genes would contain about 10 of them. If the module contains 80, the term is **enriched**: the module is probably about spermatogenesis.
#
# - **Background:** the genes that passed filtering and have at least one GO term. Genes without any term cannot be counted either way.
# - **Test:** the hypergeometric test gives the chance of finding at least this many genes with the term in a random group of the same size.
# - **Fold:** how many times more often the term occurs in the module than in the background.
# - **Term size:** we only test terms with 5 to 500 genes. Smaller ones are too small to test, larger ones are too general to say anything about a module.
# - **FDR:** we run thousands of tests (every term in every module), so some would look significant by chance. The p-values are corrected with Benjamini-Hochberg; we call a term enriched at FDR < 0.05.

# %%
background = go["FBgn"].unique()
module_size = in_module[in_module.index.isin(background)].value_counts()

term_size = go["GOid"].value_counts()
term_size = term_size[term_size.between(5, 500)]
term_names = go.drop_duplicates("GOid").set_index("GOid")["GOname"]

annotations = go[go["GOid"].isin(term_size.index)]
annotations = annotations.assign(module=annotations["FBgn"].map(in_module)).dropna(subset=["module"])

enrichment = (
    pd.crosstab(annotations["GOid"], annotations["module"].astype(int))
    .stack()
    .rename("hits")
    .reset_index()
)
enrichment["term"] = enrichment["GOid"].map(term_names)
enrichment["term size"] = term_size[enrichment["GOid"]].to_numpy()
enrichment["module size"] = module_size[enrichment["module"]].to_numpy()
enrichment["fold"] = (enrichment["hits"] / enrichment["module size"]) / (enrichment["term size"] / len(background))
enrichment["p"] = hypergeom.sf(enrichment["hits"] - 1, len(background), enrichment["term size"], enrichment["module size"])
enrichment["fdr"] = false_discovery_control(enrichment["p"])

print(f"Background: {len(background):,} genes, {len(term_size):,} terms tested")
print(f"Tests: {len(enrichment):,}, enriched (FDR < 0.05): {(enrichment['fdr'] < 0.05).sum():,}")

# %%
top_terms = (
    enrichment[enrichment["fdr"] < 0.05]
    .sort_values("p")
    .groupby("module")
    .head(3)
    .sort_values(["module", "p"])
)

with pd.option_context("display.max_colwidth", None):
    display(top_terms[["module", "term", "hits", "module size", "term size", "fold", "fdr"]].round({"fold": 1}))

# %% [markdown]
# Most modules have enriched GO terms that fit the tissue where they are active; the interpretation per module follows in section 7. Modules with only a few enriched terms, or terms with few genes, should be read with care. M12 has a single enriched term, and its hub gene is a snoRNA: see the gene types below.

# %% [markdown]
# ### What kind of genes are in each module?
#
# M12 has only one enriched GO term, and its hub gene is a snoRNA: a small non-coding RNA. Non-coding RNAs rarely have GO terms, so a module made of them can hardly be tested with GO. We check the **gene type** (`BioType` in the `Gene` table) of every gene, and compare each module with all filtered genes.

# %%
biotype = pd.read_sql("SELECT FBgn, BioType FROM Gene", engine).set_index("FBgn")["BioType"]

composition = pd.crosstab(in_module, biotype.reindex(in_module.index), normalize="index")
composition.index = [f"M{module}" for module in composition.index]
composition.loc["all genes"] = biotype.reindex(genes).value_counts(normalize=True)

composition.fillna(0).mul(100).round(1)

# %% [markdown]
# M12 is a **snoRNA module**: 91% of its genes are small nucleolar RNAs, and only 4 code for a protein. Its one GO term, cytoplasmic translation, comes from three of those four, among them the ribosomal proteins RpL38 and RpL39. snoRNAs are often produced from the introns of other genes, and how well RNA-seq measures them depends on how the samples were prepared, so this module may partly reflect a technical effect rather than a biological program.
#
# M8 (accessory glands) and M9 (testis and nervous system) contain about four to five times more long non-coding RNAs (lncRNA) than average, which may explain why M9 has hardly any GO terms. In M1 (testis) the share of lncRNAs is average: its many genes without a known function are mostly unstudied protein-coding genes.

# %% [markdown]
# ## 6. Check: comparison with WGCNA
#
# Are the modules a property of the data, or of the Leiden algorithm? To check, we find modules a second, independent way, with **WGCNA** (Zhang & Horvath, 2005): the standard method for co-expression modules. Then we compare the modules of both methods.
#
# ### Choosing the soft threshold
#
# Instead of a hard cutoff (connected if |r| >= 0.8), WGCNA gives every pair of genes a **weight** between 0 and 1:
#
# $$
# w_{ij} = \left( \frac{1 + r_{ij}}{2} \right)^{\beta}
# $$
#
# A correlation of 1 gives weight 1, a correlation of -1 gives weight 0 (a *signed* network: like our Leiden network, only genes that rise together are connected). Raising the weight to the power $\beta$ pushes weak correlations towards 0, while strong ones stay high.
#
# WGCNA chooses $\beta$ so that the network becomes approximately **scale-free**: a few hub genes with very many connections, and many genes with few. For each $\beta$ we compute each gene's **connectivity** (the sum of its weights), and measure how well their distribution fits a scale-free network ($R^2$ of a straight line on a log-log scale). We take the lowest $\beta$ with $R^2 \geq 0.8$ (dashed lines).

# %%
weights = (1 + correlation) / 2

fits = []
for beta in range(2, 22, 2):
    connectivity = (weights ** beta).sum(axis=1) - 1
    counts, bin_edges = np.histogram(connectivity, bins=10)
    middle = (bin_edges[:-1] + bin_edges[1:]) / 2
    keep = counts > 0
    slope, _, r, _, _ = linregress(np.log10(middle[keep]), np.log10(counts[keep] / counts.sum()))
    fits.append({
        "beta": beta,
        "scale-free fit (R²)": round(-np.sign(slope) * r ** 2, 2),
        "slope": round(slope, 2),
        "mean connectivity": round(float(connectivity.mean()), 1),
    })

soft_threshold = pd.DataFrame(fits).set_index("beta")
beta = soft_threshold.index[soft_threshold["scale-free fit (R²)"] >= 0.8].min()

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
left.plot(soft_threshold.index, soft_threshold["scale-free fit (R²)"], marker="o")
left.axhline(0.8, color="black", linestyle="--")
left.set(xlabel="β", ylabel="Scale-free fit (R²)")
right.plot(soft_threshold.index, soft_threshold["mean connectivity"], marker="o")
right.set(xlabel="β", ylabel="Mean connectivity", yscale="log")
for ax in (left, right):
    ax.axvline(beta, color="black", linestyle="--")
left.set_xticks(soft_threshold.index)
right.set_xticks(soft_threshold.index)
plt.show()

print(f"Chosen beta: {beta}")
soft_threshold

# %% [markdown]
# At $\beta = 10$ the scale-free fit first reaches $R^2 \geq 0.8$ (0.83), so we use $\beta = 10$. Higher powers do not improve the fit (0.81 to 0.83 up to $\beta = 16$, then below 0.8), but make the network sparser (lower mean connectivity).

# %% [markdown]
# ### WGCNA: topological overlap and clustering
#
# with $\beta$ chosen, every pair of genes gets an **adjacency** $a_{ij} = w_{ij}^{\beta}$. WGCNA does not cluster these directly, but first computes the **topological overlap (TOM)**: two genes are similar if they are strongly connected to each other *and* to the same other genes.
#
# $$
# \mathrm{TOM}_{ij} = \frac{\sum_{u} a_{iu} a_{uj} + a_{ij}}{\min(k_i, k_j) + 1 - a_{ij}}
# $$
#  where $k_i = \sum_u a_{iu}$ is the connectivity of gene $i$. Shared neighbours make TOM less sensitive to noise than a single correlation.
#
#  The genes are then clustered with **hierarchical clustering** (average linkage) on the distance $1 - \mathrm{TOM}$: the two most similar genes or groups are merged step by step, which builds a tree. Modules are the branches of this tree.
#
#  WGCNA cuts the tree with the **Dynamic Tree Cut** (Langfelder, Zhang & Horvath, 2008), an R package. We use the simpler **static cut**, which WGCNA also offers: the tree is cut into a fixed number of branches, and branches smaller than `MIN_MODULE_SIZE` are unassigned, like for Leiden. Because we do not know the right number in advance, we try several.

# %%
adjacency = weights ** beta
np.fill_diagonal(adjacency, 0)
connectivity = adjacency.sum(axis=1)

tom = (adjacency @ adjacency + adjacency) / (np.minimum.outer(connectivity, connectivity) + 1 - adjacency)
np.fill_diagonal(tom, 1)

tree = linkage(squareform(1 - tom, checks=False), method="average")
print(f"Tree built for {len(tree) + 1:,} genes")

# %%
cuts = []
for branches in [20, 50, 100, 200, 400]:
    clusters = pd.Series(fcluster(tree, t=branches, criterion="maxclust"), index=genes)
    cluster_sizes = clusters.value_counts()
    kept = cluster_sizes[cluster_sizes >= MIN_MODULE_SIZE].to_numpy()
    cuts.append({
        "branches": branches,
        "modules": len(kept),
        "largest": kept.max(initial=0),
        "genes in a module": kept.sum(),
    })

cut_results = pd.DataFrame(cuts).set_index("branches")
cut_results

# %% [markdown]
# A static cut always leaves one very large module, and almost every gene ends up in a module: genes that are only weakly connected still belong to some branch of the tree. This is the known weakness of the static cut that the Dynamic Tree Cut solves. We choose the cut that gives the same number of modules as Leiden, so both methods are compared at the same level of detail.

# %%
branches = (cut_results["modules"] - in_module.nunique()).abs().idxmin()

wgcna_clusters = pd.Series(fcluster(tree, t=branches, criterion="maxclust"), index=genes)
wgcna_sizes = wgcna_clusters.map(wgcna_clusters.value_counts())
wgcna_kept = wgcna_clusters.where(wgcna_sizes >= MIN_MODULE_SIZE)
by_size = wgcna_kept.value_counts().index
wgcna_modules = wgcna_kept.map({cluster: number for number, cluster in enumerate(by_size)}).fillna(-1).astype(int)

print(f"Cut: {branches} branches, {wgcna_modules[wgcna_modules >= 0].nunique()} modules")
wgcna_modules.value_counts()

# %% [markdown]
# The static cut gives the same number of modules as Leiden, but they are distributed differently: the four largest WGCNA modules are each larger than the largest Leiden module, and only a few hundred genes remain unassigned (Leiden: serveral thousand). Genes that Leiden leaves out because they have no strong connections are added to the large WGCNA modules. In the next step we check how the modules of both methods overlap.

# %% [markdown]
# ### Comparison: Leiden vs WGCNA
#
# Do two very different methods find the same groups? We compare them in three ways:
#
# - **Overlap heatmap:** each row is a Leiden module (M), each column a WGCNA module (W). The colour is the share of the Leiden module's genes that end up in that WGCNA module, the number is the gene count. A dark cell means a Leiden module lies almost completely inside one WGCNA module; several lighter cells in one row mean it was split.
# - **Adjusted Rand Index (ARI):** one number for how similar the two splits are, over the genes that are in a module in both methods. 1 means identical, 0 means no more similar than chance.
# - **Best match per Leiden module:** the WGCNA module with the highest **Jaccard index** (shared genes divided by all genes in either module; 1 means identical), and the share of the Leiden module that lies inside it.

# %%
overlap = pd.crosstab(modules, wgcna_modules)
overlap.index = ["unassigned" if module == -1 else f"M{module}" for module in overlap.index]
overlap.columns = ["unassigned" if module == -1 else f"W{module}" for module in overlap.columns]
shares = overlap.div(overlap.sum(axis="columns"), axis="rows")

fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
for i, j in zip(*np.nonzero(shares.to_numpy() >= 0.05)):
    ax.text(j, i, overlap.iat[i, j], ha="center", va="center", fontsize=7,
            color="white" if shares.iat[i, j] > 0.5 else "black")
ax.set_xticks(range(len(overlap.columns)), overlap.columns, rotation=90)
ax.set_yticks(range(len(overlap.index)), overlap.index)
ax.set(xlabel="WGCNA module", ylabel="Leiden module")
fig.colorbar(image, label="Share of the Leiden module's genes")
plt.show()

# %%
both = overlap.drop(index="unassigned", columns="unassigned")
print(f"Adjusted Rand Index: {adjusted_rand_index(both):.2f}")

leiden_totals = overlap.sum(axis="columns")
wgcna_totals = overlap.sum(axis="rows")
jaccard = both / (leiden_totals[both.index].to_numpy()[:, None] + wgcna_totals[both.columns].to_numpy() - both)

best_match = jaccard.idxmax(axis="columns")
matches = pd.DataFrame({
    "best WGCNA match": best_match,
    "Jaccard": jaccard.max(axis="columns").round(2),
    "share inside match": [round(both.loc[m, w] / leiden_totals[m], 2) for m, w in best_match.items()],
})
matches

# %%
left_out = overlap.loc["unassigned"]
moved = left_out.drop("unassigned")

print(f"Genes unassigned by Leiden: {left_out.sum():,}")
print(f"Of these, in a WGCNA module: {moved.sum():,} ({moved.sum() / left_out.sum():.0%})")
moved.sort_values(ascending=False).head(5)

# %% [markdown]
# The two methods largely agree (ARI = 0.53), but WGCNA works at a coarser level:
#
# - **The core modules are found by both methods.** 7 of the 15 Leiden modules lie for 87% or more inside a single WGCNA module, and the snoRNA module (M12) is found almost identically (Jaccard 0.80).
# - **WGCNA merges related Leiden modules.** W0 combines testis (M1, M9) and accessory glands (M8), W1 combines both nervous-system modules (M3, M11). Leiden keeps these apart, and the GO terms show they have different functions (e.g. spermatogenesis vs seminal fluid).
# - **The methods disagree on the loose modules** (M2, M5): less than half of their genes lie in a single WGCNA module. Where genes move together only weakly, the split depends on the method.
# - **WGCNA places almost all genes in a module**: 94% of the genes Leiden leaves unassigned end up in a WGCNA module, mostly in the four largest.
#
# The modules are therefore not an artefact of Leiden: the main groups appear with both methods. Part of the difference comes from our simplified WGCNA (static instead of Dynamic Tree Cut), so this comparison does not show that one method is better, only that Leiden gives a finer split here.

# %% [markdown]
# ## 7. Result: gene modules in FlyAtlas2
#
# This section brings the results of sections 5 and 6 together: one table with everything we know per module, and one figure that shows where each module is active, what it does, and how the modules relate.

# %% [markdown]
# ### Overview of the modules
#
# One table with everything we know per module: its size, how tightly its genes move together (`explained`), where it is active (`highest in`), how many GO terms are enriched, the strongest one, and its **hub gene**: the gene with the most connections inside the module, the most typical gene of the module.

# %%
module_a = positive["gene_a"].map(modules)
module_b = positive["gene_b"].map(modules)
inside = positive[(module_a == module_b) & (module_a >= 0)]
inside_degree = pd.concat([inside["gene_a"], inside["gene_b"]]).value_counts()
hub_genes = inside_degree.groupby(modules).idxmax()

significant = enrichment[enrichment["fdr"] < 0.05]
overview = pd.DataFrame({
    "genes": in_module.value_counts(),
    "explained": explained.round(2),
    "highest in": per_condition.apply(lambda column: ", ".join(column.nlargest(3).index)),
    "enriched terms": significant["module"].value_counts(),
    "top GO term": significant.sort_values("p").groupby("module")["term"].first(),
    "hub gene": hub_genes.map(gene_names["Symbol"]).fillna(hub_genes),
})
overview = overview.fillna({"enriched terms": 0, "top GO term": "none"}).astype({"enriched terms": int})
overview.index = [f"M{module}" for module in overview.index]

with pd.option_context("display.max_colwidth", None):
    display(overview)

# %% [markdown]
# ### Where each module is active, what it does, and how modules relate
#
# Each row is a module, each column a condition. The colour is the module's eigengene averaged per condition: red means the module is high there, blue that it is low. Modules are numbered by size (M0 is the largest). Each module is labelled with its strongest GO term (lowest FDR), or with its most common gene type if it has no enriched terms. The label is a single term, not a summary: for small modules it can rest on a few genes (M11, M12), so the interpretation per module is in the conclusion below. The percentage is how much of the module's variation its eigengene explains.
#
# The tree on the left is an **eigengene dendrogram** (Langfelder & Horvath, 2007): modules are clustered on the correlation between their eigengenes (distance $1 - r$, average linkage). Modules whose activity rises and falls together end up on the same branch. Such groups of related modules are called **meta-modules**.

# %%
between_modules = eigengenes.corr().to_numpy()
eigengene_tree = linkage(squareform(np.clip(1 - between_modules, 0, None), checks=False), method="average")

labels = overview["top GO term"].where(
    overview["top GO term"] != "none",
    composition.idxmax(axis="columns"),
)
n_modules = len(eigengenes.columns)

fig, (tree_ax, ax) = plt.subplots(
    1, 2, figsize=(16, 7), layout="constrained", gridspec_kw={"width_ratios": [1, 8]},
)
leaves = dendrogram(
    eigengene_tree, orientation="left", no_labels=True,
    color_threshold=0, above_threshold_color="black", ax=tree_ax,
)["leaves"]
ordered = eigengenes.columns[leaves]

image = ax.imshow(
    per_condition[ordered].T, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto",
    origin="lower", extent=(-0.5, len(per_condition) - 0.5, 0, 10 * n_modules),
)
ax.set_xticks(range(len(per_condition)), per_condition.index, rotation=90, fontsize=7)
ax.yaxis.tick_right()
ax.set_yticks(
    5 + 10 * np.arange(n_modules),
    [f"M{module}: {labels[f'M{module}']} ({explained[module]:.0%})" for module in ordered],
    fontsize=8,
)
tree_ax.set(yticks=[], xlabel="Distance (1 − r)")
fig.colorbar(image, ax=ax, location="top", shrink=0.5, label="Eigengene (mean per condition)")
plt.show()

# %% [markdown]
# ### Conclusion
#
# **Which groups of genes work together in the FlyAtlas2 network?**
#
# - **15 modules** hold 8,636 of the 12,918 genes. The structure is clear (modularity 0.51) and stable: at resolution 1.25, 95% of the genes stay in the same module; at 0.75 a few modules merge.
# - **Most modules are tissue programs** with a function that fits the tissue: sperm production in testis (M1), seminal fluid in the accessory glands (M8), synaptic transmission in the nervous system (M3), digestion in the midgut (M4), larval glue in the salivary gland (M10).
# - **Two modules span tissues with a shared function:** cell division and RNA processing in ovary and testis (M0), and protein production for secretion in several secreting tissues (M7).
# - **Modules form meta-modules:** male reproduction (M1, M9, M8) and the nervous system (M3, M11) are the clearest. WGCNA merges M1, M8 and M9 into one module (W0), and M3 and M11 into another (W1), so these groups are found by two independent methods.
# - **M12 is a snoRNA module**; its only GO term comes from three of its four protein-coding genes. It may partly be a technical effect.
#
# **Limitations**
#
# - The network is built over all samples together, so modules mainly group genes by the tissue where they are high. Co-regulation *within* a tissue is not visible here; the sex-specific networks (`sex-networks.py`) look at connections within tissues.
# - GO terms in the database are direct annotations only, and many testis genes have no known function.
# - The WGCNA check uses a static instead of a dynamic tree cut.
# - How the modules depend on the correlation cutoff is tested in `threshold-sensitivity.py`; how stable they are under resampling is not tested yet.
