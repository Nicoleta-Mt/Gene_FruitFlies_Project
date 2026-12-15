# %% [markdown]
# # Baseline co-expression network
#
# This notebook builds the baseline gene co-expression network for *Drosophila melanogaster* fro mthe full FlyAtlas2 dataset. Two genes are connected when their expression rises and falls together across samples.
#
# Steps:
#
# 1. Extract the individual repllicate FPKM values from the FlyAtlas2 database.
# 2. Clean the data: filter out lowly expressed genes and apply log2(FPKM + 1).
# 3. Build the network from pairwise gene correlations.
# 4. Describe the network: connections, most connected genes, influence of tissues.
# 5. Find groups of co-expressed genes (modules) and their function (GO enrichment)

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
# - **"Whole body" is not a tissue** but a mix of all tissues. We still have to decide whether it belongs in the network.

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
# Size of the tabe:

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
# Concluions:
#
# - The data is complete: every gene has a value in every sample. The empty `Replicate3` values belong to the conditions with only 2 replicates.
# - A quarter of all measurements are 0. We deal with that in step 2.
# - A few rows have the status `FAIL` or `HIDATA`. TODO: find out what this means.
#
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
#  Genes that are barely expressed give unreliable correlations: if a gene is 0 in almost every sample, its pattern is mostly noise. We remove those genes with two thresholds:
#
# 1. `MIN_FPKM`: from which FPKM do we count a gene as *expressed* in a sample?
# 2. `MIN_SAMPLES`: in how many samples must a gene be expressed to keep it?
#  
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
# With `12971` genes that is about 84 million pairs.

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
# All `9,048` connected genes and their `1,106,536`. Each dot is a gene, coloured by the tissue where it is most strongly expressed. Genes that are connected are pulled towards each other, so groups of connected genes end up close together. The lines are nearly transparent, otherwise the picture would be black. Computing might take some time.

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
# This plot shows the expression of the 5 most connected genes across all 120 samples. The shaded area is the testis samples.

# %%
is_testis = log_expression.columns.str.contains("testis")
testis_positions = np.flatnonzero(is_testis)

fig, ax = plt.subplots(figsize=(11, 4))
for gene in degree.index[:5]:
    ax.plot(log_expression.loc[gene].to_numpy(), label=hubs.loc[gene, "Symbol"])
ax.axvspan(testis_positions.min() - 0.5, testis_positions.max() + 0.5, alpha=0.2)
ax.set(xlabel="Samples (alphabetical)", ylabel="log2(FPKM + 1)", xticks=[])
ax.legend()
plt.show()

# %% [markdown]
# The same for the `1,000` most connected genes at once: each row is a gene, each column a sample, and the colour is the expression (darker = higher). The box marks the testis samples.

# %%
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
# We find modules with the **Leiden** algorithm. It splits the networks so that there are as many connections as possible *inside* modules and as few as possible *between* them (this score is called **modularity**). `RESOLUTION` sets the scale: higher values give more, smaller modules.
#
# **Why Leiden?**
#
# - It works directly on the network we built in section 3, so the modules follow from the same connections we described in section 4.
# - It finds the number of modules by itself. Methods like k-means need the number of groups in advance, and we don't know it.
# - It is fast enough for 1.1 million connections.
# - It improves on the older, widely used Louvain algorithm: Louvain can produce modules whose genes are not actually connected to each other, Leiden guarantees that every module is connected (Traag, Waltman & van Eck, 2019).
#
# The standard method for co-expression modules is **WGCNA**, which uses a different kind of network hierarchical clustering. At the end of this section we run a WGCNA-style analysis as an independent check, and compare the modules of both methods.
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
# Every gene without connections ends up in a "module" of its own, and some genes form very small groups. Small groups are not useful: there are too few genes to say what they do (GO enrichment in 5.8 needs enough genes). Modules smaller than `MIN_MODULE_SIZE` are marked as **unassigned** (`-1`).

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
# `RESOLUTION` is a choice we make, so we check how much the modules depend on it. We run Leiden at several resolutions and count the modules (of at least `MIN_MODULE_SIZE` genes), the size of the largest one, and the modularity.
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

pd.DataFrame(rows).set_index("resolution")

# %% [markdown]
# From 0.1 to 1.25 the modularity stays at 0.51 and almost every connected gene stays in a module: a highes resolution only splits large modules into smaller ones. Between 0.75 and 1.25 the result is stable: 13 to 14 modules, about 8,665 genes, modularity 0.51. Above 1.25 the structure breaks down: modularity drops to 0.41 at 1.5 and 0.30 at 2, and from 2 onwards about 1,000 genes fall into groups that are too small to count as a module.
#
# We keep `RESOLUTION = 1.0`: it has the highest modularity and lies in the middle of the stable range.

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
# ### What does each module do where?
#
# To see in which tissues, stages and sexes a module is active, we summarise each module with one expression profile: its **eigengene**. This is the first principle component of the module's genes: the pattern across the 120 samples that best describees all of them at once.
#
# - Each gene is first standardised (mean 0, standard deviation 1), so highly expressed genes do not dominate.
# - The sign of a principal component is arbitrary, so we flip it where needed: a high eigengene means the module's genes are high.
# - The percentage after each module is how much of the module's variation the eigengene explains. A high percentage means the genes really move together and the eigengene is a good summary.
#
# The heatmap shows the eigengene averaged per condition: red means the module is high there, blue that it is low.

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
explained.round(2)

# %%
per_condition = eigengenes.groupby(conditions).mean()
limit = per_condition.abs().max().max()

fig, ax = plt.subplots(figsize=(14, 5))
image = ax.imshow(per_condition.T, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
ax.set_xticks(range(len(per_condition)), per_condition.index, rotation=90, fontsize=7)
ax.set_yticks(
    range(len(per_condition.columns)),
    [f"M{module} ({explained[module]:.0%})" for module in per_condition.columns],
    fontsize=7,
)
fig.colorbar(image, label="Eigengene (mean per condition)")
plt.show()
