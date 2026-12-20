# %% [markdown]
# # Threshold sensitivity in the co-expression network
#
# This notebook explores how gene-expression and Pearson-correlation cutoffs
# change network size and how strongly each network depends on its tissue
# samples. It uses the replicate-level FlyAtlas2 FPKM matrix produced by the
# main project pipeline.
#
# The analysis keeps the existing `FPKM >= 1` expression cutoff and
# `log2(FPKM + 1)` transformation fixed. It varies:
#
# - `MIN_SAMPLES`: the number of samples in which a gene must have FPKM >= 1.
# - `MIN_CORRELATION`: the minimum absolute Pearson correlation for an edge.
#
# Tissue influence is measured by removing all samples for one tissue, then
# checking what fraction of the original network edges no longer pass the same
# correlation cutoff.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

REPLICATE_MATRIX_PATH = ROOT / "data" / "processed" / "replicate-matrix.parquet"
OUTPUT_DIR = ROOT / "results" / "threshold-sensitivity"

MIN_FPKM = 1
MIN_SAMPLES = 12
MIN_CORRELATION = 0.8
MIN_SAMPLES_VALUES = (3, 6, 9, MIN_SAMPLES, 18, 24, 36, 48, 60)
MIN_CORRELATION_VALUES = (0.5, 0.6, 0.7, MIN_CORRELATION, 0.9, 0.95)

TISSUE_PATTERN = r"^(?:adult|larval)_(?:male|female|both)_(.+)_r\d$"
EDGE_CHUNK_SIZE = 100_000

if not REPLICATE_MATRIX_PATH.exists():
    raise FileNotFoundError(
        f"Missing {REPLICATE_MATRIX_PATH}. Run the main pipeline first "
        "to extract the FlyAtlas2 replicate matrix."
    )

# %% [markdown]
# ## Load the replicate expression matrix
#
# Rows are genes and columns are biological replicate samples. The pipeline
# currently has 120 samples. Each sample column name includes its tissue,
# stage, sex, and replicate number.

# %%
fpkm = pd.read_parquet(REPLICATE_MATRIX_PATH)
print(f"Genes: {fpkm.shape[0]:,}")
print(f"Samples: {fpkm.shape[1]:,}")
display(fpkm.iloc[:5, :6])

# %% [markdown]
# ## Correlation and network summaries
#
# The correlation calculation matches the baseline network implementation.
# `summarize_network` records node and edge counts, positive and negative
# edges, connected and isolated genes, mean degree, and edge density.


# %%
def correlate(expression):
    return np.corrcoef(expression, dtype=np.float32)


def summarize_network(correlation, min_samples, min_correlation, constant_genes):
    is_edge = np.triu(np.abs(correlation) >= min_correlation, k=1)
    gene_a, gene_b = np.nonzero(is_edge)
    edge_correlations = correlation[gene_a, gene_b]
    n_genes = correlation.shape[0]
    n_edges = len(edge_correlations)
    n_connected = np.count_nonzero(is_edge.any(axis=0) | is_edge.any(axis=1))
    possible_edges = n_genes * (n_genes - 1) / 2

    return {
        "min_samples": min_samples,
        "min_correlation": min_correlation,
        "genes_kept": n_genes,
        "constant_genes": constant_genes,
        "edges": n_edges,
        "positive_edges": int(np.count_nonzero(edge_correlations > 0)),
        "negative_edges": int(np.count_nonzero(edge_correlations < 0)),
        "genes_with_edges": n_connected,
        "isolated_genes": n_genes - n_connected,
        "mean_degree": 2 * n_edges / n_genes if n_genes else 0,
        "edge_density": n_edges / possible_edges if possible_edges else 0,
    }


# %% [markdown]
# ## Tissue influence
#
# For each tissue, this computes leave-one-tissue-out correlations for the
# edges in the full network. A tissue's influence is the percentage of those
# original edges that no longer meet the same absolute-correlation cutoff
# after its samples are removed.
#
# Pair statistics are reused to avoid recomputing a full gene-by-gene
# correlation matrix for every tissue. Edge pairs are processed in chunks to
# keep temporary memory bounded.


# %%
def summarize_tissue_influence(expression, correlation, sample_names, min_samples):
    sample_tissues = sample_names.str.extract(TISSUE_PATTERN, expand=False)
    if sample_tissues.isna().any():
        unmatched = sample_names[sample_tissues.isna()].tolist()
        raise ValueError(f"Could not identify tissues for samples: {unmatched}")

    min_correlation = MIN_CORRELATION_VALUES[0]
    gene_a, gene_b = np.nonzero(np.triu(np.abs(correlation) >= min_correlation, k=1))
    edge_correlations = correlation[gene_a, gene_b]
    thresholds = np.asarray(MIN_CORRELATION_VALUES)
    original_edge_counts = np.count_nonzero(
        np.abs(edge_correlations[:, None]) >= thresholds[None, :], axis=0
    )

    expression = expression.astype(np.float32, copy=False)
    expression_sums = expression.sum(axis=1, dtype=np.float64)
    expression_squares = np.sum(expression.astype(np.float64) ** 2, axis=1)
    variances = expression_squares - expression_sums**2 / expression.shape[1]
    pair_products = edge_correlations * np.sqrt(variances[gene_a] * variances[gene_b])
    pair_products += (
        expression_sums[gene_a] * expression_sums[gene_b] / expression.shape[1]
    )

    tissues = []
    for tissue in sample_tissues.unique():
        tissue_columns = np.flatnonzero(sample_tissues == tissue)
        remaining_count = expression.shape[1] - len(tissue_columns)
        tissue_expression = expression[:, tissue_columns]
        tissue_sums = tissue_expression.sum(axis=1, dtype=np.float64)
        tissue_squares = np.sum(tissue_expression.astype(np.float64) ** 2, axis=1)
        tissue_products = tissue_expression @ tissue_expression.T
        retained_edge_counts = np.zeros(len(thresholds), dtype=np.int64)

        for start in range(0, len(gene_a), EDGE_CHUNK_SIZE):
            end = min(start + EDGE_CHUNK_SIZE, len(gene_a))
            edges_a = gene_a[start:end]
            edges_b = gene_b[start:end]
            sums_a = expression_sums[edges_a] - tissue_sums[edges_a]
            sums_b = expression_sums[edges_b] - tissue_sums[edges_b]
            squares_a = expression_squares[edges_a] - tissue_squares[edges_a]
            squares_b = expression_squares[edges_b] - tissue_squares[edges_b]
            covariance = (
                pair_products[start:end]
                - tissue_products[edges_a, edges_b]
                - sums_a * sums_b / remaining_count
            )
            variance_a = squares_a - sums_a**2 / remaining_count
            variance_b = squares_b - sums_b**2 / remaining_count
            scale = np.sqrt(np.maximum(variance_a * variance_b, 0))
            correlations = np.divide(
                covariance,
                scale,
                out=np.zeros_like(covariance),
                where=scale > 0,
            )

            for index, threshold in enumerate(thresholds):
                original_edges = np.abs(edge_correlations[start:end]) >= threshold
                retained_edge_counts[index] += np.count_nonzero(
                    original_edges & (np.abs(correlations) >= threshold)
                )

        for threshold, original_count, retained_count in zip(
            thresholds, original_edge_counts, retained_edge_counts, strict=True
        ):
            tissues.append(
                {
                    "min_samples": min_samples,
                    "min_correlation": threshold,
                    "tissue": tissue,
                    "edges_before_removal": original_count,
                    "edges_retained": retained_count,
                    "edges_lost": original_count - retained_count,
                    "edge_loss_pct": (
                        100 * (1 - retained_count / original_count)
                        if original_count
                        else 0
                    ),
                }
            )

    return pd.DataFrame(tissues)


# %% [markdown]
# ## Run the threshold sweep
#
# The sweep evaluates every combination in the two threshold grids. The
# minimum expression cutoff remains fixed at FPKM 1 throughout.

# %%
expressed = fpkm.to_numpy() >= MIN_FPKM
network_results = []
tissue_results = []

for min_samples in MIN_SAMPLES_VALUES:
    keep = expressed.sum(axis=1) >= min_samples
    selected_expression = np.log2(fpkm.loc[keep] + 1).to_numpy()
    correlation = correlate(selected_expression)
    constant_genes = int(
        np.count_nonzero(
            np.all(selected_expression == selected_expression[:, :1], axis=1)
        )
    )

    for min_correlation in MIN_CORRELATION_VALUES:
        network_results.append(
            summarize_network(correlation, min_samples, min_correlation, constant_genes)
        )

    tissue_results.append(
        summarize_tissue_influence(
            selected_expression,
            correlation,
            fpkm.columns,
            min_samples,
        )
    )

network_results = pd.DataFrame(network_results)
tissue_results = pd.concat(tissue_results, ignore_index=True)

top_tissues = tissue_results.loc[
    tissue_results.groupby(["min_samples", "min_correlation"])[
        "edge_loss_pct"
    ].idxmax(),
    ["min_samples", "min_correlation", "tissue", "edge_loss_pct"],
].rename(
    columns={
        "tissue": "top_tissue",
        "edge_loss_pct": "max_tissue_edge_loss_pct",
    }
)
network_results = network_results.merge(
    top_tissues,
    on=["min_samples", "min_correlation"],
    validate="one_to_one",
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
network_results.to_csv(OUTPUT_DIR / "threshold-sensitivity.tsv", sep="\t", index=False)
tissue_results.to_csv(OUTPUT_DIR / "tissue-influence.tsv", sep="\t", index=False)

print(f"Threshold combinations: {len(network_results):,}")
print(f"Tissues analyzed: {tissue_results['tissue'].nunique():,}")
print(f"Per-tissue results: {len(tissue_results):,}")

# %% [markdown]
# ## Compare network size and connectivity
#
# Edge counts are shown on a log scale in the heatmap because the range varies
# widely. The tissue panel shows the maximum edge loss from removing one
# tissue, with that tissue's name printed in each cell.

# %%
metrics = (
    ("edges", "Edges (log10 scale)", True),
    ("genes_with_edges", "Genes with at least one edge", False),
    ("edge_density", "Edge density", False),
    (
        "max_tissue_edge_loss_pct",
        "Max edge loss after removing one tissue (%)",
        False,
    ),
)
fig, axes = plt.subplots(1, len(metrics), figsize=(23, 6), constrained_layout=True)

for ax, (column, title, log_scale) in zip(axes, metrics, strict=True):
    table = network_results.pivot(
        index="min_samples", columns="min_correlation", values=column
    ).sort_index(ascending=False)
    values = table.to_numpy()
    if log_scale:
        values = np.log10(values + 1)
    image = ax.imshow(values, aspect="auto", cmap="Blues")
    ax.set(
        title=title,
        xlabel="Minimum absolute Pearson correlation",
        ylabel="Minimum samples with FPKM >= 1",
        xticks=np.arange(len(table.columns)),
        xticklabels=[f"{value:g}" for value in table.columns],
        yticks=np.arange(len(table.index)),
        yticklabels=table.index,
    )
    fig.colorbar(image, ax=ax, shrink=0.8)
    if column == "max_tissue_edge_loss_pct":
        labels = network_results.pivot(
            index="min_samples", columns="min_correlation", values="top_tissue"
        ).reindex(index=table.index, columns=table.columns)
        for row in range(len(table.index)):
            for column_index in range(len(table.columns)):
                ax.text(
                    column_index,
                    row,
                    labels.iat[row, column_index],
                    ha="center",
                    va="center",
                    fontsize=6,
                )

fig.suptitle("Network sensitivity to expression and correlation thresholds")
heatmap_path = OUTPUT_DIR / "threshold-sensitivity.png"
fig.savefig(heatmap_path, dpi=200)
plt.close(fig)
display(Image(filename=str(heatmap_path)))

# %% [markdown]
# ## Results at the current baseline
#
# The baseline is `MIN_SAMPLES = 12` and `MIN_CORRELATION = 0.8`. The two
# tables below show how network size changes when each threshold varies while
# the other stays at its baseline value.

# %%
baseline = network_results.loc[
    (network_results["min_samples"] == MIN_SAMPLES)
    & (network_results["min_correlation"] == MIN_CORRELATION)
]
display(baseline.T.rename(columns={baseline.index[0]: "baseline"}))

# %%
display(
    network_results.loc[
        network_results["min_correlation"] == MIN_CORRELATION,
        [
            "min_samples",
            "genes_kept",
            "edges",
            "genes_with_edges",
            "edge_density",
            "top_tissue",
            "max_tissue_edge_loss_pct",
        ],
    ].reset_index(drop=True)
)

# %%
display(
    network_results.loc[
        network_results["min_samples"] == MIN_SAMPLES,
        [
            "min_correlation",
            "edges",
            "positive_edges",
            "negative_edges",
            "genes_with_edges",
            "top_tissue",
            "max_tissue_edge_loss_pct",
        ],
    ].reset_index(drop=True)
)

# %% [markdown]
# ## Which tissues influence the baseline network most?
#
# This ranking reports the percentage of baseline edges lost after removing
# each tissue's samples and recalculating the correlations. It describes
# sensitivity to sample composition; it does not establish that the tissue
# directly regulates those genes.

# %%
baseline_tissue_influence = tissue_results.loc[
    (tissue_results["min_samples"] == MIN_SAMPLES)
    & (tissue_results["min_correlation"] == MIN_CORRELATION)
].sort_values("edge_loss_pct", ascending=False)
display(baseline_tissue_influence.head(10))

# %% [markdown]
# ## Interpretation and caveats
#
# - Raising `MIN_SAMPLES` removes genes expressed in fewer samples, reducing
#   the set of possible network edges.
# - Raising `MIN_CORRELATION` keeps only stronger correlations, making the
#   network sparser.
# - Tissue influence can reflect differences between tissues, sex, or life
#   stage because all replicate samples are correlated together.
# - These networks describe co-expression across the sampled conditions; they
#   do not establish causal regulation.
# - The input is normalized FPKM expression, not raw read counts.
#
# The full summary and per-tissue tables are written to
# `results/threshold-sensitivity/`, along with the heatmap.
