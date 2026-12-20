# Fruit Fly Gene Co-expression Networks

Compares gene co-expression networks across life stages, tissues, and sexes in
*Drosophila melanogaster*, using [FlyAtlas2](https://motif.mvls.gla.ac.uk/FlyAtlas2/) data.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
mkdir -p data/raw
curl -L -o data/raw/flyatlas2-2025-03-03.sql \
  https://motif.mvls.gla.ac.uk/downloads/FlyAtlas2_2025.03.03.sql
docker compose up -d --wait
```

## Run

```bash
uv run src/main.py
```

Settings are in `src/config.py`. Output goes to `data/processed` and `results/figures`.

### Threshold sensitivity

To compare how the minimum number of samples expressing a gene and the minimum
absolute Pearson correlation affect network structure, run:

```bash
uv run jupytext --sync notebooks/threshold-sensitivity.py
uv run jupyter lab notebooks/threshold-sensitivity.ipynb
```

Run all cells to evaluate the threshold grid and tissue influence. The notebook
holds the `FPKM >= 1` expression cutoff and `log2(FPKM + 1)` transformation
constant. Its percent-format source is `notebooks/threshold-sensitivity.py`;
the local `.ipynb` is not committed. Results are written to
`results/threshold-sensitivity`.

Before committing, update the source and HTML report after running and saving
the notebook:

```bash
uv run jupytext --sync notebooks/threshold-sensitivity.ipynb
uv run jupyter nbconvert --log-level ERROR --to html notebooks/threshold-sensitivity.ipynb
```

Commit `notebooks/threshold-sensitivity.py` and
`notebooks/threshold-sensitivity.html`, not the local `.ipynb`.

## Notebook

`notebooks/co-expression.py` goes through the analysis step by step, from the raw
database to the network: what we looked at, what we found, and what we decided. It
is self-contained and has its own settings at the top, separate from
`src/config.py`.

The database must be running (`docker compose up -d --wait`). A full run needs a
few GB of RAM and takes a few minutes, mostly for the network drawing.

### Working on the notebook

The notebook is committed as a plain `.py` file
([Jupytext](https://jupytext.readthedocs.io) percent format), so git diffs and
merges work normally. The `.ipynb` file is local only and is not committed.

The results (plots, tables) are committed separately as
`notebooks/co-expression.html`. Open it in a browser to see them without running
anything.

1. Write in `notebooks/co-expression.ipynb` (VS Code, VSCodium or
   `uv run jupyter lab`). If it does not exist yet, create it from the `.py`:

   ```bash
   uv run jupytext --sync notebooks/co-expression.py
   ```

2. Before committing, run all cells, save, then update the `.py` and the HTML from
   the notebook (make sure you've ran and saved the notebook, as these results will be used):

   ```bash
   uv run jupytext --sync notebooks/*.ipynb
   uv run jupyter nbconvert --log-level ERROR --to html notebooks/co-expression.ipynb
   ```

3. After pulling someone else's changes, close the notebook and run the same
   `--sync` command to update your `.ipynb` from the new `.py`.
