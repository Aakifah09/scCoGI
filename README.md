# scCoGI

**scCoGI: Confidence-Weighted Count Representation and Graph Refinement for Clustering of Single-Cell RNA-seq Data**

scCoGI is an unsupervised clustering method for single-cell RNA-seq (scRNA-seq) data. It:

1. learns a cell embedding with a **confidence-weighted ZINB autoencoder**, so unreliable cells have less influence on training;
2. builds a kNN cell graph and **refines its edges with a graph convolutional network (GCN)**, which weakens edges between different cell populations;
3. clusters the refined graph with **Leiden**.

It runs on a standard CPU; no GPU is needed.

## Pipeline

| Stage | Step | Details |
|---|---|---|
| Preprocessing | Subsampling | at most 3,000 cells (seed 42) |
| | Quality control | cells with < min(200, 5th percentile) genes; genes in < 3 cells |
| | Normalisation | counts per 10,000, then log(1 + x) |
| | Gene selection | 2,000 highly variable genes (Seurat flavour) |
| | Doublets | Scrublet (expected rate 6%); doublets are labelled at the end by a 15-NN vote |
| | Imputation | ALRA low-rank recovery of dropout zeros |
| Representation | ZINB autoencoder | 2000–256–128–32, Adam (lr 1e-3), batch 256, 150 epochs |
| | Confidence weights | c = ½(reconstruction rank + neighbourhood-stability rank), w = 0.25 + 0.75c; updated every 10 epochs after a 30-epoch warm-up |
| Graph | kNN graph | k = 15, self-tuning Gaussian weights exp(−d² / (σᵢσⱼ)), σ = distance to the 7th neighbour |
| | GCN refinement | 2-layer GCN (32–64–32) trained by link prediction; edge weight w′ = w · p |
| Clustering | Leiden | resolution bisected in [0.01, 10] until K clusters are found (at most 40 steps; closest result kept) |

## Installation

```bash
git clone https://github.com/Aakifah09/scCoGI.git
cd scCoGI
pip install .
```

Python 3.9 or later (3.10+ recommended). Dependencies: numpy, pandas, scipy, scikit-learn, scanpy, torch, python-igraph, leidenalg and h5py (exact versions used for the paper are pinned in `requirements.txt`). Install PyTorch first from [pytorch.org](https://pytorch.org) if you want a specific CPU or CUDA build.

## Usage

### Python, NumPy array

```python
import sccogi

# X: raw counts, shape (cells, genes); k: number of clusters
labels, kept = sccogi.cluster(X, k)
```

`kept` gives the indices of the cells that were clustered, after subsampling and quality control. Pass `y=` to also get the matching true labels back:

```python
labels, kept, y_kept = sccogi.cluster(X, k, y=y)
print(sccogi.evaluate(y_kept, labels))   # {'ARI': ..., 'NMI': ..., 'ACC': ..., 'Purity': ...}
```

### Python, AnnData

```python
import scanpy as sc
import sccogi

adata = sc.read_h5ad("data.h5ad")          # adata.X = raw counts
sccogi.cluster_anndata(adata, k=8)         # labels in adata.obs["sccogi"], -1 = removed cell
```

### Command line

```bash
sccogi data.h5 --out labels.csv            # .h5 with dataset "X" (counts) and optional "Y" (labels)
sccogi data.h5 --k 10 --max-cells 5000
```

If the file contains `Y`, K defaults to the number of label classes and ARI, NMI, ACC and Purity are printed.

### Changing parameters

Every setting is in `sccogi.CONFIG` and can be overridden per call:

```python
labels, kept = sccogi.cluster(X, k, config={"max_cells": 5000, "epochs": 200, "graph_k": 20})
```

A full example is in `examples/quickstart.py`.

## Results

Mean scores over 15 real datasets (90–8,617 cells, 3–16 cell types), compared with eight baselines: CRNMF, scIRT, DeepAE, scPhere, DTAE, SCDRHA, DREAM and scGNN.

| Metric | scCoGI mean | Winnability |
|---|---|---|
| ARI | 0.647 | 78.3% |
| NMI | 0.754 | 85.0% |
| ACC | 0.746 | 77.5% |
| Purity | 0.817 | 63.3% |

Winnability is the share of pairwise wins against the other eight methods over all 15 datasets, ties excluded.

## Testing

```bash
pip install pytest
pytest tests
```

## Authors

- Aakifah Minhaj ([@Aakifah09](https://github.com/Aakifah09))
- Mili Mohan ([@milimohan18](https://github.com/milimohan18))

Supervisor: Dr. Hussain Chaudhary, Department of Computer Science, BITS Pilani, Dubai Campus.

## Citation

If you use scCoGI, please cite:

```
A. Minhaj, M. Mohan, and H. Chaudhary, "scCoGI: Confidence-Weighted Count Representation
and Graph Refinement for Clustering of Single-Cell RNA-seq Data," preprint, 2026.
```

## License

MIT, see `LICENSE`.
