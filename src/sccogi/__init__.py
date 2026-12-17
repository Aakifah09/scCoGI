"""scCoGI: Confidence-weighted count representation and Graph refInement
for clustering single-cell RNA-seq data."""
from .core import CONFIG, cluster, preprocess, run_preprocessed
from .api import cluster_anndata, evaluate

__version__ = "1.0.0"
__all__ = ["cluster", "cluster_anndata", "evaluate", "preprocess", "run_preprocessed", "CONFIG", "__version__"]
