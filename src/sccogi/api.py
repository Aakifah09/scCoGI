"""Convenience helpers: AnnData interface and evaluation metrics."""
import numpy as np


def cluster_anndata(adata, k, key_added="sccogi", config=None, layer=None):
    """Cluster an AnnData object of raw counts (cells x genes).

    Labels are written to ``adata.obs[key_added]``. Cells removed by subsampling or
    quality control get ``-1``. Returns the label array aligned with ``adata.obs``.
    """
    from .core import cluster
    X = adata.layers[layer] if layer else adata.X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    labels, keep = cluster(X, k, config=config)
    full = np.full(adata.n_obs, -1, dtype=int)
    full[keep] = labels
    adata.obs[key_added] = full
    return full


def _acc(y, p):
    from scipy.optimize import linear_sum_assignment
    y, p = np.unique(y, return_inverse=True)[1], np.unique(p, return_inverse=True)[1]
    D = max(y.max(), p.max()) + 1
    M = np.zeros((D, D), dtype=int)
    for a, b in zip(p, y):
        M[a, b] += 1
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / len(y)


def _purity(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return sum(np.bincount(np.unique(y, return_inverse=True)[1][p == c]).max() for c in np.unique(p)) / len(y)


def evaluate(y_true, y_pred):
    """Return ARI, NMI, ACC (Hungarian-matched accuracy) and Purity."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    return {"ARI": adjusted_rand_score(y_true, y_pred), "NMI": normalized_mutual_info_score(y_true, y_pred),
            "ACC": _acc(y_true, y_pred), "Purity": _purity(y_true, y_pred)}
