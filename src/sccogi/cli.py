"""Command line: sccogi data.h5 [--k K] [--out labels.csv]

The .h5 file holds a dataset "X" (raw counts, cells x genes) and optionally "Y" (true labels).
If "Y" is given, k defaults to the number of label classes and the scores are printed.
"""
import argparse
import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sccogi", description="scCoGI clustering of scRNA-seq data")
    ap.add_argument("h5", help=".h5 file with dataset X (cells x genes counts) and optional Y (labels)")
    ap.add_argument("--k", type=int, help="number of clusters (default: number of classes in Y)")
    ap.add_argument("--out", default="sccogi_labels.csv", help="output CSV of cluster labels")
    ap.add_argument("--max-cells", type=int, default=3000, help="subsample to at most this many cells")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    import h5py
    from . import core
    from .api import evaluate
    core.VERBOSE = not a.quiet
    with h5py.File(a.h5, "r") as f:
        X = f["X"][:].astype(np.float32)
        y = f["Y"][:] if "Y" in f else None
    if y is not None and X.shape[0] != len(y):
        X = X.T
    if y is not None:
        y = pd.factorize(y)[0]
    k = a.k or (len(np.unique(y)) if y is not None else None)
    if k is None:
        ap.error("--k is required when the file has no Y labels")
    cfg = {"max_cells": a.max_cells, "seed": a.seed}
    if y is not None:
        labels, keep, yk = core.cluster(X, k, config=cfg, y=y)
        print("  ".join(f"{m} {v:.4f}" for m, v in evaluate(yk, labels).items()))
    else:
        labels, keep = core.cluster(X, k, config=cfg)
    pd.DataFrame({"cell_index": keep, "cluster": labels}).to_csv(a.out, index=False)
    print(f"labels written to {a.out}")


if __name__ == "__main__":
    main()
