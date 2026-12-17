import numpy as np
import sccogi


def test_cluster_runs_on_synthetic_counts():
    rng = np.random.default_rng(0)
    k, per, g = 3, 120, 600
    means = rng.gamma(0.5, 2.0, size=(k, g))
    means[:, :60] *= np.repeat(np.eye(k), 20, axis=1) * 20 + 1
    y = np.repeat(np.arange(k), per)
    X = rng.poisson(means[y]).astype(np.float32)
    labels, keep, yk = sccogi.cluster(X, k, config={"epochs": 40, "gnn_epochs": 40, "n_hvg": 300}, y=y)
    assert len(labels) == len(keep) == len(yk)
    assert len(np.unique(labels)) == k
    assert sccogi.evaluate(yk, labels)["ARI"] > 0.5
