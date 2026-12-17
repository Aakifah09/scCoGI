"""scCoGI core: confidence-weighted ZINB autoencoder + GCN graph refinement + Leiden.

Pipeline
  0. subsample to at most 3000 cells (seed 42)
  1-5. QC, normalisation to 1e4, log1p, 2000 highly variable genes
  6. Scrublet doublet detection (doublets labelled at the end by a 15-NN vote)
  7. ALRA imputation of dropout zeros
  8. confidence-weighted ZINB autoencoder (2000-256-128-32)
  9. 15-NN graph with self-tuning Gaussian weights
  10. GCN link-prediction refinement of the edge weights (w' = w * p)
  11. Leiden clustering, resolution bisected to give k clusters
"""
import time
import numpy as np
import pandas as pd

VERBOSE = True

CONFIG = {
    "seed": 42,
    # preprocessing
    "max_cells": 3000, "min_genes": 200, "min_cells": 3, "target_sum": 1e4, "n_hvg": 2000,
    "doublet_rate": 0.06, "min_cells_for_scrublet": 200,
    "alra_max_rank": 100, "alra_quantile": 0.001,
    # ZINB autoencoder
    "hidden": (256, 128), "latent": 32, "input_noise_sd": 0.1,
    "lr": 1e-3, "batch_size": 256, "epochs": 150, "warmup_epochs": 30,
    # confidence weights
    "conf_every": 10, "conf_knn": 15, "conf_min_weight": 0.25,
    # kNN graph (self-tuning Gaussian)
    "graph_k": 15, "knn_scale_nn": 7,
    # GCN refinement
    "gnn_hidden": 64, "gnn_out": 32, "gnn_epochs": 200, "gnn_lr": 0.01,
    # Leiden
    "res_lo": 0.01, "res_hi": 10.0, "res_iters": 40,
}


def log(msg):
    if not VERBOSE:
        return
    print(f"    [scCoGI] {msg}", flush=True)


# ============================================================== 0-5. preprocessing
def preprocess(X, cfg, y=None):
    """Returns Xlog (normalised log1p data of the HVGs, encoder input), Xcnt (raw counts of the same
    cells and genes, ZINB target) and the kept cell indices (and y restricted to them, if given)."""
    import scanpy as sc
    if hasattr(X, "toarray"):                                      # SciPy sparse input
        X = X.toarray()
    X = np.maximum(np.nan_to_num(np.asarray(X, dtype=np.float32)), 0)
    if X.max() < 30 and not np.allclose(X, np.round(X)):         # input is already log-scale
        X = np.expm1(X)
    keep = np.arange(X.shape[0])
    if X.shape[0] > cfg["max_cells"]:                              # 0. subsample
        keep = np.sort(np.random.RandomState(cfg["seed"]).choice(X.shape[0], cfg["max_cells"], replace=False))
        X = X[keep]
    ad = sc.AnnData(X)
    ad.obs["idx"] = keep
    min_genes = int(min(cfg["min_genes"], np.percentile((ad.X > 0).sum(1), 5)))
    sc.pp.filter_cells(ad, min_genes=min_genes)                    # 1. low-quality cells
    sc.pp.filter_genes(ad, min_cells=cfg["min_cells"])             # 2. rare genes
    ad.layers["counts"] = ad.X.copy()
    sc.pp.normalize_total(ad, target_sum=cfg["target_sum"])        # 3. normalisation
    sc.pp.log1p(ad)                                                # 4. log1p
    if cfg["n_hvg"] < ad.n_vars:                                   # 5. highly variable genes
        sc.pp.highly_variable_genes(ad, n_top_genes=cfg["n_hvg"], flavor="seurat")
        ad = ad[:, ad.var["highly_variable"]].copy()
    dense = lambda M: (M.toarray() if hasattr(M, "toarray") else np.asarray(M)).astype(np.float32)
    keep = ad.obs["idx"].to_numpy()
    log(f"preprocessing: {len(keep)} cells x {ad.n_vars} genes")
    return dense(ad.X), dense(ad.layers["counts"]), keep, (None if y is None else np.asarray(y)[keep])


# ============================================================== 6. doublets
def detect_doublets(Xcnt, cfg):
    n = Xcnt.shape[0]
    if n < cfg["min_cells_for_scrublet"]:
        return np.zeros(n, dtype=bool)
    import scanpy as sc
    ad = sc.AnnData(Xcnt.astype(np.float32))
    try:
        sc.pp.scrublet(ad, expected_doublet_rate=cfg["doublet_rate"], random_state=cfg["seed"], verbose=False)
        mask = ad.obs["predicted_doublet"].to_numpy().astype(bool)
    except Exception:
        mask = np.zeros(n, dtype=bool)
    log(f"doublets: {mask.sum()} of {n} cells flagged")
    return mask


# ============================================================== 7. ALRA imputation
def alra(X, cfg):
    from sklearn.utils.extmath import randomized_svd
    n, g = X.shape
    q = int(min(cfg["alra_max_rank"], n - 1, g - 1))
    U, s, Vt = randomized_svd(X, n_components=q, random_state=cfg["seed"])
    diffs = s[:-1] - s[1:]                                         # choose rank from the singular-value gaps
    tail = diffs[int(0.8 * len(diffs)):]
    big = np.where(diffs > tail.mean() + 6 * tail.std())[0]
    k = int(np.clip((big.max() + 1) if len(big) else 10, 5, 50))
    A = (U[:, :k] * s[:k]) @ Vt[:k]                                # low-rank reconstruction
    thresh = np.abs(np.quantile(A, cfg["alra_quantile"], axis=0))  # per-gene noise threshold
    A[A < thresh] = 0
    obs_nz, imp_nz = X > 0, A > 0
    for j in range(g):                                             # rescale to the observed distribution
        o, m = obs_nz[:, j], imp_nz[:, j]
        if o.sum() > 1 and m.sum() > 1:
            so, si = X[o, j].std(), A[m, j].std()
            if si > 0:
                A[m, j] = (A[m, j] - A[m, j].mean()) * (so / si) + X[o, j].mean()
    A[A < 0] = 0
    keep = obs_nz & (A == 0)
    A[keep] = X[keep]
    log(f"ALRA: rank {k}")
    return A.astype(np.float32)


# ============================================================== 8. confidence-weighted ZINB autoencoder
def zinb_nll(x, mu, theta, pi, eps=1e-8):
    import torch
    t1 = torch.lgamma(theta + eps) + torch.lgamma(x + 1.0) - torch.lgamma(x + theta + eps)
    t2 = (theta + x) * torch.log1p(mu / (theta + eps)) + x * (torch.log(theta + eps) - torch.log(mu + eps))
    nb_case = t1 + t2 - torch.log(1.0 - pi + eps)
    zero_case = -torch.log(pi + (1.0 - pi) * torch.pow(theta / (theta + mu + eps), theta) + eps)
    return torch.where(x < 1e-8, zero_case, nb_case).mean(1)


def build_ae(g, cfg):
    import torch
    import torch.nn as nn
    h1, h2 = cfg["hidden"]
    block = lambda i, o: [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU()]

    class ZINBAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(*block(g, h1), *block(h1, h2), nn.Linear(h2, cfg["latent"]))
            self.dec = nn.Sequential(*block(cfg["latent"], h2), *block(h2, h1))
            self.mean, self.disp, self.drop = nn.Linear(h1, g), nn.Linear(h1, g), nn.Linear(h1, g)

        def forward(self, x, sf):
            z = self.enc(x)
            h = self.dec(z)
            mu = torch.clamp(torch.exp(torch.clamp(self.mean(h), -15, 15)), 1e-5, 1e6) * sf[:, None]
            theta = torch.clamp(nn.functional.softplus(self.disp(h)), 1e-4, 1e4)
            return z, mu, theta, torch.sigmoid(self.drop(h))

    return ZINBAE()


def knn_idx(Z, k):
    from sklearn.neighbors import NearestNeighbors
    k = min(k, Z.shape[0] - 1)
    return NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]


def confidence(Z, nll, cfg):
    """0.5 x rank of reconstruction quality + 0.5 x rank of neighbourhood stability (Jaccard)."""
    n = len(nll)
    rec = 1.0 - np.argsort(np.argsort(nll)) / max(n - 1, 1)
    nn_idx = knn_idx(Z, cfg["conf_knn"])
    sets = [set(r) for r in nn_idx]
    agree = np.array([np.mean([len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for j in nn_idx[i]]) for i in range(n)])
    c = 0.5 * rec + 0.5 * np.argsort(np.argsort(agree)) / max(n - 1, 1)
    w = cfg["conf_min_weight"] + (1 - cfg["conf_min_weight"]) * c
    return (w / w.mean()).astype(np.float32)


def encode(model, Xi, Xc, S):
    import torch
    model.eval()
    with torch.no_grad():
        z, mu, th, pi = model(Xi, S)
        return z.numpy(), zinb_nll(Xc, mu, th, pi).numpy()


def size_factors(Xcnt):
    lib = Xcnt.sum(1)
    return (lib / np.median(lib[lib > 0])).clip(1e-3).astype(np.float32)


def train_zinb(Xin, Xcnt, cfg):
    import torch
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    n, g = Xin.shape
    Xi, Xc, S = torch.tensor(Xin), torch.tensor(Xcnt), torch.tensor(size_factors(Xcnt))
    model = build_ae(g, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    w = torch.ones(n)
    bs = min(cfg["batch_size"], n)
    gen = torch.Generator().manual_seed(cfg["seed"])
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, bs):
            idx = perm[b:b + bs]
            if len(idx) < 2:
                continue
            x = Xi[idx] + cfg["input_noise_sd"] * torch.randn(len(idx), g, generator=gen)
            _, mu, th, pi = model(x, S[idx])
            loss = (w[idx] * zinb_nll(Xc[idx], mu, th, pi)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if ep + 1 >= cfg["warmup_epochs"] and (ep + 1 - cfg["warmup_epochs"]) % cfg["conf_every"] == 0:
            Z, nll = encode(model, Xi, Xc, S)
            w = torch.tensor(confidence(Z, nll, cfg))
        if (ep + 1) % 50 == 0:
            log(f"ZINB autoencoder: epoch {ep + 1}/{cfg['epochs']}, loss {loss.item():.4f}")
    return model


# ============================================================== 9. kNN graph, self-tuning Gaussian kernel
def knn_gaussian_graph(Z, cfg):
    import scipy.sparse as sp
    from sklearn.neighbors import NearestNeighbors
    n = Z.shape[0]
    k = min(cfg["graph_k"], n - 1)
    d, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)   # Euclidean distance
    d, idx = d[:, 1:], idx[:, 1:]                                        # drop the cell itself
    s = d[:, min(cfg["knn_scale_nn"], k) - 1] + 1e-8                     # local scale of each cell
    w = np.exp(-d ** 2 / (s[:, None] * s[idx]))                          # self-tuning Gaussian weight
    W = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    W = W.maximum(W.T)                                                   # symmetric
    log(f"kNN graph: k={k}, {W.nnz // 2} edges, self-tuning Gaussian weights")
    return W


# ============================================================== 10. GCN graph refinement
def refine_graph(W, Z, cfg):
    import torch
    import scipy.sparse as sp
    torch.manual_seed(cfg["seed"])
    n = W.shape[0]
    A = W + sp.eye(n)
    Dm = sp.diags(1 / np.sqrt(np.asarray(A.sum(1)).ravel()))
    An = (Dm @ A @ Dm).tocoo()                                           # D^-1/2 (W + I) D^-1/2
    At = torch.sparse_coo_tensor(np.vstack([An.row, An.col]), An.data.astype(np.float32), (n, n)).coalesce()
    X = torch.tensor((Z - Z.mean(0)) / (Z.std(0) + 1e-8), dtype=torch.float32)
    W1 = torch.nn.Linear(X.shape[1], cfg["gnn_hidden"])
    W2 = torch.nn.Linear(cfg["gnn_hidden"], cfg["gnn_out"])
    opt = torch.optim.Adam(list(W1.parameters()) + list(W2.parameters()), lr=cfg["gnn_lr"])
    Wc = W.tocoo()
    pos = torch.tensor(np.vstack([Wc.row, Wc.col]), dtype=torch.long)
    pw = torch.tensor(Wc.data, dtype=torch.float32)
    gen = torch.Generator().manual_seed(cfg["seed"])
    embed = lambda: torch.sparse.mm(At, W2(torch.relu(torch.sparse.mm(At, W1(X)))))
    for _ in range(cfg["gnn_epochs"]):
        H = embed()
        neg = torch.randint(0, n, pos.shape, generator=gen)
        sp_ = (H[pos[0]] * H[pos[1]]).sum(1)
        sn = (H[neg[0]] * H[neg[1]]).sum(1)
        loss = (pw * torch.nn.functional.softplus(-sp_)).sum() / pw.sum() + torch.nn.functional.softplus(sn).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        H = embed()
        prob = torch.sigmoid((H[pos[0]] * H[pos[1]]).sum(1)).numpy()
    return sp.csr_matrix((Wc.data * prob, (Wc.row, Wc.col)), shape=(n, n))   # weight x edge probability


# ============================================================== 11. Leiden
def leiden(R, k_target, cfg):
    import igraph as ig
    import leidenalg as la
    Rc = R.tocoo()
    m = Rc.row < Rc.col
    G = ig.Graph(n=R.shape[0], edges=list(zip(Rc.row[m].tolist(), Rc.col[m].tolist())))
    G.es["weight"] = Rc.data[m].tolist()
    lo, hi = cfg["res_lo"], cfg["res_hi"]
    best, best_gap = None, None
    for _ in range(cfg["res_iters"]):
        res = np.sqrt(lo * hi)
        lab = np.array(la.find_partition(G, la.RBConfigurationVertexPartition, weights="weight",
                                         resolution_parameter=res, seed=cfg["seed"]).membership)
        nk = len(np.unique(lab))
        if best is None or abs(nk - k_target) < best_gap:
            best, best_gap = lab, abs(nk - k_target)
        if nk == k_target:
            break
        lo, hi = (res, hi) if nk < k_target else (lo, res)
    log(f"Leiden: {len(np.unique(best))} clusters (target {k_target})")
    return best


# ============================================================== the whole method
def run_preprocessed(Xcnt, Xlog, k, config=None):
    """Steps 6-11 on already preprocessed data (Xcnt raw counts and Xlog log-normalised, same HVGs)."""
    import torch
    cfg = dict(CONFIG, **(config or {}))
    Xcnt, Xlog = np.asarray(Xcnt, np.float32), np.asarray(Xlog, np.float32)
    doublet = detect_doublets(Xcnt, cfg)                                 # 6
    single = ~doublet
    Xin = alra(Xlog, cfg)                                                # 7
    model = train_zinb(Xin[single], Xcnt[single], cfg)                   # 8
    Z, _ = encode(model, torch.tensor(Xin), torch.tensor(Xcnt), torch.tensor(size_factors(Xcnt)))
    Zs = Z[single]
    W = knn_gaussian_graph(Zs, cfg)                                      # 9
    R = refine_graph(W, Zs, cfg)                                         # 10
    lab_s = leiden(R, k, cfg)                                            # 11
    labels = np.empty(len(Z), dtype=int)
    labels[single] = lab_s
    if doublet.any():                                                    # doublets: majority label of
        from sklearn.neighbors import NearestNeighbors                   # their 15 nearest normal cells
        idx = NearestNeighbors(n_neighbors=min(15, single.sum())).fit(Zs).kneighbors(Z[doublet], return_distance=False)
        labels[doublet] = [np.bincount(lab_s[r]).argmax() for r in idx]
    return labels


def cluster(X, k, config=None, y=None):
    """X = raw counts (cells x genes), k = number of clusters.
    Returns (labels, kept cell indices[, y of the kept cells])."""
    t0 = time.perf_counter()
    cfg = dict(CONFIG, **(config or {}))
    Xlog, Xcnt, keep, y_kept = preprocess(X, cfg, y)                     # 0-5
    labels = run_preprocessed(Xcnt, Xlog, k, cfg)                        # 6-11
    log(f"done in {time.perf_counter() - t0:.1f}s")
    return (labels, keep) if y is None else (labels, keep, y_kept)
