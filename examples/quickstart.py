"""Run scCoGI on a public dataset shipped with scanpy (PBMC 3k, 8 annotated types)."""
import scanpy as sc
import sccogi

adata = sc.datasets.pbmc3k()                      # raw counts, 2700 cells
ref = sc.datasets.pbmc3k_processed()              # reference annotation (Louvain labels)
adata = adata[ref.obs_names].copy()
adata.obs["ref"] = ref.obs["louvain"].values

labels = sccogi.cluster_anndata(adata, k=adata.obs["ref"].nunique())
kept = labels >= 0
print(sccogi.evaluate(adata.obs["ref"][kept], labels[kept]))
