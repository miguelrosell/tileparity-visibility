"""Shared code of the visibility experiment (experiments/visibility).

Everything that defines the baseline - which tiles, which genes, the spatial folds, the split
halves and the principal components - comes from tileparity's own library (bin/tileparity_lib
of this repository, the version that produced the results), so the 50-component ridge
baseline reproduces the pipeline's 6_relevance numbers. What is new here is only the
read-out: more components, all columns of the embedding, a kernel (non-linear) ridge, a small
neural network, models trained on other slides, coarser windows (pooled tiles), and per-gene
prevalence (how many tiles and regions carry a gene).

Nothing in bin/ is changed by this experiment.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
REPO = EXPERIMENT.parents[1]
sys.path.insert(0, str(REPO / "bin"))

from tileparity_lib import __version__ as TILEPARITY_VERSION  # noqa: E402
from tileparity_lib import cluster as CL  # noqa: E402
from tileparity_lib import redundancy as RED  # noqa: E402
from tileparity_lib import relevance as REL  # noqa: E402

ALPHAS_PIPELINE = np.asarray(RED.ALPHAS, float)  # 1e-2 .. 1e5, 15 values: the pipeline's grid
ALPHAS_WIDE = np.logspace(-2, 8, 31)  # for read-outs with many more columns than 50
KRR_ALPHAS = np.logspace(-4, 4, 17)
KRR_GAMMA_FACTORS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)  # kernel width: factor / median squared distance
WELL_MEASURED = REL.WELL_MEASURED  # 0.5: reliability above which a gene counts as well measured


# ---- bookkeeping ---------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - provenance is best effort
        return "unknown"


def provenance(extra: dict | None = None) -> dict:
    import scipy
    import sklearn

    info = {"experiment_commit": git_commit(), "tileparity_lib_version": TILEPARITY_VERSION,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "pandas": pd.__version__, "host": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    info.update(extra or {})
    return info


def limit_threads(n: int | None) -> None:
    """Keep the linear algebra on the CPUs that SLURM gave the job (BLAS otherwise starts one
    thread per core of the whole node)."""
    if not n:
        return
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(int(n))
    except Exception:  # noqa: BLE001 - environment variables set by the Snakefile still apply
        pass


# ---- one slide, prepared exactly as in the pipeline -----------------------------------------------
def _as_bool(s: pd.Series) -> np.ndarray:
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).to_numpy()


def load_slide(h5ad: str, view: str = "X_uni2h_rgb", n_hvg: int = 2000, seed: int = 0, block_um: float = 1000.0,
               n_folds: int = 5) -> dict:
    """The tiles of the set 'keep', their counts, the 2,000 most variable genes as z-scores,
    the spatial folds and blocks and the image view, as tileparity's clustering step prepares
    them (tp_cluster.py, run_relevance)."""
    import anndata as ad

    a = ad.read_h5ad(h5ad)
    keep = _as_bool(a.obs["keep"])
    tiles = a.obs.loc[keep].copy()
    prov = json.loads(a.uns["tileparity"]["provenance"])
    mpp = (prov.get("prepare") or {}).get("mpp_target")
    sample = str(tiles["sample_id"].iloc[0]) if "sample_id" in tiles and len(tiles) else Path(h5ad).stem
    rows = np.flatnonzero(keep)
    Yset = sparse.csc_matrix(sparse.csr_matrix(a.X)[rows].T)  # genes x tiles, as in run_relevance
    counts = sparse.csr_matrix(Yset.T)  # tiles x genes
    Z, idx = REL.expression_genes(Yset, n_hvg)
    gene_ids = a.var["gene_id"].astype(str).to_numpy()
    gene_names = a.var["gene_name"].astype(str).to_numpy()
    x, y, unit = RED.tile_centres_um(tiles, mpp)
    block = block_um if unit == "um" else max(1.0, round(block_um / 112.0))
    folds = RED.spatial_folds(x, y, block, n_folds, seed)
    if folds is None:
        raise SystemExit(f"{h5ad}: the tiles fit in fewer than 2 blocks of {block:g} {unit}")
    if view not in a.obsm:
        raise SystemExit(f"{h5ad}: no {view} in obsm (has {list(a.obsm)})")
    return {"h5ad": str(h5ad), "sample": sample, "tiles": tiles, "mpp": mpp, "counts": counts, "Z": Z, "idx": idx,
            "gene_ids": gene_ids[idx], "gene_names": gene_names[idx], "all_gene_ids": gene_ids,
            "all_gene_names": gene_names, "x": x, "y": y, "unit": unit, "block": float(block), "folds": folds,
            "blocks": RED.spatial_blocks(x, y, block), "image": np.asarray(a.obsm[view], dtype=float)[rows],
            "view": view, "results_version": str(a.uns["tileparity"].get("version")), "seed": seed,
            "synthetic": bool(a.uns["tileparity"].get("synthetic", False)),
            "n_folds": int(folds.max()) + 1}


def reliability(counts, idx, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(split-half r, Spearman-Brown reliability) of the genes ``idx``: the pipeline's split
    halves (every molecule to half A or B, seed ``seed``)."""
    A, B = REL.split_halves(counts, seed)
    return REL.gene_reliability(A, B, idx)


def pipeline_genes(path: str) -> pd.DataFrame:
    t = pd.read_csv(path, sep="\t")
    t["gene_id"] = t["gene_id"].astype(str)
    return t


def image_z(img: np.ndarray) -> np.ndarray:
    """Every column z-scored over the tiles, as tileparity prepares UNI2-h (constant columns
    dropped, as its PCA drops them)."""
    sd = np.asarray(img, float).std(axis=0)
    return CL.zscore(img)[:, sd > 0]


def r2_columns(Y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return RED.r2_scores(Y, pred)[1]


# ---- read-outs -------------------------------------------------------------------------------------
def ridge_gcv_fit_predict(Xtr, Ytr, Xte, alphas=ALPHAS_PIPELINE):
    """tileparity's rule (relevance.ridge_gcv_predict) for one split: ridge with an intercept,
    one penalty per column of Y chosen among ``alphas`` by generalised cross-validation on the
    training rows. Returns (predictions for Xte, index of the penalty chosen per column)."""
    Xtr, Ytr, Xte = (np.asarray(v, float) for v in (Xtr, Ytr, Xte))
    alphas = np.asarray(alphas, float)
    n = len(Xtr)
    xm, ym = Xtr.mean(axis=0), Ytr.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xtr - xm, full_matrices=False)
    keep = s > (s[0] * 1e-10 if s.size else 0)
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    Yc = Ytr - ym
    UtY = U.T @ Yc
    total = (Yc**2).sum(axis=0)
    D = s[None, :] ** 2 / (s[None, :] ** 2 + alphas[:, None])
    rss = total[None, :] - (2 * D - D**2) @ (UtY**2)
    dof = 1.0 + D.sum(axis=1)
    gcv = rss / np.maximum(1 - dof / n, 1e-12)[:, None] ** 2
    k = np.argmin(gcv, axis=0)
    pick = alphas[k]
    coef = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + pick[None, :])) * UtY)
    return (Xte - xm) @ coef + ym, k


def _ridge_parts(X1, Y1):
    xm, ym = X1.mean(axis=0), Y1.mean(axis=0)
    U, s, Vt = np.linalg.svd(X1 - xm, full_matrices=False)
    keep = s > (s[0] * 1e-10 if s.size else 0)
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    return xm, ym, s, Vt, U.T @ (Y1 - ym)


def ridge_cv_fit_predict(Xtr, Ytr, Xte, folds_tr, alphas=ALPHAS_WIDE):
    """Ridge with an intercept; per column of Y, the penalty with the smallest squared error
    over an inner spatial cross-validation (each training fold held out in turn, the model
    trained on the other training folds). Unlike GCV, which leaves out one tile at a time and
    so lets a model learn from the tile's neighbours, this never scores a tile with a model
    trained next to it. Returns (predictions for Xte, index of the penalty per column)."""
    Xtr, Ytr, Xte = (np.asarray(v, float) for v in (Xtr, Ytr, Xte))
    alphas = np.asarray(alphas, float)
    sse = np.zeros((len(alphas), Ytr.shape[1]))
    for f in np.unique(folds_tr):
        te = folds_tr == f
        xm, ym, s, Vt, UtY = _ridge_parts(Xtr[~te], Ytr[~te])
        XV = (Xtr[te] - xm) @ Vt.T
        for a, alpha in enumerate(alphas):
            sse[a] += ((Ytr[te] - (XV @ ((s / (s**2 + alpha))[:, None] * UtY) + ym)) ** 2).sum(axis=0)
    k = np.argmin(sse, axis=0)
    xm, ym, s, Vt, UtY = _ridge_parts(Xtr, Ytr)
    XV = (Xte - xm) @ Vt.T
    pred = np.zeros((len(Xte), Ytr.shape[1]))
    for a in np.unique(k):
        cols = k == a
        pred[:, cols] = XV @ ((s / (s**2 + alphas[a]))[:, None] * UtY[:, cols]) + ym[cols]
    return pred, k


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    D = (A**2).sum(axis=1)[:, None] + (B**2).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(D, 0.0)


def _median_sqdist(X: np.ndarray, seed: int = 0, max_rows: int = 3000) -> float:
    rng = np.random.default_rng(seed)
    S = X if len(X) <= max_rows else X[rng.choice(len(X), max_rows, replace=False)]
    D = _sqdist(S, S)
    return float(np.median(D[np.triu_indices(len(S), 1)]))


def krr_cv_fit_predict(Xtr, Ytr, Xte, folds_tr, gamma_factors=KRR_GAMMA_FACTORS, alphas=KRR_ALPHAS, seed: int = 0):
    """Kernel ridge regression (Gaussian kernel exp(-gamma |x - x'|^2), gamma = factor / median
    squared distance between training tiles) with an intercept (the training mean): a
    non-linear read-out of the same columns. Per column of Y, the kernel width and the penalty
    with the smallest squared error over the inner spatial cross-validation (as
    ridge_cv_fit_predict). Returns (predictions, index of the width, index of the penalty)."""
    Xtr, Ytr, Xte = (np.asarray(v, float) for v in (Xtr, Ytr, Xte))
    alphas = np.asarray(alphas, float)
    q = Ytr.shape[1]
    med = _median_sqdist(Xtr, seed)
    gammas = np.asarray(gamma_factors, float) / med
    sse = np.zeros((len(gammas), len(alphas), q))
    Dall = _sqdist(Xtr, Xtr)
    for f in np.unique(folds_tr):
        te = folds_tr == f
        D11, D21 = Dall[np.ix_(~te, ~te)], Dall[np.ix_(te, ~te)]
        Y1, Y2 = Ytr[~te], Ytr[te]
        ym = Y1.mean(axis=0)
        for g, gamma in enumerate(gammas):
            lam, Q = np.linalg.eigh(np.exp(-gamma * D11))
            lam = np.clip(lam, 0.0, None)
            QtY = Q.T @ (Y1 - ym)
            KQ = np.exp(-gamma * D21) @ Q
            for a, alpha in enumerate(alphas):
                sse[g, a] += ((Y2 - (KQ @ (QtY / (lam[:, None] + alpha)) + ym)) ** 2).sum(axis=0)
    flat = np.argmin(sse.reshape(len(gammas) * len(alphas), q), axis=0)
    pg, pa = flat // len(alphas), flat % len(alphas)
    ym = Ytr.mean(axis=0)
    Dte = _sqdist(Xte, Xtr)
    pred = np.zeros((len(Xte), q))
    for g in np.unique(pg):
        lam, Q = np.linalg.eigh(np.exp(-gammas[g] * Dall))
        lam = np.clip(lam, 0.0, None)
        KQ = np.exp(-gammas[g] * Dte) @ Q
        for a in np.unique(pa[pg == g]):
            cols = (pg == g) & (pa == a)
            QtY = Q.T @ (Ytr[:, cols] - ym[cols])
            pred[:, cols] = KQ @ (QtY / (lam[:, None] + alphas[a])) + ym[cols]
    return pred, pg, pa


def mlp_cv_fit_predict(Xtr, Ytr, Xte, folds_tr, alphas=(1e-2, 1.0), hidden=(256,), seed: int = 0,
                       max_epochs: int = 200, patience: int = 10):
    """A small neural network (one hidden layer of ReLU units, all genes at once, Adam). One
    training fold is held out (the largest): for every L2 penalty in ``alphas`` the network is
    trained epoch by epoch on the other training folds and stopped when its R^2 on the held-out
    fold has not improved for ``patience`` epochs. The penalty and number of epochs that did
    best are then used to train on all training folds. Returns (predictions, index of the
    penalty)."""
    from sklearn.neural_network import MLPRegressor

    Xtr, Ytr, Xte = (np.asarray(v, float) for v in (Xtr, Ytr, Xte))
    ids, sizes = np.unique(folds_tr, return_counts=True)
    val = folds_tr == ids[np.argmax(sizes)]

    def net(alpha):
        return MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3, batch_size=128,
                            random_state=seed)

    best = (-np.inf, 0, 1)
    for a, alpha in enumerate(alphas):
        m = net(alpha)
        top, top_epoch, wait = -np.inf, 1, 0
        for epoch in range(1, max_epochs + 1):
            m.partial_fit(Xtr[~val], Ytr[~val])
            r = float(np.nanmean(r2_columns(Ytr[val], m.predict(Xtr[val]))))
            if r > top + 1e-4:
                top, top_epoch, wait = r, epoch, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if top > best[0]:
            best = (top, a, top_epoch)
    m = net(alphas[best[1]])
    for _ in range(best[2]):
        m.partial_fit(Xtr, Ytr)
    return m.predict(Xte), best[1], best[2]


def out_of_fold(fit_predict, X, Y, folds, inner: bool = False, **kw):
    """Out-of-fold predictions over the spatial folds, and what each fold chose. With
    ``inner``, the fit gets the training tiles' folds (for an inner spatial cross-validation)."""
    pred = np.zeros(np.shape(Y))
    chosen = []
    for f in np.unique(folds):
        te = folds == f
        if inner:
            out = fit_predict(X[~te], Y[~te], X[te], folds[~te], **kw)
        else:
            out = fit_predict(X[~te], Y[~te], X[te], **kw)
        pred[te] = out[0]
        chosen.append(out[1:])
    return pred, chosen


def edge_share(k_list, n_values: int) -> float:
    """Share of (fold, gene) choices at either end of a grid of ``n_values`` (a sign that the
    grid was too narrow)."""
    k = np.concatenate([np.ravel(c) for c in k_list]) if k_list else np.array([])
    return float(np.mean((k == 0) | (k == n_values - 1))) if k.size else float("nan")


# ---- prevalence: how many tiles and regions carry a gene -----------------------------------------
def prevalence(counts, idx, blocks) -> pd.DataFrame:
    """Per gene (columns ``idx``): detection (share of tiles with at least one molecule),
    participation ratio over tiles and over 1 mm blocks (1 = spread evenly; 1 / n = all in one
    tile or block), and mean log expression. A gene with a low block participation ratio lives
    in few regions, so a model has few independent examples to learn it from."""
    N = REL.normalise(counts)[:, idx].toarray()  # log1p of counts per 10 000
    E = np.expm1(N)
    n = E.shape[0]
    detect = np.asarray((sparse.csr_matrix(counts)[:, idx] > 0).mean(axis=0)).ravel()
    s1, s2 = E.sum(axis=0), (E**2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        tile_pr = np.where(s2 > 0, s1**2 / (n * s2), np.nan)
        nb = int(blocks.max()) + 1
        B = np.zeros((nb, E.shape[1]))
        np.add.at(B, blocks, E)
        Bm = B / np.bincount(blocks, minlength=nb)[:, None]
        b1, b2 = Bm.sum(axis=0), (Bm**2).sum(axis=0)
        block_pr = np.where(b2 > 0, b1**2 / (nb * b2), np.nan)
    return pd.DataFrame({"detection": detect, "tile_participation": tile_pr, "block_participation": block_pr,
                         "mean_log_expression": N.mean(axis=0), "n_blocks": nb})


# ---- coarser windows: k x k tiles pooled ----------------------------------------------------------
def pool_tiles(slide: dict, k: int, min_fill: float = 0.5):
    """Super-tiles of k x k tiles of the grid (row // k, col // k): counts summed, image vectors
    averaged, centre = mean of the tile centres. Super-tiles with fewer than ``min_fill`` of
    their k^2 tiles in the set are dropped. Returns (counts, image, x, y)."""
    t = slide["tiles"]
    r = t["row"].to_numpy(int) // k
    c = t["col"].to_numpy(int) // k
    key, _ = pd.factorize(pd.Series(list(zip(r.tolist(), c.tolist()))))
    g = int(key.max()) + 1
    M = sparse.csr_matrix((np.ones(len(key)), (key, np.arange(len(key)))), shape=(g, len(key)))
    n_per = np.asarray(M.sum(axis=1)).ravel()
    ok = n_per >= min_fill * k * k
    M = M[ok]
    n_per = n_per[ok]
    counts = sparse.csr_matrix(M @ slide["counts"])
    image = np.asarray(M @ slide["image"]) / n_per[:, None]
    x = np.asarray(M @ slide["x"]).ravel() / n_per
    y = np.asarray(M @ slide["y"]).ravel() / n_per
    return counts, image, x, y


def zscore_genes(counts, idx) -> np.ndarray:
    """z-scores (clipped at 10) of the genes ``idx`` of log1p counts per 10 000 (the pipeline's
    preparation of the expression)."""
    return REL.zscore_genes(counts, idx)


# ---- reading the gene sets --------------------------------------------------------------------------
def gene_sets() -> dict:
    d = EXPERIMENT / "gene_sets"
    go = pd.read_csv(d / "go_flags.tsv", sep="\t")
    mac = pd.read_csv(d / "macrophage_genes.tsv", sep="\t")
    rare = pd.read_csv(d / "rare_cell_genes.tsv", sep="\t")
    return {"ligand": set(go.loc[go["ligand"].astype(bool), "gene_name"]),
            "matrix": set(go.loc[go["matrix_structural"].astype(bool), "gene_name"]),
            "annotated": set(go["gene_name"]),
            "macrophage_identity": set(mac.loc[mac["set"] == "identity", "gene_name"]),
            "macrophage_state": set(mac.loc[mac["set"] == "state", "gene_name"]),
            "rare_cell": set(rare["gene_name"])}
