#!/usr/bin/env python3
"""Across slides: train on the other slides, predict the held-out slide.

Genes: those among the 2,000 most variable genes of every slide given (the intersection of the
slides' relevance_genes tables), each z-scored within its own slide (log1p of counts per
10 000, z-scores clipped at 10, as the pipeline). Image: every UNI2-h column z-scored within
its own slide (a simple correction for differences of staining and scanning between slides).
Penalties (and the kernel width) are chosen per gene by leave-one-slide-out among the training
slides (train on one, score on the other, in turn), then the model is refitted on all of them.
Score: R^2 of the held-out slide's genes; divided by the held-out slide's split-half
reliability (from its relevance_genes table) it gives the share of the reachable, as within
a slide.

Read-outs: pc50_ridge (50 principal components fitted on the training slides), full_ridge,
full_krr (Gaussian kernel)."""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vislib as V  # noqa: E402


def prepare(h5ad, genes_path, view, name):
    import anndata as ad
    from scipy import sparse

    a = ad.read_h5ad(h5ad)
    keep = V._as_bool(a.obs["keep"])
    rows = np.flatnonzero(keep)
    counts = sparse.csr_matrix(a.X)[rows]
    P = V.pipeline_genes(genes_path)
    return {"name": name, "counts": counts, "var_ids": a.var["gene_id"].astype(str).to_numpy(),
            "var_names": a.var["gene_name"].astype(str).to_numpy(), "pipeline": P,
            "image": np.asarray(a.obsm[view], dtype=float)[rows], "h5ad": str(h5ad)}


def loso_ridge(Xs, Ys, alphas):
    """Per gene, the penalty with the best mean R^2 when training on one slide and scoring on
    another (every ordered pair of training slides)."""
    score = np.zeros((len(alphas), Ys[0].shape[1]))
    n = 0
    for i in range(len(Xs)):
        for j in range(len(Xs)):
            if i == j:
                continue
            Xtr, Ytr, Xte, Yte = Xs[i], Ys[i], Xs[j], Ys[j]
            xm, ym = Xtr.mean(axis=0), Ytr.mean(axis=0)
            U, s, Vt = np.linalg.svd(Xtr - xm, full_matrices=False)
            keep = s > s[0] * 1e-10
            U, s, Vt = U[:, keep], s[keep], Vt[keep]
            UtY = U.T @ (Ytr - ym)
            XV = (Xte - xm) @ Vt.T
            for a, alpha in enumerate(alphas):
                pred = XV @ ((s / (s**2 + alpha))[:, None] * UtY) + ym
                score[a] += V.r2_columns(Yte, pred)
            n += 1
    return np.argmax(score / max(n, 1), axis=0)


def ridge_fixed(Xtr, Ytr, Xte, alphas, pick):
    xm, ym = Xtr.mean(axis=0), Ytr.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xtr - xm, full_matrices=False)
    keep = s > s[0] * 1e-10
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    UtY = U.T @ (Ytr - ym)
    XV = (Xte - xm) @ Vt.T
    pred = np.zeros((len(Xte), Ytr.shape[1]))
    for a in np.unique(pick):
        cols = pick == a
        pred[:, cols] = XV @ ((s / (s**2 + alphas[a]))[:, None] * UtY[:, cols]) + ym[cols]
    return pred


def loso_krr(Xs, Ys, gamma_factors, alphas, med):
    """Per gene, the (kernel width, penalty) with the best mean R^2 when training on one slide
    and scoring on another."""
    q = Ys[0].shape[1]
    score = np.zeros((len(gamma_factors), len(alphas), q))
    n = 0
    for i in range(len(Xs)):
        for j in range(len(Xs)):
            if i == j:
                continue
            Xtr, Ytr, Xte, Yte = Xs[i], Ys[i], Xs[j], Ys[j]
            ym = Ytr.mean(axis=0)
            Dtr, Dte = V._sqdist(Xtr, Xtr), V._sqdist(Xte, Xtr)
            for g, c in enumerate(gamma_factors):
                gamma = c / med
                lam, Q = np.linalg.eigh(np.exp(-gamma * Dtr))
                lam = np.clip(lam, 0.0, None)
                QtY = Q.T @ (Ytr - ym)
                KQ = np.exp(-gamma * Dte) @ Q
                for a, alpha in enumerate(alphas):
                    score[g, a] += V.r2_columns(Yte, KQ @ (QtY / (lam[:, None] + alpha)) + ym)
            n += 1
    flat = (score / max(n, 1)).reshape(len(gamma_factors) * len(alphas), q)
    best = np.argmax(flat, axis=0)
    return best // len(alphas), best % len(alphas)


def krr_fixed(Xtr, Ytr, Xte, gamma_factors, alphas, med, pick_g, pick_a):
    ym = Ytr.mean(axis=0)
    Dtr, Dte = V._sqdist(Xtr, Xtr), V._sqdist(Xte, Xtr)
    pred = np.zeros((len(Xte), Ytr.shape[1]))
    for g in np.unique(pick_g):
        gamma = gamma_factors[g] / med
        lam, Q = np.linalg.eigh(np.exp(-gamma * Dtr))
        lam = np.clip(lam, 0.0, None)
        KQ = np.exp(-gamma * Dte) @ Q
        for a in np.unique(pick_a[pick_g == g]):
            cols = (pick_g == g) & (pick_a == a)
            QtY = Q.T @ (Ytr[:, cols] - ym[cols])
            pred[:, cols] = KQ @ (QtY / (lam[:, None] + alphas[a])) + ym[cols]
    return pred


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", nargs="+", required=True)
    ap.add_argument("--pipeline-genes", nargs="+", required=True, help="in the order of --h5ad")
    ap.add_argument("--names", nargs="+", required=True, help="slide names, in the order of --h5ad")
    ap.add_argument("--held-out", required=True, help="name of the slide to predict")
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--view", default="X_uni2h_rgb")
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    V.limit_threads(args.threads)
    t0 = time.time()
    from sklearn.decomposition import PCA

    if not len(args.h5ad) == len(args.pipeline_genes) == len(args.names):
        raise SystemExit("--h5ad, --pipeline-genes and --names need one entry per slide, in the same order")
    slides = [prepare(h, g, args.view, n) for h, g, n in zip(args.h5ad, args.pipeline_genes, args.names)]
    names = [s["name"] for s in slides]
    if args.held_out not in names:
        raise SystemExit(f"--held-out {args.held_out} is none of {names}")
    common = set(slides[0]["pipeline"]["gene_id"])
    for s in slides[1:]:
        common &= set(s["pipeline"]["gene_id"])
    common = sorted(common)
    V.log(f"{len(common)} genes are among the 2,000 most variable genes of every slide")
    const = np.zeros(slides[0]["image"].shape[1], bool)
    for s in slides:
        const |= ~(s["image"].std(axis=0) > 0)
    for s in slides:
        pos = pd.Series(np.arange(len(s["var_ids"])), index=s["var_ids"])
        cols = pos.loc[common].to_numpy()
        s["Y"] = V.zscore_genes(s["counts"], cols)
        s["X"] = V.CL.zscore(s["image"][:, ~const])
        s["names_common"] = s["var_names"][cols]
    test = slides[names.index(args.held_out)]
    train = [s for s in slides if s["name"] != args.held_out]
    Xs, Ys = [s["X"] for s in train], [s["Y"] for s in train]
    Xtr, Ytr = np.vstack(Xs), np.vstack(Ys)
    out = pd.DataFrame({"gene_id": common, "gene_name": test["names_common"]})
    rel = test["pipeline"].set_index("gene_id").reindex(common)
    out["reliability"] = rel["reliability"].to_numpy(float)
    out["r2_within_pipeline"] = rel["r2_UNI2H_RGB"].to_numpy(float) if "r2_UNI2H_RGB" in rel else np.nan
    info = {"held_out": args.held_out, "train": [s["name"] for s in train], "n_genes": len(common),
            "n_tiles": {s["name"]: int(len(s["X"])) for s in slides}, "image_columns": int((~const).sum()),
            "parameters": vars(args), "checks": {}, "timings_s": {}}

    tic = time.time()
    pca = PCA(n_components=args.n_pcs, random_state=args.seed).fit(Xtr)
    Ps = [pca.transform(x) for x in Xs]
    pick = loso_ridge(Ps, Ys, V.ALPHAS_WIDE)
    out["r2_cross_pc50_ridge"] = V.r2_columns(test["Y"], ridge_fixed(np.vstack(Ps), Ytr, pca.transform(test["X"]),
                                                                       V.ALPHAS_WIDE, pick))
    info["checks"]["pc50_alpha_at_grid_edge"] = V.edge_share([pick], len(V.ALPHAS_WIDE))
    info["timings_s"]["pc50_ridge"] = round(time.time() - tic, 1)
    V.log("pc50_ridge done")

    tic = time.time()
    pick = loso_ridge(Xs, Ys, V.ALPHAS_WIDE)
    out["r2_cross_full_ridge"] = V.r2_columns(test["Y"], ridge_fixed(Xtr, Ytr, test["X"], V.ALPHAS_WIDE, pick))
    info["checks"]["full_ridge_alpha_at_grid_edge"] = V.edge_share([pick], len(V.ALPHAS_WIDE))
    info["timings_s"]["full_ridge"] = round(time.time() - tic, 1)
    V.log("full_ridge done")

    tic = time.time()
    med = V._median_sqdist(Xtr, args.seed)
    gam = np.asarray(V.KRR_GAMMA_FACTORS, float)
    pg, pa = loso_krr(Xs, Ys, gam, V.KRR_ALPHAS, med)
    out["r2_cross_full_krr"] = V.r2_columns(test["Y"], krr_fixed(Xtr, Ytr, test["X"], gam, V.KRR_ALPHAS, med, pg, pa))
    info["checks"]["krr_width_at_grid_edge"] = V.edge_share([pg], len(gam))
    info["checks"]["krr_alpha_at_grid_edge"] = V.edge_share([pa], len(V.KRR_ALPHAS))
    info["timings_s"]["full_krr"] = round(time.time() - tic, 1)
    V.log("full_krr done")

    with gzip.open(args.out, "wt") as fh:
        out.to_csv(fh, sep="\t", index=False, float_format="%.6g", na_rep="NA")
    info["total_s"] = round(time.time() - t0, 1)
    info["provenance"] = V.provenance()
    Path(args.info).write_text(json.dumps(info, indent=2, default=str))
    V.log(f"wrote {args.out} in {info['total_s']} s")


if __name__ == "__main__":
    main()
