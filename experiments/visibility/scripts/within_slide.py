#!/usr/bin/env python3
"""Within one slide: how much of each gene's reproducible variation richer read-outs of the
same UNI2-h embedding predict, on exactly the tiles, genes, spatial folds and split halves of
tileparity's 6_relevance.

Read-outs (all trained on 4 spatial folds of 1 mm blocks and scored on the 5th, in turn):
  pc50_ridge   the pipeline's: ridge on the 50 leading principal components (must reproduce
               the column r2_UNI2H_RGB of the slide's relevance_genes table)
  pcK_ridge_cv ridge on the K leading components, K in --pcs (does the gap close as K grows?)
  full_ridge   ridge on every column of the embedding (1,536 for UNI2-h)
  full_krr     kernel ridge with a Gaussian kernel on every column (non-linear)
  full_mlp     a small neural network on every column (non-linear; --mlp)
The new read-outs choose their penalties by an inner spatial cross-validation (the training
folds held out in turn), never by leaving out single tiles, which would let a flexible model
learn a tile from its neighbours.
plus, per gene, its prevalence (detection, participation over tiles and over 1 mm blocks),
and, with --pool, the pipeline read-out and the full ridge on super-tiles of k x k tiles.
"""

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", required=True, help="the slide's AnnData from tileparity's export")
    ap.add_argument("--pipeline-genes", required=True, help="the slide's 6_relevance/*.relevance_genes.tsv.gz")
    ap.add_argument("--out", required=True, help="per-gene table (.tsv.gz)")
    ap.add_argument("--info", required=True, help="what was run and the checks (.json)")
    ap.add_argument("--scale-out", default=None, help="per-gene table of the pooled windows (.tsv.gz)")
    ap.add_argument("--view", default="X_uni2h_rgb")
    ap.add_argument("--pcs", default="10,25,50,100,200,400,800")
    ap.add_argument("--pool", default="2,3,4", help="k of the k x k super-tiles; empty for none")
    ap.add_argument("--mlp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--n-hvg", type=int, default=2000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    V.limit_threads(args.threads)
    t0 = time.time()
    timings = {}

    def lap(name, since):
        timings[name] = round(time.time() - since, 1)
        V.log(f"{name}: {timings[name]} s")

    s = V.load_slide(args.h5ad, args.view, args.n_hvg, args.seed, args.block_um, args.folds)
    Z, folds = s["Z"], s["folds"]
    V.log(f"{s['sample']}: {len(s['tiles'])} tiles, {Z.shape[1]} genes, {s['n_folds']} folds, "
          f"image {s['image'].shape[1]} columns")
    info = {"sample": s["sample"], "h5ad": s["h5ad"], "pipeline_genes": args.pipeline_genes,
            "results_tileparity_version": s["results_version"], "synthetic": s["synthetic"], "view": args.view,
            "n_tiles": int(len(s["tiles"])),
            "n_genes": int(Z.shape[1]), "n_folds": s["n_folds"], "block": s["block"], "block_unit": s["unit"],
            "fold_sizes": np.bincount(folds).tolist(), "seed": args.seed, "parameters": vars(args), "checks": {}}

    # 1. the pipeline's genes and reliability
    P = V.pipeline_genes(args.pipeline_genes)
    same_genes = bool(len(P) == len(s["gene_ids"]) and (P["gene_id"].to_numpy() == s["gene_ids"]).all())
    info["checks"]["same_genes_in_same_order"] = same_genes
    P = P.set_index("gene_id").reindex(s["gene_ids"])
    tic = time.time()
    r_half, rel = V.reliability(s["counts"], s["idx"], args.seed)
    lap("split halves", tic)
    d_rel = np.abs(rel - P["reliability"].to_numpy(float))
    info["checks"]["reliability_max_abs_difference"] = float(np.nanmax(d_rel)) if np.isfinite(d_rel).any() else None

    out = pd.DataFrame({"gene_id": s["gene_ids"], "gene_name": s["gene_names"],
                        "reliability": P["reliability"].to_numpy(float), "reliability_here": rel,
                        "split_half_r": r_half, "r2_pipeline": P.get("r2_UNI2H_RGB", pd.Series(np.nan, P.index)).to_numpy(float)})

    # 2. the pipeline's read-out, reproduced with its own functions
    tic = time.time()
    Xz_all = V.CL.zscore(s["image"])  # as the clustering step (constant columns are dropped by its PCA)
    P50, evr = V.CL.pca(Xz_all, args.n_pcs, args.seed)
    pred = V.REL.ridge_gcv_predict(P50, Z, folds)
    out["r2_pc50_ridge"] = V.r2_columns(Z, pred)
    d = np.abs(out["r2_pc50_ridge"] - out["r2_pipeline"]).to_numpy(float)
    info["checks"]["baseline_r2_max_abs_difference"] = float(np.nanmax(d)) if np.isfinite(d).any() else None
    info["checks"]["baseline_r2_median_abs_difference"] = float(np.nanmedian(d)) if np.isfinite(d).any() else None
    info["pc50_variance_explained"] = float(evr.sum())
    lap("pc50_ridge (pipeline read-out)", tic)

    # 3. more components: exact principal components of the z-scored embedding
    tic = time.time()
    X = V.image_z(s["image"])
    Xc = X - X.mean(axis=0)
    U, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    scores = U * sv
    ev = sv**2 / (sv**2).sum()
    ks = sorted({int(k) for k in args.pcs.split(",") if k.strip()} | {args.n_pcs})
    info["pcs_variance_explained"] = {}
    # penalties of the new read-outs: inner spatial cross-validation over the training folds
    # (vislib.ridge_cv_fit_predict); the pipeline's GCV is kept only for the baseline above
    for k in ks:
        k_ = min(k, scores.shape[1])
        pred, chosen = V.out_of_fold(V.ridge_cv_fit_predict, scores[:, :k_], Z, folds, inner=True,
                                     alphas=V.ALPHAS_WIDE)
        out[f"r2_pc{k}_ridge_cv"] = V.r2_columns(Z, pred)
        info["pcs_variance_explained"][str(k)] = float(ev[:k_].sum())
        info["checks"][f"pc{k}_alpha_at_grid_edge"] = V.edge_share([c[0] for c in chosen], len(V.ALPHAS_WIDE))
    lap("principal-component sweep", tic)

    # 4. every column, linear (and, for comparison, with the pipeline's GCV rule)
    tic = time.time()
    pred, chosen = V.out_of_fold(V.ridge_cv_fit_predict, X, Z, folds, inner=True, alphas=V.ALPHAS_WIDE)
    out["r2_full_ridge"] = V.r2_columns(Z, pred)
    info["checks"]["full_ridge_alpha_at_grid_edge"] = V.edge_share([c[0] for c in chosen], len(V.ALPHAS_WIDE))
    pred, _ = V.out_of_fold(V.ridge_gcv_fit_predict, X, Z, folds, alphas=V.ALPHAS_WIDE)
    out["r2_full_ridge_gcv"] = V.r2_columns(Z, pred)
    lap("full_ridge", tic)

    # 5. every column, kernel ridge (non-linear)
    tic = time.time()
    pred, chosen = V.out_of_fold(V.krr_cv_fit_predict, X, Z, folds, inner=True, seed=args.seed)
    out["r2_full_krr"] = V.r2_columns(Z, pred)
    info["checks"]["krr_width_at_grid_edge"] = V.edge_share([c[0] for c in chosen], len(V.KRR_GAMMA_FACTORS))
    info["checks"]["krr_alpha_at_grid_edge"] = V.edge_share([c[1] for c in chosen], len(V.KRR_ALPHAS))
    lap("full_krr", tic)

    # 6. every column, small neural network (non-linear)
    if args.mlp:
        tic = time.time()
        pred, chosen = V.out_of_fold(V.mlp_cv_fit_predict, X, Z, folds, inner=True, seed=args.seed)
        out["r2_full_mlp"] = V.r2_columns(Z, pred)
        info["mlp_penalty_index_and_epochs_per_fold"] = [[int(c[0]), int(c[1])] for c in chosen]
        lap("full_mlp", tic)

    # 7. prevalence
    prev = V.prevalence(s["counts"], s["idx"], s["blocks"])
    for c in prev.columns:
        out[c] = prev[c].to_numpy()

    with gzip.open(args.out, "wt") as fh:
        out.to_csv(fh, sep="\t", index=False, float_format="%.6g", na_rep="NA")
    V.log(f"wrote {args.out}")

    # 8. coarser windows
    if args.scale_out:
        tic = time.time()
        rows = []
        pools = [int(k) for k in str(args.pool).split(",") if k.strip()]
        tile_um = float(s["tiles"]["tile_px"].iloc[0]) * float(s["mpp"] or 0)
        for k in [1] + pools:
            if k == 1:
                counts, image, x, y = s["counts"], s["image"], s["x"], s["y"]
            else:
                counts, image, x, y = V.pool_tiles(s, k)
            fk = V.RED.spatial_folds(x, y, s["block"], args.folds, args.seed)
            if fk is None or len(x) < 3 * args.folds:
                continue
            Zk = V.zscore_genes(counts, s["idx"])
            _, relk = V.reliability(counts, s["idx"], args.seed)
            Pk, _ = V.CL.pca(V.CL.zscore(image), args.n_pcs, args.seed)
            r2_pc = V.r2_columns(Zk, V.REL.ridge_gcv_predict(Pk, Zk, fk))
            pf, _ = V.out_of_fold(V.ridge_cv_fit_predict, V.image_z(image), Zk, fk, inner=True,
                                  alphas=V.ALPHAS_WIDE)
            r2_full = V.r2_columns(Zk, pf)
            rows.append(pd.DataFrame({"pool_tiles": k, "window_um": k * tile_um, "n_units": len(x),
                                      "gene_id": s["gene_ids"], "gene_name": s["gene_names"], "reliability": relk,
                                      "r2_pc50_ridge": r2_pc, "r2_full_ridge": r2_full}))
            V.log(f"pooled {k}x{k}: {len(x)} units")
        scale = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        with gzip.open(args.scale_out, "wt") as fh:
            scale.to_csv(fh, sep="\t", index=False, float_format="%.6g", na_rep="NA")
        lap("pooled windows", tic)

    info["timings_s"] = timings
    info["total_s"] = round(time.time() - t0, 1)
    info["provenance"] = V.provenance()
    Path(args.info).write_text(json.dumps(info, indent=2, default=str))
    V.log(f"done in {info['total_s']} s; checks: {json.dumps(info['checks'], default=str)}")


if __name__ == "__main__":
    main()
