#!/usr/bin/env python3
"""Extended visibility table of one slide: more genes, sparsity measured without counting
noise, and the composition test.

1. Genes: the --n-hvg most variable genes (default 5,000, the pipeline's own selection rule),
   so that genes that vary little on a slide (interferon-response genes on P1 and P5, say) are
   measured too. The pipeline's 2,000 genes are among them; for those the 50-component
   baseline must reproduce the pipeline's R^2 (checked).
2. Sparsity without counting noise. Tile participation = (sum x)^2 / (n sum x^2) of a gene's
   counts per 10,000 over the tiles (1 = the same in every tile, 1/n = all in one tile).
   Counting noise inflates sum x^2, so sparse-looking genes may only be noisy. With the
   pipeline's split halves A and B (independent halves of every tile's molecules), sum a*b
   estimates sum x^2 without the noise: *_participation_signal.
3. H&E read-outs, as in within_slide.py: 50 PCs + ridge (GCV, the pipeline's rule), all UNI2-h
   columns + ridge and + kernel ridge (inner spatial CV); also the Pearson correlation of the
   kernel ridge prediction with the measurement (the "raw" score other studies report).
4. Composition test: per tile, a score for each of ~15 cell types (mean z-score of canonical
   markers, gene_sets/composition_markers.tsv). Each gene is predicted from these scores alone
   (ridge and kernel ridge, same spatial folds, inner spatial CV). share = R^2 / reliability,
   as for the image. Marker genes themselves are left out (NaN): they would predict
   themselves. If what H&E sees of a gene matches what local cell composition explains of it,
   H&E sees composition; genes that vary independently of composition stay invisible.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vislib as V  # noqa: E402


def participation_signal(counts, idx, blocks, seed=0):
    """Tile and block participation from the split halves: noise-free second moments."""
    A, B = V.REL.split_halves(counts, seed)
    lib = np.asarray(sparse.csr_matrix(counts).sum(axis=1)).ravel().astype(float)
    f = np.where(lib > 0, 2e4 / np.maximum(lib, 1), 0.0)  # each half scaled to estimate counts per 10,000
    a = sparse.csr_matrix(A)[:, idx].multiply(f[:, None]).toarray()
    b = sparse.csr_matrix(B)[:, idx].multiply(f[:, None]).toarray()
    n = a.shape[0]
    m = (a + b) / 2
    s2 = (a * b).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        tile = np.where(s2 > 0, m.sum(axis=0) ** 2 / (n * s2), np.nan)
        nb = int(blocks.max()) + 1
        cnt = np.bincount(blocks, minlength=nb)[:, None]
        Ab, Bb = np.zeros((nb, a.shape[1])), np.zeros((nb, a.shape[1]))
        np.add.at(Ab, blocks, a)
        np.add.at(Bb, blocks, b)
        Ab, Bb = Ab / cnt, Bb / cnt
        bs2 = (Ab * Bb).sum(axis=0)
        block = np.where(bs2 > 0, ((Ab + Bb) / 2).sum(axis=0) ** 2 / (nb * bs2), np.nan)
    return np.clip(tile, 0, None), np.clip(block, 0, None)


def composition_scores(counts, var_names, markers):
    """Per tile, the mean z-score (log1p counts per 10,000) of each cell type's markers found
    in the data; cell types with fewer than 2 markers found are dropped."""
    pos = pd.Series(np.arange(len(var_names)), index=var_names)
    pos = pos[~pos.index.duplicated()]
    N = V.REL.normalise(counts)
    scores, used = [], {}
    for ct, d in markers.groupby("cell_type", sort=False):
        genes = [g for g in d["gene_name"] if g in pos.index]
        if len(genes) < 2:
            continue
        Zm = V.CL.zscore(N[:, pos.loc[genes].to_numpy()].toarray())
        Zm = Zm[:, np.asarray(Zm.std(axis=0) > 0)]
        if Zm.shape[1] < 2:
            continue
        scores.append(Zm.mean(axis=1))
        used[ct] = genes
    return np.column_stack(scores), used


def pearson_columns(Y, P):
    Yc, Pc = Y - Y.mean(axis=0), P - P.mean(axis=0)
    den = np.sqrt((Yc**2).sum(axis=0) * (Pc**2).sum(axis=0))
    return np.divide((Yc * Pc).sum(axis=0), den, out=np.full(den.shape, np.nan), where=den > 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--pipeline-genes", required=True)
    ap.add_argument("--markers", required=True, help="gene_sets/composition_markers.tsv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--n-hvg", type=int, default=5000)
    ap.add_argument("--view", default="X_uni2h_rgb")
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
    V.log(f"{s['sample']}: {len(s['tiles'])} tiles, {Z.shape[1]} genes, image {s['image'].shape[1]} columns")
    info = {"sample": s["sample"], "h5ad": s["h5ad"], "pipeline_genes": args.pipeline_genes, "n_tiles": int(len(s["tiles"])),
            "n_genes": int(Z.shape[1]), "results_tileparity_version": s["results_version"], "synthetic": s["synthetic"],
            "parameters": vars(args), "checks": {}}
    P = V.pipeline_genes(args.pipeline_genes).set_index("gene_id")
    in_pipe = np.isin(s["gene_ids"], P.index)
    info["checks"]["pipeline_genes_included"] = float(np.isin(P.index, s["gene_ids"]).mean())

    tic = time.time()
    r_half, rel = V.reliability(s["counts"], s["idx"], args.seed)
    out = pd.DataFrame({"gene_id": s["gene_ids"], "gene_name": s["gene_names"], "in_pipeline_genes": in_pipe,
                        "reliability": rel, "split_half_r": r_half})
    prev = V.prevalence(s["counts"], s["idx"], s["blocks"])
    for c in prev.columns:
        out[c] = prev[c].to_numpy()
    out["tile_participation_signal"], out["block_participation_signal"] = participation_signal(
        s["counts"], s["idx"], s["blocks"], args.seed)
    lap("reliability and participation", tic)

    # H&E read-outs
    tic = time.time()
    P50, _ = V.CL.pca(V.CL.zscore(s["image"]), 50, args.seed)
    out["r2_pc50_ridge"] = V.r2_columns(Z, V.REL.ridge_gcv_predict(P50, Z, folds))
    piped = P.reindex(s["gene_ids"])["r2_UNI2H_RGB"].to_numpy(float)
    d = np.abs(out["r2_pc50_ridge"].to_numpy() - piped)[in_pipe]
    info["checks"]["baseline_r2_max_abs_difference_on_pipeline_genes"] = float(np.nanmax(d)) if np.isfinite(d).any() else None
    X = V.image_z(s["image"])
    pred, _ = V.out_of_fold(V.ridge_cv_fit_predict, X, Z, folds, inner=True, alphas=V.ALPHAS_WIDE)
    out["r2_full_ridge"] = V.r2_columns(Z, pred)
    lap("H&E ridge read-outs", tic)
    tic = time.time()
    pred, chosen = V.out_of_fold(V.krr_cv_fit_predict, X, Z, folds, inner=True, seed=args.seed)
    out["r2_full_krr"] = V.r2_columns(Z, pred)
    out["pearson_full_krr"] = pearson_columns(Z, pred)
    info["checks"]["krr_width_at_grid_edge"] = V.edge_share([c[0] for c in chosen], len(V.KRR_GAMMA_FACTORS))
    lap("H&E kernel ridge", tic)

    # composition read-outs
    tic = time.time()
    markers = pd.read_csv(args.markers, sep="\t")
    S, used = composition_scores(s["counts"], s["all_gene_names"], markers)
    Sz = V.CL.zscore(S)
    is_marker = np.isin(s["gene_names"], markers["gene_name"])
    out["is_composition_marker"] = is_marker
    info["composition_cell_types"] = used
    targets = np.flatnonzero(~is_marker)
    Zt = Z[:, targets]
    pred, _ = V.out_of_fold(V.ridge_cv_fit_predict, Sz, Zt, folds, inner=True, alphas=V.ALPHAS_WIDE)
    r2c = np.full(Z.shape[1], np.nan)
    r2c[targets] = V.r2_columns(Zt, pred)
    out["r2_comp_ridge"] = r2c
    pred, _ = V.out_of_fold(V.krr_cv_fit_predict, Sz, Zt, folds, inner=True, seed=args.seed)
    r2k = np.full(Z.shape[1], np.nan)
    r2k[targets] = V.r2_columns(Zt, pred)
    out["r2_comp_krr"] = r2k
    lap("composition read-outs", tic)

    with gzip.open(args.out, "wt") as fh:
        out.to_csv(fh, sep="\t", index=False, float_format="%.6g", na_rep="NA")
    info["timings_s"] = timings
    info["total_s"] = round(time.time() - t0, 1)
    info["provenance"] = V.provenance()
    Path(args.info).write_text(json.dumps(info, indent=2, default=str))
    V.log(f"done in {info['total_s']} s; checks: {json.dumps(info['checks'], default=str)}")


if __name__ == "__main__":
    main()
