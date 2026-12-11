#!/usr/bin/env python3
"""Learning curve across slides: does a gene become more predictable when the model learns
from more slides?

The held-out slide is predicted by ridge on all UNI2-h columns, trained on one other Visium HD
slide (each in turn) and on both other slides together. If the genes the image hides gain much
more from the second training slide than the other genes do, part of their invisibility was a
lack of examples (few tiles or regions to learn from); if they stay flat while the others are
near their ceiling, it is the image.

Score: besides R^2, the squared correlation between prediction and measurement (negative
correlations count as 0), divided by the held-out slide's reliability. R^2 of a gene the image
cannot see is below 0 when the model overfits, and less so with more training tiles, so it
"gains" from a second slide without any signal; the squared correlation stays near 0 for such a
gene, so the gain is measured on it (tested on synthetic slides).

Same genes and preparation as cross_slide.py: genes among the 2,000 most variable genes of
every slide, z-scored within their own slide; image columns z-scored within their own slide.
Penalties are chosen per gene by inner spatial cross-validation over the training tiles (5
folds of 1 mm blocks in every training slide; fold k of every slide held out together), the
same rule for one and for two training slides, so the two points of the curve are comparable.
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


def prepare(h5ad, genes_path, view, name, seed, block_um, n_folds):
    import anndata as ad
    from scipy import sparse

    a = ad.read_h5ad(h5ad)
    keep = V._as_bool(a.obs["keep"])
    rows = np.flatnonzero(keep)
    tiles = a.obs.loc[keep].copy()
    mpp = (json.loads(a.uns["tileparity"]["provenance"]).get("prepare") or {}).get("mpp_target")
    x, y, unit = V.RED.tile_centres_um(tiles, mpp)
    block = block_um if unit == "um" else max(1.0, round(block_um / 112.0))
    folds = V.RED.spatial_folds(x, y, block, n_folds, seed)
    if folds is None:
        raise SystemExit(f"{h5ad}: too few blocks for {n_folds} spatial folds")
    return {"name": name, "counts": sparse.csr_matrix(a.X)[rows], "var_ids": a.var["gene_id"].astype(str).to_numpy(),
            "var_names": a.var["gene_name"].astype(str).to_numpy(), "pipeline": V.pipeline_genes(genes_path),
            "image": np.asarray(a.obsm[view], dtype=float)[rows], "folds": folds}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", nargs="+", required=True)
    ap.add_argument("--pipeline-genes", nargs="+", required=True, help="in the order of --h5ad")
    ap.add_argument("--names", nargs="+", required=True, help="slide names, in the order of --h5ad")
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--view", default="X_uni2h_rgb")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    V.limit_threads(args.threads)
    t0 = time.time()
    if not len(args.h5ad) == len(args.pipeline_genes) == len(args.names):
        raise SystemExit("--h5ad, --pipeline-genes and --names need one entry per slide, in the same order")
    slides = [prepare(h, g, args.view, n, args.seed, args.block_um, args.folds)
              for h, g, n in zip(args.h5ad, args.pipeline_genes, args.names)]
    names = [s["name"] for s in slides]
    if args.held_out not in names:
        raise SystemExit(f"--held-out {args.held_out} is none of {names}")
    common = set(slides[0]["pipeline"]["gene_id"])
    for s in slides[1:]:
        common &= set(s["pipeline"]["gene_id"])
    common = sorted(common)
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
    out = pd.DataFrame({"gene_id": common, "gene_name": test["names_common"]})
    out["reliability"] = test["pipeline"].set_index("gene_id").reindex(common)["reliability"].to_numpy(float)
    info = {"held_out": args.held_out, "train": [s["name"] for s in train], "n_genes": len(common),
            "read_out": "ridge on all UNI2-h columns, penalties by inner spatial CV", "parameters": vars(args),
            "checks": {}, "timings_s": {}}

    def fit(sets, label):
        tic = time.time()
        Xtr = np.vstack([s["X"] for s in sets])
        Ytr = np.vstack([s["Y"] for s in sets])
        ftr = np.concatenate([s["folds"] for s in sets])
        pred, k = V.ridge_cv_fit_predict(Xtr, Ytr, test["X"], ftr, alphas=V.ALPHAS_WIDE)
        info["checks"][f"{label}_alpha_at_grid_edge"] = V.edge_share([k], len(V.ALPHAS_WIDE))
        info["timings_s"][label] = round(time.time() - tic, 1)
        V.log(f"{label}: {len(Xtr)} training tiles")
        Yc = test["Y"] - test["Y"].mean(axis=0)
        Pc = pred - pred.mean(axis=0)
        den = np.sqrt((Yc**2).sum(axis=0) * (Pc**2).sum(axis=0))
        rho = np.divide((Yc * Pc).sum(axis=0), den, out=np.zeros(den.shape), where=den > 0)
        return V.r2_columns(test["Y"], pred), np.clip(rho, 0, None) ** 2

    singles = []
    for s in train:
        out[f"r2_train1_{s['name']}"], out[f"rho2_train1_{s['name']}"] = fit([s], f"train1_{s['name']}")
        singles.append(s["name"])
    out["r2_train1_mean"] = out[[f"r2_train1_{n}" for n in singles]].mean(axis=1)
    out["rho2_train1_mean"] = out[[f"rho2_train1_{n}" for n in singles]].mean(axis=1)
    out["r2_train_all"], out["rho2_train_all"] = fit(train, f"train{len(train)}")
    info["n_training_slides_all"] = len(train)
    with gzip.open(args.out, "wt") as fh:
        out.to_csv(fh, sep="\t", index=False, float_format="%.6g", na_rep="NA")
    info["total_s"] = round(time.time() - t0, 1)
    info["provenance"] = V.provenance()
    Path(args.info).write_text(json.dumps(info, indent=2, default=str))
    V.log(f"wrote {args.out} in {info['total_s']} s")


if __name__ == "__main__":
    main()
