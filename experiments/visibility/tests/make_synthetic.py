#!/usr/bin/env python3
"""Synthetic slides for testing the visibility experiment, laid out like tileparity's results
(export/<scale>/anndata/<slide>_<scale>.h5ad and <slide>/<scale>/6_relevance/...genes.tsv.gz).

The pipeline's relevance table is made with tileparity's own relevance.run, so the test can
check that the experiment's 50-component baseline reproduces it exactly.

Built-in truth: the image (a random linear mix of four smooth fields, plus noise) sees fields
f1-f4 and not h1-h3. Macrophage identity markers follow f1 (visible); macrophage state genes
and the ligands follow h1 and h2 (hidden); matrix and epithelial genes follow f2 and f3
(visible); ten genes NL01-NL10 follow f1 x f2 (visible to a non-linear read-out only)."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "bin"))
from tileparity_lib import cluster as CL  # noqa: E402
from tileparity_lib import relevance as REL  # noqa: E402

IDENTITY = ["CD68", "CD163", "C1QA", "C1QB", "C1QC", "LYZ", "MRC1", "CD14", "AIF1", "TYROBP", "FCER1G", "APOE",
            "MS4A6A", "CSF1R"]
STATE = ["SPP1", "IL1B", "CXCL9", "CXCL10", "OSM", "IL1RN", "CCL18", "CCL3", "CCL4", "CXCL8", "IDO1", "TREM2", "MMP9",
         "CHI3L1"]
LIGANDS = ["CCL2", "CXCL12", "TGFB1", "VEGFA", "IL6", "CCL19", "CCL21", "WNT5A", "BMP4", "GDF15", "EDN1", "PDGFB",
           "ANGPT2", "IGF2", "FGF7", "TNF", "CCL5", "CXCL13", "CCL20", "SEMA3C"]
MATRIX = ["COL1A1", "COL1A2", "COL3A1", "COL6A1", "FN1", "LUM", "DCN", "BGN", "SPARC", "POSTN"]
EPITHELIUM = ["EPCAM", "KRT20", "CDH17", "VIL1", "LGALS4", "CEACAM5", "PIGR", "FABP1", "MUC2", "TFF3"]


def field(rng, n, sigma):
    z = gaussian_filter(rng.standard_normal((n, n)), sigma)
    return ((z - z.mean()) / z.std()).ravel()


def slide(name, n, seed, out, scale="mpp0.5000", n_other=200, dim=128, depth=3000, state="hidden"):
    import anndata as ad

    rng = np.random.default_rng(seed)  # this slide: its fields and noise
    shared = np.random.default_rng(12345)  # the biology and the image model, the same on every slide
    f = np.vstack([field(rng, n, 3 + i) for i in range(4)])  # visible fields
    h = np.vstack([field(rng, n, 3 + i) for i in range(3)])  # hidden fields
    names, logits = [], []
    for g in IDENTITY:
        names.append(g); logits.append(1.0 * f[0])
    for g in STATE:  # hidden (the default), or visible only to a non-linear read-out (--state nonlinear)
        names.append(g); logits.append((1.0 * h[0] if state == "hidden" else 1.2 * f[0] * f[1]) + 0.2 * f[0])
    for g in LIGANDS:
        names.append(g); logits.append(1.0 * h[1] + 0.2 * f[shared.integers(4)])
    for g in MATRIX:
        names.append(g); logits.append(1.0 * f[1])
    for g in EPITHELIUM:
        names.append(g); logits.append(1.0 * f[2])
    for i in range(10):
        names.append(f"NL{i + 1:02d}"); logits.append(1.2 * f[0] * f[1])
    for i in range(n_other):
        w = shared.normal(0, 0.6, 7)
        names.append(f"G{i + 1:04d}"); logits.append(w[:4] @ f + w[4:] @ h)
    L = np.vstack(logits).T + rng.normal(0, 0.15, (n * n, len(names)))  # tiles x genes
    base = shared.lognormal(0, 1, len(names))
    rate = base[None, :] * np.exp(L)
    rate = rate / rate.sum(axis=1, keepdims=True) * depth * rng.lognormal(0, 0.2, (n * n, 1))
    Y = rng.poisson(rate)
    A = shared.standard_normal((4, dim))
    img = f.T @ A + 0.8 * rng.standard_normal((n * n, dim))
    rr, cc = np.divmod(np.arange(n * n), n)
    inside = (rr - n / 2) ** 2 + (cc - n / 2) ** 2 < (0.48 * n) ** 2
    tile_px = 224
    tiles = pd.DataFrame({"tile_id": [f"{name}_r{r}_c{c}" for r, c in zip(rr, cc)], "sample_id": name,
                          "keep": inside, "row": rr, "col": cc, "x0_px": cc * tile_px, "y0_px": rr * tile_px,
                          "tile_px": tile_px, "cx_fullres": cc * tile_px + 112.0, "cy_fullres": rr * tile_px + 112.0})
    gene_ids = np.array([f"ENSGSYN{i:07d}" for i in range(len(names))])
    adata = ad.AnnData(X=sparse.csr_matrix(Y.astype(np.int32)),
                       obs=tiles.set_index(tiles["tile_id"].to_numpy()),
                       var=pd.DataFrame({"gene_name": names, "gene_id": gene_ids}, index=gene_ids),
                       obsm={"X_uni2h_rgb": img.astype(np.float32),
                             "spatial": tiles[["cx_fullres", "cy_fullres"]].to_numpy(float)},
                       uns={"tileparity": {"version": "0.7.4", "synthetic": True,
                                           "provenance": json.dumps({"prepare": {"mpp_target": 0.5}})}})
    d = out / "export" / scale / "anndata"
    d.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(d / f"{name}_{scale}.h5ad", compression="gzip")

    # the pipeline's relevance table, from tileparity's own code (as tp_cluster.run_relevance)
    keep = tiles["keep"].to_numpy()
    tk = tiles[keep].reset_index(drop=True)
    Yset = sparse.csc_matrix(sparse.csr_matrix(Y)[np.flatnonzero(keep)].T)
    counts = sparse.csr_matrix(Yset.T)
    Z, idx = REL.expression_genes(Yset, 2000)
    E = CL.pca(CL.expression_features(Yset, 2000)[0], 50, 0)[0]
    U = CL.pca(CL.zscore(img[keep].astype(np.float32).astype(float)), 50, 0)[0]
    rel = REL.run({"EXPRESSION": E, "UNI2H_RGB": U}, {"EXPRESSION": 0.5, "UNI2H_RGB": 0.5}, tk, ["UNI2H_RGB"], "keep",
                  0.5, genes=(Z, gene_ids[idx], np.asarray(names)[idx]), gene_views=("UNI2H_RGB",), pairs=(),
                  n_folds=5, block_um=1000.0, seed=0, null_shifts=0, n_boot=0, gene_null_shifts=0, counts=counts,
                  gene_index=idx, n_hvg=2000)
    g = out / name / scale / "6_relevance"
    g.mkdir(parents=True, exist_ok=True)
    with gzip.open(g / f"{name}_{scale}.relevance_genes.tsv.gz", "wt") as fh:
        rel["genes"].to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.6g")
    print(f"{name}: {int(keep.sum())} kept tiles, {len(names)} genes, median reliability "
          f"{np.nanmedian(rel['genes']['reliability']):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", choices=["hidden", "nonlinear"], default="hidden",
                    help="macrophage state genes hidden from the image (the gap should hold) or visible to a "
                         "non-linear read-out only (the macrophage gap should close)")
    a = ap.parse_args()
    out = Path(a.out)
    for name, n, seed in [("A_P1_CRC", 36, 1), ("A_P2_CRC", 36, 2), ("A_P5_CRC", 36, 3), ("ZEN36", 24, 4)]:
        slide(name, n, seed, out, state=a.state)


if __name__ == "__main__":
    main()
