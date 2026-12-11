#!/usr/bin/env python3
"""Summary of the visibility experiment: does the gap between the genes H&E sees and the genes
it does not see survive richer read-outs, other slides and a control for prevalence?

Share of the reachable = R^2 of a gene predicted from the image / its split-half reliability
(1 = the image predicts all of the gene's reproducible variation). Only genes with
reliability >= 0.5 are used.

Two contrasts, each as a linear model over genes (ordinary least squares):
  ligand gap        share ~ ligand + reliability [+ prevalence]
                    ligand = GO 'receptor ligand activity' or a descendant
  macrophage gap    share ~ state + reliability [+ prevalence], over the macrophage genes:
                    activation/signalling genes (state) against identity markers
prevalence = log10 participation ratio over tiles + participation ratio over 1 mm blocks (how
many tiles and regions carry the gene: few means few examples to learn from).

Decision rule, fixed before the run (README.md), on the Visium HD slides pooled and with the
prevalence control: the gap HOLDS when the best within-slide read-out (more components, all
columns, or kernel ridge) keeps at least half of the 50-component gap (same penalty rule) with
a 95 % confidence interval that excludes 0, and the best read-out trained on the other slides
also has a gap whose interval excludes 0; it CLOSES when the best within-slide read-out keeps
less than a third of it, or its interval includes 0; otherwise it is PARTIAL.
"""

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vislib as V  # noqa: E402

WITHIN_LABELS = {"pc50_ridge": "50 PCs, ridge, GCV (the pipeline)", "pc50_ridge_cv": "50 PCs, ridge",
                 "full_ridge": "all columns, ridge", "full_krr": "all columns, kernel ridge",
                 "full_mlp": "all columns, neural net (exploratory)"}
CROSS_LABELS = {"cross_pc50_ridge": "other slides: 50 PCs, ridge", "cross_full_ridge": "other slides: all, ridge",
                "cross_full_krr": "other slides: all, kernel ridge"}
SHORT = {"pc50_ridge": "pipeline\n50 PCs", "pc50_ridge_cv": "50\nPCs", "full_ridge": "all\ncolumns",
         "full_krr": "kernel\nridge", "full_mlp": "neural\nnet*", "cross_pc50_ridge": "50\nPCs",
         "cross_full_ridge": "all\ncolumns", "cross_full_krr": "kernel\nridge"}
BASELINE = "pc50_ridge_cv"  # the within-slide gap the richer read-outs are compared with (same rule)
COL = {"ligand": "#D55E00", "other": "#0072B2", "identity": "#009E73", "state": "#CC79A7"}


def name_of(path: str) -> str:
    """The slide of a result file: <slide>.genes.tsv.gz, <slide>.info.json, <slide>.scale.tsv.gz."""
    return Path(path).name.split(".")[0]


def ols(y, X, names):
    """Coefficients, 95 % intervals and p-values of y ~ 1 + X (ordinary least squares)."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, p = X.shape
    if n <= p + 1:
        return {k: (np.nan, np.nan, np.nan, np.nan) for k in names}, int(n)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (n - p)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = stats.t.ppf(0.975, n - p)
    out = {}
    for i, k in enumerate(names, start=1):
        pv = 2 * stats.t.sf(abs(beta[i] / se[i]), n - p) if se[i] > 0 else np.nan
        out[k] = (float(beta[i]), float(beta[i] - t * se[i]), float(beta[i] + t * se[i]), float(pv))
    return out, int(n)


def contrast(d: pd.DataFrame, flag: str, share: str, rel: str, tile_pr: str, block_pr: str) -> dict:
    """The gap of the genes with ``flag`` against the others, raw and adjusted."""
    d = d[np.isfinite(d[share])].copy()
    d[flag] = d[flag].astype(bool)
    a, b = d.loc[d[flag], share], d.loc[~d[flag], share]
    row = {"n_flag": int(len(a)), "n_other": int(len(b)), "median_flag": float(a.median()) if len(a) else np.nan,
           "median_other": float(b.median()) if len(b) else np.nan}
    row["ratio_of_medians"] = row["median_flag"] / row["median_other"] if row["median_other"] else np.nan
    row["mw_p_less"] = float(stats.mannwhitneyu(a, b, alternative="less").pvalue) if len(a) > 2 and len(b) > 2 else np.nan
    f = d[flag].astype(float)
    r1, n1 = ols(d[share], [f, d[rel]], ["flag", "rel"])
    lp = np.log10(d[tile_pr].clip(lower=1e-6))
    r2, n2 = ols(d[share], [f, d[rel], lp, d[block_pr]], ["flag", "rel", "tile", "block"])
    row.update({"gap_rel": r1["flag"][0], "gap_rel_low": r1["flag"][1], "gap_rel_high": r1["flag"][2],
                "gap_rel_p": r1["flag"][3], "gap_relprev": r2["flag"][0], "gap_relprev_low": r2["flag"][1],
                "gap_relprev_high": r2["flag"][2], "gap_relprev_p": r2["flag"][3], "n_model": n2})
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--within", nargs="+", required=True)
    ap.add_argument("--within-info", nargs="+", required=True)
    ap.add_argument("--cross", nargs="*", default=[])
    ap.add_argument("--cross-info", nargs="*", default=[])
    ap.add_argument("--scale", nargs="*", default=[])
    ap.add_argument("--learning", nargs="*", default=[], help="learning_curve.py tables (one per held-out slide)")
    ap.add_argument("--hd", nargs="+", required=True, help="the Visium HD slides (pooled analyses)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gs = V.gene_sets()

    # ---- long table: gene x slide x read-out -------------------------------------------------------
    W = {name_of(p): pd.read_csv(p, sep="\t") for p in args.within}
    Cx = {name_of(p): pd.read_csv(p, sep="\t") for p in args.cross}
    infos = {name_of(p): json.loads(Path(p).read_text()) for p in args.within_info}
    within_models = [m for m in WITHIN_LABELS if all(f"r2_{m}" in t for t in W.values())]
    sweep = sorted({int(c[len("r2_pc"):-len("_ridge_cv")]) for t in W.values() for c in t.columns
                    if c.startswith("r2_pc") and c.endswith("_ridge_cv")})
    rows = []
    for s, t in W.items():
        base = t[["gene_id", "gene_name", "reliability", "tile_participation", "block_participation"]].copy()
        for m in within_models + [f"pc{k}_ridge_cv" for k in sweep if f"pc{k}_ridge_cv" not in within_models]:
            d = base.copy()
            d["slide"], d["analysis"], d["model"] = s, "within", m
            d["r2"] = t[f"r2_{m}"]
            rows.append(d)
    for s, t in Cx.items():
        prev = W[s][["gene_id", "tile_participation", "block_participation"]] if s in W else None
        for m in CROSS_LABELS:
            if f"r2_{m}" not in t:
                continue
            d = t[["gene_id", "gene_name", "reliability"]].copy()
            if prev is not None:
                d = d.merge(prev, on="gene_id", how="left")
            else:
                d["tile_participation"] = d["block_participation"] = np.nan
            d["slide"], d["analysis"], d["model"] = s, "cross", m
            d["r2"] = t[f"r2_{m}"].to_numpy()
            rows.append(d)
    L = pd.concat(rows, ignore_index=True)
    L = L[L["reliability"] >= V.WELL_MEASURED].copy()
    L["share"] = L["r2"] / L["reliability"]
    L["ligand"] = L["gene_name"].isin(gs["ligand"])
    L["rare_cell"] = L["gene_name"].isin(gs["rare_cell"])
    L["mac_identity"] = L["gene_name"].isin(gs["macrophage_identity"])
    L["mac_state"] = L["gene_name"].isin(gs["macrophage_state"])
    L.to_csv(out_dir / "visibility_genes.tsv.gz", sep="\t", index=False, float_format="%.5g", na_rep="NA")

    # ---- contrasts per slide and pooled over the Visium HD slides ----------------------------------
    hd = [s for s in args.hd if s in set(L["slide"])]
    res = []

    def add(d, analysis, model, slide):
        lig = contrast(d, "ligand", "share", "reliability", "tile_participation", "block_participation")
        lig_nr = contrast(d[~d["rare_cell"]], "ligand", "share", "reliability", "tile_participation",
                          "block_participation")
        mac = d[d["mac_identity"] | d["mac_state"]]
        mc = contrast(mac, "mac_state", "share", "reliability", "tile_participation", "block_participation")
        base = {"analysis": analysis, "model": model, "slide": slide, "median_share_all": float(d["share"].median()),
                "n_genes": int(len(d))}
        res.append({**base, "contrast": "ligand vs other", **lig})
        res.append({**base, "contrast": "ligand vs other, rare-cell genes removed", **lig_nr})
        res.append({**base, "contrast": "macrophage state vs identity", **mc})

    for (analysis, model, slide), d in L.groupby(["analysis", "model", "slide"]):
        add(d, analysis, model, slide)
    for (analysis, model), d in L[L["slide"].isin(hd)].groupby(["analysis", "model"]):
        g = d.groupby("gene_id")
        if analysis == "within":
            nslides = g["slide"].nunique()
            keep_all = nslides[nslides == d.loc[d["slide"].isin(hd), "slide"].nunique()].index
        else:
            nslides = g["slide"].nunique()
            keep_all = nslides[nslides == nslides.max()].index
        agg = g.agg(gene_name=("gene_name", "first"), share=("share", "mean"), reliability=("reliability", "min"),
                    tile_participation=("tile_participation", "mean"),
                    block_participation=("block_participation", "mean"), ligand=("ligand", "first"),
                    rare_cell=("rare_cell", "first"), mac_identity=("mac_identity", "first"),
                    mac_state=("mac_state", "first"))
        pooled_all = agg.loc[agg.index.isin(keep_all)]
        lig = contrast(pooled_all, "ligand", "share", "reliability", "tile_participation", "block_participation")
        lig_nr = contrast(pooled_all[~pooled_all["rare_cell"]], "ligand", "share", "reliability",
                          "tile_participation", "block_participation")
        mac = agg[agg["mac_identity"] | agg["mac_state"]]  # reliable on at least one HD slide
        mc = contrast(mac, "mac_state", "share", "reliability", "tile_participation", "block_participation")
        base = {"analysis": analysis, "model": model, "slide": "pooled HD",
                "median_share_all": float(pooled_all["share"].median()), "n_genes": int(len(pooled_all))}
        res.append({**base, "contrast": "ligand vs other", **lig})
        res.append({**base, "contrast": "ligand vs other, rare-cell genes removed", **lig_nr})
        res.append({**base, "contrast": "macrophage state vs identity", **mc})
    R = pd.DataFrame(res)

    # ---- decision ------------------------------------------------------------------------------------
    # within: the best of the read-outs that choose penalties by inner spatial cross-validation
    # (principal-component sweep, all columns, kernel ridge), against the 50-component read-out
    # with the same rule; across: the best read-out trained on the other slides. The neural
    # network is exploratory (it overfits genes with no signal: see README) and not used here.
    pooled = R[R["slide"] == "pooled HD"]
    verdicts = {}
    candidates_w = [f"pc{k}_ridge_cv" for k in sweep] + ["full_ridge", "full_krr"]
    for c in ["ligand vs other", "macrophage state vs identity"]:
        p = pooled[pooled["contrast"] == c].set_index(["analysis", "model"])
        g0 = p.loc[("within", BASELINE), "gap_relprev"] if ("within", BASELINE) in p.index else np.nan
        cand_w = [m for m in candidates_w if ("within", m) in p.index]
        cand_c = [m for m in CROSS_LABELS if ("cross", m) in p.index]
        best_w = max(cand_w, key=lambda m: p.loc[("within", m), "median_share_all"]) if cand_w else None
        best_c = max(cand_c, key=lambda m: p.loc[("cross", m), "median_share_all"]) if cand_c else None
        info = {"baseline_model": BASELINE, "baseline_gap": float(g0),
                "pipeline_gap": float(p.loc[("within", "pc50_ridge"), "gap_relprev"])
                if ("within", "pc50_ridge") in p.index else np.nan}

        def judge(key):
            r = p.loc[key]
            kept = float(r["gap_relprev"] / g0) if np.isfinite(g0) and g0 != 0 else np.nan
            return {"model": key[1], "gap": float(r["gap_relprev"]), "low": float(r["gap_relprev_low"]),
                    "high": float(r["gap_relprev_high"]), "kept_share_of_baseline_gap": kept,
                    "excludes_0": bool(r["gap_relprev_high"] < 0)}

        jw = judge(("within", best_w)) if best_w else None
        jc = judge(("cross", best_c)) if best_c else None
        info["best_within"], info["best_cross"] = jw, jc
        if not (np.isfinite(g0) and g0 < 0):
            v = "NOT TESTABLE (no negative gap with the 50-component read-out)"
        elif jw is None or not jw["excludes_0"] or jw["kept_share_of_baseline_gap"] < 1 / 3:
            v = "CLOSES"
        elif jw["kept_share_of_baseline_gap"] >= 0.5 and jc is not None and jc["excludes_0"]:
            v = "HOLDS"
        else:
            v = "PARTIAL"
        info["verdict"] = v
        verdicts[c] = info
    # ---- learning curve: one training slide against two (exploratory, not part of the rule) ---------
    LCcurve, learning = learning_curve(args.learning, W, gs, out_dir)
    if learning["rows"]:
        R = pd.concat([R, pd.DataFrame(learning["rows"])], ignore_index=True)
    R.to_csv(out_dir / "visibility_contrasts.tsv", sep="\t", index=False, float_format="%.5g", na_rep="NA")

    # ---- coarser windows -----------------------------------------------------------------------------
    S = []
    for p in args.scale:
        t = pd.read_csv(p, sep="\t")
        if t.empty:
            continue
        t["slide"] = name_of(p)
        S.append(t)
    S = pd.concat(S, ignore_index=True) if S else pd.DataFrame()
    scale_rows = []
    if not S.empty:
        S = S[S["reliability"] >= V.WELL_MEASURED].copy()
        S["ligand"] = S["gene_name"].isin(gs["ligand"])
        for m in ["r2_pc50_ridge", "r2_full_ridge"]:
            S[m.replace("r2_", "share_")] = S[m] / S["reliability"]
        for (slide, k), d in S[S["slide"].isin(hd)].groupby(["slide", "pool_tiles"]):
            for m in ["share_pc50_ridge", "share_full_ridge"]:
                scale_rows.append({"slide": slide, "pool_tiles": k, "window_um": float(d["window_um"].iloc[0]),
                                   "n_units": int(d["n_units"].iloc[0]), "read_out": m.replace("share_", ""),
                                   "median_ligand": float(d.loc[d["ligand"], m].median()),
                                   "median_other": float(d.loc[~d["ligand"], m].median()),
                                   "n_ligand": int(d["ligand"].sum()), "n_other": int((~d["ligand"]).sum())})
    SC = pd.DataFrame(scale_rows)
    SC.to_csv(out_dir / "visibility_by_window.tsv", sep="\t", index=False, float_format="%.5g", na_rep="NA")

    # ---- principal-component sweep (pooled HD, gene means) -----------------------------------------
    sw = []
    Lw = L[(L["analysis"] == "within") & L["slide"].isin(hd)]
    for k in sweep:
        d = Lw[Lw["model"] == f"pc{k}_ridge_cv"].groupby("gene_id").agg(
            share=("share", "mean"), ligand=("ligand", "first"), mi=("mac_identity", "first"),
            ms=("mac_state", "first"))
        sw.append({"k": k, "ligand": d.loc[d["ligand"], "share"].median(), "other": d.loc[~d["ligand"], "share"].median(),
                   "identity": d.loc[d["mi"], "share"].median(), "state": d.loc[d["ms"], "share"].median()})
    SW = pd.DataFrame(sw)

    # ---- the figure ----------------------------------------------------------------------------------
    figure(R, SW, SC, within_models, verdicts, hd, infos, out_dir, args, LCcurve, learning)
    write_verdict(R, verdicts, within_models, hd, infos, out_dir, learning)
    V.log(f"summary written to {out_dir}")


def learning_curve(paths, W, gs, out_dir):
    """Share of the reachable on each held-out HD slide with one training slide (mean over the
    two) and with two; the gain of the hidden genes against the others, raw and adjusted."""
    out = {"rows": [], "statements": {}}
    if not paths:
        return pd.DataFrame(), out
    parts = []
    for p in paths:
        t = pd.read_csv(p, sep="\t")
        s = name_of(p)
        t["slide"] = s
        if s in W:
            t = t.merge(W[s][["gene_id", "tile_participation", "block_participation"]], on="gene_id", how="left")
        else:
            t["tile_participation"] = t["block_participation"] = np.nan
        parts.append(t)
    LC = pd.concat(parts, ignore_index=True)
    LC = LC[LC["reliability"] >= V.WELL_MEASURED].copy()
    # squared correlation, not R^2: see learning_curve.py (R^2 of a gene without signal rises
    # towards 0 with more training tiles only because the model overfits less)
    LC["share_r2_1"] = LC["r2_train1_mean"] / LC["reliability"]
    LC["share_r2_2"] = LC["r2_train_all"] / LC["reliability"]
    LC["share_1"] = LC["rho2_train1_mean"] / LC["reliability"]
    LC["share_2"] = LC["rho2_train_all"] / LC["reliability"]
    LC["gain"] = LC["share_2"] - LC["share_1"]
    LC["gap_closed"] = LC["gain"] / np.maximum(1 - LC["share_1"], 0.05)
    LC["ligand"] = LC["gene_name"].isin(gs["ligand"])
    LC["mac_identity"] = LC["gene_name"].isin(gs["macrophage_identity"])
    LC["mac_state"] = LC["gene_name"].isin(gs["macrophage_state"])
    LC.to_csv(out_dir / "visibility_learning_genes.tsv.gz", sep="\t", index=False, float_format="%.5g", na_rep="NA")
    g = LC.groupby("gene_id")
    nsl = g["slide"].nunique()
    agg = g.agg(gene_name=("gene_name", "first"), share_1=("share_1", "mean"), share_2=("share_2", "mean"),
                gain=("gain", "mean"), gap_closed=("gap_closed", "mean"), reliability=("reliability", "min"),
                tile_participation=("tile_participation", "mean"), block_participation=("block_participation", "mean"),
                ligand=("ligand", "first"), mac_identity=("mac_identity", "first"), mac_state=("mac_state", "first"))
    pooled_all = agg[agg.index.isin(nsl[nsl == nsl.max()].index)]
    mac = agg[agg["mac_identity"] | agg["mac_state"]]
    for metric in ("gain", "gap_closed"):
        base = {"analysis": "learning", "model": f"full_ridge_{metric}", "slide": "pooled HD",
                "median_share_all": float(pooled_all["share_2"].median()), "n_genes": int(len(pooled_all))}
        for c, d, flag in [("ligand vs other", pooled_all, "ligand"), ("macrophage state vs identity", mac, "mac_state")]:
            r = contrast(d, flag, metric, "reliability", "tile_participation", "block_participation")
            out["rows"].append({**base, "contrast": c, **r})
            if metric == "gain":
                if r["gap_relprev_low"] > 0:
                    txt = "the hidden genes gain MORE from a second training slide than the others: part of their gap may be a lack of examples"
                elif r["gap_relprev_high"] < 0:
                    txt = "the hidden genes gain LESS from a second training slide than the others"
                else:
                    txt = "no sign that a second training slide helps the hidden genes more than the others"
                out["statements"][c] = (f"{txt} (extra gain {r['gap_relprev']:+.2f}, 95% CI {r['gap_relprev_low']:+.2f} "
                                        f"to {r['gap_relprev_high']:+.2f}, adjusted for reliability and prevalence)")
    curve = []
    for key, mask in [("other", ~pooled_all["ligand"]), ("ligand", pooled_all["ligand"])]:
        curve.append({"group": key, "share_1": pooled_all.loc[mask, "share_1"].median(),
                      "share_2": pooled_all.loc[mask, "share_2"].median()})
    for key, col in [("identity", "mac_identity"), ("state", "mac_state")]:
        d = mac[mac[col]]
        curve.append({"group": key, "share_1": d["share_1"].median(), "share_2": d["share_2"].median()})
    return pd.DataFrame(curve), out


def figure(R, SW, SC, within_models, verdicts, hd, infos, out_dir, args, LCcurve=None, learning=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})
    cap = caption_text(R, SW, SC, within_models, verdicts, hd, infos, args, learning)
    has_lc = LCcurve is not None and not LCcurve.empty
    n_lines = cap.count("\n") + 1
    W, left, gap, right = 7.2, 0.62, 0.75, 0.12
    pw, ph = (W - left - gap - right) / 2, 2.1
    synthetic = any(i.get("synthetic") for i in infos.values())
    top1, below1, top2, below2 = 0.32 + (0.3 if synthetic else 0.0), 1.05, 0.32, 0.8
    cap_h = 0.2 + 0.112 * n_lines
    top3, below3 = (0.32, 1.05) if has_lc else (0.0, 0.0)
    H = top1 + ph + below1 + top2 + ph + below2 + (top3 + ph + below3 if has_lc else 0) + cap_h
    fig = plt.figure(figsize=(W, H))

    def axes(col, row):
        y = [H - (top1 + ph), H - (top1 + ph + below1 + top2 + ph),
             H - (top1 + ph + below1 + top2 + ph + below2 + top3 + ph)][row]
        return fig.add_axes([(left + col * (pw + gap)) / W, y / H, pw / W, ph / H])

    axa, axd, axb, axc = axes(0, 0), axes(1, 0), axes(0, 1), axes(1, 1)

    # a: share against the number of principal components
    if not SW.empty:
        for key, lab, ls in [("other", "other genes", "-"), ("ligand", "ligands", "-"),
                             ("identity", "macrophage identity", "--"), ("state", "macrophage state", "--")]:
            axa.plot(SW["k"], SW[key], ls, marker="o", ms=3, color=COL[key], label=lab, lw=1.4)
        axa.set_xscale("log")
        axa.set_xticks(SW["k"].tolist())
        axa.set_xticklabels([str(k) for k in SW["k"]])
        axa.minorticks_off()
    axa.set_xlabel("principal components of UNI2-h used (ridge)")
    axa.set_ylabel("median share of the reachable")
    axa.set_title("More components: does the gap close?", loc="left")
    axa.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)

    # d: coarser windows
    if not SC.empty:
        for ro, ls in [("pc50_ridge", "-"), ("full_ridge", ":")]:
            d = SC[SC["read_out"] == ro].groupby("window_um")[["median_ligand", "median_other"]].mean()
            what = "50 PCs" if ro == "pc50_ridge" else "all columns"
            axd.plot(d.index, d["median_other"], ls, marker="o", ms=3, color=COL["other"], label=f"other genes, {what}")
            axd.plot(d.index, d["median_ligand"], ls, marker="o", ms=3, color=COL["ligand"], label=f"ligands, {what}")
        axd.set_xticks(sorted(SC["window_um"].unique()))
        axd.set_xticklabels([f"{w:g}" for w in sorted(SC["window_um"].unique())])
        axd.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    axd.set_xlabel("window (µm): k x k tiles pooled")
    axd.set_ylabel("median share of the reachable")
    axd.set_title("Bigger windows: do ligands catch up?", loc="left")

    # b and c: the two gaps by read-out
    order = [("within", m) for m in within_models] + [("cross", m) for m in CROSS_LABELS]
    for ax, c, title in [(axb, "ligand vs other", "Ligands minus other genes"),
                         (axc, "macrophage state vs identity", "Macrophage state minus identity")]:
        d = R[R["contrast"] == c]
        xs, labels, groups = [], [], []
        i = 0
        for an, m in order:
            dm = d[(d["analysis"] == an) & (d["model"] == m)]
            if dm.empty:
                continue
            xs.append(i)
            labels.append(SHORT[m])
            groups.append(an)
            for j, sl in enumerate(hd):
                r = dm[dm["slide"] == sl]
                if len(r):
                    ax.plot(i - 0.2 + 0.1 * j, r["gap_relprev"].iloc[0], "o", ms=2.5, color="#8C8C8C", zorder=2)
            r = dm[dm["slide"] == "pooled HD"]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(i + 0.18, r["gap_relprev"], yerr=[[r["gap_relprev"] - r["gap_relprev_low"]],
                                                               [r["gap_relprev_high"] - r["gap_relprev"]]],
                            fmt="o", ms=4, color="black", capsize=2, lw=1, zorder=3)
            i += 1
        ax.axhline(0, color="#8C8C8C", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_xlim(-0.6, max(xs) + 0.6 if xs else 1)
        nw = groups.count("within")
        if nw and len(xs) > nw:
            ax.axvline(nw - 0.5, color="#BBBBBB", lw=0.8, ls=":")
        for grp, lab in [("within", "within each slide"), ("cross", "trained on the other slides")]:
            pos = [x for x, g_ in zip(xs, groups) if g_ == grp]
            if pos:
                ax.text(np.mean(pos), -0.27, lab, transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=6.5, color="#555555")
        ax.set_ylabel("gap in share (adjusted)")
        ax.set_title(f"{title}  [{verdicts.get(c, {}).get('verdict', '')}]", loc="left")
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, -0.05), max(hi, 0.05))
    panels = [(axa, "a"), (axd, "d"), (axb, "b"), (axc, "c")]
    if has_lc:
        axe, axf = axes(0, 2), axes(1, 2)
        for _, r in LCcurve.iterrows():
            ls = "-" if r["group"] in ("other", "ligand") else "--"
            lab = {"other": "other genes", "ligand": "ligands", "identity": "macrophage identity",
                   "state": "macrophage state"}[r["group"]]
            axe.plot([1, 2], [r["share_1"], r["share_2"]], ls, marker="o", ms=3, color=COL[r["group"]], label=lab, lw=1.4)
        axe.set_xticks([1, 2])
        axe.set_xticklabels(["1 slide", "2 slides"])
        axe.set_xlim(0.7, 2.3)
        axe.set_xlabel("training slides (the held-out slide is predicted)")
        axe.set_ylabel("median share (squared correlation)")
        axe.set_title("More slides: do hidden genes catch up?", loc="left")
        axe.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
        lr = R[R["analysis"] == "learning"]
        xs, labs = [], []
        for i, (c, m, lab) in enumerate([("ligand vs other", "full_ridge_gain", "ligands\ngain"),
                                         ("ligand vs other", "full_ridge_gap_closed", "ligands\ngap closed"),
                                         ("macrophage state vs identity", "full_ridge_gain", "mac. state\ngain"),
                                         ("macrophage state vs identity", "full_ridge_gap_closed",
                                          "mac. state\ngap closed")]):
            r = lr[(lr["contrast"] == c) & (lr["model"] == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            axf.errorbar(i, r["gap_relprev"], yerr=[[r["gap_relprev"] - r["gap_relprev_low"]],
                                                    [r["gap_relprev_high"] - r["gap_relprev"]]],
                         fmt="o", ms=4, color="black", capsize=2, lw=1)
            xs.append(i)
            labs.append(lab)
        axf.axhline(0, color="#8C8C8C", lw=0.8)
        axf.set_xticks(xs)
        axf.set_xticklabels(labs, fontsize=6.5)
        axf.set_xlim(-0.6, 3.6)
        axf.set_ylabel("extra gain vs the others (adjusted)")
        axf.set_title("Second slide: extra gain of the hidden genes", loc="left")
        panels += [(axe, "e"), (axf, "f")]
    for ax, letter in panels:
        ax.text(-0.2, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=9)

    # the explanation under the figure
    fig.text(0.15 / W, (cap_h - 0.1) / H, cap, va="top", ha="left", fontsize=6.6)
    if synthetic:
        fig.text(0.5, 1 - 0.06 / H, "SYNTHETIC TEST DATA - not results", ha="center", va="top", fontsize=9,
                 color="#B00000", fontweight="bold")
    fig.savefig(out_dir / "visibility_summary.png")
    plt.close(fig)


def fmt_gap(r):
    return f"{r['gap_relprev']:+.2f} (95% CI {r['gap_relprev_low']:+.2f} to {r['gap_relprev_high']:+.2f})"


def caption_text(R, SW, SC, within_models, verdicts, hd, infos, args, learning=None) -> str:
    pooled = R[R["slide"] == "pooled HD"]
    def g(an, m, c):
        r = pooled[(pooled["analysis"] == an) & (pooled["model"] == m) & (pooled["contrast"] == c)]
        return r.iloc[0] if len(r) else None
    lines = []
    if any(i.get("synthetic") for i in infos.values()):
        lines.append("SYNTHETIC TEST DATA (tests/make_synthetic.py): these are not results, only a test of the code.")
    lines.append("What this shows. Share of the reachable = R² of a gene predicted from the H&E image (UNI2-h) / the "
                 "gene's split-half reliability; 1 = the image predicts all of the gene's reproducible variation. "
                 "Genes with reliability ≥ 0.5 only.")
    lines.append("a, Median share against the number of UNI2-h principal components given to the ridge read-out "
                 "(Visium HD slides pooled: gene means). If ligands or macrophage state genes were hidden in later "
                 "components, their curves would rise towards the others.")
    lines.append("b, c, The gap (ligands minus other genes; macrophage activation/signalling genes minus identity "
                 "markers), adjusted for reliability and prevalence (participation over tiles and over 1 mm blocks), by "
                 "read-out. Grey: each Visium HD slide; black: the HD slides pooled, with 95 % CI. Left of the dotted "
                 "line: trained within each slide (5 spatial folds of 1 mm blocks); right: trained on the other slides.")
    lines.append("d, Median share when k x k neighbouring tiles are pooled (counts summed, image vectors averaged), "
                 "HD slides averaged; fewer units at larger windows, so less certain.")
    if learning and learning.get("statements"):
        lines.append("e, Each HD slide predicted from one other HD slide (mean of the two) and from both, ridge on all "
                     "columns, penalties by inner spatial cross-validation; share = squared correlation of prediction "
                     "and measurement / reliability (R² would reward a gene without signal for overfitting less); "
                     "medians of gene means. f, Extra gain of the "
                     "hidden genes from the second slide against the other genes (ligands vs other; macrophage state vs "
                     "identity), as gain in share and as share of the remaining gap closed, adjusted for reliability and "
                     "prevalence, 95 % CI; above 0 = they gain more. Exploratory: two points only, not part of the rule.")
        for c, txt in learning["statements"].items():
            lines.append(f"Learning curve, {c}: {txt}.")
    for c, lab in [("ligand vs other", "Ligand gap"), ("macrophage state vs identity", "Macrophage gap")]:
        v = verdicts.get(c, {})
        r0 = g("within", BASELINE, c)
        rp = g("within", "pc50_ridge", c)
        bw, bc = v.get("best_within"), v.get("best_cross")
        txt = f"{lab}: {v.get('verdict', 'n/a')}."
        if r0 is not None:
            txt += f" 50 components {fmt_gap(r0)}"
            if rp is not None:
                txt += f" (pipeline's GCV rule: {rp['gap_relprev']:+.2f}; adjusted for reliability only: {rp['gap_rel']:+.2f})."
        if bw:
            txt += (f" Best within-slide read-out ({WITHIN_LABELS.get(bw['model'], bw['model'])}): {bw['gap']:+.2f} "
                    f"[{bw['low']:+.2f}, {bw['high']:+.2f}], {100 * bw['kept_share_of_baseline_gap']:.0f} % of the "
                    "50-component gap.")
        if bc:
            txt += (f" Best cross-slide read-out ({CROSS_LABELS.get(bc['model'], bc['model'])}): {bc['gap']:+.2f} "
                    f"[{bc['low']:+.2f}, {bc['high']:+.2f}].")
        lines.append(txt)
    lines.append("Rule fixed before the run: HOLDS if the best within-slide read-out (more components, all columns or "
                 "kernel ridge; penalties by inner spatial cross-validation) keeps at least half of the 50-component gap "
                 "with a 95 % CI excluding 0, and the best read-out trained on the other slides has a gap whose CI "
                 "excludes 0; CLOSES if the best within-slide read-out keeps less than a third of it or its CI includes "
                 "0; otherwise PARTIAL. * neural net: exploratory, not used in the rule (it overfits genes without "
                 "signal).")
    diffs = [i.get("checks", {}).get("baseline_r2_max_abs_difference") for i in infos.values()]
    diffs = [d for d in diffs if d is not None]
    tiles = ", ".join(f"{s} {i.get('n_tiles')}" for s, i in infos.items())
    prov = next(iter(infos.values()), {}).get("provenance", {})
    lines.append("Source: tileparity-visibility, experiments/visibility (commit "
                 f"{prov.get('experiment_commit', '?')}, tileparity_lib {prov.get('tileparity_lib_version', '?')}) on "
                 f"tileparity {next(iter(infos.values()), {}).get('results_tileparity_version', '?')} results; tiles: "
                 f"{tiles}. Check: the 50-component baseline reproduces the pipeline's R² (largest difference "
                 f"{max(diffs) if diffs else float('nan'):.1g}). Made {time.strftime('%Y-%m-%d %H:%M')}.")
    return "\n".join(textwrap.fill(x, 148) for x in lines)


def write_verdict(R, verdicts, within_models, hd, infos, out_dir, learning=None):
    pooled = R[R["slide"] == "pooled HD"]
    lines = ["VISIBILITY EXPERIMENT: VERDICT", "=" * 30, ""]
    if any(i.get("synthetic") for i in infos.values()):
        lines[2:3] = ["SYNTHETIC TEST DATA: not results, only a test of the code.", ""]
    for c, v in verdicts.items():
        lines.append(f"{c}: {v['verdict']}")
        lines.append(f"  50-component gap, inner-CV rule (adjusted for reliability and prevalence): {v['baseline_gap']:+.3f}")
        lines.append(f"  the same with the pipeline's GCV rule: {v['pipeline_gap']:+.3f}")
        for k in ("best_within", "best_cross"):
            b = v.get(k)
            if b:
                lines.append(f"  {k.replace('_', ' ')}: {b['model']}  gap {b['gap']:+.3f} [{b['low']:+.3f}, "
                             f"{b['high']:+.3f}]  = {100 * b['kept_share_of_baseline_gap']:.0f} % of the 50-component gap")
        lines.append("")
    if learning and learning.get("statements"):
        lines.append("Learning curve (exploratory, one vs two training slides):")
        for c, txt in learning["statements"].items():
            lines.append(f"  {c}: {txt}")
        lines.append("")
    lines.append("Median share of the reachable, all reliable genes (pooled HD):")
    pv = pooled[(pooled["contrast"] == "ligand vs other") & (pooled["analysis"] != "learning")]
    for (an, m), d in pv.groupby(["analysis", "model"]):
        lines.append(f"  {an:6s} {m:22s} {d['median_share_all'].iloc[0]:.3f}")
    lines.append("")
    lines.append("Checks (the 50-PC baseline must reproduce the pipeline's 6_relevance R², max |difference| ~0):")
    for s, i in infos.items():
        lines.append(f"  {s}: {json.dumps(i.get('checks', {}), default=str)}")
    (out_dir / "visibility_verdict.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
