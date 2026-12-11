# Visibility experiment: is what H&E cannot see a property of the tissue or of the read-out?

This folder is an experiment *on* tileparity's results. It changes nothing in the pipeline
(`bin/`, `modules/`, `conf/` are untouched); it imports `bin/tileparity_lib` so that tiles,
genes, spatial folds, split halves and principal components are exactly the pipeline's.

## The question

In the tileparity 0.7.4 results (colorectal cancer: P1, P2, P5 on Visium HD; ZEN36 on
Visium), UNI2-h predicts most of the reproducible expression of genes that say *who a cell is*
(identity markers, matrix, compartments) and little of genes that carry *signals between
cells* (ligands, activation states), although both are measured equally reproducibly. That
read-out was narrow: ridge regression on the 50 leading principal components, trained within
each slide. Four things could produce the gap without it being a property of H&E:

1. **The read-out.** States could hide in later components or in non-linear combinations.
   Tested with ridge on 10 to 800 components and on all 1,536 columns, with kernel ridge
   (Gaussian kernel) and, as an exploratory check, a small neural network.
2. **The slide.** A within-slide model could learn slide-specific shortcuts. Tested by
   training on two Visium HD slides and predicting the third (3 rotations).
3. **Prevalence.** A gene that lives in a few tiles or regions gives a model few examples to
   learn from, whatever the image shows; the split-half ceiling corrects for counting noise,
   not for this. Tested by adjusting every contrast for the gene's participation ratio over
   tiles and over 1 mm blocks.
4. **The window.** Signals could follow composition at a larger scale (a breast cancer study
   predicted CXCL9 well across ~600 µm regions). Tested by pooling 2 x 2, 3 x 3 and 4 x 4 tiles
   (224, 336, 448 µm).

5. **Too few examples, directly.** A learning curve across slides (exploratory): each Visium HD
   slide is predicted by ridge on all columns trained on one other slide, then on both. If the
   hidden genes gain much more from the second slide than the other genes, part of their gap
   was a lack of examples; if they stay flat, it is the image. With three HD slides the curve has
   two points, so it is reported beside the rule, not in it. It is scored with the squared
   correlation between prediction and measurement (/ reliability), not R²: in the synthetic
   test, R² of genes the image cannot see rose from about −0.08 to −0.03 with a second slide
   only because the model overfit less, which looked like "learning".

## Decision rule (fixed before the run)

On the Visium HD slides pooled, with the reliability and prevalence adjustment, for each of the
two contrasts (ligands against other genes; macrophage activation/signalling genes against
macrophage identity markers):

* **HOLDS**: the best within-slide read-out (more components, all columns or kernel ridge) keeps
  at least half of the 50-component gap with a 95 % confidence interval that excludes 0, and
  the best read-out trained on the other slides also has a gap whose interval excludes 0.
* **CLOSES**: the best within-slide read-out keeps less than a third of the gap, or its
  interval includes 0.
* **PARTIAL**: anything else.

"Best" = the read-out with the highest median share over all reliable genes. The 50-component
gap used for comparison is computed with the same penalty rule as the richer read-outs (inner
spatial cross-validation); the pipeline's own numbers (GCV rule) are reported beside it.

## Read-outs and why their penalties are chosen as they are

| Read-out | What | Penalty chosen by |
|---|---|---|
| `pc50_ridge` | the pipeline's: ridge on 50 PCs; must reproduce `r2_UNI2H_RGB` of `6_relevance` | GCV (as the pipeline) |
| `pcK_ridge_cv` | ridge on K PCs, K = 10 ... 800 | inner spatial CV |
| `full_ridge` | ridge on all columns of UNI2-h | inner spatial CV |
| `full_krr` | kernel ridge, Gaussian kernel, all columns | inner spatial CV (width and penalty) |
| `full_mlp` | one hidden layer of 256 ReLU units, all genes at once (exploratory) | one held-out training fold, early stopping on it |
| `cross_*` | the same, trained on the other Visium HD slides | leave-one-slide-out among the training slides |
| learning curve | ridge on all columns, trained on 1 or 2 other HD slides | inner spatial CV over the training tiles (same rule for 1 and 2) |

Inner spatial CV: inside the 4 training folds, each fold is held out in turn and the model is
trained on the other three; the penalty with the smallest squared error wins, then the model is
refitted on the 4 folds and scored on the 5th. GCV (which leaves out one tile at a time) lets a
flexible model learn a tile from its neighbours and so makes it look better on genes without
signal; in the synthetic test (below) kernel ridge with GCV gave a median R² of −0.16 on genes
the image cannot see, against −0.04 with inner spatial CV.

Share of the reachable = R² / split-half reliability; only genes with reliability ≥ 0.5.

## Running it on the UZH server (Snakemake on SLURM)

Follows the group's "best practices" slides: everything heavy goes through SLURM, Snakemake runs
on the login node (wimbledon) inside `tmux` and only submits and waits, at most 4 jobs at a
time, memory of all running jobs together capped at 64 GB, CPU jobs on `barbara` (the GPU of
`rolandgarros` stays free), one retry after a failure. See `profiles/slurm/config.yaml`.

```bash
# once: a small interactive session on the CPU node for the set-up (slides: srun ... --pty bash).
# Run the srun line alone and wait for the new prompt before pasting the rest: text pasted
# while the session starts can lose its first characters.
srun --nodelist=barbara --cpus-per-task=2 --mem=8G --time=01:00:00 --pty bash

source $HOME/tileparity/env.sh
cd $TP/tileparity-visibility && git pull
conda create -y -n smk -c conda-forge -c bioconda snakemake snakemake-executor-plugin-slurm
conda activate smk
which snakemake            # must be inside .../envs/smk/, not /usr/bin (an old system Snakemake)
cd $TP/tileparity-visibility/experiments/visibility
RES=$TP/runs/four_samples/results_v074
snakemake --profile profiles/slurm --config results_dir=$RES -n          # dry run: total 12
snakemake --profile profiles/slurm --config results_dir=$RES --conda-create-envs-only
exit

# the run: from the login node, in tmux
tmux new -s vis
source $HOME/tileparity/env.sh && conda activate smk
cd $TP/tileparity-visibility/experiments/visibility
snakemake --profile profiles/slurm --config results_dir=$TP/runs/four_samples/results_v074
# Ctrl-b then d leaves tmux running; tmux attach -t vis comes back; squeue -u $USER shows the jobs
```

What it asks SLURM for: 4 jobs `within_slide` (4 CPUs, 16 GB, up to 2 h), 3 jobs `cross_slide`
(8 CPUs, 24 GB, up to 3 h), 3 jobs `learning_curve` (4 CPUs, 16 GB, up to 1 h), 1 job
`summarise` (1 CPU, 4 GB, 20 min). On slides of about 2,500
tiles each job should take minutes to about an hour.

## Outputs (in `results/`)

| File | What it holds |
|---|---|
| `summary/visibility_summary.png` | The figure, with its explanation printed under it: a, share against the number of components; b, ligand gap by read-out; c, macrophage gap by read-out; d, share by window size; e, share with one and two training slides; f, extra gain of the hidden genes from the second slide; verdicts, rule and provenance. |
| `summary/visibility_verdict.txt` | The verdict of each contrast in plain text, the numbers behind it and the checks. |
| `summary/visibility_contrasts.tsv` | Every contrast (ligands; ligands without rare-cell genes; macrophage state vs identity) for every read-out, slide and the pooled HD slides: n, medians, ratio of medians, Mann–Whitney p, gap adjusted for reliability (`gap_rel*`) and for reliability and prevalence (`gap_relprev*`) with 95 % CI and p. |
| `summary/visibility_genes.tsv.gz` | Per gene, slide and read-out: R², reliability, share, prevalence, gene-set flags. |
| `summary/visibility_by_window.tsv` | Median share of ligands and other genes per slide and window. |
| `summary/visibility_learning_genes.tsv.gz` | Per gene and held-out slide: share with one training slide (mean of the two) and with two, gain, share of the remaining gap closed, prevalence, flags. The learning rows of `visibility_contrasts.tsv` (`analysis` = learning) hold the adjusted extra gain of the hidden genes (above 0 = they gain more). |
| `within/<slide>.genes.tsv.gz` | Per gene: reliability (pipeline and recomputed), R² of every read-out, prevalence. |
| `within/<slide>.info.json` | What ran, timings, versions, and the checks (the 50-PC baseline against the pipeline; share of penalties at the edge of their grids). |
| `within/<slide>.scale.tsv.gz` | Per gene and window: reliability and R² of the 50-PC and all-column ridge. |
| `cross/<slide>.genes.tsv.gz`, `.info.json` | The same for the slide predicted from the other HD slides. |
| `learning/<slide>.genes.tsv.gz`, `.info.json` | R² of the held-out slide from each single other slide and from both. |
| `logs/` | One log per job. |

## Step 2 of the experiment: more genes, noise-free sparsity, composition (`extended_all`)

The first run showed that a gene's sparsity (tile participation) explains about half of the
differences in visibility between genes, and that what is left, beyond sparsity, is immune
signalling. `scripts/extended.py` checks this and asks why:

* **More genes**: the 5,000 most variable genes per slide (`extended_n_hvg` in config.yaml),
  so that genes that vary little on a slide, such as interferon-response genes on P1 and P5,
  are measured too. The pipeline's 2,000 genes are among them, and the 50-component baseline
  must reproduce the pipeline's R² on them (checked in `extended/<slide>.info.json`).
* **Sparsity without counting noise**: participation recomputed from the split halves A and
  B, whose product estimates the squared expression without the noise
  (`tile_participation_signal`, `block_participation_signal`).
* **Composition test**: each gene predicted from local cell composition alone (mean z-score of
  canonical markers of ~15 cell types, `gene_sets/composition_markers.tsv`), with the same
  spatial folds: `r2_comp_ridge`, `r2_comp_krr`. Marker genes are left out (NaN). If H&E
  visibility follows what composition explains, H&E sees composition, and genes that vary
  independently of composition (immune signalling states?) stay invisible.
* **Raw score**: `pearson_full_krr`, the plain correlation of prediction and measurement that
  other studies report, beside the noise-calibrated share.

```bash
snakemake extended_all --profile profiles/slurm --config results_dir=$TP/runs/four_samples/results_v074
```

4 jobs `extended` (4 CPUs, 24 GB, up to 3 h each). Output: `results/extended/<slide>.genes.tsv.gz`
and `.info.json`. The pathway screen (Reactome) is run on these tables afterwards, off the server.

## Tests

`tests/run_tests.sh` makes synthetic slides (tests/make_synthetic.py) whose truth is known —
genes the image cannot see, genes it sees linearly, genes it sees only non-linearly — with the
pipeline's own relevance tables, and runs the whole workflow on them locally. It checks that the
50-PC baseline reproduces the pipeline exactly, that the verdict is HOLDS when the macrophage
state genes are hidden, and CLOSES for the macrophage contrast when they are visible only to a
non-linear read-out.

## Gene sets

`gene_sets/README.md`: GO ligands and matrix constituents, macrophage identity and state genes,
rare-cell genes; the same sets as in the first analysis.
