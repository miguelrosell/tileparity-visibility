# Gene sets of the visibility experiment

The same sets as in the first analysis of the tileparity 0.7.4 results (11 December 2026), so
that the experiment tests exactly the contrasts reported there.

| File | What | Source |
|---|---|---|
| `go_flags.tsv` | `ligand`: the gene has the GO molecular function *receptor ligand activity* (GO:0048018) or one of its descendants. `matrix_structural`: *extracellular matrix structural constituent* (GO:0005201) or a descendant. One row per gene symbol among the 2,000 most variable genes of the four slides (4,634 symbols that MyGene.info resolved). | Gene Ontology release 2026-07-26: descendants from the Ontology Lookup Service (OLS), gene annotations (`go.MF`) from MyGene.info, human, by symbol. |
| `macrophage_genes.tsv` | 14 macrophage identity markers (`identity`) and 14 activation or signalling genes of the same cells (`state`). | Chosen from known macrophage biology before looking at their visibility (identity: CD68, CD163, C1Q, LYZ, MRC1, CD14, AIF1, TYROBP, FCER1G, APOE, MS4A6A, CSF1R; state: the CXCL9:SPP1 polarity axis, IL1B, OSM, IL1RN, CCL18, CCL3, CCL4, CXCL8, IDO1, TREM2, MMP9, CHI3L1). |
| `rare_cell_genes.tsv` | Products of rare cells of the colon (enteroendocrine cells, enteric neurons, Paneth-like cells), removed in one sensitivity analysis of the ligand gap. | Known markers. |

A gene missing from `go_flags.tsv` counts as not a ligand.
