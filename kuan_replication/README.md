# Kuan et al. (2017) recreation

Code and outputs of our attempt to recreate Kuan PF et al., "Gene expression associated with PTSD in World Trade Center responders: An RNA sequencing study", *Translational Psychiatry* 2017;7:1297. This is the v4 notebook from the local project folder.

| Path | What it is |
|---|---|
| `v4-ptsd-biomarkers.ipynb` | The recreation, with outputs: a single 195/87 split (Phase 1), 100 random splits (Phase 2), WTC 2021 transfer (Phase 3), permutation and learning curve (Phase 4), pathways (Phase 5) |
| `scripts/kuan_30gene_transfer.py`, `scripts/kuan_5gene_transfer.py` | Apply Kuan's published 30-gene and 5 highlighted-gene models to the other cohorts |
| `results_v4/` | Cached results (CSV/PKL) used by the notebook and by `analysis/sriya_final.ipynb` |
| `figures_v4/` | Figures from the notebook |
| `kuan2017_30gene_list.csv` | Kuan's 30 non-zero genes and coefficients from the gene-body model (their Supplementary Table 4). `01-Mar` in the supplement is Excel's mangling of MARC1. |
| `data/genesets/` | Reactome 2022 and MSigDB Hallmark 2020 `.gmt` files for Phase 5 |

**Not copied:** the raw count matrices and GEO metadata, which are already in `Data/` and `Data/geo_metadata_cache/`, and Kuan's full supplementary table.

**To rerun:** the notebook and scripts expect a `data/` folder next to them that holds the raw counts, `*_meta.csv` and `kuan2017_supp/kuan2017_SuppTable4.csv`. Paths were made relative when copying. Cached results load from `results_v4/` unless `RERUN_CACHED = True`.

Item 4 of `analysis/sriya_final.ipynb` adds a new run on top of this recreation. It selects genes with DESeq2 on all 282 samples before splitting, and is paired seed-by-seed with Phase 2.
