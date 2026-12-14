"""Builds analysis/sriya_final.ipynb from the cell sources below.

Run from the repo root:  python analysis/build_sriya_final.py
Then execute the notebook (Jupyter, or nbclient) from the analysis/ folder.
"""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# PTSD blood-transcriptome biomarkers: Kuan 2017 gene overlap, cross-cohort effect sizes, cohort differences and gene-selection leakage
*Final analyses for the paper (Sriya)*

Four analyses for the write-up. They load the **processed matrices in `Data/`** (`X_*`, `y_*`, `meta_*`) and the saved models in `models/`, and do **not** rerun preprocessing or retune models.
The one exception is Item 4's new run, which needs DESeq2 on the **raw 2017 counts** (`Data/GSE97356_RawCounts.csv`), as the Kuan recreation does.

| Item | Question | Outputs |
|---|---|---|
| 1 | Do Kuan et al. (2017)'s 30 genes overlap our selected genes? | `analysis/tables/item1_kuan_overlap.csv` |
| 2 | Do the 6 consensus genes point the same way in all 4 cohorts? | `analysis/tables/item2_consensus_cohens_d.csv`, `figures/final/item2_consensus_cohens_d.png` |
| 3 | How do the cohorts differ? | `analysis/tables/item3_cohort_table.csv` |
| 4 | Numbers from the Kuan recreation, plus a new run that selects genes **before** splitting | `analysis/tables/item4_*.csv`, `figures/final/item4_selection_before_split.png` |

Every number the paper quotes is written to **`analysis/paper_numbers.csv`** (last cell).
The Kuan recreation (code and outputs) is in `kuan_replication/`.
""")

code(r"""
import os, re, json, time, warnings, __main__
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import joblib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import display
from sklearn.feature_selection import f_classif, mutual_info_classif

warnings.filterwarnings("ignore")

BASE = Path.cwd().parent if Path.cwd().name == "analysis" else Path.cwd()
DATA, MODELS, KUAN = BASE / "Data", BASE / "models", BASE / "kuan_replication"
TAB, FIG = BASE / "analysis" / "tables", BASE / "figures" / "final"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 2000
RERUN_ITEM4 = False          # True -> recompute Item 4's new run instead of loading its cached CSV
CONSENSUS = ["C1orf122", "LOC100128176", "NT5M", "SLC35F1", "L2HGDH", "PCBP2"]
COHORTS = {"train": "WTC 2017 (GSE97356, training)", "validation": "WTC 2021 (GSE164877, validation)",
           "marine": "Marine (GSE64813)", "canada": "Canada (GSE109409)"}
UP, DOWN = "#ec4647", "#257de0"   # higher / lower in current PTSD (validated diverging pair)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- every number the paper quotes goes through rec() -----------------------
NUMBERS = []
def rec(key, item, quantity, value, ci_low=None, ci_high=None, n=None, source=""):
    NUMBERS.append(dict(key=key, item=item, quantity=quantity, value=value,
                        ci_low=ci_low, ci_high=ci_high, n=n, source=source))
    return value

def save_fig(name):
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.show()
""")

code(r"""
# Processed matrices (z-scored log-CPM, already aligned to the training gene set)
X, Y, META = {}, {}, {}
for k in COHORTS:
    X[k] = pd.read_csv(DATA / f"X_{k}.csv", index_col=0)
    Y[k] = pd.read_csv(DATA / f"y_{k}.csv", index_col=0)["label"].astype(int)
    META[k] = pd.read_csv(DATA / f"meta_{k}.csv", index_col=0)
    assert X[k].index.equals(Y[k].index)
    assert (Y[k].index.str.split(":").str[-1] == META[k].index).all()
    assert X[k].columns.equals(X["train"].columns)
UNIVERSE = pd.Index(X["train"].columns)
N_UNIVERSE = len(UNIVERSE)
display(pd.DataFrame({COHORTS[k]: {"samples": len(Y[k]), "current": int(Y[k].sum()),
                                   "never": int((Y[k] == 0).sum())} for k in COHORTS}).T)
print(f"Gene universe (X_train columns): {N_UNIVERSE:,}")
rec("universe_genes", 1, "Genes after our expression filter (X_train columns)", N_UNIVERSE, source="Data/X_train.csv")
""")

# ------------------------------------------------------------------ Item 1
md(r"""
## Item 1 · Do Kuan's 30 genes overlap our selected genes?

**Kuan's list:** the 30 genes with non-zero weight in the gene-body model, from Supplementary Table 4 of Kuan et al. (2017), saved in `kuan_replication/kuan2017_30gene_list.csv`. The table's `01-Mar` is Excel's mangling of **MARC1**.

**Our lists (all limited to the X_train universe):**
* **Statistic top-50:** the 50 top-ranked genes by each selection statistic (ANOVA F, Welch t, information gain), computed on all 279 training samples.
* **Model top-50:** for each saved model (XGBoost, linear SVM, elastic net, random forest, L2 logistic regression) under each selection method, the 50 genes with the largest |weight| or importance. This is the same rule as the `TOP_N = 50` overlap cell in the three notebooks. Models that keep fewer than 50 non-zero genes give shorter lists.
* **Consensus genes:** the 6 genes shared across the elastic net, SVM, XGBoost and L2 LR top-50s.
* **Recreation genes:** the genes the elastic net kept in at least 50% of the recreation's 100 random 7:3 splits (`phase2_gene_frequency.csv`). No single split gives a usable list: the one-split model kept 1,027 genes.

**Test:** a one-sided hypergeometric test for each list, P(overlap ≥ observed), with N = X_train genes and K = the Kuan genes that pass our filter. BH correction across lists.
Comparing 30 genes with a list of about 6 is close to trivial: the expected overlap is about 0.01, so one shared gene is already "significant".
""")

code(r"""
kuan_tab = pd.read_csv(KUAN / "kuan2017_30gene_list.csv")
KUAN30 = kuan_tab["gene"].str.strip().tolist()
assert len(KUAN30) == 30
kuan_in = [g for g in KUAN30 if g in UNIVERSE]
kuan_out = [g for g in KUAN30 if g not in UNIVERSE]
print(f"Kuan genes that pass our filter: {len(kuan_in)}/30")
print("Not in our universe:", kuan_out)

# Were the missing ones dropped by the filter, or are they absent/renamed in the raw counts?
raw17 = pd.read_csv(DATA / "GSE97356_RawCounts.csv", index_col=0, usecols=[0, 1]).index
ALIASES = {"MARC1": ["MTARC1", "MARCH1"], "TMEM206": ["PACC1"], "SLC25A53": [], "SMA5": [], "SCAND2P": [], "LOC645166": []}
miss_info = pd.DataFrame([{"gene": g, "in raw 2017 counts": g in raw17,
                           "alias in universe": ", ".join(a for a in ALIASES.get(g, []) if a in UNIVERSE) or "-"}
                          for g in kuan_out])
display(miss_info)
rec("kuan_in_universe", 1, "Kuan 30 genes that pass our expression filter", len(kuan_in), n=30,
    source="kuan_replication/kuan2017_30gene_list.csv vs Data/X_train.csv")
""")

code(r"""
# ---- statistic top-50 on all 279 training samples ---------------------------
def welch_t_scores(X, y):
    r = stats.ttest_ind(X[y == 1], X[y == 0], axis=0, equal_var=False)
    p = np.where(np.isfinite(r.pvalue), r.pvalue, 1.0)
    return -p, p

def information_gain_scores(X, y):
    return mutual_info_classif(X, y, discrete_features=False, random_state=SEED)

# the saved pipelines pickled these two functions from the notebooks' __main__
__main__.welch_t_scores, __main__.information_gain_scores = welch_t_scores, information_gain_scores

Xtr, ytr = X["train"].to_numpy(np.float32), Y["train"].to_numpy()
stat_scores = {"ANOVA": f_classif(Xtr, ytr)[0], "Welch": welch_t_scores(Xtr, ytr)[0],
               "Info gain": information_gain_scores(Xtr, ytr)}
LISTS = {}
for m, s in stat_scores.items():
    LISTS[f"{m}: statistic top-50"] = list(pd.Series(s, index=UNIVERSE).fillna(-np.inf).nlargest(50).index)

# ---- model top-50 from the saved models ---------------------------------------
METHOD_NAME = {"f_classif": "ANOVA", "welch_t_scores": "Welch", "information_gain_scores": "Info gain"}
MODEL_NAME = {"xgboost": "XGBoost", "linear_svm": "Linear SVM", "elastic_net": "Elastic Net",
              "random_forest": "Random Forest", "l2_logistic_regression": "L2 Logistic Regression"}
STEP = {"XGBoost": "xgb", "Linear SVM": "svm", "Elastic Net": "enet", "Random Forest": "rf", "L2 Logistic Regression": "lr"}
model_rows = []
for path in sorted(MODELS.glob("*.joblib")):
    model = MODEL_NAME[re.sub(r"_[0-9a-f]{32}$", "", path.stem)]
    pipe = joblib.load(path)["model"]
    sel = pipe.named_steps["select"]
    method = METHOD_NAME[sel.score_func.__name__]
    est = pipe.named_steps[STEP[model]]
    imp = est.coef_.ravel() if hasattr(est, "coef_") else est.feature_importances_
    genes = UNIVERSE[sel.get_support()]
    assert len(genes) == len(imp)
    s = pd.Series(np.abs(imp), index=genes)
    top = list(s[s > 1e-8].sort_values(ascending=False).head(50).index)
    LISTS[f"{method}: {model} top-50"] = top
    model_rows.append({"method": method, "model": model, "k selected": int(sel.k), "top genes": len(top)})
display(pd.DataFrame(model_rows).pivot(index="model", columns="method", values="top genes"))

# ---- consensus and recreation lists -------------------------------------------
LISTS["Consensus genes (6)"] = CONSENSUS
freq = pd.read_csv(KUAN / "results_v4" / "phase2_gene_frequency.csv", index_col=0)
LISTS["Recreation: elastic net kept in >=50% of 100 splits"] = list(freq.index[freq["enet_freq"] >= 0.5])
print("Consensus genes in universe:", [g for g in CONSENSUS if g in UNIVERSE])
""")

code(r"""
K = len(kuan_in)
rows = [{"comparison": "Our expression filter (X_train universe)", "list size": N_UNIVERSE,
         "Kuan genes overlapping": K, "expected overlap": np.nan, "fold enrichment": np.nan,
         "hypergeom p": np.nan, "BH q": np.nan,
         "shared genes": "not kept: " + ", ".join(kuan_out)}]
for name, genes in LISTS.items():
    g = [x for x in dict.fromkeys(genes) if x in UNIVERSE]
    shared = sorted(set(g) & set(kuan_in))
    exp = K * len(g) / N_UNIVERSE
    rows.append({"comparison": name, "list size": len(g), "Kuan genes overlapping": len(shared),
                 "expected overlap": exp, "fold enrichment": len(shared) / exp if exp else np.nan,
                 "hypergeom p": stats.hypergeom.sf(len(shared) - 1, N_UNIVERSE, K, len(g)),
                 "shared genes": ", ".join(shared) or "-"})
item1 = pd.DataFrame(rows)
tested = item1["hypergeom p"].notna()
item1.loc[tested, "BH q"] = stats.false_discovery_control(item1.loc[tested, "hypergeom p"], method="bh")
item1.to_csv(TAB / "item1_kuan_overlap.csv", index=False)
with pd.option_context("display.max_colwidth", 80, "display.width", 250):
    display(item1.round({"expected overlap": 3, "fold enrichment": 1, "hypergeom p": 4, "BH q": 4}))

any_shared = item1.loc[tested & (item1["Kuan genes overlapping"] > 0)]
rec("item1_lists_tested", 1, "Gene lists compared with Kuan's 30", int(tested.sum()), source="analysis/tables/item1_kuan_overlap.csv")
rec("item1_lists_with_overlap", 1, "Lists sharing >=1 gene with Kuan's 30", len(any_shared), source="analysis/tables/item1_kuan_overlap.csv")
rec("item1_min_bh_q", 1, "Smallest BH q across lists", float(item1.loc[tested, "BH q"].min()), source="analysis/tables/item1_kuan_overlap.csv")
union = sorted(set().union(*[set(s.split(", ")) for s in any_shared["shared genes"]])) if len(any_shared) else []
rec("item1_union_shared", 1, "Kuan genes found in any of our lists", ", ".join(union) or "none", n=len(union),
    source="analysis/tables/item1_kuan_overlap.csv")
for _, r in item1.loc[tested].iterrows():
    rec(f"item1_overlap::{r['comparison']}", 1, f"Kuan overlap with {r['comparison']} (BH q in ci_high)",
        int(r["Kuan genes overlapping"]), ci_low=r["hypergeom p"], ci_high=r["BH q"], n=int(r["list size"]),
        source="analysis/tables/item1_kuan_overlap.csv")
""")

# ------------------------------------------------------------------ Item 2
md(r"""
## Item 2 · Consensus genes: Cohen's d (current vs never) in all 4 cohorts

d = (mean current − mean never) / pooled SD, computed on the processed matrices. d does not change with the per-cohort z-scoring.
95% CIs come from a stratified percentile bootstrap (2,000 resamples). Positive d (red) means higher in current PTSD.

Label definitions differ by cohort (see Item 3), so "current vs never" means a different comparison in each.

Notebook section 5.5 found the training effects **reversed** in WTC 2021 (Spearman ρ = −0.23 across all genes; only 26 of the top-100 training genes had the same sign). Here we check whether the 6 consensus genes flip too.
""")

code(r"""
def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan

rng = np.random.default_rng(SEED)
rows = []
for k, label in COHORTS.items():
    y = Y[k].to_numpy()
    for g in CONSENSUS:
        if g not in X[k].columns:
            rows.append({"gene": g, "cohort": label, "d": np.nan}); continue
        v = X[k][g].to_numpy(float)
        a, b = v[y == 1], v[y == 0]
        boots = [cohens_d(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(N_BOOT)]
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        rows.append({"gene": g, "cohort": label, "n current": len(a), "n never": len(b),
                     "d": cohens_d(a, b), "ci_low": lo, "ci_high": hi})
item2 = pd.DataFrame(rows)
item2["CI excludes 0"] = (item2["ci_low"] > 0) | (item2["ci_high"] < 0)
item2.to_csv(TAB / "item2_consensus_cohens_d.csv", index=False)
display(item2.pivot(index="gene", columns="cohort", values="d").reindex(CONSENSUS)[list(COHORTS.values())].round(2))

for _, r in item2.iterrows():
    ck = [k for k, v in COHORTS.items() if v == r["cohort"]][0]
    rec(f"d::{r['gene']}::{ck}", 2, f"Cohen's d current vs never, {r['gene']}, {r['cohort']}",
        round(r["d"], 3), round(r["ci_low"], 3), round(r["ci_high"], 3),
        n=int(r["n current"] + r["n never"]), source="analysis/tables/item2_consensus_cohens_d.csv")
""")

code(r"""
# Figure: gene x cohort dot plot. Colour = sign, size = |d|, filled = 95% CI excludes 0.
cols = list(COHORTS.values())
TICK = {"train": "WTC 2017\nGSE97356\ntraining", "validation": "WTC 2021\nGSE164877\nvalidation",
        "marine": "Marine\nGSE64813\ntest", "canada": "Canada\nGSE109409\ntest"}
fig, ax = plt.subplots(figsize=(8.2, 4.4))
for _, r in item2.iterrows():
    if np.isnan(r["d"]): continue
    xi, yi = cols.index(r["cohort"]), CONSENSUS[::-1].index(r["gene"])
    c = UP if r["d"] > 0 else DOWN
    ax.scatter(xi, yi, s=60 + 1400 * min(abs(r["d"]), 1.0) ** 1.2,
               facecolor=c if r["CI excludes 0"] else "white", edgecolor=c, linewidth=2, zorder=3)
    ax.text(xi + 0.24, yi, f"{r['d']:+.2f}", va="center", ha="left", fontsize=8.5, color="#191919")
ax.set_xticks(range(len(cols)), [TICK[k] for k in COHORTS], fontsize=8.5)
ax.set_yticks(range(len(CONSENSUS)), CONSENSUS[::-1])
ax.set_xlim(-0.5, len(cols) - 0.2); ax.set_ylim(-0.6, len(CONSENSUS) - 0.4)
ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
handles = [Line2D([], [], marker="o", ls="", ms=9, mfc=UP, mec=UP, label="Higher in current PTSD (d > 0)"),
           Line2D([], [], marker="o", ls="", ms=9, mfc=DOWN, mec=DOWN, label="Lower in current PTSD (d < 0)"),
           Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec="#666666", mew=2, label="Hollow: 95% CI includes 0")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=8)
ax.set_title("Consensus genes: Cohen's d, current vs never PTSD (dot size = |d|)", fontsize=10.5, loc="left")
save_fig("item2_consensus_cohens_d")
""")

code(r"""
piv = item2.pivot(index="gene", columns="cohort", values="d").reindex(CONSENSUS)
tr, va = COHORTS["train"], COHORTS["validation"]
flip = pd.DataFrame({"d training": piv[tr], "d WTC 2021": piv[va],
                     "flipped": np.sign(piv[tr]) != np.sign(piv[va])})
sig = item2.set_index(["gene", "cohort"])["CI excludes 0"]
flip["2021 CI excludes 0"] = [bool(sig[(g, va)]) for g in flip.index]
display(flip.round(2))
n_flip = int(flip["flipped"].sum())
print(f"{n_flip}/6 consensus genes reverse sign in WTC 2021 ({int((flip['flipped'] & flip['2021 CI excludes 0']).sum())} with a 2021 CI that excludes 0).")
rec("item2_flips_2021", 2, "Consensus genes whose sign reverses in WTC 2021 vs training", n_flip, n=6,
    source="analysis/tables/item2_consensus_cohens_d.csv")
rec("item2_flips_2021_sig", 2, "...of which the 2021 CI excludes 0", int((flip["flipped"] & flip["2021 CI excludes 0"]).sum()),
    n=6, source="analysis/tables/item2_consensus_cohens_d.csv")
for k in ["marine", "canada"]:
    same = int((np.sign(piv[tr]) == np.sign(piv[COHORTS[k]])).sum())
    rec(f"item2_same_sign_{k}", 2, f"Consensus genes with the same sign as training in {COHORTS[k]}", same, n=6,
        source="analysis/tables/item2_consensus_cohens_d.csv")
rec("sec55_rho_2021", 2, "Notebook 5.5: Spearman rho, training d vs WTC 2021 d (all genes)", -0.2323,
    source="Final_CompMed_ANOVA_OUTPUTS.ipynb section 5.5 (output)")
rec("sec55_top100_same_2021", 2, "Notebook 5.5: top-100 training genes with the same sign in WTC 2021", 26, n=100,
    source="Final_CompMed_ANOVA_OUTPUTS.ipynb section 5.5 (output)")
""")

# ------------------------------------------------------------------ Item 3
md(r"""
## Item 3 · Cohort differences

One table. Library size is the median total raw count (with IQR) over the samples we analysed, taken from the raw matrices in `Data/`. Nothing is re-normalised.
The demographics column lists only what GEO provides; the 2017 GEO series has none.

**Existing figures to reuse in the paper** (in `figures/`):
* `eda_02_class_balance.png`: N and case/control balance per cohort
* `eda_04_covariates_canada_test.png`, `eda_04_covariates_marine_test.png`: covariates vs label (Canada and Marine only)
* `eda_05_count_qc.png`: library size and detected genes per cohort
* `eda_11_pca_before_scaling.png`: samples separate by cohort before per-cohort scaling
* `eda_13_batch_eta_squared.png`: share of variance explained by cohort
""")

code(r"""
RAW = {"train": ("GSE97356", "GSE97356_RawCounts.csv", ","), "validation": ("GSE164877", "GSE164877_RawCounts.csv", ","),
       "marine": ("GSE64813", "GSE64813_RAW_COUNT_MATRIX.txt", "\t"), "canada": ("GSE109409", "GSE109409_counts.csv", ",")}
LABEL_SOURCE = {
    "train": "GEO 'ptsd' field: current vs never (42 'past' excluded)",
    "validation": "Self-report PCL-17: >= 44 current, < 44 never",
    "marine": "GEO condition: PTSD case vs control, post-deployment samples",
    "canada": "GEO ptsd_diagnosis: positive vs negative",
}
ROLE = {"train": "Training", "validation": "Validation (external)", "marine": "Test (exploratory)", "canada": "Test (exploratory)"}

def demog(k, m):
    out = []
    if "subject_gender" in m: out.append("sex: " + ", ".join(f"{v} {c}" for v, c in m["subject_gender"].value_counts().items()))
    if "gender" in m: out.append("sex: " + ", ".join(f"{v} {c}" for v, c in m["gender"].value_counts().items()))
    if "age_group" in m: out.append("age group: " + ", ".join(f"{v} {c}" for v, c in m["age_group"].value_counts().sort_index().items()))
    if "subject_race/ethnicity" in m: out.append("race: " + ", ".join(f"{v} {c}" for v, c in m["subject_race/ethnicity"].value_counts().items()))
    if "pcl" in m: out.append(f"PCL-17 median {m['pcl'].median():.0f} [{m['pcl'].min():.0f}-{m['pcl'].max():.0f}]")
    if "pclm_score" in m: out.append(f"PCL-M median {pd.to_numeric(m['pclm_score'], errors='coerce').median():.0f}")
    return "; ".join(out) or "none in GEO"

rows = []
for k, (gse, f, sep) in RAW.items():
    m, y = META[k], Y[k]
    raw = pd.read_csv(DATA / f, sep=sep, index_col=0)
    lib = raw[list(m.index)].sum(axis=0) / 1e6
    tissue = m["tissue"] if "tissue" in m else m["source"]
    rows.append({"cohort": COHORTS[k], "GEO": gse, "role": ROLE[k], "N analysed": len(y),
                 "current PTSD": int(y.sum()), "never / control": int((y == 0).sum()),
                 "prevalence": round(y.mean(), 3), "label source": LABEL_SOURCE[k],
                 "tissue": ", ".join(sorted(tissue.str.lower().unique())),
                 "library size, M reads: median [IQR]": f"{lib.median():.1f} [{lib.quantile(.25):.1f}-{lib.quantile(.75):.1f}]",
                 "demographics in GEO": demog(k, m)})
    rec(f"n::{k}", 3, f"N analysed, {COHORTS[k]}", len(y), source=f"Data/y_{k}.csv")
    rec(f"cases::{k}", 3, f"Current PTSD, {COHORTS[k]}", int(y.sum()), n=len(y), source=f"Data/y_{k}.csv")
    rec(f"controls::{k}", 3, f"Never/control, {COHORTS[k]}", int((y == 0).sum()), n=len(y), source=f"Data/y_{k}.csv")
    rec(f"libsize::{k}", 3, f"Median library size (M reads), {COHORTS[k]}", round(lib.median(), 2),
        round(lib.quantile(.25), 2), round(lib.quantile(.75), 2), n=len(y), source=f"Data/{f}")
item3 = pd.DataFrame(rows)
item3.to_csv(TAB / "item3_cohort_table.csv", index=False)
with pd.option_context("display.max_colwidth", 120, "display.width", 250):
    display(item3.set_index("cohort").T)
""")

# ------------------------------------------------------------------ Item 4
md(r"""
## Item 4 · Kuan recreation numbers, and a new run that selects genes before splitting

**New run (selection leakage).** The recreation (`kuan_replication/v4-ptsd-biomarkers.ipynb`, Phase 2) runs DESeq2 **inside** each discovery set. Here we run DESeq2 **once on all 282** current/never samples. We use the same covariates (5 RNA cell-type marker scores), filter and FDR < 0.05 rule, which means the replication samples help choose the genes.
For each of the same 100 seeds (1000–1099), plus the Phase 1 seed (42), we use the identical 195/87 split, fit the same elastic net (fast grid, discovery only) on those pre-selected genes, and score the replication set.
Because the seeds match, each leaky AUROC pairs with its honest Phase 2 AUROC (`results_v4/phase2_splits.csv`).
The cost is one DESeq2 fit plus 101 elastic-net fits. The result is cached in `analysis/tables/item4_selection_before_split.csv`; set `RERUN_ITEM4 = True` to recompute it.
""")

code(r"""
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Settings copied from kuan_replication/v4-ptsd-biomarkers.ipynb (config cell and helpers)
N_DISCOVERY, FDR, MIN_CPM, MIN_FRAC = 195, 0.05, 0.5, 0.25
MIN_DE_FEATURES, FALLBACK_TOP_N = 20, 200
C_GRID_FAST, L1_GRID_FAST = np.logspace(-2, 1, 7), [0.2, 0.5, 0.8, 1.0]
COVARIATES = ["CD4T", "CD8T", "NK", "Bcell", "Mono"]
CELL_MARKERS = {"CD4T": ["CD40LG", "IL7R", "MAL", "CD4", "TRAT1"], "CD8T": ["CD8A", "CD8B"],
                "NK": ["KLRF1", "NCR1", "SH2D1B", "KIR2DL1", "PRF1"], "Bcell": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "FCRL1"],
                "Mono": ["CD14", "CSF1R", "VCAN", "FCN1"], "Gran": ["FCGR3B", "CXCR2", "CSF3R", "FPR1"]}

def cell_marker_scores(counts):
    lg = np.log2(counts / counts.sum() * 1e6 + 1); cpm = counts / counts.sum() * 1e6
    out = {}
    for ct, genes in CELL_MARKERS.items():
        g = [x for x in genes if x in lg.index and cpm.loc[x].mean() >= 1]
        z = lg.loc[g].sub(lg.loc[g].mean(axis=1), axis=0).div(lg.loc[g].std(axis=1), axis=0)
        out[ct] = z.mean(axis=0)
    return pd.DataFrame(out)

def run_deseq(counts, y, covars):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    from pydeseq2.default_inference import DefaultInference
    samples = list(y.index)
    md_ = pd.DataFrame({"ptsd": y.astype(int).astype(str).values}, index=samples)
    cv = covars.loc[samples]; cv = (cv - cv.mean()) / cv.std(ddof=0)
    for c in cv.columns: md_[c] = cv[c].values
    inf = DefaultInference(n_cpus=max(1, (os.cpu_count() or 2) - 1))
    dds = DeseqDataSet(counts=counts[samples].T, metadata=md_, design="~" + " + ".join(list(cv.columns) + ["ptsd"]),
                       inference=inf, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["ptsd", "1", "0"], inference=inf, quiet=True); ds.summary()
    res = ds.results_df.copy()
    res["pvalue"], res["padj"] = res["pvalue"].fillna(1.0), res["padj"].fillna(1.0)
    return res

def select_features(de):
    sig = list(de.index[de["padj"] < FDR])
    return (sig, "FDR<0.05") if len(sig) >= MIN_DE_FEATURES else (list(de["pvalue"].nsmallest(FALLBACK_TOP_N).index), "fallback")

def mor_reference(c):
    pos = (c > 0).all(axis=1); return np.log(c[pos]).mean(axis=1)
def mor_size_factors(c, ref):
    c = c.loc[ref.index]; return np.exp(np.log(c.where(c > 0)).sub(ref, axis=0).median(axis=0, skipna=True))
def log_norm(c, sf):
    return np.log2(c / sf + 1)

def fit_enet_fast(X_, y_, seed):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=5000, tol=1e-3, random_state=seed))
    grid = {"logisticregression__C": C_GRID_FAST, "logisticregression__l1_ratio": L1_GRID_FAST}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1).fit(X_, y_)

def leaky_split(seed, counts, y, feats):
    warnings.simplefilter("ignore")
    d, r = train_test_split(list(y.index), train_size=N_DISCOVERY, stratify=y, random_state=seed)
    ref = mor_reference(counts[d])
    Xd = log_norm(counts[d], mor_size_factors(counts[d], ref)).loc[feats].T
    Xr = log_norm(counts[r], mor_size_factors(counts[r], ref)).loc[feats].T
    gs = fit_enet_fast(Xd, y.loc[d], seed)
    w = gs.best_estimator_[-1].coef_.ravel()
    return {"seed": seed, "auroc_leaky": roc_auc_score(y.loc[r], gs.predict_proba(Xr)[:, 1]),
            "n_enet_leaky": int((w != 0).sum()), "best_C": gs.best_params_["logisticregression__C"],
            "best_l1": gs.best_params_["logisticregression__l1_ratio"]}
""")

code(r"""
CACHE4 = TAB / "item4_selection_before_split.csv"
SEEDS = [42] + list(range(1000, 1100))
if CACHE4.exists() and not RERUN_ITEM4:
    leak = pd.read_csv(CACHE4)
    meta4 = json.loads((TAB / "item4_selection_before_split_meta.json").read_text())
    print("Loaded cached Item 4 run:", meta4)
else:
    t0 = time.time()
    c = pd.read_csv(DATA / "GSE97356_RawCounts.csv", index_col=0)
    c.index, c.columns = c.index.astype(str), c.columns.astype(str)
    c = c[~c.index.duplicated()].round().astype(np.int64)
    m = pd.read_csv(DATA / "geo_metadata_cache" / "GSE97356_meta.csv").set_index("title")
    ids_cn = m.index[m["ptsd"].isin(["never", "current"])]           # same order as v4 -> same splits
    y_all = (m.loc[ids_cn, "ptsd"] == "current").astype(int)
    keep = (c / c.sum() * 1e6 >= MIN_CPM).mean(axis=1) >= MIN_FRAC
    counts_tr = c.loc[keep]
    COV = cell_marker_scores(c)[COVARIATES]                         # all 324 samples, label-free (as in v4)
    de_all = run_deseq(counts_tr, y_all, COV)                        # <-- uses ALL 282 samples: the leak
    feats, mode = select_features(de_all)
    print(f"DESeq2 on all {len(y_all)}: {len(feats)} genes ({mode}); genes tested {len(counts_tr):,}")
    leak = pd.DataFrame(Parallel(n_jobs=max(1, (os.cpu_count() or 2) - 1), verbose=2)(
        delayed(leaky_split)(s, counts_tr, y_all, feats) for s in SEEDS))
    meta4 = {"n_samples": int(len(y_all)), "n_current": int(y_all.sum()), "genes_tested": int(len(counts_tr)),
             "n_selected_all": len(feats), "feature_mode": mode, "minutes": round((time.time() - t0) / 60, 1)}
    leak.to_csv(CACHE4, index=False)
    (TAB / "item4_selection_before_split_meta.json").write_text(json.dumps(meta4, indent=1))
    print(meta4)

honest = pd.read_csv(KUAN / "results_v4" / "phase2_splits.csv")[["seed", "auroc", "n_enet"]].rename(
    columns={"auroc": "auroc_honest", "n_enet": "n_enet_honest"})
paired = leak[leak.seed != 42].merge(honest, on="seed", how="inner")
assert len(paired) == 100, len(paired)
paired["gain"] = paired["auroc_leaky"] - paired["auroc_honest"]
paired.to_csv(TAB / "item4_selection_before_split_paired.csv", index=False)

q = lambda s: (s.median(), s.quantile(.05), s.quantile(.95))
summ = pd.DataFrame({"genes selected before split, then split": q(paired["auroc_leaky"]),
                     "genes selected inside discovery (recreation Phase 2)": q(paired["auroc_honest"]),
                     "paired difference (leaky - honest)": q(paired["gain"])}, index=["median", "5%", "95%"]).T
display(summ.round(3))
wil = stats.wilcoxon(paired["auroc_leaky"], paired["auroc_honest"])
p1_leaky = float(leak.loc[leak.seed == 42, "auroc_leaky"].iloc[0])
print(f"Leaky > honest in {(paired.gain > 0).sum()}/100 splits; Wilcoxon p = {wil.pvalue:.2e}")
print(f"Phase 1 split (seed 42): leaky AUROC {p1_leaky:.3f} vs honest 0.593 (recreation Phase 1)")
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.4, 3.6))
jit = np.random.default_rng(SEED).uniform(-0.12, 0.12, (len(paired), 2))
xs = np.column_stack([0 + jit[:, 0], 1 + jit[:, 1]])
ax.plot(xs.T, paired[["auroc_honest", "auroc_leaky"]].to_numpy().T, color="#bbbbbb", lw=0.4, zorder=0)
for i, col in enumerate(["auroc_honest", "auroc_leaky"]):
    v = paired[col].to_numpy()
    ax.scatter(xs[:, i], v, s=14, color=DOWN if i == 0 else UP, alpha=.6, lw=0, zorder=2)
    ax.hlines(np.median(v), i - 0.25, i + 0.25, color="#191919", lw=2, zorder=3)
    ax.text(i + 0.28, np.median(v), f"median {np.median(v):.2f}", va="center", fontsize=9)
ax.axhline(0.5, color="#666666", lw=0.8, ls=":"); ax.axhline(0.764, color="#666666", lw=0.8, ls="--")
ax.text(1.55, 0.764, "Kuan 2017\nreplication 0.764", va="center", fontsize=8, color="#666666")
ax.set_xticks([0, 1], ["Selected inside discovery\n(recreation, honest)", "Selected on all 282,\nthen split (leaky)"])
ax.set_xlim(-0.5, 1.9); ax.set_ylabel("Replication AUROC (87 samples)")
ax.set_title("Same 100 splits, gene selection before vs after splitting", fontsize=10.5, loc="left")
save_fig("item4_selection_before_split")
""")

code(r"""
src4 = "analysis/tables/item4_selection_before_split_paired.csv"
med, lo, hi = q(paired["auroc_leaky"])
rec("item4_leaky_auroc", 4, "Replication AUROC, genes selected before splitting: median [5-95%] over 100 splits", round(med, 3), round(lo, 3), round(hi, 3), n=100, source=src4)
med, lo, hi = q(paired["auroc_honest"])
rec("item4_honest_auroc", 4, "Replication AUROC, genes selected inside discovery (same 100 splits)", round(med, 3), round(lo, 3), round(hi, 3), n=100, source="kuan_replication/results_v4/phase2_splits.csv")
med, lo, hi = q(paired["gain"])
rec("item4_leak_gain", 4, "Paired AUROC gain from selecting before splitting: median [5-95%]", round(med, 3), round(lo, 3), round(hi, 3), n=100, source=src4)
rec("item4_leak_wins", 4, "Splits where leaky AUROC > honest AUROC", int((paired.gain > 0).sum()), n=100, source=src4)
rec("item4_wilcoxon_p", 4, "Wilcoxon signed-rank p, leaky vs honest", float(f"{wil.pvalue:.3g}"), n=100, source=src4)
rec("item4_leaky_phase1", 4, "Leaky replication AUROC on the Phase 1 split (seed 42); honest = 0.593", round(p1_leaky, 3), source="analysis/tables/item4_selection_before_split.csv")
rec("item4_n_selected_all", 4, "DE genes (FDR<0.05) when DESeq2 is run on all 282", meta4["n_selected_all"], n=meta4["n_samples"], source="analysis/tables/item4_selection_before_split_meta.json")
rec("item4_leaky_n_enet", 4, "Genes kept by elastic net, leaky run: median", float(paired["n_enet_leaky"].median()), n=100, source=src4)
""")

md(r"""
### Numbers read from the local Kuan recreation files
""")

code(r"""
# WTC 2021 AUROC range for the 30-gene models (frozen gene-body, frozen exon, refit on the 30 genes)
t30 = pd.read_csv(KUAN / "results_v4" / "kuan_30gene_transfer.csv")
display(t30)
r21 = t30[t30["cohort"].str.startswith("2021")].iloc[0]
auc_cols = ["frozen Kuan model (gene body) AUROC", "frozen exon model AUROC", "refit on 30 genes AUROC"]
a21 = r21[auc_cols].astype(float)
rec("kuan30_2021_auc_min", 4, "WTC 2021 AUROC, 30-gene models: lowest (" + a21.idxmin() + ")", a21.min(), n=int(r21["n"]), source="kuan_replication/results_v4/kuan_30gene_transfer.csv")
rec("kuan30_2021_auc_max", 4, "WTC 2021 AUROC, 30-gene models: highest (" + a21.idxmax() + ")", a21.max(), n=int(r21["n"]), source="kuan_replication/results_v4/kuan_30gene_transfer.csv")
rec("kuan30_2021_frozen_ci", 4, "WTC 2021 AUROC, frozen gene-body model, with 95% CI", float(r21["frozen Kuan model (gene body) AUROC"]),
    *[float(x) for x in re.findall(r"[\d.]+", r21["95% CI"])], n=int(r21["n"]), source="kuan_replication/results_v4/kuan_30gene_transfer.csv")
print(f"WTC 2021 (PCL>=44, n={r21['n']}): 30-gene AUROC range {a21.min():.3f}-{a21.max():.3f}")
print("Note: n = 226 here (all GSE164877 samples, PCL >= 44) vs 224 in Data/y_validation.csv (after QC).")

# Permutations
nb4 = json.loads((KUAN / "v4-ptsd-biomarkers.ipynb").read_text())
cfg = "".join(next(c["source"] for c in nb4["cells"] if "N_PERM" in "".join(c["source"]) and c["cell_type"] == "code"))
n_perm = int(re.search(r"N_PERM\s*=\s*(\d+)", cfg).group(1))
perm = pd.read_csv(KUAN / "results_v4" / "phase4_permutations.csv")
assert len(perm[perm.seed >= 0]) == n_perm
final = pd.read_csv(KUAN / "results_v4" / "final_kuan_vs_us.csv", index_col=0)
perm_p = final.loc["Permutation p (within / external)", "v4 (this notebook)"]
print(f"N_PERM = {n_perm} label shuffles (+1 observed row, seed -1); permutation p within / external = {perm_p}")
rec("kuan_n_perm", 4, "Permutations in the recreation (full pipeline incl. DESeq2 rerun per shuffle)", n_perm, source="kuan_replication/v4-ptsd-biomarkers.ipynb config; results_v4/phase4_permutations.csv")
p_w, p_e = [float(x) for x in perm_p.split("/")]
rec("kuan_perm_p_within", 4, "Permutation p, replication split", p_w, n=n_perm, source="kuan_replication/results_v4/final_kuan_vs_us.csv")
rec("kuan_perm_p_external", 4, "Permutation p, WTC 2021", p_e, n=n_perm, source="kuan_replication/results_v4/final_kuan_vs_us.csv")

# Is logistic regression included?
src_all = "\n".join("".join(c["source"]) for c in nb4["cells"] if c["cell_type"] == "code")
s30 = (KUAN / "scripts" / "kuan_30gene_transfer.py").read_text()
print("v4 recreation classifier: elastic-net logistic regression (LogisticRegression, saga, tuned l1_ratio):", "l1_ratio" in src_all)
print("30-gene refit uses plain L2 logistic regression (C=1):", "LogisticRegression(C=1.0" in s30)
print("Repo notebooks include an 'L2 Logistic Regression' model:", any("l2_logistic_regression" in p.name for p in MODELS.glob("*.joblib")))
rec("kuan_lr_included", 4, "Logistic regression in recreation?",
    "Yes: elastic-net logistic regression is the recreation's only classifier; the 30-gene refit uses L2 logistic regression (C=1); repo models also include L2 logistic regression",
    source="kuan_replication/v4-ptsd-biomarkers.ipynb; kuan_replication/scripts/kuan_30gene_transfer.py; models/")
for step, col in [("Replication AUROC [95% CI]", "v4 (this notebook)"), ("Outside cohort (2021) AUROC", "v4 (this notebook)")]:
    v = final.loc[step, col]; nums = [float(x) for x in re.findall(r"[\d.]+", v)]
    rec(f"kuan_{'rep' if 'Replication' in step else 'ext2021'}_auroc", 4, f"Recreation Phase 1: {step}", nums[0], nums[1], nums[2],
        source="kuan_replication/results_v4/final_kuan_vs_us.csv")
""")

md(r"""
## Paper numbers
""")

code(r"""
nums = pd.DataFrame(NUMBERS)
assert nums["key"].is_unique
nums.to_csv(BASE / "analysis" / "paper_numbers.csv", index=False)
print(f"{len(nums)} numbers written to analysis/paper_numbers.csv")
with pd.option_context("display.max_rows", 200, "display.max_colwidth", 70, "display.width", 250):
    display(nums.drop(columns="source"))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("sriya_final.ipynb")
nbf.write(nb, out)
print("wrote", out)
