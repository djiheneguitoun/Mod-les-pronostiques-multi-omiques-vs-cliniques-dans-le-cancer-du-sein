# Does a multi-omic model really beat a clinical model for prognosis?

Survival prediction in TCGA from expression and methylation, with **nested
cross-validation** and **external validation on an independent cohort
(METABRIC)** — built to answer the only question that matters: *is the gain of
omics over cheap clinical variables real, or an artefact of methodology?*

The project is deliberately unglamorous. It is engineered to make it **easy to
report a negative result honestly**, because in breast-cancer prognosis a
rigorously established "omics add almost nothing beyond age, stage and grade" is
both the likely truth and a more convincing demonstration of competence than an
inflated C-index.

> The entire pipeline runs **offline** on realistic synthetic data (right-censored
> survival included). No download is required to reproduce every figure and table.

---

## Scientific question

How much prognostic information do omics add **beyond age, stage and grade**? And
does that information **survive a change of cohort and technology platform**
(RNA-seq -> microarray)?

Concretely, we ask three nested questions:

1. Can a penalised Cox model on expression beat a clinical Cox model on the same
   patients (internal, nested CV)?
2. If it seems to, is the improvement **statistically distinguishable from zero**
   (paired bootstrap on the C-index delta)?
3. Does whatever advantage remains **transfer to METABRIC**, an independent
   cohort on a different platform — and is the signature even better than a
   **random** set of genes of the same size (Venet et al., 2011)?

---

## Data and cBioPortal access

| Cohort | Role | Modalities | cBioPortal study id |
|--------|------|-----------|---------------------|
| **TCGA-BRCA** | discovery | RNA-seq, methylation (450k), clinical | `brca_tcga_pan_can_atlas_2018` |
| **METABRIC** | external validation (different platform) | microarray expression, clinical | `brca_metabric` |

Reference comparators the omics must beat: **PAM50 subtype, AJCC stage,
Nottingham grade, age**.

`src/multiomics_survival/download.py` is a small cBioPortal REST client
(`https://www.cbioportal.org/api`). It auto-detects molecular profiles, resolves
HUGO gene symbols to Entrez ids, downloads expression/methylation/clinical, and
writes each cohort to `data/<cohort>/{expression,methylation,clinical}.csv`.

```bash
python scripts/00_download.py --genes my_panel.txt          # real data
python scripts/00_download.py --synthetic                   # offline stand-in
```

**Alternatives** (documented, not implemented here): GDC via
[`TCGAbiolinks`](https://bioconductor.org/packages/TCGAbiolinks/) (R), or
[`recount3`](https://rna.recount.bio/) for uniformly reprocessed RNA-seq.

**Two honest caveats about the data**

* TCGA-BRCA has **few death events (~15%)** and therefore low statistical power
  for overall survival. TCGA-LGG / -GBM / -KIRC give much clearer survival
  signals — but they have **no METABRIC-equivalent external cohort**, which is
  the whole point here.
* METABRIC on cBioPortal has expression + clinical but **no 450k methylation**
  (different platform). The methylation experiments therefore run on TCGA (or on
  the synthetic cohort, which includes a methylation block).

---

## Install

```bash
# conda (recommended)
conda env create -f environment.yml
conda activate multiomics_survival
pip install -e .

# or pure pip
pip install -r requirements.txt
pip install -e .
```

Python 3.10+. Core stack: `pandas`, `scikit-learn`, `scikit-survival`,
`lifelines`, `shap`, `gseapy`, `matplotlib`, `scipy`.

---

## Reproduce in 3 commands

```bash
pip install -e .                 # 1. install the package
make all                         # 2. run the whole offline pipeline (synthetic data)
ls results/ figures/             # 3. inspect tables and figures
```

`make all` chains: synthetic data -> harmonisation QC -> PAM50 warm-up ->
survival baselines -> nested CV + paired bootstrap -> multi-omic integration ->
external validation -> random-signature test -> figures. Every step also has its
own target (`make nested-cv`, `make external`, ...) and its own script.

---

## Pipeline overview

| Step | Script | What it does |
|------|--------|--------------|
| 0 | `00_download.py` | cBioPortal download, or `--synthetic` offline cohorts |
| 1 | `01_qc_harmonize.py` | common genes, normalisation, batch correction (ComBat / z-score / rank) |
| 2 | `02_pam50.py` | **Task A** warm-up: classify PAM50 from expression (sanity check) |
| 3 | `03_survival_baselines.py` | clinical Cox, elastic-net Cox, RSF, combined — nested-CV C-index |
| 4 | `04_nested_cv.py` | the rigorous **paired** clinical-vs-combined comparison + bootstrap CI |
| 5 | `05_multiomics.py` | expression-only vs early fusion vs late fusion (does methylation help?) |
| 6 | `06_external_validation.py` | train TCGA -> test METABRIC; report the **drop** |
| 7 | `07_random_signatures.py` | the **Venet** test: signature vs 1000 random signatures |
| 8 | `08_figures.py` | Kaplan-Meier, forest, C-index comparison, null histogram |

Modules live in `src/multiomics_survival/`; `nested_cv.py` is the heart.

---

## The two traps this project is built around

### Trap 1 — p >> n and selection leakage

There are ~20,000 genes for ~1,000 patients (here ~2,000 genes for ~800
patients). With p >> n, **any feature selection or hyper-parameter tuning done
outside the cross-validation loop inflates the C-index by 0.05–0.15**. It is the
single most common mistake in applied bioinformatics, and a jury knows it by
heart.

The fix is **nested cross-validation**:

* the **inner loop** does everything that looks at the outcome to make a choice —
  univariate Cox gene pre-selection *and* elastic-net `(l1_ratio, alpha)` tuning;
* the **outer loop** only ever *evaluates* a model it had no hand in building.

In `nested_cv.py` the leak-prone steps are fed strictly the outer-training rows,
and explicit `assert` statements guard fold disjointness (`train ∩ test = ∅`).
Selecting genes once, up front, on all patients would be the classic way to
"beat" the clinical model — and it would be wrong.

### Trap 2 — censoring is not regression on time

A patient alive at their last visit at 5 years **did not survive 5 years** — they
survived **at least** 5 years. Feeding that "5" to a `RandomForestRegressor` as
if it were an observed death time is simply incorrect. Every model here consumes
a right-censored structured array `(event, time)` built by `utils.build_surv`
(scikit-survival `Surv.from_arrays`), and the C-index is Harrell's
concordance for censored data. There is no regression on raw time anywhere in the
codebase — `build_surv` even rejects negative times as a contract check.

---

## Expected results (ballpark)

These are the honest ranges the design targets; the synthetic data is calibrated
to reproduce them, and real TCGA/METABRIC behaves similarly.

| Model / comparison | Expected C-index (or delta) | Interpretation |
|--------------------|-----------------------------|----------------|
| Clinical-only Cox (age+stage+grade) | **0.68 – 0.72** | strong, cheap baseline |
| Elastic-net Cox, expression-only | 0.60 – 0.68 | usually *below* clinical |
| Clinical + omic (combined) | clinical **+0.01 – 0.03** | small gain… |
| …and the paired bootstrap CI on that gain | **often includes 0** | …usually **not significant** |
| Add methylation (early/late fusion) | ~ +0.00 | redundant with expression |
| External drop TCGA -> METABRIC (omic) | **−0.03 – −0.10** | signatures travel poorly |
| Real signature vs 1000 random signatures | often **not in the top 5%** | signature isn't special |

PAM50 warm-up (Task A) should reach **~0.85–0.92 balanced accuracy** — if it
doesn't, fix QC/normalisation before trusting any survival number.

> **The central message:** a rigorously established negative result is a result.
> Showing cleanly that omics add little that is real, reproducible and
> transferable is the deliverable.

---

## The random-signature test (Venet et al., 2011)

Venet and colleagues showed that in breast cancer **most randomly chosen gene
sets are significantly associated with outcome**, because a large fraction of the
transcriptome tracks proliferation, which tracks survival. "Associated with
survival" is therefore close to the *default*, not evidence of a special
signature.

`random_signatures.py` implements the test with a single, leakage-controlled
recipe applied identically to every signature:

1. split patients once into train/test (stratified on the event);
2. define the real signature (the pipeline's own top-k genes, selected on
   **train only**, or an externally supplied list);
3. score any gene set out-of-sample: per-gene hazard **direction** and
   standardisation are learned on train, the signature score is the mean of
   (sign × standardised expression) on **test**, and we take its C-index there;
4. build the null from **1000 random gene sets of the same size** and locate the
   real signature's percentile.

If the real signature is **not in the top 5%** of the null, `07_random_signatures.py`
prints exactly that, in plain language. That paragraph is worth three extra
models.

---

## Project layout

```
projet_2/
├── README.md                     ← you are here
├── environment.yml / requirements.txt / pyproject.toml
├── Makefile                      ← setup, synthetic, ..., all, clean
├── configs/
│   └── default.yaml              ← paths, cohorts, CV splits, grids, seed
├── src/multiomics_survival/
│   ├── config.py                 ← typed config + YAML loader
│   ├── utils.py                  ← seeding, logging, IO, Surv builder
│   ├── download.py               ← cBioPortal REST client
│   ├── synthetic.py              ← offline right-censored multi-omic cohorts
│   ├── data.py                   ← loading, gene alignment, normalisation, design
│   ├── harmonize.py              ← ComBat (empirical Bayes) + z-score / rank
│   ├── pam50.py                  ← Task A subtype classifier
│   ├── survival_models.py        ← Cox / Coxnet / RSF / combined wrappers
│   ├── nested_cv.py              ← leakage-free nested CV (the core)
│   ├── integration.py            ← early vs late vs expression-only fusion
│   ├── interpret.py              ← Coxnet coeffs, SHAP, gseapy enrichment
│   ├── external.py               ← TCGA -> METABRIC validation + drop
│   ├── random_signatures.py      ← the Venet null-distribution test
│   └── plots.py                  ← KM, forest, C-index, null histogram
├── scripts/00_download.py … 08_figures.py   ← thin argparse CLIs
└── tests/test_smoke.py           ← tiny-cohort smoke tests (pytest)
```

Outputs land in `data/` (cohorts), `results/` (tables, pickles, JSON) and
`figures/` (PNGs) — all git-ignored.

---

## Limitations

* **Statistical power.** With ~15% events in real TCGA-BRCA, confidence intervals
  on C-index deltas are wide; "not significant" here means "underpowered to
  detect a small effect", not "proven zero". We report CIs, not just point
  estimates, precisely so this is visible.
* **Harmonisation is imperfect.** ComBat assumes the batch effect is a per-gene
  location/scale shift with shared biological structure; RNA-seq vs microarray
  violates this to some degree. We offer per-cohort z-score and rank transforms
  as conservative fallbacks and default external validation to z-scoring (which
  never pools the two cohorts). Any cross-platform result is sensitive to this
  choice.
* **Overall survival is a blunt endpoint.** Disease-specific or
  progression-free survival would be biologically cleaner but are less uniformly
  available across TCGA and METABRIC.
* **Gene-symbol harmonisation** across platforms loses genes with no shared
  identifier; the common-gene intersection shrinks the feature space.
* **The synthetic data is a model, not reality.** It is calibrated to reproduce
  the *qualitative* phenomena (clinical dominance, redundant methylation,
  external drop, random-signature parity) so the methodology can be validated
  offline; absolute numbers on real data will differ.
* **SHAP and enrichment are interpretability aids, not inference.** Enrichment
  (`gseapy`/Enrichr) needs network access and real gene symbols; it degrades
  gracefully (returns nothing) offline and on synthetic gene names.
* **Single train/test split in the Venet test.** The null is robust, but the real
  signature's out-of-sample C-index inherits the variance of one split; treat the
  percentile as indicative.

---

## References

* Venet D, Dhanasekaran JE, Aliferis CF, Sander C. **Most random gene expression
  signatures are significantly associated with breast cancer outcome.** *PLoS
  Computational Biology*, 2011; 7(10):e1002240.
* Johnson WE, Li C, Rabinovic A. **Adjusting batch effects in microarray
  expression data using empirical Bayes methods (ComBat).** *Biostatistics*,
  2007; 8(1):118–127.
* Harrell FE, Lee KL, Mark DB. **Multivariable prognostic models** (the
  concordance index). *Statistics in Medicine*, 1996; 15:361–387.
* Simon RM, Subramanian J, Li M-C, Menezes S. **Using cross-validation to
  evaluate predictive accuracy of survival risk classifiers based on
  high-dimensional data.** *Briefings in Bioinformatics*, 2011; 12(3):203–214.
* Ishwaran H, Kogalur UB, Blackstone EH, Lauer MS. **Random survival forests.**
  *Annals of Applied Statistics*, 2008; 2(3):841–860.
* Pölsterl S. **scikit-survival: a library for time-to-event analysis.** *JMLR*,
  2020; 21(212):1–6.
* Cerami E, Gao J, et al. **The cBioPortal for Cancer Genomics.** *Cancer
  Discovery*, 2012; 2(5):401–404.
* Curtis C, et al. **The genomic and transcriptomic architecture of 2,000 breast
  tumours (METABRIC).** *Nature*, 2012; 486:346–352.

---

*R alternative.* The same analysis is idiomatic in R with `glmnet` (Cox family),
`randomForestSRC`, `survival`/`survcomp`, `sva::ComBat` and
`TCGAbiolinks`/`curatedTCGAData`. This repository implements everything in Python
for a single, reproducible stack.
