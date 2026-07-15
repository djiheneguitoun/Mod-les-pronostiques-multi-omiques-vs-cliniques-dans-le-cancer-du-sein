"""multiomics_survival — a rigorous survival-analysis pipeline for TCGA/METABRIC.

The package answers a single, deliberately unglamorous question:

    *How much prognostic information do omics add BEYOND age, stage and grade,
    and does that information survive a change of cohort and platform?*

The honest answer is usually "very little", and demonstrating that cleanly —
with nested cross-validation, external validation, and a comparison against
1000 random gene signatures (Venet et al., 2011) — is the point of the project.

Sub-modules
-----------
config              Typed configuration + YAML loader.
utils               Seeding, logging, IO, and the scikit-survival ``Surv`` builder.
download            cBioPortal REST client (TCGA-BRCA, METABRIC).
synthetic           Offline, right-censored synthetic multi-omic cohorts.
data                Loading, gene alignment, normalisation, clinical design.
harmonize           ComBat (empirical Bayes) + z-score / rank fallbacks.
pam50               Task A warm-up: PAM50 subtype classification.
survival_models     Uniform Cox / Coxnet / RSF / combined wrappers.
nested_cv           Leakage-free nested cross-validation (the central module).
integration         Early vs late vs expression-only multi-omic fusion.
interpret           Coxnet coefficients, SHAP on the RSF, gseapy enrichment.
external            Train on TCGA, validate on METABRIC, report the drop.
random_signatures   The Venet null-distribution test.
plots               Kaplan-Meier, forest, C-index and null-histogram figures.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
