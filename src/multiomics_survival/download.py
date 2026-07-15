"""cBioPortal REST client to fetch TCGA-BRCA and METABRIC data.

cBioPortal (https://www.cbioportal.org) exposes ready-made TCGA/METABRIC studies
through a documented REST API. This module wraps the handful of endpoints we
need — studies, molecular profiles, clinical data and molecular data — and
writes each cohort to disk in the SAME layout the offline synthetic generator
uses (``expression.csv``, ``methylation.csv``, ``clinical.csv``), so the rest of
the pipeline is agnostic to where the data came from.

Design notes
------------
* Real network calls are guarded with retries and timeouts; the whole download
  is *skip-if-present* so re-running is cheap.
* Molecular profile ids and clinical attribute ids differ between studies and do
  drift over time. We auto-detect molecular profiles where possible and keep a
  small, overridable map of clinical attribute ids. If cBioPortal renames
  something, adjust :data:`CLINICAL_ATTRIBUTE_MAP` — the README explains this.
* METABRIC on cBioPortal has expression + clinical but **no 450k methylation**
  (different platform); the client simply skips methylation when the profile is
  absent. This is itself part of the scientific story (see README).

Nothing here is required to run the pipeline: ``--synthetic`` bypasses all of it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import Config, load_config
from .utils import ensure_dir, get_logger, set_seed

LOGGER = get_logger(__name__)

# --------------------------------------------------------------------------- #
# API constants
# --------------------------------------------------------------------------- #
CBIOPORTAL_BASE_URL = "https://www.cbioportal.org/api"
REQUEST_TIMEOUT = 60          # seconds per request
PAGE_SIZE = 10_000_000        # cBioPortal accepts very large page sizes

# Canonical -> study-specific clinical attribute ids. Adjust if the portal
# renames attributes. Values are the cBioPortal ``clinicalAttributeId``s.
CLINICAL_ATTRIBUTE_MAP: dict[str, dict[str, str]] = {
    "tcga": {
        "age": "AGE",
        "stage": "AJCC_PATHOLOGIC_TUMOR_STAGE",
        "grade": "NEOPLASM_HISTOLOGIC_GRADE",
        "PAM50": "SUBTYPE",
        "OS_MONTHS": "OS_MONTHS",
        "OS_STATUS": "OS_STATUS",
    },
    "metabric": {
        "age": "AGE_AT_DIAGNOSIS",
        "stage": "TUMOR_STAGE",
        "grade": "GRADE",
        "PAM50": "CLAUDIN_SUBTYPE",
        "OS_MONTHS": "OS_MONTHS",
        "OS_STATUS": "OS_STATUS",
    },
}

# Minimal default gene panel (the PAM50 genes) so the client is runnable without
# a user-supplied panel. For a real survival analysis pass a larger panel via
# ``--genes genes.txt`` (one HUGO symbol per line).
PAM50_GENES: list[str] = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20",
    "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1",
    "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17",
    "KRT5", "MAPT", "MDM2", "MELK", "MIA", "MKI67", "MLPH", "MMP11", "MYBL2",
    "MYC", "NAT1", "NDC80", "NUF2", "ORC6", "PGR", "PHGDH", "PTTG1", "RRM2",
    "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]


# --------------------------------------------------------------------------- #
# HTTP plumbing
# --------------------------------------------------------------------------- #
def _make_session():
    """Return a ``requests.Session`` with retries and a JSON content type."""
    import requests
    from requests.adapters import HTTPAdapter

    try:
        from urllib3.util.retry import Retry
    except Exception:  # pragma: no cover - very old urllib3
        Retry = None  # type: ignore

    session = requests.Session()
    if Retry is not None:
        retry = Retry(
            total=5,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET", "POST"]),
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    session.headers.update({"Accept": "application/json", "Content-Type": "application/json"})
    return session


def _get(session, path: str, params: dict | None = None) -> list | dict:
    """GET ``{BASE}{path}`` and return parsed JSON, raising on HTTP errors."""
    url = f"{CBIOPORTAL_BASE_URL}{path}"
    resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _post(session, path: str, json_body, params: dict | None = None) -> list | dict:
    """POST ``json_body`` to ``{BASE}{path}`` and return parsed JSON."""
    url = f"{CBIOPORTAL_BASE_URL}{path}"
    resp = session.post(url, json=json_body, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------- #
# Metadata helpers
# --------------------------------------------------------------------------- #
def study_exists(session, study_id: str) -> bool:
    """Return True if the cBioPortal study id resolves."""
    try:
        _get(session, f"/studies/{study_id}")
        return True
    except Exception as exc:  # pragma: no cover - network dependent
        LOGGER.error("Study '%s' not reachable: %s", study_id, exc)
        return False


def pick_molecular_profiles(session, study_id: str) -> dict[str, str | None]:
    """Auto-detect the expression and methylation molecular-profile ids.

    Prefers a continuous mRNA expression profile (RSEM / microarray intensities)
    over a pre-computed z-score profile, and returns the first methylation
    profile if any exists.
    """
    profiles = _get(session, f"/studies/{study_id}/molecular-profiles")
    expression_id: str | None = None
    expression_fallback: str | None = None
    methylation_id: str | None = None

    for prof in profiles:
        alt = prof.get("molecularAlterationType")
        pid = prof.get("molecularProfileId", "")
        if alt == "MRNA_EXPRESSION":
            if "zscore" not in pid.lower() and expression_id is None:
                expression_id = pid
            elif expression_fallback is None:
                expression_fallback = pid
        elif alt == "METHYLATION" and methylation_id is None:
            methylation_id = pid

    expression_id = expression_id or expression_fallback
    LOGGER.info(
        "Study %s profiles -> expression=%s, methylation=%s",
        study_id, expression_id, methylation_id,
    )
    return {"expression": expression_id, "methylation": methylation_id}


def fetch_entrez_ids(session, gene_symbols: list[str]) -> dict[int, str]:
    """Resolve HUGO symbols to Entrez ids. Returns ``{entrezGeneId: hugoSymbol}``."""
    genes = _post(
        session,
        "/genes/fetch",
        json_body=list(gene_symbols),
        params={"geneIdType": "HUGO_GENE_SYMBOL", "projection": "SUMMARY"},
    )
    mapping = {int(g["entrezGeneId"]): g["hugoGeneSymbol"] for g in genes}
    LOGGER.info("Resolved %d/%d gene symbols to Entrez ids", len(mapping), len(gene_symbols))
    return mapping


# --------------------------------------------------------------------------- #
# Data fetchers
# --------------------------------------------------------------------------- #
def fetch_molecular_matrix(
    session,
    molecular_profile_id: str,
    sample_list_id: str,
    entrez_to_hugo: dict[int, str],
) -> pd.DataFrame:
    """Fetch a molecular-data matrix (samples x genes) for a profile.

    Uses the bulk ``molecular-data/fetch`` endpoint and pivots the long result
    (one row per sample x gene) into a wide matrix with HUGO symbols as columns.
    """
    records = _post(
        session,
        f"/molecular-profiles/{molecular_profile_id}/molecular-data/fetch",
        json_body={
            "sampleListId": sample_list_id,
            "entrezGeneIds": list(entrez_to_hugo.keys()),
        },
        params={"projection": "SUMMARY"},
    )
    if not records:
        raise ValueError(f"No molecular data returned for profile {molecular_profile_id}")

    frame = pd.DataFrame.from_records(records)
    frame["gene"] = frame["entrezGeneId"].astype(int).map(entrez_to_hugo)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    matrix = frame.pivot_table(index="sampleId", columns="gene", values="value")
    matrix.index.name = "SAMPLE_ID"
    LOGGER.info(
        "Fetched profile %s: %d samples x %d genes",
        molecular_profile_id, matrix.shape[0], matrix.shape[1],
    )
    return matrix


def _fetch_clinical_long(session, study_id: str, clinical_type: str) -> pd.DataFrame:
    """Fetch all clinical data of a given type ('SAMPLE' or 'PATIENT') as long."""
    records = _get(
        session,
        f"/studies/{study_id}/clinical-data",
        params={"clinicalDataType": clinical_type, "projection": "SUMMARY", "pageSize": PAGE_SIZE},
    )
    return pd.DataFrame.from_records(records) if records else pd.DataFrame()


def fetch_clinical_wide(session, study_id: str) -> pd.DataFrame:
    """Fetch clinical data and pivot to a wide table indexed by sample id.

    Patient-level attributes are broadcast onto every sample of the patient.
    """
    sample_long = _fetch_clinical_long(session, study_id, "SAMPLE")
    patient_long = _fetch_clinical_long(session, study_id, "PATIENT")
    if sample_long.empty:
        raise ValueError(f"No sample-level clinical data for study {study_id}")

    sample_wide = sample_long.pivot_table(
        index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first"
    )
    # Map each sample to its patient so we can attach patient-level attributes.
    sample_to_patient = sample_long.drop_duplicates("sampleId").set_index("sampleId")["patientId"]

    if not patient_long.empty:
        patient_wide = patient_long.pivot_table(
            index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first"
        )
        patient_on_sample = patient_wide.reindex(sample_to_patient.values)
        patient_on_sample.index = sample_to_patient.index
        # Sample attributes win on name clashes.
        wide = patient_on_sample.join(sample_wide, how="right", rsuffix="_sample")
    else:  # pragma: no cover - most studies have patient data
        wide = sample_wide

    wide.index.name = "SAMPLE_ID"
    LOGGER.info("Fetched clinical for %s: %d samples x %d attributes",
                study_id, wide.shape[0], wide.shape[1])
    return wide


def build_canonical_clinical(
    wide: pd.DataFrame, cohort_key: str, config: Config
) -> pd.DataFrame:
    """Reduce a wide cBioPortal clinical table to our canonical columns.

    Produces ``age, stage, grade, PAM50`` plus the configured time/event columns.
    ``OS_STATUS`` strings such as ``"1:DECEASED"`` are converted to a 0/1 event
    indicator.
    """
    attr = CLINICAL_ATTRIBUTE_MAP.get(cohort_key, CLINICAL_ATTRIBUTE_MAP["tcga"])
    out = pd.DataFrame(index=wide.index)

    def col(name: str) -> pd.Series:
        src = attr.get(name)
        if src is not None and src in wide.columns:
            return wide[src]
        LOGGER.warning("Clinical attribute '%s' (%s) missing for %s", name, src, cohort_key)
        return pd.Series(index=wide.index, dtype=object)

    out["age"] = pd.to_numeric(col("age"), errors="coerce")
    out["stage"] = col("stage")
    out["grade"] = col("grade")
    out["PAM50"] = col("PAM50")
    out[config.survival.time_column] = pd.to_numeric(col("OS_MONTHS"), errors="coerce")

    status = col("OS_STATUS").astype(str).str.upper()
    event = status.str.contains("DECEASED") | status.str.startswith("1")
    out[config.survival.event_column] = event.astype(int)

    out.index.name = "SAMPLE_ID"
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def load_gene_panel(path: str | None) -> list[str]:
    """Load a newline-delimited gene panel, or fall back to the PAM50 genes."""
    if path is None:
        LOGGER.warning(
            "No --genes panel supplied; defaulting to the %d PAM50 genes. Pass a "
            "larger panel for a real survival analysis.", len(PAM50_GENES),
        )
        return list(PAM50_GENES)
    genes = [g.strip() for g in Path(path).read_text().splitlines() if g.strip()]
    LOGGER.info("Loaded %d genes from %s", len(genes), path)
    return genes


def download_cohort(
    config: Config,
    cohort_key: str,
    gene_symbols: list[str],
    force: bool = False,
) -> None:
    """Download one cohort (expression, methylation, clinical) to ``<data>/<key>``."""
    study_id = config.cohorts[cohort_key].name
    out_dir = ensure_dir(config.paths.data_dir / cohort_key)
    expr_path = out_dir / "expression.csv"

    if expr_path.exists() and not force:
        LOGGER.info("Cohort '%s' already present at %s; skipping (use --force).",
                    cohort_key, out_dir)
        return

    session = _make_session()
    if not study_exists(session, study_id):
        raise RuntimeError(f"cBioPortal study '{study_id}' not found or unreachable")

    profiles = pick_molecular_profiles(session, study_id)
    sample_list_id = f"{study_id}_all"
    entrez_to_hugo = fetch_entrez_ids(session, gene_symbols)

    # Expression (required).
    if not profiles["expression"]:
        raise RuntimeError(f"No mRNA expression profile found for {study_id}")
    expression = fetch_molecular_matrix(
        session, profiles["expression"], sample_list_id, entrez_to_hugo
    )
    expression.to_csv(expr_path)

    # Methylation (optional; METABRIC has none on cBioPortal).
    if profiles["methylation"]:
        try:
            methylation = fetch_molecular_matrix(
                session, profiles["methylation"], sample_list_id, entrez_to_hugo
            )
            methylation.to_csv(out_dir / "methylation.csv")
        except Exception as exc:  # pragma: no cover - network dependent
            LOGGER.warning("Methylation fetch failed for %s: %s", study_id, exc)
    else:
        LOGGER.info("No methylation profile for %s (expected for METABRIC).", study_id)

    # Clinical.
    wide = fetch_clinical_wide(session, study_id)
    clinical = build_canonical_clinical(wide, cohort_key, config)
    # Keep only samples that have expression data.
    common = expression.index.intersection(clinical.index)
    clinical.loc[common].to_csv(out_dir / "clinical.csv")

    LOGGER.info("Cohort '%s' written to %s (%d samples).", cohort_key, out_dir, len(common))


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download TCGA-BRCA and METABRIC from cBioPortal.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    parser.add_argument(
        "--cohorts", nargs="*", default=None,
        help="Cohort keys to download (default: all in the config).",
    )
    parser.add_argument("--genes", default=None, help="Path to a HUGO gene panel (one per line).")
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for downloading cohorts from cBioPortal."""
    args = _build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()

    genes = load_gene_panel(args.genes)
    cohorts = args.cohorts or list(config.cohorts.keys())
    for key in cohorts:
        try:
            download_cohort(config, key, genes, force=args.force)
        except Exception as exc:  # pragma: no cover - network dependent
            LOGGER.error("Failed to download cohort '%s': %s", key, exc)
            LOGGER.error("Tip: run the pipeline with --synthetic to work fully offline.")


if __name__ == "__main__":  # pragma: no cover
    main()
