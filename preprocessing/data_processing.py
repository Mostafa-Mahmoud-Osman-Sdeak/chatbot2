import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from .data_cleaning import add_quality_flags, detect_languages

PRIMARY_SOURCE_KEYWORD = "mayo"

OPTION_PREFIX_PATTERN = r"^\s*(ans|answer)\b[\s.:)\-]*(is[\s.:)\-]*)?['\"(]?[a-eA-E]['\")]?"

RESPIRATORY_TERMS = [
    "lung", "asthma", "copd", "pneumonia", "bronch", "tuberculosis",
    "respirat", "pulmonary", "sinus", "influenza", "flu", "covid",
    "sars", "apnea", "apnoea", "fibrosis", "emphysema", "pleur",
    "cough", "allerg", "pharyng", "laryng", "trache", "embol",
    "hiccup", "whooping", "croup", "silicosis", "asbest", "sarcoid",
    "histoplasm", "legionella", "pertussis", "rsv", "rhinitis",
    "tonsill", "epiglott", "atelectasis", "pneumothorax", "effusion",
    "nodule", "hypox", "dyspnea", "dyspnoea", "wheez", "sputum",
    "airway", "spiromet", "ventilat", "oxygen", "breath", "drown",
    "cold", "throat", "chest infection", "valley fever", "histoplasmosis",
]

KEEP_COLUMNS = [
    "record_id", "category", "disease_name", "question", "answer",
    "language", "source_name", "source_url", "access_date", "review_status",
    "tier", "content_status", "has_option_prefix", "looks_respiratory", "reject_reason",
]

CONTENT_STATUS = {
    "primary": "unverified_candidate",
    "quarantine": "quarantined_unreviewed",
    "rejected": "rejected",
}

_option_prefix = re.compile(OPTION_PREFIX_PATTERN, re.IGNORECASE)
_resp_pattern = re.compile("|".join(re.escape(t) for t in RESPIRATORY_TERMS), re.IGNORECASE)


def assign_tiers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_primary_source"] = df["source_name"].str.lower().str.contains(PRIMARY_SOURCE_KEYWORD)
    df["has_option_prefix"] = df["answer"].map(lambda a: bool(_option_prefix.match(str(a))))
    df["looks_respiratory"] = [
        bool(_resp_pattern.search(f"{q} {d}")) for q, d in zip(df["question"], df["disease_name"])
    ]
    df["tier"] = "quarantine"
    df.loc[df["reject_reason"] != "", "tier"] = "rejected"
    df.loc[(df["tier"] == "quarantine") & df["is_primary_source"], "tier"] = "primary"
    df["content_status"] = df["tier"].map(CONTENT_STATUS)
    return df


def build_report(df: pd.DataFrame, input_path: str) -> dict:
    return {
        "input_file": input_path,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_rows": int(len(df)),
        "columns": list(df.columns[:10]),
        "detected_languages": detect_languages(df),
        "sources": {k: int(v) for k, v in df["source_name"].value_counts().items()},
        "categories": {k: int(v) for k, v in df["category"].value_counts().items()},
        "tiers": {k: int(v) for k, v in df["tier"].value_counts().items()},
        "reject_reasons": {
            k: int(v) for k, v in df.loc[df["reject_reason"] != "", "reject_reason"].value_counts().items()
        },
        "primary": {
            "unique_diseases": int(df.loc[df["tier"].eq("primary"), "disease_name"].nunique()),
            "with_source_url": int((df.loc[df["tier"].eq("primary"), "source_url"].str.strip() != "").sum()),
            "categories": {
                k: int(v)
                for k, v in df.loc[df["tier"].eq("primary"), "category"].value_counts().items()
            },
        },
        "notes": [
            "primary = rows attributed to Mayo Clinic pages in the uploaded CSV; kept for the knowledge base",
            "quarantine = exam-MCQ explanation rows held out of retrieval",
            "rejected = duplicates, empty questions, or broken answers",
        ],
    }


def write_text_report(report: dict, path: Path) -> None:
    lines = [
        "Dataset Analysis and Cleaning Report",
        "=" * 40,
        f"Input file: {report['input_file']}",
        f"Generated at: {report['generated_at']}",
        "",
        f"Total rows: {report['input_rows']}",
        f"Detected content languages: {report['detected_languages']}",
        "",
        "Sources:",
    ]
    lines += [f"  {k}: {v}" for k, v in report["sources"].items()]
    lines.append("")
    lines.append("Categories (all rows):")
    lines += [f"  {k}: {v}" for k, v in report["categories"].items()]
    lines.append("")
    lines.append(f"Cleaning tiers: {report['tiers']}")
    lines.append(f"Reject reasons: {report['reject_reasons']}")
    lines.append("")
    lines.append(f"Knowledge-base candidates (primary): {report['tiers'].get('primary', 0)}")
    lines.append(f"Unique diseases covered: {report['primary']['unique_diseases']}")
    lines.append(f"Candidates with source URL: {report['primary']['with_source_url']}")
    lines.append("Candidate categories:")
    lines += [f"  {k}: {v}" for k, v in report["primary"]["categories"].items()]
    lines.append("")
    lines.append("Notes:")
    lines += [f"  - {n}" for n in report["notes"]]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(input_path: str, processed_dir: str, outputs_dir: str) -> dict:
    processed = Path(processed_dir)
    outputs = Path(outputs_dir)
    processed.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_path, encoding="utf-8-sig", dtype=str).fillna("")
    df = add_quality_flags(df)
    df = assign_tiers(df)
    for tier, name in [("primary", "primary.csv"), ("quarantine", "quarantine.csv"), ("rejected", "rejected.csv")]:
        df.loc[df["tier"] == tier, KEEP_COLUMNS].to_csv(processed / name, index=False, encoding="utf-8-sig")
    report = build_report(df, input_path)
    (processed / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_text_report(report, outputs / "dataset_report.txt")
    print(f"input={report['input_rows']} tiers={report['tiers']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and tier the respiratory dataset")
    parser.add_argument("--input", required=True)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()
    run(args.input, args.processed_dir, args.outputs_dir)


if __name__ == "__main__":
    main()
