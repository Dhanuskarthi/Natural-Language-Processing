"""Verifies that reported numbers in docs and reports match benchmark/results/registry.json."""

import json
import os
import sys


DOC_FILES = [
    "README.md",
    "docs/FINAL_REVIEW.md",
    "docs/REVIEW1.md",
    "reports/report.md",
]


def main() -> int:
    with open("benchmark/results/registry.json", "r", encoding="utf-8") as f:
        registry = json.load(f)

    # Key numbers from registry.json that must appear accurately in every results doc
    expected_tokens = []
    for entry in registry:
        expected_tokens.append(f"{entry['accuracy'] * 100:.2f}%")
        expected_tokens.append(f"{entry['size_mb']:.2f}")
        expected_tokens.append(f"{entry['latency_ms']['bs1']['p50']:.2f}")
        expected_tokens.append(f"{entry['latency_ms']['bs1']['p95']:.2f}")

    # Deduplicate while preserving order
    unique_tokens = list(dict.fromkeys(expected_tokens))

    failed = False
    for doc_path in DOC_FILES:
        if not os.path.exists(doc_path):
            print(f"FAIL: Missing file {doc_path}")
            failed = True
            continue
        with open(doc_path, "r", encoding="utf-8") as f:
            content = f.read()

        missing = [tok for tok in unique_tokens if tok not in content]
        if missing:
            print(f"FAIL: {doc_path} is missing registry values: {missing}")
            failed = True
        else:
            print(f"PASS: {doc_path} matches all {len(unique_tokens)} registry metrics.")

    site_reg_path = "site/data/registry.json"
    if not os.path.exists(site_reg_path):
        print(f"FAIL: Missing file {site_reg_path}")
        failed = True
    else:
        with open(site_reg_path, "r", encoding="utf-8") as f:
            site_registry = json.load(f)
        if site_registry != registry:
            print(f"FAIL: {site_reg_path} does not match benchmark/results/registry.json")
            failed = True
        else:
            print(f"PASS: {site_reg_path} matches benchmark/results/registry.json exactly.")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
