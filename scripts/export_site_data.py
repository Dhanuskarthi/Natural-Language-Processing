"""Exports benchmark/results/registry.json to site/data/registry.json for the static landing page."""

import json
from pathlib import Path


def export_site_data(
    src_path: str = "benchmark/results/registry.json",
    dst_path: str = "site/data/registry.json",
) -> None:
    """Copies registry.json cleanly to site/data/registry.json."""
    src = Path(src_path)
    dst = Path(dst_path)
    data = json.loads(src.read_text(encoding="utf-8"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(data)} models to {dst}")


if __name__ == "__main__":
    export_site_data()
