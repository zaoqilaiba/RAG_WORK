"""Generate evaluation figures from reports/retrieval_metrics.json.

Thin wrapper around src.eval.figures; the same figures are also produced
automatically at the end of `eval-retrieval`.

Usage: python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

from src.eval.figures import generate_all


def main() -> None:
    data = json.loads(Path("reports/retrieval_metrics.json").read_text(encoding="utf-8"))
    for path in generate_all(data, "reports/figures"):
        print("wrote", path)


if __name__ == "__main__":
    main()
