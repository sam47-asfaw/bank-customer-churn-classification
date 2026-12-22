"""Build docs/index.html: one file holding the page, the scorer and the model.

    python -m churn.build_demo
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).with_name("web")
OUTPUT = ROOT / "docs" / "index.html"


def build():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    page = (WEB / "page.html").read_text()
    parts = {
        "/*SCORER*/": (WEB / "scorer.js").read_text(),
        "/*MODEL*/": Path(__file__).with_name("model.json").read_text().strip(),
        "/*METRICS*/": json.dumps(metrics["test"]),
    }
    for marker, content in parts.items():
        if page.count(marker) != 1:
            raise ValueError(f"page.html must contain {marker} exactly once")
        page = page.replace(marker, content)
    OUTPUT.write_text(page)


if __name__ == "__main__":
    build()
