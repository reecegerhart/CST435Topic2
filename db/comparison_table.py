"""Generate the README comparison tables from SQL.

    python -m db.comparison_table            # print both markdown tables
    python -m db.comparison_table --write    # also update README.md in place

Reads two Supabase views (db/migrations/002_run_comparison.sql):
  * ``activation_comparison`` - the controlled ReLU / GELU / tanh experiment
    (runs that match the baseline in everything except the activation)
  * ``run_comparison``        - every run, with its seed and epoch budget

With --write, each table replaces whatever sits between its pair of markers in
README.md:

    <!-- ACTIVATION_COMPARISON_START -->  ...  <!-- ACTIVATION_COMPARISON_END -->
    <!-- RUN_COMPARISON_START -->         ...  <!-- RUN_COMPARISON_END -->
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from api import db

README = Path(__file__).resolve().parent.parent / "README.md"

ACTIVATION_COLUMNS = [
    ("run_id", "Run"), ("activation", "Activation"), ("hidden_sizes", "Hidden sizes"),
    ("dropout", "Dropout"), ("epochs", "Epochs"), ("seed", "Seed"), ("best_epoch", "Best epoch"),
    ("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
    ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("ece", "ECE"),
]
RUN_COLUMNS = [
    ("run_id", "Run"), ("name", "Config"), ("hidden_sizes", "Hidden sizes"),
    ("activation", "Activation"), ("dropout", "Dropout"), ("epochs", "Epochs"),
    ("seed", "Seed"), ("best_epoch", "Best epoch"),
    ("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
    ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("ece", "ECE"),
]
# (view, order column, columns, marker prefix)
TABLES = [
    ("activation_comparison", "activation", ACTIVATION_COLUMNS, "ACTIVATION_COMPARISON"),
    ("run_comparison", "run_id", RUN_COLUMNS, "RUN_COMPARISON"),
]


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, list):
        return "/".join(str(v) for v in value)
    return str(value)


def build_table(view: str, order: str, columns: list) -> str:
    rows = db.get_client().table(view).select("*").order(order).execute().data
    header = "| " + " | ".join(label for _, label in columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(_fmt(r.get(key)) for key, _ in columns) + " |" for r in rows]
    return "\n".join([header, divider, *body])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="update README.md in place")
    write = parser.parse_args().write
    text = README.read_text(encoding="utf-8") if write else ""
    for view, order, columns, prefix in TABLES:
        table = build_table(view, order, columns)
        print(f"\n## {view}\n{table}")
        if write:
            start, end = f"<!-- {prefix}_START -->", f"<!-- {prefix}_END -->"
            if start not in text or end not in text:
                raise SystemExit(f"Add the {start} / {end} markers to README.md first.")
            pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
            text = pattern.sub(lambda _m: f"{start}\n{table}\n{end}", text)
    if write:
        README.write_text(text, encoding="utf-8")
        print("\nREADME.md updated.")


if __name__ == "__main__":
    main()
