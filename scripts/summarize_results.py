"""Summarize ACT evaluation JSON files into Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def format_summary_row(label: str, summary: dict) -> str:
    sr = summary["success_rate"] * 100.0
    ci_lo, ci_hi = [x * 100.0 for x in summary["success_ci95"]]
    st = summary["stage_reached_rate"]
    s1 = st["1"] * 100.0
    s2 = st["2"] * 100.0
    s3 = st["3"] * 100.0
    s4 = st["4"] * 100.0
    ms = summary["mean_ms_per_step"]
    return (
        f"| {label} | {summary['task']} | {summary['mode']} | {summary['episodes']} | "
        f"{sr:.1f}% | [{ci_lo:.1f}%, {ci_hi:.1f}%] | "
        f"{s1:.0f}% / {s2:.0f}% / {s3:.0f}% / {s4:.0f}% | {ms:.2f} |"
    )


def collect_summaries(outputs_dir: Path) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    for summary_path in sorted(outputs_dir.rglob("summary.json")):
        rel = summary_path.parent.relative_to(outputs_dir).as_posix()
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append((rel, data))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize all evaluation summary.json files.")
    parser.add_argument("--outputs-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--min-episodes", type=int, default=50)
    args = parser.parse_args()

    rows = collect_summaries(args.outputs_dir)
    filtered = [(lbl, d) for lbl, d in rows if int(d.get("episodes", 0)) >= args.min_episodes]

    header = (
        "| Run / Eval | Task | Mode | Episodes | Success | 95% CI | Stages 1/2/3/4 | ms/step |\n"
        "| --- | --- | --- | ---: | ---: | --- | --- | ---: |"
    )
    print(header)
    for lbl, d in filtered:
        print(format_summary_row(lbl, d))


if __name__ == "__main__":
    main()
