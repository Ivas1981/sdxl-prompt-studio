"""Compare every saved prompt eval into one table.

Reads outputs/eval_*.report.json (written by tools/eval_prompt.py) and rewrites
outputs/eval_comparison.txt, newest run last.

    python tools/eval_compare.py           # rebuild outputs/eval_comparison.txt
    python tools/eval_compare.py --stdout  # also print here
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
COMPARISON = OUTPUTS / "eval_comparison.txt"

METRICS = [
    ("style_pct", "style %"),
    ("shot_pct", "shot %"),
    ("spatial_pct", "spatial %"),
    ("exposure_pct", "exposure %"),
    ("intimate_pct", "intimate %"),
    ("chars_in_range", "chars ok %"),
    ("neg_tags_in_range", "tags ok %"),
]

TRIMMED = {
    "missing_style_layer": "style",
    "missing_shot_layer": "shot",
    "missing_spatial_layer": "spatial",
}


def _cfg(tweaks: dict, temperature: float) -> str:
    """Flag column: a flag counts as ON only when it differs from its default.

    Defaults come from `converter.prompt_tweaks.DEFAULTS`, so the baseline
    behaviour never shows up as an active experiment.
    """
    from converter.prompt_tweaks import DEFAULTS

    sampling = {"temperature", "repeat_penalty"}

    def _is_on(key: str, value) -> bool:
        if key not in DEFAULTS:
            return bool(value)
        return value != DEFAULTS[key]

    on = [k for k, v in sorted(tweaks.items()) if k not in sampling and _is_on(k, v)]
    temp = temperature if temperature is not None else 0.2
    flags = "+".join(on) if on else "baseline"
    return f"temp {temp} {flags}"


def _cell(other: str, width: int) -> str:
    return str(other)[:width]


def load_reports() -> list:
    rows = []
    for path in sorted(OUTPUTS.glob("eval_*.report.json"), key=lambda p: p.stat().st_mtime):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(report, dict) or not report.get("aggregate"):
            continue
        agg = report["aggregate"]
        run = agg.get("run", {})
        soft = [TRIMMED.get(k, k) for k in agg.get("soft_kinds", [])]
        rows.append({
            "tag": report.get("tag", path.stem),
            "cfg": _cfg(report.get("tweaks", {}), report.get("temperature")),
            "mode": report.get("layer_mode") or "soft",
            "style": agg.get("style_pct", 0.0),
            "shot": agg.get("shot_pct", 0.0),
            "spatial": agg.get("spatial_pct", 0.0),
            "exposure": agg.get("exposure_pct", 0.0),
            "intimate": agg.get("intimate_pct", 0.0),
            "chars_ok": agg.get("chars_in_range", 0.0),
            "tags_ok": agg.get("neg_tags_in_range", 0.0),
            "contradictions": agg.get("neg_contradictions", 0),
            "soft": agg.get("soft_total", 0),
            "soft_kinds": ",".join(soft) if soft else "-",
            "blocking": agg.get("blocking_total", 0),
            "avg_s": run.get("avg_seconds", 0.0),
            "scenes": agg.get("scenes", 0),
        })
    return rows


def render(rows: list) -> str:
    header = ["tag", "config", "mode"] + [label for _, label in METRICS] + [
        "neg contradict", "soft", "soft kinds", "blocking", "avg s/scene", "scenes",
    ]
    tag_w = max([len(header[0])] + [len(r["tag"]) for r in rows])
    cfg_w = max([len(header[1])] + [len(r["cfg"]) for r in rows])
    mode_w = max([len(header[2])] + [len(str(r["mode"])) for r in rows])
    widths = [tag_w, cfg_w, mode_w] + [9] * len(METRICS) + [13, 5, 22, 8, 11, 6]

    def line(cells: list) -> str:
        out = []
        for value, width in zip(cells, widths):
            out.append(_cell(value, width).ljust(width))
        return "  ".join(out).rstrip()

    text = [line(header), line(["-" * w for w in widths])]
    for row in rows:
        shown = [
            row["tag"], row["cfg"], str(row["mode"]),
            f'{row["style"]:.0f}', f'{row["shot"]:.0f}', f'{row["spatial"]:.0f}',
            f'{row["exposure"]:.0f}', f'{row["intimate"]:.0f}',
            f'{row["chars_ok"]:.0f}', f'{row["tags_ok"]:.0f}',
            str(row["contradictions"]), str(row["soft"]), row["soft_kinds"],
            str(row["blocking"]), f'{row["avg_s"]:.0f}', str(row["scenes"]),
        ]
        text.append(line(shown))
    return "\n".join(text) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved prompt evals")
    parser.add_argument("--stdout", action="store_true", help="print the table too")
    args = parser.parse_args()

    rows = load_reports()
    if not rows:
        print("no eval reports found in outputs/")
        return

    table = render(rows)
    COMPARISON.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON.write_text(table, encoding="utf-8")
    if args.stdout:
        print(table)
    print(f"{len(rows)} runs -> {COMPARISON}")


if __name__ == "__main__":
    main()
