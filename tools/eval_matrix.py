"""Eval matrix runner: model × temperature × layer-mode.

Runs tools/eval_prompt.py as a subprocess for every combination so each run
gets a fresh process/state and its own outputs/eval_<tag>.report.json.

    python tools/eval_matrix.py --models model-a,model-b \
        --temperatures 0.2,0.5 --layer-modes soft,retry_once \
        --count 10 --profile nsfw --tag matrix
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def safe_part(value) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value)).strip("_") or "x"


def build_runs(models: list[str], temperatures: list[str], layer_modes: list[str], base_tag: str) -> list[dict]:
    runs = []
    for model in models:
        for temperature in temperatures:
            for layer_mode in layer_modes:
                runs.append(
                    {
                        "model": model,
                        "temperature": temperature,
                        "layer_mode": layer_mode,
                        "tag": f"{base_tag}_{safe_part(model)}_{safe_part(temperature)}_{safe_part(layer_mode)}",
                    }
                )
    return runs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True)
    parser.add_argument("--temperatures", default="0.2")
    parser.add_argument("--layer-modes", default="soft")
    parser.add_argument("--tag", default="matrix")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--profile", default="photoreal")
    parser.add_argument("--theme", default="Обычный рабочий день")
    parser.add_argument("--comment", default="")
    parser.add_argument("--url", default=None)
    parser.add_argument("--dry-list", action="store_true", help="print the matrix and exit")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    temperatures = [t.strip() for t in args.temperatures.split(",") if t.strip()]
    layer_modes = [m.strip() for m in args.layer_modes.split(",") if m.strip()]
    runs = build_runs(models, temperatures, layer_modes, args.tag)
    if args.dry_list:
        for run in runs:
            print(run)
        return 0

    eval_script = Path(__file__).resolve().parent / "eval_prompt.py"
    for run in runs:
        cmd = [
            sys.executable,
            str(eval_script),
            "--model",
            run["model"],
            "--temperature",
            run["temperature"],
            "--layer-mode",
            run["layer_mode"],
            "--tag",
            run["tag"],
            "--count",
            str(args.count),
            "--profile",
            args.profile,
            "--theme",
            args.theme,
            "--comment",
            args.comment,
        ]
        if args.url:
            cmd += ["--url", args.url]
        print(f"=== matrix run: {run} ===")
        code = subprocess.run(cmd).returncode
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
