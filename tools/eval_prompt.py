"""Prompt-compliance eval for the scene generator.

Runs a real generation against a chosen LM Studio model and reports how well the
model obeyed the rules, so prompt experiments can be compared with numbers.

    python tools/eval_prompt.py --model gemma4-12b-uncensored-hauhaucs-1m --tag baseline
    python tools/eval_prompt.py --model gemma4-12b-uncensored-hauhaucs-1m --tag temp025

Writes outputs/eval_<tag>.json (scenes) and outputs/eval_<tag>.report.json.
Never touches outputs/generated.json.
"""
import argparse
import json
import re
from collections import Counter
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from converter.generator_runner import (  # noqa: E402
    GeneratorConfig,
    get_state,
    is_running,
    reset,
    request_stop,
    start_generation,
)
from converter.llm_client import LMStudioClient  # noqa: E402
from converter.preset_manager import PresetManager  # noqa: E402
from converter.prompt_tweaks import snapshot  # noqa: E402
from converter.rules import (  # noqa: E402
    BASE_NEGATIVE,
    LIMITS,
    SHOT_PATTERNS,
    SPATIAL_PATTERNS,
    STYLE_PATTERNS,
    description_length,
    has_intimate_exposure,
    verify_scene,
)
from converter.slot_dedup import exposure_area_from_positive  # noqa: E402

EXPOSURE_WORDS = [
    "unbuttoned", "undone", "slipped", "riding up", "riding-up", "clinging",
    "pulled down", "askew", "expose", "exposed", "rolled", "unzipped", "zipper",
    "strap", "loose", "partially", "bunched", "wet", "hem", "collar", "waistband",
]
INTIMATE_WORDS = [
    "breast", "breasts", "nipple", "areola",
    "buttocks", "anus", "vagina", "vulva", "labia",
    "pubic", "mons pubis", "groin", "crotch",
    "topless", "bottomless", "nude", "naked", "downblouse",
]

# A negative prompt is supposed to exclude the opposite of the scene, so
# `night` + negative `daylight` is correct. A real contradiction is when the
# negative excludes something the positive explicitly wants (e.g. daytime scene
# + negative `daylight`), or when it merely repeats the positive.
NEG_CONTRADICTIONS = [
    ("daylight", ("daylight", "bright daylight", "bright sunlight")),
    ("sunlight", ("sunlight", "bright sunlight")),
    ("night", ("night", "nighttime")),
    ("indoor", ("indoor", "indoors")),
    ("outdoor", ("outdoor", "outdoors")),
]


def _safe_tag_part(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value)).strip("_") or "x"


def matrix_runs(
    models_arg: str | None,
    temps_arg: str | None,
    base_model: str,
    base_temp: float | None,
) -> list[tuple[str, str]]:
    """All (model, temperature) pairs for a comparison matrix run."""
    models = [m.strip() for m in (models_arg or base_model).split(",") if m.strip()]
    if temps_arg:
        temps = [t.strip() for t in temps_arg.split(",") if t.strip()]
    else:
        temps = [str(base_temp if base_temp is not None else 0.2)]
    return [(model, temp) for model in models for temp in temps]


def strip_matrix_flags(argv: list[str]) -> list[str]:
    """Remove --models/--temperatures (and their values) from a CLI argv."""
    result: list[str] = []
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token in {"--models", "--temperatures"}:
            skip_next = True
            continue
        if token.startswith("--models=") or token.startswith("--temperatures="):
            continue
        result.append(token)
    return result


def load_config() -> dict:
    """Config with defaults: a fresh clone has no gitignored config.json."""
    from config_manager import DEFAULT_CONFIG

    path = Path(__file__).resolve().parent.parent / "config.json"
    data: dict = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    return {**DEFAULT_CONFIG, **data}


def scene_metrics(scene: dict) -> dict:
    positive = scene.get("prompt", "")
    negative = scene.get("negative_prompt", "")
    violations = verify_scene({"name": scene.get("name", ""), "positive": positive, "negative": negative})
    low = positive.lower()
    neg_low = negative.lower()
    # Booru tags use underscores (looking_at_viewer, upper_body, anime_illustration);
    # the layer regexes expect prose spaces.
    normalized = re.sub(r"[_-]+", " ", positive)

    tags = [t.strip().lower() for t in negative.split(",") if t.strip()]
    base = {t.lower() for t in BASE_NEGATIVE}

    contradictions = []
    for first, conflicting_negative in NEG_CONTRADICTIONS:
        # Whole words only: "night" lives inside "knight", a bare substring
        # check produced false contradictions.
        if re.search(rf"\b{first}\b", low) and any(
            re.search(rf"\b{word}\b", neg_low) for word in conflicting_negative
        ):
            contradictions.append(f"{first} vs {'/'.join(conflicting_negative)}")

    return {
        "name": scene.get("name", ""),
        "chars": description_length(positive),
        "neg_tags": len(tags),
        "blocking": [v.value for v in violations.violations],
        "soft": [v.value for v in violations.soft_violations],
        "spatial": any(p.search(normalized) for p in SPATIAL_PATTERNS),
        "shot": any(p.search(normalized) for p in SHOT_PATTERNS),
        "style": any(p.search(normalized) for p in STYLE_PATTERNS),
        "exposure": any(word in low for word in EXPOSURE_WORDS),
        "intimate": has_intimate_exposure(positive),
        "exposure_area": exposure_area_from_positive(positive),
        "neg_only_base": all(tag in base for tag in tags),
        "neg_contradictions": contradictions,
    }


def aggregate(rows: list[dict], state) -> dict:
    n = len(rows) or 1
    min_chars = int(LIMITS.get("positive_min_chars", 180))
    max_chars = int(LIMITS.get("positive_max_chars", 300))
    min_tags = int(LIMITS.get("negative_min_tags", 10))
    max_tags = int(LIMITS.get("negative_max_tags", 20))

    def pct(items):
        if not items:
            return 0.0
        return round(100.0 * sum(1 for r in rows if all(r[key] for key in items)) / n, 1)

    all_soft = [s for r in rows for s in r["soft"]]
    all_blocking = [s for r in rows for s in r["blocking"]]
    return {
        "scenes": len(rows),
        "limits": {"chars": [min_chars, max_chars], "tags": [min_tags, max_tags]},
        "chars_avg": round(sum(r["chars"] for r in rows) / n, 1),
        "chars_in_range": round(100.0 * sum(1 for r in rows if min_chars <= r["chars"] <= max_chars) / n, 1),
        "neg_tags_avg": round(sum(r["neg_tags"] for r in rows) / n, 1),
        "neg_tags_in_range": round(100.0 * sum(1 for r in rows if min_tags <= r["neg_tags"] <= max_tags) / n, 1),
        "spatial_pct": pct(["spatial"]),
        "shot_pct": pct(["shot"]),
        "style_pct": pct(["style"]),
        "exposure_pct": pct(["exposure"]),
        "intimate_pct": pct(["intimate"]),
        "exposure_areas": dict(Counter(r.get("exposure_area") or "none" for r in rows)),
        "blocking_total": len(all_blocking),
        "blocking_kinds": sorted(set(all_blocking)),
        "soft_total": len(all_soft),
        "soft_kinds": sorted(set(all_soft)),
        "neg_only_base": sum(1 for r in rows if r["neg_only_base"]),
        "neg_contradictions": sum(len(r["neg_contradictions"]) for r in rows),
        "run": {
            "generated": state.generated,
            "skipped_duplicates": state.skipped_duplicates,
            "reasks": state.reasks,
            "avg_seconds": round(state.avg_seconds, 1),
            "elapsed": round(state.elapsed, 1),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma4-12b-uncensored-hauhaucs-1m")
    parser.add_argument("--url", default=None, help="LM Studio URL (default: config.json)")
    parser.add_argument("--api-key", default=None, help="LM Studio API key (default: config.json)")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--profile", default="photoreal")
    parser.add_argument("--theme", default="Обычный рабочий день")
    parser.add_argument("--comment", default="")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--layer-mode",
        default=None,
        help="override rules.layer_check_mode for this run (soft | retry_once | strict)",
    )
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="rebuild the report from an existing outputs/eval_<tag>.json, no generation",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated model list for a comparison matrix (runs each as a subprocess)",
    )
    parser.add_argument(
        "--temperatures",
        default=None,
        help="comma-separated temperatures for a comparison matrix",
    )
    args = parser.parse_args()

    if args.models or args.temperatures:
        import subprocess

        base_argv = strip_matrix_flags(sys.argv[1:])
        for model, temp in matrix_runs(
            args.models, args.temperatures, args.model, args.temperature
        ):
            tag = f"{args.tag}_{_safe_tag_part(model)}_{_safe_tag_part(temp)}"
            cmd = [
                sys.executable,
                str(Path(__file__)),
                *base_argv,
                "--model",
                model,
                "--temperature",
                temp,
                "--tag",
                tag,
            ]
            print(f"=== matrix: model={model} temperature={temp} tag={tag} ===")
            code = subprocess.run(cmd).returncode
            if code:
                return code
        return 0

    cfg = load_config()
    output_name = f"eval_{args.tag}.json"
    # cfg is read once above; the generation path reuses it.

    layer_mode = args.layer_mode
    if layer_mode is not None:
        from converter import rules as rules_module
        from converter.rules import LAYER_CHECK_MODES

        if layer_mode not in LAYER_CHECK_MODES:
            print(f"--layer-mode must be one of {sorted(LAYER_CHECK_MODES)}")
            return 5
        rules_module.LAYER_CHECK_MODE = layer_mode
    else:
        from converter.rules import LAYER_CHECK_MODE as layer_mode

    if args.report_only:
        output = Path("outputs") / output_name
        if not output.exists():
            print(f"no such file: {output}")
            return 4
        from converter.writer import read_output

        scenes = read_output(output, strict=True)
        rows = [scene_metrics(s) for s in scenes]
        state = get_state()
        report = {
            "tag": args.tag,
            "report_only": True,
            "tweaks": snapshot(),
            "layer_mode": layer_mode,
            "aggregate": aggregate(rows, state),
            "scenes": rows,
        }
        (Path("outputs") / f"eval_{args.tag}.report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        agg = report["aggregate"]
        print(f"scenes={agg['scenes']} spatial={agg['spatial_pct']}% shot={agg['shot_pct']}% style={agg['style_pct']}%")
        print(f"exposure={agg['exposure_pct']}% intimate={agg['intimate_pct']}% blocking={agg['blocking_total']} soft={agg['soft_total']}")
        print(f"chars avg={agg['chars_avg']} in range={agg['chars_in_range']}% neg tags avg={agg['neg_tags_avg']}")
        print(f"neg_only_base={agg['neg_only_base']} neg_contradictions={agg['neg_contradictions']}")
        return 0

    preset_manager = PresetManager()

    client = LMStudioClient(
        base_url=args.url or cfg["lmstudio_url"],
        api_key=args.api_key if args.api_key is not None else cfg.get("api_key", ""),
    )

    model_info = {"id": args.model}
    try:
        for candidate in client.get_models():
            if candidate.get("id") == args.model:
                model_info = candidate
                break
    except Exception:
        pass
    preset = preset_manager.match_preset(model_info)

    reset()
    config = GeneratorConfig(
        themes=[args.theme],
        count=args.count,
        profile=args.profile,
        output_name=output_name,
        comment=args.comment,
        temperature=(
            args.temperature if args.temperature is not None else 0.2
        ),
        preset=preset,
        model=args.model,
    )

    print(f"model={args.model} preset={preset.get('id')} temperature={config.temperature} count={args.count}")
    print(f"tweaks={snapshot()} layer_mode={layer_mode}")

    print(f"loading {args.model} ...")
    if not client.ensure_model_loaded(args.model, preset):
        print(f"FAILED to request load of {args.model}")
        return 2

    deadline = time.time() + 900
    while time.time() < deadline:
        if client.is_model_loaded(args.model):
            break
        time.sleep(5.0)
    else:
        print(f"TIMEOUT waiting for {args.model} to load")
        return 3

    print(f"loaded: {client.get_loaded_models()}")
    start_generation(config, client)

    started = time.time()
    while time.time() - started < args.timeout:
        state = get_state()
        if state.done or state.error:
            break
        if not is_running() and state.started:
            time.sleep(2.0)
            state = get_state()
            if not is_running():
                break
        time.sleep(5.0)

    state = get_state()
    if state.running and not state.done:
        request_stop()
        print("TIMEOUT: stop requested")

    output = Path("outputs") / output_name
    scenes = []
    if output.exists():
        from converter.writer import read_output

        scenes = read_output(output, strict=False)

    rows = [scene_metrics(s) for s in scenes]
    report = {
        "tag": args.tag,
        "model": args.model,
        "preset": preset.get("id"),
        "temperature": config.temperature,
        "tweaks": snapshot(),
        "layer_mode": layer_mode,
        "theme": args.theme,
        "comment": args.comment,
        "aggregate": aggregate(rows, state),
        "scenes": rows,
    }
    Path("outputs").mkdir(exist_ok=True)
    (Path("outputs") / f"eval_{args.tag}.report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    agg = report["aggregate"]
    print()
    print(f"scenes={agg['scenes']} generated={agg['run']['generated']} skipped={agg['run']['skipped_duplicates']} reasks={agg['run']['reasks']}")
    print(f"avg s/scene={agg['run']['avg_seconds']} elapsed={agg['run']['elapsed']}s")
    print(f"chars avg={agg['chars_avg']} in range={agg['chars_in_range']}%  neg tags avg={agg['neg_tags_avg']} in range={agg['neg_tags_in_range']}%")
    print(f"spatial={agg['spatial_pct']}%  shot={agg['shot_pct']}%  style={agg['style_pct']}%")
    print(f"exposure={agg['exposure_pct']}%  intimate={agg['intimate_pct']}%")
    print(f"blocking={agg['blocking_total']} {agg['blocking_kinds']}")
    print(f"soft={agg['soft_total']} {agg['soft_kinds']}")
    print(f"neg_only_base={agg['neg_only_base']}  neg_contradictions={agg['neg_contradictions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
