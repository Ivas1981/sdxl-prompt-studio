"""Background scene generator.

Mirrors `generation_runner` (worker thread + stop + incremental write) but
invents scenes instead of converting them, and enforces slot uniqueness:
a scene whose (role, action, place) matches an existing one is regenerated,
and dropped after MAX_ATTEMPTS tries.
"""

import contextlib
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from converter.layer_repair import (
    ensure_negative_specificity as repair_negative_specificity,
    ensure_role_in_positive,
    finalize_scene,
    fix_exposure_anatomy,
    remove_negative_contradictions,
    repair_positive_layers,
    rewrite_world_conflict,
)
from converter.pipeline import (
    GenerationStopped,
    _build_positive,
    _resolve_name,
    process_scenes,
)
from converter.writer import (
    OutputCorruptionError,
    calculate_input_hash,
    get_output_path,
    max_scene_number,
    read_output,
    reset_output,
    save_progress,
)
from converter.preprocessing import sanitize_negative
from converter.profiles import build_generator_prompt, get_profile
from converter.response_parser import parse_marked_response
from converter.rules import check_banned_words, clean_comment
from converter.schema import InputScene, scene_to_dict
from converter.slot_dedup import (
    EXPOSURE_RECENT_WINDOW,
    RECENT_SLOTS_IN_CONTEXT,
    SceneSlots,
    SlotLedger,
    exposure_area_from_positive,
    exposure_areas_from_positive,
    exposure_method_from_positive,
    is_repeat_exposure_method,
    name_theme_from_slots,
    normalize_slot,
    outfit_from_positive,
    similarity,
    slots_from_name,
)
from converter.verification import verify_scene
from . import activity
from . import rules as rules_module
from .rules import PLACEHOLDER_START, build_violations_message

MAX_ATTEMPTS = 3

_executor = ThreadPoolExecutor(max_workers=1)
_lock = threading.Lock()
_stop_event = threading.Event()
_generation = 0
RESET_TIMEOUT = 5.0

_PLACE_FOCUS_OPTIONS = [
    ("a photo studio with seamless backdrops, midday", "soft diffused light from a large front window"),
    ("a backstage area with clothing racks, evening", "warm overhead spotlights from above"),
    ("a hotel room with a vanity mirror, morning", "warm sunlight from a window on the right"),
    ("a bedroom with soft curtains, dawn", "soft morning light from the left"),
    ("a shop fitting area with mirrors, midday", "bright overhead light from the ceiling"),
    ("a theatre dressing room, evening", "warm bulbs around a vanity mirror"),
    ("a rooftop at dusk", "orange light from the setting sun from the side"),
    ("a carnival backstage, daytime", "bright sunlight streaming from the side"),
    ("a cafe with large windows, morning", "sunlight streaming from the right side"),
    ("a library aisle, afternoon", "soft sunlight streaming from a high window from the left"),
    ("a museum hall, midday", "cool skylight from above"),
    ("a train station platform, evening", "cold fluorescent light from overhead"),
]

_METHOD_FOCUS_LABELS = {
    "fastening_open": "an open, unbuttoned or unzipped garment",
    "strap_slip": "a slipped strap or off-shoulder neckline",
    "neckline_lowered": "a pulled-down neckline or collar",
    "pulled_aside": "fabric pulled or held aside",
    "torn_seam": "a torn or ripped seam",
    "wet_fabric": "wet, clinging fabric",
    "other": "any other everyday exposure",
}


def _theme_requires_override(themes: list[str]) -> bool:
    """True only when the theme explicitly pins a location/outfit.

    A broad theme ("cosplay try-on") must NOT override the anti-repeat lists:
    doing so tells the model that repeating the first dressing room is required
    by the theme, which is what caused 9/10 scenes to be skipped.
    """
    text = " ".join(themes or []).lower()
    return any(
        marker in text
        for marker in (
            "always in",
            "always at",
            "same location",
            "same room",
            "same place",
            "only in",
            "only at",
            "fixed location",
            "one location",
            "never leaves",
            # Russian themes are first-class in this app.
            "всегда в",
            "всегда на",
            "одна комната",
            "одно место",
            "одна локация",
            "только в",
            "только на",
            "фиксированная локация",
            "не покидает",
        )
    )


def _choose_place_focus(ledger: SlotLedger) -> tuple[str, str]:
    """Pick a location/light pair not used recently, to force per-scene variety."""
    used = [normalize_slot(s.place) for s in ledger.recent() if s.place]
    for option in _PLACE_FOCUS_OPTIONS:
        candidate = normalize_slot(option[0])
        if candidate in used:
            continue
        if any(similarity(candidate, u) >= 0.7 for u in used):
            continue
        return option
    return _PLACE_FOCUS_OPTIONS[0]


def _is_place_repeat(place: str, ledger: SlotLedger) -> bool:
    norm = normalize_slot(place)
    if not norm:
        return False
    return any(
        similarity(norm, normalize_slot(s.place)) >= 0.85
        for s in ledger.recent(EXPOSURE_RECENT_WINDOW)
        if s.place
    )


def _override_place(
    positive: str,
    old_place: str,
    new_place: str,
    new_light: str,
) -> str:
    """Replace a repeated place (and its light) with the focus pair."""
    if old_place and old_place.lower() in positive.lower():
        positive = re.sub(
            re.escape(old_place), new_place, positive, count=1, flags=re.I
        )
    light_re = re.compile(
        r"[^,]*\b(?:light|lighting|sunlight|lamplight|glow|spotlight|neon|candle|daylight|moonlight)\b[^,]*",
        re.I,
    )
    if light_re.search(positive):
        positive = light_re.sub(new_light, positive, count=1)
    elif new_light:
        positive = f"{positive}, {new_light}"
    return re.sub(r",\s*", ", ", positive)


@dataclass
class GeneratorConfig:
    themes: list[str] = field(default_factory=list)
    count: int = 10
    profile: str = "nsfw"
    output_name: str = "generated.json"
    comment: str = ""
    continue_file: bool = False
    temperature: float = 0.2
    preset: dict = field(default_factory=dict)
    model: str = ""
    reask_environment: bool = True
    reask_light: bool = True
    reask_exposure_area: bool = True
    reask_outfit: bool = True


@dataclass
class GeneratorState:
    running: bool = False
    started: bool = False
    done: bool = False
    stopped: bool = False
    error: Optional[str] = None
    mode: str = "conversion"

    requested: int = 0
    generated: int = 0
    skipped_duplicates: int = 0
    failed_checks: int = 0
    processing: int = 0
    reasks: int = 0
    # Conversion-mode aggregates (audit: scene_to_dict drops _source, so the
    # results panel could not recover these from the output file).
    lora_dropped_total: int = 0
    failed_checks_total: int = 0

    last_name: str = ""
    last_attempts: int = 0
    elapsed: float = 0.0
    avg_seconds: float = 0.0
    conversion_avg_seconds: float = 0.0
    generation_avg_seconds: float = 0.0
    scene_times: list[float] = field(default_factory=list)
    last_scene_seconds: float = 0.0
    started_at: float = 0.0
    current_scene_started: float = 0.0
    model_load_seconds: float = 0.0
    output_name: str = ""
    preview: list[dict] = field(default_factory=list)

    # Conversion-mode fields (mirror of the old root generator_runner).
    loading_model: bool = False
    model_ready: bool = False
    model: str = ""
    total: int = 0
    processed: int = 0
    last_scene: str = ""
    results: list = field(default_factory=list)

    @property
    def completed(self) -> int:
        # Generation counts generated+skipped_duplicates; conversion counts processed.
        return max(self.processed, self.generated + self.skipped_duplicates)

    @property
    def total_count(self) -> int:
        return self.requested or self.total

    @property
    def attempts(self) -> int:
        return self.generated + self.skipped_duplicates

    @property
    def progress(self) -> float:
        total = self.total_count
        return (self.completed / total) if total else 0.0

    @property
    def eta_seconds(self) -> float:
        remaining = max(0, self.total_count - self.completed)
        samples = self.scene_times[-10:]
        if samples:
            ordered = sorted(samples)
            average = ordered[len(ordered) // 2]
        else:
            average = self.avg_seconds
        if not average:
            return 0.0
        eta = remaining * average
        if self.current_scene_started:
            current = max(0.0, time.monotonic() - self.current_scene_started)
            eta = max(0.0, eta - current)
        return eta

    @property
    def current_scene_elapsed(self) -> float:
        if not self.current_scene_started:
            return 0.0
        return max(0.0, time.monotonic() - self.current_scene_started)

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at and self.running:
            return max(0.0, time.monotonic() - self.started_at)
        return self.elapsed

    @property
    def is_active(self) -> bool:
        return self.running and not self.done


_state = GeneratorState()
_future: Optional[Future] = None


def get_state() -> GeneratorState:
    with _lock:
        return _state


def is_running() -> bool:
    return get_state().running and not get_state().done


def request_stop() -> None:
    logger.info("Generator stop requested")
    _stop_event.set()


def reset(timeout: float = RESET_TIMEOUT) -> bool:
    """Stop the previous worker before starting a clean state.

    The old implementation replaced `_state`/`_future` and cleared the stop
    event while the worker was still running in the single-thread executor:
    the stale worker kept writing into the new state and the next run queued
    behind it. Now the stop flag is set, the future is cancelled/awaited (up to
    `timeout`), and only a worker that actually finished is discarded. When the
    timeout expires the old state is kept visible and its stop flag stays set so
    a new run cannot be queued behind a stuck one.
    """
    global _state, _future, _generation
    with _lock:
        old_future = _future
        old_state = _state

    _stop_event.set()
    if old_future is not None and not old_future.done():
        old_future.cancel()
        try:
            old_future.result(timeout=timeout)
        except Exception:
            pass

    finished = old_future is None or old_future.done()
    with _lock:
        if finished:
            _generation += 1
            _state = GeneratorState()
            _future = None
        else:
            _state = old_state
            _future = old_future
    if finished:
        _stop_event.clear()
    return finished


def clear_stop() -> None:
    _stop_event.clear()


def should_stop() -> bool:
    return _stop_event.is_set()


def start_conversion(
    scenes: list,
    output_name: str,
    comment: str,
    profile: str,
    client,
    preset: dict,
    model: str,
    resume_index: int = 0,
    continue_file: bool = False,
    max_concurrency: int = 1,
    reask_environment: bool = True,
    reask_light: bool = True,
    reask_exposure_area: bool = True,
    reask_outfit: bool = True,
) -> bool:
    """Launch scene *conversion* in a worker thread (the "Конвертер" tab).

    New scenes are appended to the output file by `pipeline.process_scenes`; only a
    fresh run (`continue_file=False`) truncates the file first. With `continue_file=True`
    the existing output is kept and new scenes are written after it.
    """
    global _state, _future, _generation

    with _lock:
        if _state.running and not _state.done:
            return False
        if not activity.acquire("generator", "конвертер", model):
            logger.warning(f"Conversion rejected: {activity.describe()}")
            return False
        _generation += 1
        _state = GeneratorState(
            running=True,
            started=True,
            total=len(scenes),
            model=model,
            output_name=output_name,
            mode="conversion",
        )
        _future = None

    _stop_event.clear()
    input_hash = calculate_input_hash(scenes)
    output_path = get_output_path(output_name)

    # Read-only here: the existing file must survive a failed model load.
    existing_records = read_output(output_path, strict=False)
    existing_count = len(existing_records)
    existing_names = [
        record.get("name", "")
        for record in existing_records
        if isinstance(record, dict)
    ]
    output_offset = (
        max_scene_number(existing_names)
        if continue_file and resume_index <= 0
        else 0
    )
    force_number = bool(continue_file and resume_index <= 0)

    def _worker() -> None:
        processed = resume_index
        effective_resume = resume_index

        def _on_scene_done(idx: int, result, seconds: float = 0.0) -> None:
            nonlocal processed
            processed = idx + 1
            with _lock:
                _state.processed = processed
                _state.last_scene = result.name
                if seconds > 0:
                    _state.scene_times.append(seconds)
                    _state.last_scene_seconds = seconds
                    recent = _state.scene_times[-10:]
                    ordered = sorted(recent)
                    _state.avg_seconds = ordered[len(ordered) // 2]
                    _state.conversion_avg_seconds = _state.avg_seconds
                src = result._source if isinstance(result._source, dict) else {}
                _state.lora_dropped_total += int(src.get("dropped_lora_count") or 0)
                if result.failed_checks:
                    _state.failed_checks_total += 1

        try:
            with _lock:
                _state.loading_model = True

            load_started = time.monotonic()
            loaded = client.get_loaded_models()
            if any(m["id"] == model for m in loaded):
                logger.info(f"Model {model} already loaded")
            else:
                for inst in loaded:
                    if inst["id"] != model:
                        client.unload_model(inst["instance_id"])
                if not client.ensure_model_loaded(model, preset):
                    raise RuntimeError(f"Не удалось загрузить модель «{model}» в LM Studio")

            if effective_resume > 0 and existing_count < effective_resume:
                logger.warning(
                    f"Resume index {effective_resume} is beyond the {existing_count} "
                    "scenes in the output file; restarting the run"
                )
                effective_resume = 0

            if effective_resume <= 0 and not continue_file:
                reset_output(output_name)
                save_progress(input_hash, [], False, output_name)

            with _lock:
                _state.loading_model = False
                _state.model_ready = True
                _state.model_load_seconds = time.monotonic() - load_started
                _state.started_at = time.monotonic()

            from .async_runner import run as run_async

            results = run_async(
                process_scenes(
                    scenes=scenes,
                    output_name=output_name,
                    comment=comment,
                    profile=profile,
                    client=client,
                    preset=preset,
                    model=model,
                    on_scene_done=_on_scene_done,
                    resume_index=effective_resume,
                    should_stop=should_stop,
                    input_hash=input_hash,
                    output_offset=output_offset,
                    force_number=force_number,
                    max_concurrency=max_concurrency,
                    reask_environment=reask_environment,
                    reask_light=reask_light,
                    reask_exposure_area=reask_exposure_area,
                    reask_outfit=reask_outfit,
                )
            )

            full_output = read_output(output_path, strict=False)
            with _lock:
                end = time.monotonic()
                _state.elapsed = end - (_state.started_at or end)
                _state.results = full_output or results
                _state.processed = processed if effective_resume > 0 else len(scenes)
                _state.stopped = _stop_event.is_set()
                _state.done = True
                _state.running = False

            logger.info(
                f"Conversion finished: {len(results)}/{len(scenes)} scenes"
                + (" (stopped by user)" if _state.stopped else "")
            )

        except GenerationStopped:
            partial = _read_partial_output(output_path)
            with _lock:
                _state.elapsed = time.monotonic() - (_state.started_at or time.monotonic())
                _state.stopped = True
                _state.done = True
                _state.running = False
                _state.results = partial
            logger.warning("Conversion stopped; partial output preserved")

        except Exception as e:
            logger.error(f"Conversion failed: {e}")
            partial = _read_partial_output(output_path)
            with _lock:
                _state.elapsed = time.monotonic() - (_state.started_at or time.monotonic())
                _state.loading_model = False
                _state.error = str(e)
                _state.done = True
                _state.running = False
                _state.results = partial

        finally:
            activity.release("generator")

    try:
        _future = _executor.submit(_worker)
    except Exception:
        activity.release("generator")
        raise
    return True


def _read_partial_output(output_path: Path) -> list:
    """Recover rows committed to disk before a stop or an error."""
    try:
        return [
            scene_to_dict(record)
            for record in read_output(output_path, strict=True)
            if isinstance(record, dict)
        ]
    except OutputCorruptionError:
        logger.error(f"Partial output {output_path} is corrupted and cannot be read")
        return []


def _existing_names(output_path: Path) -> list[str]:
    return [
        record.get("name", "")
        for record in read_output(output_path, strict=False)
        if isinstance(record, dict)
    ]


def detect_interrupted_generation(output_name: str) -> Optional[dict]:
    """Describe an earlier generation on the same output file, if any.

    A generation has no .progress.json (unlike the converter): its resume
    traces are the appended scenes in the output plus the slots sidecar. The
    UI uses this to offer "continue" before a fresh run overwrites the file.
    """
    from .slot_dedup import SlotLedger

    path = get_output_path(output_name)
    if not path.exists():
        return None

    names = _existing_names(path)
    if not names:
        return None

    try:
        ledger = SlotLedger(output_name=output_name)
        ledger.load(fallback_names=names)
        known_slots = len(ledger._known)
    except Exception:
        known_slots = 0

    return {
        "path": str(path),
        "scene_count": len(names),
        "last_number": max_scene_number(names),
        "known_slots": known_slots,
    }


def start_generation(config: GeneratorConfig, client) -> bool:
    global _state, _future, _generation

    if config.count < 1:
        logger.error(f"Generator count must be >= 1, got {config.count}")
        return False

    with _lock:
        if _state.running and not _state.done:
            logger.warning(
                "start_generation rejected: a run is already active "
                f"(scene {_state.processing}/{_state.total})"
            )
            return False
        if not activity.acquire("generator", "генератор", config.model):
            logger.warning(f"Generation rejected: {activity.describe()}")
            return False
        _generation += 1
        _state = GeneratorState(
            running=True,
            started=True,
            requested=config.count,
            output_name=config.output_name,
            model=config.model,
            mode="generation",
        )
        _future = None

    _stop_event.clear()
    output_path = get_output_path(config.output_name)

    themes_text = ", ".join(config.themes) if config.themes else "invented per scene"
    comment_text = config.comment.strip()[:120] or "-"
    logger.info(
        f"Generator start: model={config.model or '<current>'}, profile={config.profile}, "
        f"count={config.count}, output={output_path.name}, themes={themes_text}, "
        f"comment={comment_text!r}"
    )

    def _worker() -> None:
        ledger = SlotLedger(output_name=config.output_name)
        if config.continue_file:
            existing = _existing_names(output_path)
            ledger.load(fallback_names=existing)
        # A fresh run starts with an empty ledger on purpose: the sidecar keeps
        # slots from every earlier run, and its LOCATIONS/OUTFITS "avoid" lists
        # then contradict the new theme ("home photos" vs "avoid bedroom,
        # kitchen, apartment"), which the model resolves against the theme.
        # In "continue" mode the sidecar is loaded above, so accumulation and
        # numbering continuity are unaffected.

        scene_times: list[float] = []
        run_started = time.time()

        try:
            model = config.model or client.get_current_model() or ""
            config.model = model
            with _lock:
                _state.loading_model = True
                _state.model = model

            loaded = client.get_loaded_models()
            if not model:
                raise RuntimeError("Модель не выбрана и ни одна модель не загружена")
            if not any(instance["id"] == model for instance in loaded):
                for instance in loaded:
                    if instance["id"] != model:
                        client.unload_model(instance["instance_id"])
                if not client.ensure_model_loaded(model, config.preset):
                    raise RuntimeError(f"Не удалось загрузить модель «{model}» в LM Studio")
            with _lock:
                _state.loading_model = False
                _state.model_ready = True
                _state.model_load_seconds = time.time() - run_started
                _state.started_at = time.monotonic()

            # Only now may the old output be removed: a failed model load must
            # not destroy the previous generated set.
            if not config.continue_file:
                reset_output(config.output_name)
                with contextlib.suppress(OSError):
                    ledger.slots_path.unlink()

            # max_scene_number handles both the legacy 3-digit and the current
            # 4-digit prefixes; a 3-digit-only regex here restarted numbering
            # at 0001 in continue mode.
            next_number = max_scene_number(_existing_names(output_path)) if config.continue_file else 0

            for i in range(config.count):
                if _stop_event.is_set():
                    raise GenerationStopped(f"Stopped after {_state.generated} scenes")

                theme = config.themes[i % len(config.themes)] if config.themes else None
                started = time.monotonic()
                with _lock:
                    _state.current_scene_started = started

                accepted, slots, attempts_used = _generate_one_scene(
                    client=client,
                    config=config,
                    ledger=ledger,
                    theme=theme,
                    number=next_number + 1,
                )

                scene_seconds = time.monotonic() - started
                with _lock:
                    _state.current_scene_started = 0.0
                    _state.scene_times.append(scene_seconds)
                    _state.last_scene_seconds = scene_seconds
                    recent = _state.scene_times[-10:]
                    ordered = sorted(recent)
                    _state.avg_seconds = ordered[len(ordered) // 2]
                    _state.generation_avg_seconds = _state.avg_seconds

                if accepted is None:
                    with _lock:
                        _state.skipped_duplicates += 1
                    logger.info(f"Scene #{i + 1}: skipped (duplicate slots after {attempts_used} tries)")
                    continue

                next_number += 1
                scene_times.append(scene_seconds)

                with _lock:
                    _state.generated += 1
                    _state.reasks += max(0, attempts_used - 1)
                    _state.last_name = accepted["name"]
                    _state.last_attempts = attempts_used
                    _state.preview.append(
                        {
                            "name": accepted["name"],
                            "role": slots.role,
                            "action": slots.action,
                            "place": slots.place,
                            "prompt": accepted["prompt"],
                            "negative_prompt": accepted["negative_prompt"],
                            "violations": accepted.get("violations", {}),
                            "soft_violations": accepted.get("soft_violations", []),
                        }
                    )
                    if accepted.get("violations"):
                        _state.failed_checks += 1

                scene_violations = accepted.get("violations") or []
                logger.info(
                    f"Generated {_state.generated}/{config.count}: {accepted['name']} "
                    f"({attempts_used} attempt(s))"
                    + (f" — violations: {', '.join(scene_violations)}" if scene_violations else "")
                )

            with _lock:
                _state.elapsed = time.time() - run_started
                _state.done = True
                _state.running = False
            logger.info(
                f"Generator finished: {_state.generated} scenes, "
                f"{_state.skipped_duplicates} skipped, "
                f"{_state.failed_checks} accepted with violations"
            )

        except GenerationStopped:
            logger.warning("Generator stopped by user")
            with _lock:
                _state.elapsed = time.time() - run_started
                _state.stopped = True
                _state.done = True
                _state.running = False

        except Exception as e:
            logger.error(f"Generator failed: {e}")
            with _lock:
                _state.elapsed = time.time() - run_started
                _state.loading_model = False
                _state.error = str(e)
                _state.done = True
                _state.running = False

        finally:
            activity.release("generator")

    try:
        _future = _executor.submit(_worker)
    except Exception:
        activity.release("generator")
        raise
    return True


def _report_violations(violations) -> dict[str, str]:
    """Blocking violations in one shape for accepted and best paths.

    Soft layer violations are reported separately (`soft_violations`) and never
    counted as failed checks; the old accepted path mixed both into a list and
    the best path returned a dict of blocking violations only.
    """
    return {
        v.value: violations.details.get(v.value, "")
        for v in violations.violations
    }


def _filter_reask(violations, exposure_repeat: str, config: GeneratorConfig):
    """Drop re-ask categories the user disabled."""
    if not config.reask_environment:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "missing_environment"
        ]
    if not config.reask_light:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "missing_light"
        ]
    if not config.reask_outfit:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "outfit_repeat"
        ]
    if not config.reask_exposure_area:
        exposure_repeat = ""
    return violations, exposure_repeat


def _generate_one_scene(
    client,
    config: GeneratorConfig,
    ledger: SlotLedger,
    theme: Optional[str],
    number: int,
) -> tuple[Optional[dict], SceneSlots, int]:
    """One accepted scene, or None when every attempt was a duplicate.

    Attempt budget depends on what the model got wrong:
      * duplicate slots or a blocking rule -> the full MAX_ATTEMPTS;
      * only soft layer violations -> no re-ask ("soft") or exactly one
        ("retry_once").
    A small model cannot write a style layer, and spending three attempts on it
    only triples the runtime of a run.
    """
    duplicate_reason = ""
    violation_reason = ""
    previous_positive = ""
    previous_negative = ""
    layer_mode = rules_module.LAYER_CHECK_MODE
    soft_retry_left = 1 if layer_mode == "retry_once" else 0
    # With a user theme, role+place legitimately repeat across scenes, so only
    # an action repeat (or an identical name) counts as a duplicate.
    min_matches = 3 if config.themes else 2
    place_focus, light_focus = _choose_place_focus(ledger)

    best: Optional[dict] = None
    best_slots: Optional[SceneSlots] = None
    attempts_used = 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if _stop_event.is_set():
            raise GenerationStopped("Stopped")

        attempts_used = attempt
        profile = get_profile(config.profile)
        # The exposure rule lives in the profile overlay, deep in the system
        # prompt; small models lose it there, so restate it in the user message.
        exposure_required = "LOGIC OF EXPOSURE" in (profile.get("system_overlay") or "")
        # The system prompt stays static (cacheable); all dynamic used-lists go
        # into the user message. This avoids sending the same history twice.
        system_prompt = build_generator_prompt(
            profile_id=config.profile,
            comment=config.comment,
            used_slots="",
            place_summary="",
            used_outfits="",
            used_exposure_areas="",
            used_exposure_methods="",
            theme_override=_theme_requires_override(config.themes),
        )

        if duplicate_reason:
            system_prompt += (
                "\nPREVIOUS ATTEMPT REJECTED: role+action+place duplicated an existing scene.\n"
                f"Conflicting scene: {duplicate_reason}\n"
                "Invent a different role, action AND place.\n"
            )
        if violation_reason:
            system_prompt += f"\nVIOLATIONS TO FIX:\n{violation_reason}\n"

        user_message = _build_user_message(
            theme,
            number,
            attempt,
            comment=config.comment,
            theme_override=_theme_requires_override(config.themes),
            exposure_required=exposure_required,
            previous_positive=previous_positive,
            previous_negative=previous_negative,
            violation_reason=violation_reason,
            used_slots="\n".join(s.one_line() for s in ledger.recent(RECENT_SLOTS_IN_CONTEXT)),
            place_summary=ledger.place_summary(),
            used_outfits=ledger.outfit_summary(),
            used_exposure_areas=ledger.exposure_area_summary(
                EXPOSURE_RECENT_WINDOW
            ),
            used_exposure_methods=ledger.exposure_method_summary(
                EXPOSURE_RECENT_WINDOW
            ),
            area_focus=ledger.least_used_exposure_area(),
            used_actions=", ".join(
                list(dict.fromkeys(s.action for s in ledger.recent() if s.action))[:10]
            ),
            place_focus=f"{place_focus}, {light_focus}",
            method_focus=ledger.least_used_exposure_method(),
        )

        response = _call_model(client, config, system_prompt, user_message)
        if not response:
            logger.warning(f"Scene #{number}: no response from LLM")
            violation_reason = "Model returned nothing. Produce all seven labels."
            continue

        parsed = parse_marked_response(response)
        if parsed.self_check:
            logger.info(f"Scene #{number}: model self-check: {parsed.self_check}")
        slots = SceneSlots(
            name=parsed.name,
            role=parsed.role,
            world=parsed.world,
            action=parsed.action,
            place=parsed.place,
        )
        if not slots.is_complete() and parsed.name:
            # Small models often omit a slot label but encode the same facts in
            # the name. Recover them so duplicate protection is not disabled.
            derived = slots_from_name(parsed.name)
            slots = SceneSlots(
                name=slots.name,
                role=slots.role or derived.role,
                world=slots.world,
                action=slots.action or derived.action,
                place=slots.place or derived.place,
            )

        slot_text = " ".join(
            part for part in (slots.name, slots.role, slots.action, slots.place) if part
        )
        slot_ok, slot_banned = check_banned_words(slot_text)
        if not slot_ok:
            violation_reason = (
                "NAME/ROLE/ACTION/PLACE contain banned identity words: "
                + ", ".join(slot_banned[:8])
            )
            previous_positive = ""
            previous_negative = ""
            logger.info(
                f"Scene #{number}: attempt {attempt} has banned words in labels: "
                f"{slot_banned[:8]}"
            )
            continue

        duplicate_of = ledger.find_duplicate(slots, min_matches=min_matches)
        if duplicate_of:
            duplicate_reason = duplicate_of
            previous_positive = ""
            previous_negative = ""
            logger.info(f"Scene #{number}: attempt {attempt} duplicated '{duplicate_of}'")
            continue

        # This attempt is not a duplicate; a later validation failure must not
        # keep telling the model that the previous answer duplicated a scene.
        duplicate_reason = ""

        # Small 4B models sometimes put the whole description into ACTION and
        # leave POSITIVE empty. Use the labelled slots as a salvage path instead
        # of falling back to an empty `{prompt}, ` line and burning an attempt.
        fallback_body = ", ".join(
            part.strip()
            for part in (parsed.action, parsed.place)
            if part and part.strip()
        )
        from converter.rules import infer_world

        world_from_name = infer_world(slots.role, slots.name) if not slots.world else slots.world
        if not slots.world:
            slots.world = world_from_name

        scene = InputScene(
            name=slots.name or f"{number:04d}_scene",
            prompt=fallback_body,
        )
        positive = _build_positive(scene, parsed.positive, context=f"Scene #{number}")
        positive_body = positive.split("{prompt},", 1)[-1].strip(" ,")
        if not positive_body:
            logger.warning(
                f"Scene #{number}: attempt {attempt} returned empty positive"
            )
            violation_reason = (
                "Empty positive; return a full scene with ROLE, ACTION and PLACE."
            )
            previous_positive = ""
            previous_negative = ""
            continue
        positive = _strip_theme_prefix(positive, theme or "")
        positive = _strip_scene_number(positive, number)
        if _is_place_repeat(slots.place, ledger):
            positive = _override_place(
                positive, slots.place, place_focus, light_focus
            )
            slots.place = place_focus
        used_areas_before = set()
        for s in ledger.recent(EXPOSURE_RECENT_WINDOW):
            if s.exposure_areas:
                used_areas_before.update(s.exposure_areas)
            elif s.exposure_area:
                used_areas_before.add(s.exposure_area)
        used_methods_before = {
            s.exposure_method for s in ledger.recent() if s.exposure_method
        }
        positive = repair_positive_layers(
            positive,
            profile,
            used_exposure_areas=used_areas_before,
            used_exposure_methods=used_methods_before,
        )
        positive = fix_exposure_anatomy(positive)
        if not slots.world:
            slots.world = infer_world(positive) or world_from_name
        if slots.world:
            positive = rewrite_world_conflict(
                positive,
                slots.role,
                slots.world,
                slots.action,
                slots.name,
                exposure_area_from_positive(positive),
                used_outfits=[s.outfit for s in ledger.recent() if s.outfit],
            )
        positive = ensure_role_in_positive(positive, slots.role)
        negative, _ = sanitize_negative(parsed.negative)
        negative = remove_negative_contradictions(negative, positive)
        negative = repair_negative_specificity(negative, positive)
        slots.outfit = outfit_from_positive(positive)
        slots.exposure_area = exposure_area_from_positive(positive)
        slots.exposure_method = exposure_method_from_positive(positive)
        slots.exposure_areas = exposure_areas_from_positive(positive)

        used_areas = set()
        for s in ledger.recent(EXPOSURE_RECENT_WINDOW):
            if s.exposure_areas:
                used_areas.update(s.exposure_areas)
            elif s.exposure_area:
                used_areas.add(s.exposure_area)
        used_methods = {
            s.exposure_method
            for s in ledger.recent(EXPOSURE_RECENT_WINDOW)
            if s.exposure_method
        }
        exposure_repeat = ""
        used_now = slots.exposure_areas or (
            {slots.exposure_area} if slots.exposure_area else set()
        )
        if used_now & used_areas:
            exposure_repeat = (
                f"Exposure area '{', '.join(sorted(used_now & used_areas))}' was already used. "
                "Choose a different area: breasts, buttocks, pubic area, vagina or anus."
            )
        elif is_repeat_exposure_method(slots.exposure_method, used_methods):
            exposure_repeat = (
                f"Exposure method '{slots.exposure_method}' was already used. "
                "Choose a different mechanism derived from this garment and action."
            )

        # Validate the name the file will actually carry: the name is normalised
        # below, so a camelCase name would burn an attempt and still end up
        # rewritten.
        name_evidence = " ".join(
            part for part in (slots.role, slots.world, slots.place, slots.action) if part
        )
        from converter.preprocessing import normalize_name

        parsed_theme = normalize_name(parsed.name) if parsed.name else ""
        slot_theme = name_theme_from_slots(slots, positive)
        # NAME from the model is authoritative; slots are only a fallback when
        # the model omitted or produced an invalid name.
        name_theme = parsed_theme or slot_theme
        name_scene = InputScene(name=name_theme or slots.name, prompt="")
        resolved_name = _resolve_name(
            name_scene, name_theme or slots.name, index=number - 1, force_number=True
        )
        slots.name = resolved_name

        violations = verify_scene(
            {"name": resolved_name, "positive": positive, "negative": negative},
            used_outfits=[s.outfit for s in ledger.recent() if s.outfit],
            camera_terms_to_avoid=profile.get("camera_terms_to_avoid") or None,
            require_exposure=profile.get("id") == "nsfw",
            require_environment=True,
            require_light=True,
            require_name_content=False,
            name_evidence=name_evidence,
            role=slots.role,
            world=slots.world,
            require_role=True,
            require_world=True,
        )

        result = {
            "name": resolved_name,
            "prompt": positive,
            "negative_prompt": negative,
        }
        slots.name = resolved_name

        violations, exposure_repeat = _filter_reask(
            violations, exposure_repeat, config
        )
        result["soft_violations"] = [v.value for v in violations.soft_violations]
        reported = _report_violations(violations)
        if exposure_repeat:
            reported["exposure_repeat"] = exposure_repeat
        result["violations"] = reported
        if not violations.has_violations and not exposure_repeat:
            # A soft layer violation only buys a retry in "retry_once" mode.
            if violations.has_soft_violations and soft_retry_left > 0:
                soft_retry_left -= 1
                violation_reason = build_violations_message(violations, include_soft=True)
                previous_positive = positive
                previous_negative = negative
                logger.info(
                    f"Scene #{number}: attempt {attempt} has only soft layer violations, "
                    f"one retry left (layer_check_mode={layer_mode})"
                )
            else:
                if violations.has_soft_violations:
                    logger.info(
                        f"Scene #{number}: accepted with soft layer violations "
                        f"(reported, not blocking): "
                        f"{', '.join(v.value for v in violations.soft_violations)}"
                    )
                slots.outfit = outfit_from_positive(result["prompt"])
                slots.exposure_area = exposure_area_from_positive(
                    result["prompt"]
                )
                slots.exposure_method = exposure_method_from_positive(
                    result["prompt"]
                )
                slots.exposure_areas = exposure_areas_from_positive(
                    result["prompt"]
                )
                ledger.add(slots)
                ledger.save()
                _append_output(result, config.output_name)
                return result, slots, attempt

        blocking = build_violations_message(violations)
        if blocking:
            violation_reason = blocking
            if exposure_repeat:
                violation_reason += "\n" + exposure_repeat
            previous_positive = positive
            previous_negative = negative
            # Log violation types only: details can contain clothing fragments
            # ("Outfit '...' repeats") and must not leak into log files.
            violation_types = ", ".join(v.value for v in violations.violations)
            logger.warning(
                f"Scene #{number}: attempt {attempt} rejected, violations: {violation_types}"
                + (f" + exposure_repeat" if exposure_repeat else "")
            )
        elif exposure_repeat:
            violation_reason = exposure_repeat
            previous_positive = positive
            previous_negative = negative
            logger.warning(
                f"Scene #{number}: attempt {attempt} rejected, {exposure_repeat}"
            )

        if best is None or len(result["violations"]) < len(best["violations"]):
            best = result
            best_slots = slots

    if best is not None and best_slots is not None:
        best["prompt"], best["negative_prompt"] = finalize_scene(
            best["prompt"],
            best["negative_prompt"],
            profile,
            used_exposure_areas={
                s.exposure_area for s in ledger.recent() if s.exposure_area
            },
            used_exposure_methods={
                s.exposure_method for s in ledger.recent() if s.exposure_method
            },
        )
        best_name_evidence = " ".join(
            part
            for part in (
                best_slots.role,
                best_slots.world,
                best_slots.place,
                best_slots.action,
            )
            if part
        )
        post = verify_scene(
            {
                "name": best["name"],
                "positive": best["prompt"],
                "negative": best["negative_prompt"],
            },
            used_outfits=[s.outfit for s in ledger.recent() if s.outfit],
            camera_terms_to_avoid=profile.get("camera_terms_to_avoid") or None,
            require_exposure=exposure_required,
            require_environment=True,
            require_light=True,
            require_name_content=False,
            name_evidence=best_name_evidence,
            role=best_slots.role,
            world=best_slots.world,
            require_role=True,
            require_world=True,
        )
        post, _ = _filter_reask(post, "", config)
        best["violations"] = _report_violations(post)
        best["soft_violations"] = [v.value for v in post.soft_violations]
        if best["violations"]:
            logger.warning(
                f"Scene #{number}: accepted with violations after {attempts_used} attempts: "
                f"{', '.join(best['violations'])}"
            )
        else:
            logger.info(
                f"Scene #{number}: accepted after {attempts_used} attempts "
                "(violations repaired)"
            )
        best_slots.outfit = outfit_from_positive(best["prompt"])
        best_slots.exposure_area = exposure_area_from_positive(best["prompt"])
        best_slots.exposure_method = exposure_method_from_positive(best["prompt"])
        best_slots.exposure_areas = exposure_areas_from_positive(best["prompt"])
        ledger.add(best_slots)
        ledger.save()
        _append_output(best, config.output_name)
        return best, best_slots, attempts_used

    return None, SceneSlots(), attempts_used


def _strip_theme_prefix(positive: str, theme: str) -> str:
    """Remove a verbatim theme phrase the model copied after `{prompt}, `.

    The model often drops the theme's trailing period and replaces it with a
    comma, so compare without trailing punctuation.
    """
    theme_text = clean_comment(theme).rstrip(".,;:!?")
    if not theme_text:
        return positive
    prefix = f"{PLACEHOLDER_START}{theme_text}"
    if positive.lower().startswith(prefix.lower()):
        rest = positive[len(prefix):].lstrip()
        if rest.startswith(",") or rest.startswith("."):
            rest = rest[1:].lstrip()
        return PLACEHOLDER_START + rest
    return positive


def _strip_scene_number(positive: str, number: int) -> str:
    """Remove a scene number the model copied after `{prompt}, ` (0001, 1)."""
    for token in (f"{number:04d}", str(number)):
        prefix = f"{PLACEHOLDER_START}{token}"
        if positive.lower().startswith(prefix.lower()):
            rest = positive[len(prefix):].lstrip()
            if rest.startswith(","):
                rest = rest[1:].lstrip()
            return PLACEHOLDER_START + rest
    return positive


def _build_user_message(
    theme: Optional[str],
    number: int,
    attempt: int,
    comment: str = "",
    theme_override: bool = False,
    exposure_required: bool = False,
    previous_positive: str = "",
    previous_negative: str = "",
    violation_reason: str = "",
    used_slots: str = "",
    place_summary: str = "",
    used_outfits: str = "",
    used_exposure_areas: str = "",
    used_exposure_methods: str = "",
    area_focus: str = "",
    used_actions: str = "",
    place_focus: str = "",
    method_focus: str = "",
) -> str:
    lines = [f"Generate scene number {number:04d}."]

    if theme:
        lines.append(f"THEME (must match this scene): {theme}")
        lines.append(
            "THEME is a topic, not text to include. Do not copy the theme phrase "
            "into POSITIVE; start POSITIVE with ROLE."
        )
        if theme_override:
            lines.append(
                "The ALREADY USED / LOCATIONS / OUTFITS lists in the instructions exist only "
                "to prevent accidental repeats. When the THEME above requires a location, role "
                "or outfit from those lists, follow the THEME — it is the primary requirement."
            )
    else:
        lines.append("THEME: invent an original theme yourself.")

    comment_text = clean_comment(comment)
    if comment_text:
        lines.append(f"USER COMMENT (obey exactly): {comment_text}")

    if area_focus:
        lines.append(
            f"AREA FOCUS: {area_focus.replace('_', ' ')} — make this the exposed area."
        )
    if place_focus:
        lines.append(
            f"PLACE FOCUS: {place_focus} — set the scene here."
        )
    if method_focus:
        lines.append(
            f"METHOD FOCUS: {_METHOD_FOCUS_LABELS.get(method_focus, method_focus)} "
            "— use this exposure mechanism."
        )

    if used_slots:
        trimmed = [l for l in used_slots.splitlines() if l.strip()][-60:]
        lines.append(
            "ALREADY USED (do not repeat role + action + place):\n"
            + "\n".join(trimmed)
        )
    if used_actions:
        lines.append(
            "ACTIONS ALREADY USED (choose a different action):\n" + used_actions
        )
    if place_summary:
        lines.append(f"LOCATIONS ALREADY USED (avoid repeating): {place_summary}")
    if used_outfits:
        lines.append(
            "OUTFITS ALREADY USED (each scene must use a different outfit — repeating one is a rejection):\n"
            f"{used_outfits}"
        )
    if used_exposure_areas:
        lines.append(
            "EXPOSURE AREAS ALREADY USED (do not repeat):\n" + used_exposure_areas
        )
    if used_exposure_methods:
        lines.append(
            "EXPOSURE METHODS ALREADY USED (do not repeat):\n"
            + used_exposure_methods
        )
    if theme and theme_override:
        lines.append(
            "Themed run: each scene must feature a different specific subject, "
            "character or outfit. Do not repeat the same one."
        )
    if theme and any(
        word in theme.lower()
        for word in ("cosplay", "косплей", "heroine", "героин")
    ):
        lines.append(
            "If the theme mentions known heroines, name a different heroine in "
            "ROLE or ACTION for every scene."
        )

    if exposure_required:
        lines.append(
            "This scene MUST show a clothing-state change that exposes intimate areas: "
            "breasts, buttocks, pubic area/vulva/vagina, anus, or full nudity. "
            "A fully covered scene, a rolled sleeve or an undone button alone, collarbone, "
            "upper chest, shoulder, midriff or thigh alone is rejected. "
            "Derive the mechanism from THIS garment and action; do not repeat an "
            "exposure area or an exposure method from the ALREADY USED lists."
        )

    if attempt > 1:
        lines.append(
            f"This is attempt {attempt}. The previous attempt was rejected — "
            "do not send the same output again."
        )
        if violation_reason:
            lines.append(f"VIOLATIONS TO FIX:\n{violation_reason}\n")
        if previous_positive or previous_negative:
            lines.append("YOUR REJECTED OUTPUT (fix it, do not repeat it):")
            lines.append(f"POSITIVE: {previous_positive}")
            lines.append(f"NEGATIVE: {previous_negative}")
            lines.append("")

    lines.append("Reply using the seven labels from the instructions.")

    return "\n".join(lines)


def _sampling_for(config: GeneratorConfig) -> dict:
    """Sampling for one generation, with `prompt_tweaks` overrides applied.

    `temperature: null`    -> the value the UI asked for (unchanged behaviour)
    `temperature: 0.25`    -> always 0.25, regardless of the UI slider
    `temperature: "preset"`-> the preset's own temperature (e.g. 0.6 for gemma-dense)
    `repeat_penalty: 1.15` -> override the preset's repeat penalty
    """
    from .prompt_tweaks import float_setting, get

    preset_sampling = dict((config.preset or {}).get("sampling_params") or {})
    temperature = float(config.temperature)

    tweak = get("temperature")
    if tweak == "preset":
        temperature = float(preset_sampling.get("temperature", temperature))
    elif tweak is not None:
        temperature = float(tweak)

    sampling = {**preset_sampling, "temperature": temperature}

    repeat = float_setting("repeat_penalty")
    if repeat is not None:
        sampling["repeat_penalty"] = repeat
    return sampling


def _call_model(client, config: GeneratorConfig, system_prompt: str, user_message: str) -> Optional[str]:
    from .async_runner import run as run_async

    preset = {
        "sampling_params": _sampling_for(config),
        "reasoning": (config.preset or {}).get("reasoning", "off"),
    }

    async def _go():
        return await client.chat_completion(
            model=config.model or client.get_current_model() or "",
            system_prompt=system_prompt,
            user_message=user_message,
            preset=preset,
            structured=False,
        )

    return run_async(_go())


def _append_output(scene: dict, output_name: str) -> None:
    from converter.writer import append_scene_to_output

    append_scene_to_output(
        {
            "name": scene["name"],
            "prompt": scene["prompt"],
            "negative_prompt": scene["negative_prompt"],
        },
        str(get_output_path(output_name)),
    )
