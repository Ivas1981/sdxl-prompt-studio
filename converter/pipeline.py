import asyncio
import json
import re
import time
from typing import Callable, Optional
from loguru import logger

from .schema import InputScene, OutputScene, RuleViolations, ViolationType
from .preprocessing import preprocess_scene, sanitize_negative, sanitize_positive
from .response_parser import parse_marked_response
from .llm_client import LMStudioClient
from .verification import verify_scene, build_reasoning_for_recheck
from .rules import (
    build_violations_message,
    check_name_content,
    infer_world,
    normalize_world,
    nudity_input_hint,
)
from . import rules as rules_module
from .layer_repair import (
    _insert_gaze,
    ensure_negative_specificity,
    ensure_role_in_positive,
    finalize_scene,
    remove_negative_contradictions,
    repair_positive_layers,
    rewrite_world_conflict,
)
from .slot_dedup import (
    EXPOSURE_RECENT_WINDOW,
    exposure_area_from_positive,
    exposure_areas_from_positive,
    exposure_method_from_positive,
    outfit_from_positive,
)
from .writer import (
    append_scene_to_output,
    get_output_path,
    read_output,
    save_progress,
)


class GenerationStopped(Exception):
    """Raised when the user requests a stop during batch generation."""


# Violations that a re-ask cannot influence: the converter keeps the input
# name authoritative and refine_scene pins it, so a name failure is stable
# across attempts. A real run burned both re-asks on every final scene over
# this (name_pattern violations, 10/10 scenes, 0 fixes).
_NAME_ONLY_VIOLATION_TYPES = {
    ViolationType.NAME_PATTERN,
    ViolationType.NAME_CONTENT_MISMATCH,
}


def _reask_cannot_fix(violations: RuleViolations) -> bool:
    """True when every blocking violation is outside the model's control."""
    return bool(violations.violations) and all(
        v in _NAME_ONLY_VIOLATION_TYPES for v in violations.violations
    )


def _check_stop(should_stop: Optional[Callable[[], bool]], idx: int, total: int) -> None:
    if should_stop and should_stop():
        logger.warning(f"Generation stopped by user at scene {idx + 1}/{total}")
        raise GenerationStopped(f"Stopped at scene {idx + 1}/{total}")


def _is_better_positive(current: str, candidate: str) -> bool:
    """Accept a re-ask only if it is not a degraded reply (e.g. just '{prompt}')."""
    from .rules import check_banned_words, check_placeholder_start

    cand_words = len(candidate.split())
    if cand_words < 5:
        return False

    cur_ok, _ = check_placeholder_start(current)
    cand_ok, _ = check_placeholder_start(candidate)
    if cur_ok and not cand_ok:
        return False

    cur_bad = len(check_banned_words(current)[1])
    cand_bad = len(check_banned_words(candidate)[1])
    if cand_bad > cur_bad:
        return False

    return cand_words >= len(current.split()) or cand_bad < cur_bad


def _drop_marker_leaks(text: str) -> str:
    """Strip model debris that leaked from the labels into the description.

    Small models sometimes repeat the NAME value inside POSITIVE, or dump the
    ROLE / ACTION / PLACE slots there verbatim. A name-shaped or slot-shaped
    segment is never part of a description, and it also inflates the length
    check, so it is dropped along with exact duplicates.
    """
    kept: list[str] = []
    for segment in (s.strip() for s in text.split(",")):
        if not segment:
            continue
        if re.fullmatch(r"\d{3,4}_[a-z0-9_]+", segment):
            continue
        if segment.count(" / ") >= 2:
            continue
        if segment not in kept:
            kept.append(segment)
    return ", ".join(kept)


def _build_positive(scene: InputScene, raw_positive: str, context: str = "") -> str:
    """Normalise an LLM positive into '{prompt}, <description>'.

    Falls back to the cleaned input prompt when the model returns a
    degenerate reply such as just '{prompt}'.
    """
    from .preprocessing import (
        force_placeholder_start,
        sanitize_positive,
        remove_lora_tags,
        fold_emphasis_weights,
        ensure_placeholder_start,
    )
    from .rules import strip_placeholder

    raw_positive, lora_dropped = remove_lora_tags(raw_positive or "")
    if lora_dropped:
        logger.info(f"{context}: removed {lora_dropped} LoRA tag(s) from LLM output")
    raw_positive = fold_emphasis_weights(raw_positive)

    positive, removed = sanitize_positive(force_placeholder_start(raw_positive))
    if removed:
        logger.info(f"{context}: sanitized positive ({removed} banned words removed)")

    positive = re.sub(r"^\{prompt\},\s*\{prompt\},\s*", "{prompt}, ", positive)

    if len(strip_placeholder(positive)) < 20 or "{" in positive[len("{prompt}, "):]:
        if len(strip_placeholder(positive).split()) < 3:
            logger.warning(
                f"{context}: LLM returned too short positive, falling back to cleaned input prompt"
            )
        fallback, _ = remove_lora_tags(scene.prompt)
        fallback = fold_emphasis_weights(fallback)
        fallback = ensure_placeholder_start(fallback)
        if len(strip_placeholder(fallback).split()) < 3:
            logger.warning(f"{context}: no usable fallback, returning empty positive")
            return ""
        positive, _ = sanitize_positive(force_placeholder_start(fallback))
        positive = re.sub(
            r"^\{prompt\},\s*\{prompt\},\s*", "{prompt}, ", positive
        )

    tail = positive[len("{prompt}, "):]
    tail = re.sub(r"\{.*?\}\s*,?\s*", "", tail).strip()
    tail = _drop_marker_leaks(tail)
    tail = re.sub(r",\s*,+", ",", tail)
    tail = re.sub(r"\s+", " ", tail).strip(" ,")

    words = tail.split()
    if len(words) < 3:
        logger.warning(f"{context}: positive has no meaningful content")
        return ""
    if len(words) > 3 and len(set(words)) == 1:
        logger.warning(f"{context}: positive is a repeated token")
        return ""

    from .rules import check_eye_contact

    if tail and not check_eye_contact(tail):
        logger.info(f"{context}: gaze directive missing, inserting explicit eye contact")
        tail = _insert_gaze(tail)

    positive = "{prompt}, " + tail

    if not tail:
        logger.warning(f"{context}: positive empty after cleanup")
        fallback, _ = remove_lora_tags(scene.prompt)
        fallback = fold_emphasis_weights(fallback)
        fallback = ensure_placeholder_start(fallback)
        if len(strip_placeholder(fallback).split()) < 3:
            return ""
        positive = fallback
        tail = strip_placeholder(positive)

    positive, _ = sanitize_positive(positive)

    return positive


def _resolve_name(
    scene: InputScene,
    raw_name: str,
    index: int = 0,
    force_number: bool = False,
    theme: Optional[str] = None,
) -> str:
    """Return a NNNN_theme name, deriving one from the input file name if needed.

    The number is always the scene index. The model invents the prefix itself
    and repeats one constant across a whole run — six scenes named `012_*` in a
    single 10-scene file — which breaks the numbering and the generator's
    name-based duplicate check. A canonical name that the input already carries
    is repeated exactly instead (HARD RULE 5: repeat the input name).

    `force_number=True` (generator path) always replaces the prefix with the
    requested scene number, even when the model returned a canonical-looking
    name. Otherwise a model that answers `001_...` forever would overwrite the
    numbering and create duplicate file names in continue mode.

    `theme` overrides the name-derived theme: a junk input name (a TXT file
    stem like `civitai_prompt_pos_20`) used to become the theme verbatim, so
    the caller passes words from the parsed content instead.
    """
    from .preprocessing import normalize_name
    from .rules import check_name_pattern

    prefix = f"{index + 1:04d}_"

    if (
        theme is None
        and scene.name
        and check_name_pattern(scene.name)
        and not force_number
    ):
        return scene.name

    if theme is None:
        if raw_name:
            if check_name_pattern(raw_name):
                theme = re.sub(r"^\d{3,4}_", "", raw_name)
            else:
                theme = normalize_name(raw_name)
        elif scene.name:
            theme = re.sub(r"^\d{3,4}_", "", normalize_name(scene.name))
        if not theme:
            theme = "scene"
    theme = normalize_name(theme)
    words = [word for word in theme.split("_") if word][:5]
    theme = "_".join(words) or "scene"

    return f"{prefix}{theme}"


_EXTRA_NAME_STOPWORDS = {
    "wearing",
    "woman",
    "man",
    "girl",
    "boy",
    "person",
    "subject",
    "scene",
    "prompt",
    "photorealistic",
    "anime",
    "painting",
    "render",
    "cinematic",
    "documentary",
    "masterpiece",
    "detailed",
}


def _distinguishing_word(positive: str, name: str) -> str:
    """First meaningful word in POSITIVE that is not already in NAME."""
    from .rules import NAME_STOPWORDS

    existing = set((name or "").lower().split("_"))
    for token in re.findall(r"[a-zA-Z]{4,}", (positive or "").lower()):
        if token in existing or token in NAME_STOPWORDS:
            continue
        if token in _EXTRA_NAME_STOPWORDS:
            continue
        return token
    return ""


def _unique_scene_name(
    scene: InputScene,
    raw_name: str,
    index: int,
    used_names: set[str],
    force_number: bool = False,
    positive: str = "",
) -> str:
    """Resolve a name and guarantee it is not already present in the output.

    Use the generated name as the source, not the original input scene: otherwise
    `_resolve_name` preserves an old canonical input name like `001_a` and throws
    away the content-derived name produced by `process_scene`.
    """
    from .rules import check_name_pattern

    source = InputScene(name=raw_name or scene.name, prompt="")
    seed = index
    name = _resolve_name(source, raw_name, index=seed, force_number=force_number)
    if name not in used_names:
        return name

    if positive:
        word = _distinguishing_word(positive, name)
        if word:
            parts = name.split("_", 1)
            prefix = parts[0] if parts else ""
            suffix = parts[1] if len(parts) > 1 else ""
            candidate = (
                f"{prefix}_{suffix}_{word}" if suffix else f"{prefix}_{word}"
            )
            if candidate not in used_names and check_name_pattern(candidate):
                return candidate

    while name in used_names:
        seed += 1
        name = _resolve_name(source, raw_name, index=seed, force_number=True)
    return name


async def process_scene(
    scene: InputScene,
    client: LMStudioClient,
    system_prompt: str,
    index: int,
    model: Optional[str] = None,
    preset: Optional[dict] = None,
    response: Optional[str] = None,
    preprocessed: Optional[InputScene] = None,
    dropped_lora: int = 0,
    used_outfits: Optional[list[str]] = None,
) -> OutputScene:
    """Convert one scene.

    `response`/`preprocessed`/`dropped_lora` are pre-fetched by the caller
    when the two-phase pipeline gathers LLM calls in parallel; without them
    the request happens here, exactly as before.
    """
    if preprocessed is None:
        preprocessed, dropped_lora = preprocess_scene(scene)

    input_json = json.dumps(
        preprocessed.model_dump(), ensure_ascii=False, indent=2
    )

    if response is None:
        response = await client.chat_completion(
            model=model or client.get_current_model(),
            system_prompt=system_prompt,
            user_message=input_json,
            preset=preset,
            structured=False
        )

    if not response:
        logger.warning(f"Scene {index}: No response from LLM")
        return OutputScene(
            name=scene.name,
            positive="",
            negative="",
            failed_checks=True,
            _source={
                "index": index,
                "original_name": scene.name,
                "dropped_lora_count": dropped_lora,
                "failed_checks": True,
            },
        )

    parsed = parse_marked_response(response)

    # LoRA tags can also arrive inside the MODEL's positive (they were
    # previously only logged, never counted into the run metric).
    from .preprocessing import remove_lora_tags

    llm_positive, llm_lora_dropped = remove_lora_tags(parsed.positive or "")
    positive = _build_positive(scene, llm_positive, context=f"Scene {index}")
    world = (
        infer_world(scene.name, parsed.role)
        or normalize_world(parsed.world)
        or infer_world(positive)
    )
    positive = rewrite_world_conflict(
        positive,
        parsed.role,
        world,
        parsed.action,
        scene.name,
        exposure_area_from_positive(positive),
        used_outfits=used_outfits,
    )
    positive = ensure_role_in_positive(positive, parsed.role)
    evidence = " ".join(
        part
        for part in (parsed.role, parsed.world, parsed.place, parsed.action)
        if part
    )
    # NAME and ROLE are authoritative. Keep the input name exactly when it is
    # already canonical; do not derive the name from clothing or positive.
    from .rules import check_name_pattern

    raw_name = scene.name or parsed.name
    theme = None
    if not check_name_pattern(raw_name):
        # A junk input name (a TXT file stem like `civitai_prompt_pos_20`)
        # used to become the name theme verbatim; derive the theme from the
        # parsed content instead (same naming as the generator).
        from .slot_dedup import SceneSlots, name_theme_from_slots

        content_slots = SceneSlots(
            role=parsed.role,
            world=parsed.world,
            place=parsed.place,
            action=parsed.action,
        )
        theme = name_theme_from_slots(content_slots, positive)

    result_name = _resolve_name(scene, raw_name, index=index, theme=theme)

    if result_name != parsed.name:
        logger.info(f"Scene {index}: normalised name '{parsed.name}' -> '{result_name}'")

    negative, neg_fixes = sanitize_negative(parsed.negative)
    if neg_fixes:
        logger.info(f"Scene {index}: sanitized negative ({neg_fixes} banned/excess tags removed)")

    return OutputScene(
        name=result_name,
        positive=positive,
        negative=negative,
        _source={
            "index": index,
            "original_name": scene.name,
            "dropped_lora_count": dropped_lora + llm_lora_dropped,
            "failed_checks": False,
            "world": world,
            "role": parsed.role,
            "name_evidence": " ".join(
                part
                for part in (parsed.role, world, parsed.place, parsed.action)
                if part
            ),
        }
    )


def _exposure_areas_of(positive: str) -> list[str]:
    """Every intimate area named in a scene (for the converter repeat ledger)."""
    areas = exposure_areas_from_positive(positive)
    if not areas:
        area = exposure_area_from_positive(positive)
        if area and area != "multiple":
            areas = {area}
    return sorted(areas)


def _filter_reask_violations(
    violations,
    reask_environment: bool,
    reask_light: bool,
    reask_exposure_area: bool,
    reask_outfit: bool,
):
    """Drop re-ask categories the user disabled."""
    if not reask_environment:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "missing_environment"
        ]
    if not reask_light:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "missing_light"
        ]
    if not reask_exposure_area:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "exposure_repeat"
        ]
    if not reask_outfit:
        violations.violations = [
            v
            for v in violations.violations
            if getattr(v, "value", "") != "outfit_repeat"
        ]
    return violations


async def process_scenes(
    scenes: list[InputScene],
    output_name: str,
    comment: str,
    profile: str,
    client: LMStudioClient,
    preset: dict,
    model: str,
    on_scene_done: Optional[Callable] = None,
    resume_index: int = 0,
    should_stop: Optional[Callable[[], bool]] = None,
    input_hash: str = "",
    output_offset: int = 0,
    force_number: bool = False,
    max_concurrency: int = 1,
    reask_environment: bool = True,
    reask_light: bool = True,
    reask_exposure_area: bool = True,
    reask_outfit: bool = True,
) -> list[OutputScene]:
    from .profiles import build_system_prompt, get_profile

    results = []
    processed_indices = list(range(resume_index)) if resume_index > 0 else []
    profile_info = get_profile(profile) or {}
    camera_terms_to_avoid = profile_info.get("camera_terms_to_avoid") or None

    # Outfits/exposure history is rebuilt from the output file: no caller
    # ever passed an override, so the dead parameter is gone.
    outfits_used: list[str] = []
    exposure_areas_used: list[str] = []
    exposure_scene_areas: list[set[str]] = []
    exposure_methods_used: list[str] = []
    existing_records = read_output(get_output_path(output_name), strict=False)
    used_names = {
        record.get("name")
        for record in existing_records
        if isinstance(record, dict) and record.get("name")
    }

    def _recent_areas() -> set[str]:
        if not exposure_scene_areas:
            return set()
        return set().union(*exposure_scene_areas[-EXPOSURE_RECENT_WINDOW:])

    if not outfits_used:
        # Resume/continue must know the outfits already committed to this
        # output file; otherwise the first new scene can repeat the last outfit.
        for record in existing_records:
            if not isinstance(record, dict):
                continue
            prompt = record.get("prompt") or record.get("positive") or ""
            outfit = outfit_from_positive(prompt)
            if outfit:
                outfits_used.append(outfit)
            areas = _exposure_areas_of(prompt)
            if areas:
                exposure_scene_areas.append(set(areas))
            exposure_areas_used.extend(areas)
            method = exposure_method_from_positive(prompt)
            if method:
                exposure_methods_used.append(method)

    if resume_index > 0:
        logger.info(f"Resuming from scene {resume_index}")

    max_concurrency = max(1, int(max_concurrency or 1))
    if max_concurrency > 1:
        logger.info(f"Two-phase pipeline: max_concurrency={max_concurrency}")

    idx = resume_index
    while idx < len(scenes):
        # ---- Phase 1: prepare requests for a window of scenes ----
        # Prefetch depth = window size: scenes k+1..k+n are prepared against
        # the ledger state after scene k, so inside one window the exposure
        # history hint is shared. The per-scene ledger checks in phase 2
        # still reject actual repeats — only the prompt hint is stale.
        window = []
        while idx < len(scenes) and len(window) < max_concurrency:
            scene = scenes[idx]
            _check_stop(should_stop, idx, len(scenes))

            input_violations = verify_scene(
                {"positive": scene.prompt, "negative": scene.negative_prompt}
            )
            reasoning = build_reasoning_for_recheck(scene.model_dump(), input_violations)
            if input_violations.has_violations:
                reasoning = (
                    "Input scene issues to improve (not a previous model answer):\n"
                    f"{reasoning}\n\n"
                )

            system_prompt = build_system_prompt(profile, comment, reasoning)
            if profile_info.get("id") == "nsfw" and (
                exposure_areas_used or exposure_methods_used
            ):
                system_prompt += (
                    "\nEXPOSURE AREAS ALREADY USED (do not repeat): "
                    f"{', '.join(dict.fromkeys(exposure_areas_used))}\n"
                    "EXPOSURE METHODS ALREADY USED (do not repeat): "
                    f"{', '.join(dict.fromkeys(exposure_methods_used))}\n"
                )
            system_prompt += nudity_input_hint(scene.prompt)

            preprocessed, dropped_lora = preprocess_scene(scene)
            input_json = json.dumps(
                preprocessed.model_dump(), ensure_ascii=False, indent=2
            )

            window.append({
                "idx": idx,
                "scene": scene,
                "system_prompt": system_prompt,
                "input_json": input_json,
                "preprocessed": preprocessed,
                "dropped_lora": dropped_lora,
            })
            idx += 1

        # ---- Phase 1 LLM calls: parallel when the window has >1 scene ----
        # The fetch time must be charged to the scenes: phase 2 measures only
        # post-processing, and without the fetch share every per-scene metric
        # (ETA, "Наблюдаемое среднее", "Последняя сцена") collapses to ~0.
        phase1_started = time.monotonic()
        if len(window) == 1:
            window[0]["response"] = await client.chat_completion(
                model=model or client.get_current_model(),
                system_prompt=window[0]["system_prompt"],
                user_message=window[0]["input_json"],
                preset=preset,
                structured=False,
            )
        else:
            responses = await asyncio.gather(*(
                client.chat_completion(
                    model=model or client.get_current_model(),
                    system_prompt=w["system_prompt"],
                    user_message=w["input_json"],
                    preset=preset,
                    structured=False,
                )
                for w in window
            ))
            for w, response in zip(window, responses):
                w["response"] = response
        fetch_per_scene = (time.monotonic() - phase1_started) / len(window)

        # ---- Phase 2: deterministic post-processing strictly in order ----
        for w in window:
            # scene_idx, NOT the outer cursor: overwriting idx here made the
            # window loop re-process the same scenes forever.
            scene_idx = w["idx"]
            scene = w["scene"]
            _check_stop(should_stop, scene_idx, len(scenes))

            logger.info(f"Processing scene {scene_idx + 1}/{len(scenes)}: {scene.name}")

            # Backdate the scene start by its share of the parallel fetch so
            # the reported per-scene time approximates the real wall time.
            scene_started_at = time.monotonic() - fetch_per_scene
            result = await process_scene(
                scene,
                client,
                w["system_prompt"],
                scene_idx + output_offset,
                model=model,
                preset=preset,
                response=w["response"],
                preprocessed=w["preprocessed"],
                dropped_lora=w["dropped_lora"],
                used_outfits=outfits_used,
            )
        
            negative, neg_fixes = sanitize_negative(result.negative)
            if negative != result.negative:
                result.negative = negative
            if neg_fixes:
                logger.info(f"Scene {scene_idx + 1}: sanitized negative ({neg_fixes} banned/excess tags removed)")

            positive, pos_fixes = sanitize_positive(result.positive)
            if positive != result.positive:
                result.positive = positive
            if pos_fixes:
                logger.info(f"Scene {scene_idx + 1}: sanitized positive ({pos_fixes} banned words removed)")
        
            result.positive = repair_positive_layers(
                result.positive,
                profile_info,
                used_exposure_areas=exposure_areas_used[-EXPOSURE_RECENT_WINDOW:],
                used_exposure_methods=exposure_methods_used[-EXPOSURE_RECENT_WINDOW:],
            )
            result.negative = remove_negative_contradictions(result.negative, result.positive)
            result.negative = ensure_negative_specificity(result.negative, result.positive)
            result.name = _unique_scene_name(
                scene,
                result.name,
                scene_idx + output_offset,
                used_names,
                force_number=force_number,
                positive=result.positive,
            )

            verify_result = verify_scene(
                {
                    "name": result.name,
                    "positive": result.positive,
                    "negative": result.negative,
                },
                used_outfits=outfits_used,
                camera_terms_to_avoid=camera_terms_to_avoid,
                require_exposure=profile_info.get("id") == "nsfw",
                require_environment=True,
                require_light=True,
                require_name_content=False,
                name_evidence=(result._source or {}).get("name_evidence", "") if isinstance(result._source, dict) else "",
                role=(result._source or {}).get("role", "") if isinstance(result._source, dict) else "",
                world=(result._source or {}).get("world", "") if isinstance(result._source, dict) else "",
                require_role=True,
                require_world=True,
                used_exposure_areas=_recent_areas(),
            )
            verify_result = _filter_reask_violations(
                verify_result,
                reask_environment,
                reask_light,
                reask_exposure_area,
                reask_outfit,
            )
        
            attempts = 0
            while (
                verify_result.has_violations
                and not _reask_cannot_fix(verify_result)
                and result.positive
                and attempts < rules_module.MAX_REASK_ATTEMPTS
            ):
                attempts += 1
                logger.info(
                    f"Scene {scene_idx + 1}: re-ask {attempts}/{rules_module.MAX_REASK_ATTEMPTS} "
                    f"({[str(v) for v in verify_result.violations]})"
                )
            
                violations_msg = build_violations_message(verify_result)
                retry_prompt = build_system_prompt(profile, comment, f"Fix these violations:\n{violations_msg}\n")
                retry_prompt += nudity_input_hint(scene.prompt)
            
                refined = await refine_scene(
                    scene, client, retry_prompt, violations_msg,
                    comment, name_pin=result.name, model=model, preset=preset,
                    previous_positive=result.positive,
                    previous_negative=result.negative,
                    index=scene_idx + output_offset,
                )
            
                refined.positive = repair_positive_layers(
                    refined.positive,
                    profile_info,
                    used_exposure_areas=exposure_areas_used[-EXPOSURE_RECENT_WINDOW:],
                    used_exposure_methods=exposure_methods_used[-EXPOSURE_RECENT_WINDOW:],
                )
                refined.negative = remove_negative_contradictions(
                    refined.negative, refined.positive
                )
                refined.negative = ensure_negative_specificity(
                    refined.negative, refined.positive
                )
                refined.name = _unique_scene_name(
                    scene,
                    refined.name,
                    scene_idx + output_offset,
                    used_names,
                    force_number=force_number,
                    positive=refined.positive,
                )
                candidate_verify = verify_scene(
                    {
                        "name": refined.name,
                        "positive": refined.positive,
                        "negative": refined.negative,
                    },
                    used_outfits=outfits_used,
                    camera_terms_to_avoid=camera_terms_to_avoid,
                    require_exposure=profile_info.get("id") == "nsfw",
                    require_environment=True,
                    require_light=True,
                    require_name_content=False,
                    name_evidence=(result._source or {}).get("name_evidence", "") if isinstance(result._source, dict) else "",
                    role=(result._source or {}).get("role", "") if isinstance(result._source, dict) else "",
                    world=(result._source or {}).get("world", "") if isinstance(result._source, dict) else "",
                    require_role=True,
                    require_world=True,
                    used_exposure_areas=_recent_areas(),
                )
                candidate_verify = _filter_reask_violations(
                    candidate_verify,
                    reask_environment,
                    reask_light,
                    reask_exposure_area,
                    reask_outfit,
                )
                current_key = (
                    len(verify_result.violations),
                    len(verify_result.soft_violations),
                )
                candidate_key = (
                    len(candidate_verify.violations),
                    len(candidate_verify.soft_violations),
                )
                accept_refined = bool(refined.positive) and (
                    candidate_key < current_key
                    or (
                        candidate_key == current_key
                        and _is_better_positive(result.positive, refined.positive)
                    )
                )

                if accept_refined:
                    refined._source = result._source
                    result = refined
                    negative, neg_fixes = sanitize_negative(result.negative)
                    if negative != result.negative:
                        result.negative = negative
                    positive, pos_fixes = sanitize_positive(result.positive)
                    if positive != result.positive:
                        result.positive = positive
                    verify_result = verify_scene(
                        {
                            "name": result.name,
                            "positive": result.positive,
                            "negative": result.negative,
                        },
                        used_outfits=outfits_used,
                        camera_terms_to_avoid=camera_terms_to_avoid,
                        require_exposure=profile_info.get("id") == "nsfw",
                        require_environment=True,
                        require_light=True,
                        require_name_content=False,
                        name_evidence=(result._source or {}).get("name_evidence", "") if isinstance(result._source, dict) else "",
                        role=(result._source or {}).get("role", "") if isinstance(result._source, dict) else "",
                        world=(result._source or {}).get("world", "") if isinstance(result._source, dict) else "",
                        require_role=True,
                        require_world=True,
                        used_exposure_areas=_recent_areas(),
                    )
                    verify_result = _filter_reask_violations(
                        verify_result,
                        reask_environment,
                        reask_light,
                        reask_exposure_area,
                        reask_outfit,
                    )
                else:
                    logger.info(f"Scene {scene_idx + 1}: re-ask result discarded, keeping better original")

            result.positive, result.negative = finalize_scene(
                result.positive,
                result.negative,
                profile_info,
                used_exposure_areas=exposure_areas_used[-EXPOSURE_RECENT_WINDOW:],
                used_exposure_methods=exposure_methods_used[-EXPOSURE_RECENT_WINDOW:],
            )
            verify_result = verify_scene(
                {
                    "name": result.name,
                    "positive": result.positive,
                    "negative": result.negative,
                },
                used_outfits=outfits_used,
                camera_terms_to_avoid=camera_terms_to_avoid,
                require_exposure=profile_info.get("id") == "nsfw",
                require_environment=True,
                require_light=True,
                require_name_content=False,
                name_evidence=(result._source or {}).get("name_evidence", "") if isinstance(result._source, dict) else "",
                role=(result._source or {}).get("role", "") if isinstance(result._source, dict) else "",
                world=(result._source or {}).get("world", "") if isinstance(result._source, dict) else "",
                require_role=True,
                require_world=True,
                used_exposure_areas=_recent_areas(),
            )
            verify_result = _filter_reask_violations(
                verify_result,
                reask_environment,
                reask_light,
                reask_exposure_area,
                reask_outfit,
            )

            if verify_result.has_violations:
                logger.warning(f"Scene {scene_idx + 1} still has violations: {[str(v) for v in verify_result.violations]}")
                result.failed_checks = True
        
            results.append(result)
            processed_indices.append(scene_idx)
            if result.name:
                used_names.add(result.name)

            outfit = outfit_from_positive(result.positive)
            if outfit:
                outfits_used.append(outfit)
            areas = _exposure_areas_of(result.positive)
            if areas:
                exposure_scene_areas.append(set(areas))
            exposure_areas_used.extend(areas)
            method = exposure_method_from_positive(result.positive)
            if method:
                exposure_methods_used.append(method)

            if on_scene_done:
                on_scene_done(scene_idx, result, time.monotonic() - scene_started_at)

            # Progress is committed BEFORE the scene is appended. A crash between
            # the two steps then leaves progress pointing at a scene that is not
            # in the file; the resume guard ("Resume index is beyond the scenes in
            # the output file") detects that and restarts the run. The old order
            # (append first) produced a duplicate of the interrupted scene on
            # resume instead — a silent content duplicate is worse than a restart.
            if input_hash:
                save_progress(input_hash, processed_indices, False, output_name)

            append_scene_to_output(result, str(get_output_path(output_name)))
    
    if input_hash:
        save_progress(input_hash, processed_indices, True, output_name)
    
    return results


def build_reask_user_message(
    input_json: str,
    violations_message: str = "",
    previous_positive: str = "",
    previous_negative: str = "",
) -> str:
    """Build the user message of a re-ask: what to fix and what was rejected.

    Without the rejected output the model is told what it missed but cannot see
    what it wrote, so it usually repeats itself.
    """
    parts: list[str] = []

    if violations_message:
        parts.append(
            "YOUR PREVIOUS OUTPUT WAS REJECTED. Fix exactly these violations:\n"
            + violations_message.strip()
        )

    if previous_positive or previous_negative:
        parts.append(
            "YOUR REJECTED OUTPUT (fix it, do not repeat it):\n"
            f"POSITIVE: {previous_positive}\n"
            f"NEGATIVE: {previous_negative}"
        )

    parts.append(f"ORIGINAL INPUT SCENE:\n{input_json}")
    parts.append("Reply again using the three labels from the instructions.")

    return "\n\n".join(parts)


async def refine_scene(
    scene: InputScene,
    client: LMStudioClient,
    system_prompt: str,
    violations_message: str,
    comment: str,
    name_pin: Optional[str] = None,
    model: Optional[str] = None,
    preset: Optional[dict] = None,
    previous_positive: str = "",
    previous_negative: str = "",
    index: int = 0,
) -> OutputScene:
    from .preprocessing import sanitize_negative, force_placeholder_start, sanitize_positive
    from .rules import check_name_pattern

    input_data = scene.model_dump()

    if name_pin:
        input_data["name"] = name_pin

    input_json = json.dumps(input_data, ensure_ascii=False, indent=2)

    user_message = build_reask_user_message(
        input_json,
        violations_message=violations_message,
        previous_positive=previous_positive,
        previous_negative=previous_negative,
    )

    response = await client.chat_completion(
        model=model or client.get_current_model(),
        system_prompt=system_prompt,
        user_message=user_message,
        preset=preset,
        structured=False
    )
    
    if not response:
        logger.warning("Refine: No response from LLM")
        return OutputScene(
            name=scene.name,
            positive="",
            negative=""
        )
    
    parsed = parse_marked_response(response)
    positive = _build_positive(scene, parsed.positive, context="Refine")
    raw_name = name_pin or scene.name or parsed.name
    result_name = _resolve_name(scene, raw_name, index=index)
    negative, _ = sanitize_negative(parsed.negative)
    return OutputScene(
        name=result_name,
        positive=positive,
        negative=negative
    )

