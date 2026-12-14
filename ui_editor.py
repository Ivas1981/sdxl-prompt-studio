"""
Editor UI - Streamlit rendering for Editor tab
Pure UI logic, business logic in editor_logic.py
"""

import streamlit as st
import json
import threading
from pathlib import Path
from typing import Optional

import ui_components

from converter import activity
from converter.loaders import decode_json_bytes
from converter.schema import OutputScene
from converter.editor_logic import (
    MAX_UNDO,
    check_file,
    apply_safe_fixes,
    dry_run_scenes,
    export_subset,
    to_raw_json,
    renumber_scenes,
)
from converter import rules as rules_module
from converter.rules import verify_scene, build_violations_message, nudity_input_hint
from converter.writer import write_output

PROGRESS_FILE = ".progress.json"
LEGACY_PROGRESS_FILE = "progress.json"

_JOB: dict = {
    "running": False,
    "done": 0,
    "total": 0,
    "error": None,
    "namespace": "",
    "token": 0,
    "stop_event": None,
    "stopped": False,
}
_PENDING: list[dict] = []


def _reset_reprocess_state(namespace: str = "") -> None:
    """Invalidate the current reprocess job and drop diffs of the previous file."""
    old_event = _JOB.get("stop_event")
    if old_event is not None:
        old_event.set()
    _PENDING.clear()
    _JOB.update(
        {
            "running": False,
            "done": 0,
            "total": 0,
            "error": None,
            "namespace": namespace,
            "token": int(_JOB.get("token", 0)) + 1,
            "stop_event": None,
            "stopped": False,
        }
    )


def _request_reprocess_stop() -> bool:
    """Ask the running reprocess worker to stop after the current scene."""
    event = _JOB.get("stop_event")
    if event is None:
        return False
    event.set()
    return True


def _load_scenes(data) -> tuple[list[OutputScene], list[str]]:
    """Accept both output format (positive/negative) and input format
    (prompt/negative_prompt). Returns (scenes, skipped_notes)."""
    if isinstance(data, dict):
        for key in ("items", "records", "prompts", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]

    scenes: list[OutputScene] = []
    skipped: list[str] = []

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            skipped.append(f"#{idx + 1}: не объект")
            continue

        name = item.get("name") or f"{idx + 1:04d}_scene"
        keys = {str(k).strip(): v for k, v in item.items()}

        if "positive" in keys:
            positive = keys.get("positive") or ""
            negative = keys.get("negative") or ""
        elif "prompt" in keys:
            positive = keys.get("prompt") or ""
            negative = keys.get("negative_prompt") or ""
        else:
            skipped.append(f"#{idx + 1}: нет positive/prompt")
            continue

        scenes.append(OutputScene(name=name, positive=positive, negative=negative))

    return scenes, skipped


class _Source:
    """Identity of the open file — widget keys are namespaced by it, so values
    from one file can never leak into another."""

    def __init__(self, key: str, data, path: Optional[str]):
        self.key = key
        self.data = data
        self.path = path


def _resolve_source() -> Optional[_Source]:
    """Render the source pickers and return the currently selected input."""
    col1, col2 = st.columns(2)
    with col1:
        uploaded_file = st.file_uploader("Загрузить JSON файл", type="json", key="editor_file_uploader")
    with col2:
        if st.button("🔄 Обновить", key="editor_refresh_btn"):
            st.rerun()

    if uploaded_file:
        try:
            data = decode_json_bytes(uploaded_file.getvalue())
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            st.error(f"Не удалось прочитать JSON: {e}")
            return None
        return _Source(f"upload:{uploaded_file.name}:{uploaded_file.size}", data, None)

    files = sorted(
        (
            p
            for p in Path("outputs").glob("*.json")
            if p.name not in {PROGRESS_FILE, LEGACY_PROGRESS_FILE}
            and not p.name.endswith(".slots.json")
            and not p.name.endswith(".meta.json")
            and not p.name.endswith(".journal.jsonl")
            and not (p.name.startswith("eval_") and p.name.endswith(".report.json"))
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not files:
        return None

    selected = st.selectbox(
        "Выберите файл",
        options=[f.name for f in files],
        key="editor_file_select",
    )
    path = Path("outputs") / selected
    try:
        cache_key = f"{selected}:{path.stat().st_mtime_ns}"
        cached = st.session_state.get("_editor_file_cache")
        if cached and cached.get("key") == cache_key:
            data = cached["data"]
        else:
            data = _read_json(path)
            st.session_state["_editor_file_cache"] = {
                "key": cache_key,
                "data": data,
            }
    except (json.JSONDecodeError, OSError) as e:
        st.error(f"Не удалось прочитать «{selected}»: {e}")
        return None

    return _Source(f"file:{selected}:{path.stat().st_mtime_ns}", data, str(path))


def _read_json(path: Path):
    """Read an output file including any un-compacted JSONL journal."""
    from converter.writer import read_output

    return read_output(path, strict=True)


def render_editor_ui():
    ui_components.page_header("Редактор", "правка и переобработка сцен")

    source = _resolve_source()
    if source is None:
        st.info("Нет файлов для редактирования")
        return

    if st.session_state.get("editor_source") != source.key:
        scenes, skipped = _load_scenes(source.data)
        st.session_state.editor_source = source.key
        st.session_state.editor_scenes = scenes
        st.session_state.editor_path = source.path
        st.session_state.editor_dirty = False
        st.session_state.editor_selected = set()
        # Undo snapshots and pending reprocess diffs belong to the previous
        # file; restoring them here would splice foreign scenes into the new one.
        st.session_state.editor_undo = []
        _reset_reprocess_state(source.key)
        if skipped:
            st.warning(f"Пропущено записей: {len(skipped)} — {', '.join(skipped[:5])}")
        if not scenes:
            st.info("Нет сцен в файле")
            return

    scenes = st.session_state.editor_scenes
    namespace = st.session_state.editor_source

    left, right = st.columns([1, 4])
    with left:
        mode = st.radio(
            "Режим",
            ["Таблица", "Raw JSON"],
            horizontal=True,
            key="editor_mode",
        )
        st.caption(f"Файл: `{source.path or source.key}`")
        st.caption(f"Сцен: {len(scenes)}")
        from converter.clip_tokens import count_tokens, SDXL_CHUNK_SIZE

        total_tokens = sum(
            count_tokens(s.positive) + count_tokens(s.negative) for s in scenes
        )
        total_chunks = sum(
            max(1, (count_tokens(s.positive) + SDXL_CHUNK_SIZE - 1) // SDXL_CHUNK_SIZE)
            for s in scenes
        ) if scenes else 0
        st.caption(f"CLIP-токенов ≈ {total_tokens}, чанков по 75 ≈ {total_chunks}")
    with right:
        _render_reprocess_panel(scenes, namespace)
        _render_image_generation(scenes, namespace)
        if mode == "Таблица":
            _render_table_mode(scenes, namespace)
        else:
            _render_raw_mode(scenes, namespace)


def _matches_search(scene: OutputScene, query: str) -> bool:
    """Case-insensitive substring search over name/positive/negative."""
    if not query:
        return True
    q = query.lower()
    return (
        q in scene.name.lower()
        or q in scene.positive.lower()
        or q in scene.negative.lower()
    )


def _push_undo(scenes: list[OutputScene]) -> None:
    """Snapshot the current scenes onto the undo stack (depth MAX_UNDO)."""
    stack = st.session_state.setdefault("editor_undo", [])
    stack.append([s.model_copy(deep=True) for s in scenes])
    if len(stack) > MAX_UNDO:
        del stack[: len(stack) - MAX_UNDO]


def _render_undo_button(scenes: list[OutputScene], namespace: str) -> None:
    """Roll the editor back one destructive action (fix/renumber/accept/raw apply)."""
    stack = st.session_state.setdefault("editor_undo", [])
    depth = len(stack)
    if st.button(f"↩ Отменить ({depth})", key=f"{namespace}|undo_btn", disabled=depth == 0):
        restored = stack.pop()
        old_len = len(scenes)
        st.session_state.editor_scenes = restored
        st.session_state.editor_dirty = True
        _drop_scene_widgets(namespace, range(max(old_len, len(restored))))
        st.rerun()


def _sync_edits(scenes: list[OutputScene], namespace: str) -> bool:
    """Pull widget values back into the scene models. Returns True if anything changed."""
    changed = False
    for idx, scene in enumerate(scenes):
        new_name = st.session_state.get(f"{namespace}|name_{idx}")
        new_positive = st.session_state.get(f"{namespace}|positive_{idx}")
        new_negative = st.session_state.get(f"{namespace}|negative_{idx}")

        if new_name is not None and new_name != scene.name:
            scene.name = new_name
            changed = True
        if new_positive is not None and new_positive != scene.positive:
            scene.positive = new_positive
            changed = True
        if new_negative is not None and new_negative != scene.negative:
            scene.negative = new_negative
            changed = True

    if changed:
        st.session_state.editor_dirty = True
    return changed


def _drop_scene_widgets(namespace: str, indices) -> None:
    """Forget widget state for the given scenes.

    A namespaced `st.text_input` / `st.text_area` keeps its own value in session
    state and ignores the `value=` argument on rerun. Any button that mutates a
    scene must drop the widget keys, otherwise `_sync_edits` writes the stale
    value straight back and the change disappears.
    """
    for idx in indices:
        for field in ("name", "positive", "negative"):
            st.session_state.pop(f"{namespace}|{field}_{idx}", None)


def _render_table_mode(scenes: list[OutputScene], namespace: str):
    _sync_edits(scenes, namespace)
    violations_list = check_file(scenes)

    show_only_violations = st.checkbox(
        "Показать только с нарушениями", value=False, key="editor_only_violations"
    )
    query = st.text_input(
        "Поиск (имя или текст промпта)",
        value="",
        key="editor_search",
    ).strip().lower()

    total = len(scenes)
    with_violations = sum(1 for v in violations_list if v.has_violations)

    col_a, col_b, col_c, col_u = st.columns(4)
    col_a.metric("Сцен", total)
    col_b.metric("С нарушениями", with_violations)
    col_c.metric("Чистых", total - with_violations)
    with col_u:
        _render_undo_button(scenes, namespace)

    # The editor renders two text areas per scene. With 300+ scenes in
    # result.json that made the whole Streamlit page too large for the browser,
    # and later tabs (Settings) never finished rendering. Show one page only.
    page_size = int(st.selectbox(
        "Сцен на странице",
        options=[10, 20, 50, 100],
        index=1,
        key=f"{namespace}|page_size",
    ))
    page_start_key = f"{namespace}|page_start"

    # A new query resets pagination, otherwise a stale page start can point
    # past the end of the filtered list.
    if st.session_state.get(f"{namespace}|last_search", "") != query:
        st.session_state[f"{namespace}|last_search"] = query
        st.session_state[page_start_key] = 0

    visible = [
        idx for idx in range(total)
        if (not show_only_violations or violations_list[idx].has_violations)
        and _matches_search(scenes[idx], query)
    ]

    if not visible:
        st.success("Ничего не найдено" if query else "Нарушений не найдено")

    start = int(st.session_state.get(page_start_key, 0))
    start = max(0, min(start, max(0, len(visible) - 1)))
    end = min(len(visible), start + page_size)
    if start != st.session_state.get(page_start_key, 0):
        st.session_state[page_start_key] = start

    col_prev, col_page, col_next = st.columns([1, 3, 1])
    with col_prev:
        if st.button("← Назад", key=f"{namespace}|page_prev", disabled=start <= 0):
            st.session_state[page_start_key] = max(0, start - page_size)
            st.rerun()
    with col_page:
        filters = []
        if show_only_violations:
            filters.append("только с нарушениями")
        if query:
            filters.append(f"поиск «{query}»")
        st.caption(
            f"Показаны сцены {start + 1}–{end} из {len(visible)}"
            + (f" ({'; '.join(filters)})" if filters else "")
        )
    with col_next:
        if st.button(
            "Вперёд →",
            key=f"{namespace}|page_next",
            disabled=end >= len(visible),
        ):
            st.session_state[page_start_key] = end
            st.rerun()

    for idx in visible[start:end]:
        scene = scenes[idx]
        violations = violations_list[idx]
        violation_count = len(violations.violations)

        with st.expander(f"{idx + 1}. {scene.name}" + (" ⚠️" if violation_count else " ✅")):
            cols = st.columns([3, 1])
            with cols[0]:
                st.text_input("Name", value=scene.name, key=f"{namespace}|name_{idx}")
                st.text_area("Positive", value=scene.positive, height=100, key=f"{namespace}|positive_{idx}")
                st.text_area("Negative", value=scene.negative, height=80, key=f"{namespace}|negative_{idx}")
            with cols[1]:
                selected_key = f"{namespace}|sel_{idx}"
                if st.checkbox(
                    "Выбрать",
                    value=idx in st.session_state.editor_selected,
                    key=selected_key,
                ):
                    st.session_state.editor_selected.add(idx)
                else:
                    st.session_state.editor_selected.discard(idx)

                if violation_count:
                    st.warning(f"Нарушения: {violation_count}")
                    for v in violations.violations:
                        st.text(f"• {v.value}")
                else:
                    st.success("OK")
                if st.button("⚙️ Исправить", key=f"{namespace}|fix_{idx}"):
                    _push_undo(scenes)
                    scenes[idx] = apply_safe_fixes(scene)
                    _drop_scene_widgets(namespace, [idx])
                    st.session_state.editor_dirty = True
                    st.rerun()

    st.divider()

    selected = sorted(i for i in st.session_state.editor_selected if 0 <= i < len(scenes))

    if st.session_state.get("editor_dirty"):
        st.warning("Есть несохранённые изменения")

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        if st.button("🛠 Исправить все", key="editor_fix_all_btn"):
            _push_undo(scenes)
            for i, scene in enumerate(scenes):
                scenes[i] = apply_safe_fixes(scene)
            _drop_scene_widgets(namespace, range(len(scenes)))
            st.session_state.editor_dirty = True
            st.rerun()
    with col2:
        if st.button("🔢 Перенумеровать", key="editor_renumber_btn"):
            _push_undo(scenes)
            renumbered = renumber_scenes(scenes)
            for i, scene in enumerate(renumbered):
                scenes[i] = scene
            _drop_scene_widgets(namespace, range(len(scenes)))
            st.session_state.editor_dirty = True
            st.rerun()
    with col3:
        if st.button("♻️ Переобработать выбранные", key="editor_reprocess_btn"):
            _start_reprocess(scenes, namespace)
    with col6:
        if st.button("🔍 Dry-run", key="editor_dry_run_btn"):
            subset = [scenes[i] for i in selected] if selected else scenes
            st.session_state["editor_dry_run"] = {
                "namespace": namespace,
                "rows": dry_run_scenes(subset),
            }
    with col4:
        if st.button("💾 Сохранить", key="editor_save_btn"):
            path = st.session_state.get("editor_path")
            name = Path(path).stem if path else "editor_save.json"
            saved_path = write_output(scenes, name, collision_suffix=False)
            st.session_state.editor_path = saved_path
            # The source key contains mtime_ns; point it at the freshly saved
            # file so the next rerun does not treat our own save as a new file
            # and wipe undo/selection.
            saved = Path(saved_path)
            new_key = f"file:{saved.name}:{saved.stat().st_mtime_ns}"
            st.session_state.editor_source = new_key
            _reset_reprocess_state(new_key)
            st.session_state.editor_dirty = False
            st.success(f"Сохранено в {saved_path}")

    st.text_area(
        "Комментарий для переобработки",
        placeholder="Например: усили свет, убери перечисление…",
        key="editor_reprocess_comment",
    )
    st.caption(f"Выбрано сцен для действий: {len(selected) or len(scenes)}")

    export_name = st.text_input("Имя экспорта", value="export", key="editor_export_name")

    from converter.writer import _safe_stem

    safe_export = _safe_stem(export_name)

    dry = st.session_state.get("editor_dry_run")
    if dry and dry.get("namespace") == namespace:
        rows = dry.get("rows") or []
        bad = [row for row in rows if row.get("blocking")]
        st.caption(
            f"Dry-run: проверено {len(rows)}, с блокирующими нарушениями {len(bad)}"
        )
        with st.expander("Результаты dry-run"):
            for row in rows:
                st.text(
                    f"{row['index'] + 1}. {row['name']}: "
                    f"blocking={row['blocking']} soft={row['soft']}"
                )

    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    with col_e1:
        if st.button("📥 Экспорт JSON", key="editor_export_btn"):
            subset = [scenes[i] for i in selected] if selected else scenes
            path = export_subset(
                subset,
                f"outputs/export_{safe_export}.json",
                "json",
            )
            st.success(f"Экспорт в {path}")
    with col_e2:
        if st.button("📥 Экспорт TXT", key="editor_export_txt_btn"):
            subset = [scenes[i] for i in selected] if selected else scenes
            path = export_subset(
                subset,
                f"outputs/export_{safe_export}.txt",
                "txt",
            )
            st.success(f"Экспорт в {path}")
    with col_e3:
        if st.button("📥 Экспорт CSV", key="editor_export_csv_btn"):
            subset = [scenes[i] for i in selected] if selected else scenes
            path = export_subset(
                subset,
                f"outputs/export_{safe_export}.csv",
                "csv",
            )
            st.success(f"Экспорт в {path}")
    with col_e4:
        if st.button("📥 Только positive", key="editor_export_positive_btn"):
            subset = [scenes[i] for i in selected] if selected else scenes
            path = export_subset(
                subset,
                f"outputs/export_{safe_export}_positive.txt",
                "positive",
            )
            st.success(f"Экспорт в {path}")


def _render_image_generation(scenes: list[OutputScene], namespace: str) -> None:
    """Optional Forge/A1111 or ComfyUI image generation for one scene."""
    if not scenes:
        return
    with st.expander("🎨 Сгенерировать изображение (Forge/A1111 / ComfyUI)"):
        from converter.image_backends import generate_automatic1111, generate_comfyui
        from converter.subject_presets import load_presets

        preset_data = load_presets()
        preset_options = ["—"] + [p["id"] for p in preset_data.get("presets", [])]
        preset_labels = {"—": "—"} | {
            p["id"]: p.get("name", p["id"]) for p in preset_data.get("presets", [])
        }
        c1, c2, c3 = st.columns(3)
        backend = c1.selectbox(
            "Бэкенд",
            ["Forge / A1111", "ComfyUI"],
            key=f"{namespace}|img_backend",
        )
        url = c2.text_input(
            "URL API",
            value="http://127.0.0.1:7860",
            key=f"{namespace}|img_url",
        )
        preset_id = c3.selectbox(
            "Пресет субъекта",
            preset_options,
            format_func=lambda x: preset_labels.get(x, x),
            key=f"{namespace}|img_preset",
        )
        scene_idx = st.selectbox(
            "Сцена",
            list(range(len(scenes))),
            format_func=lambda i: f"{scenes[i].name}",
            key=f"{namespace}|img_scene",
        )
        subject = st.text_input(
            "Subject вместо {prompt}",
            value="",
            key=f"{namespace}|img_subject",
        )
        workflow_text = ""
        if backend == "ComfyUI":
            workflow_text = st.text_area(
                "Workflow JSON (API format, с {{PROMPT}} / {{NEGATIVE}} / {{SEED}})",
                value="",
                height=160,
                key=f"{namespace}|img_workflow",
            )
        if st.button("Сгенерировать", key=f"{namespace}|img_generate"):
            scene = scenes[scene_idx]
            if not subject.strip() and preset_id != "—":
                preset = next(
                    (p for p in preset_data.get("presets", []) if p["id"] == preset_id),
                    None,
                )
                if preset:
                    subject = preset.get("subject", "")
            try:
                if backend == "Forge / A1111":
                    path = generate_automatic1111(
                        url, scene.positive, scene.negative, subject=subject
                    )
                else:
                    workflow = json.loads(workflow_text) if workflow_text.strip() else {}
                    path = generate_comfyui(
                        url, workflow, scene.positive, scene.negative, subject=subject
                    )
                st.success(f"Изображение сохранено: {path}")
                st.image(path)
            except Exception as exc:
                st.error(f"Ошибка генерации: {exc}")


def _render_raw_mode(scenes: list[OutputScene], namespace: str):
    raw_json = to_raw_json(scenes)
    edited = st.text_area("JSON", value=raw_json, height=400, key=f"{namespace}|raw_json_editor")

    if st.button("📝 Применить", key="raw_apply_btn"):
        try:
            data = json.loads(edited)
        except json.JSONDecodeError as e:
            st.error(f"Ошибка JSON: {e}")
        else:
            parsed, skipped = _load_scenes(data)
            if not parsed:
                st.error("Не найдено записей с полями positive/prompt")
            else:
                _push_undo(scenes)
                st.session_state.editor_scenes = parsed
                st.session_state.editor_selected = set()
                _drop_scene_widgets(namespace, range(len(parsed)))
                scenes = parsed
                st.session_state.editor_dirty = True
                if skipped:
                    st.warning(f"Пропущено: {len(skipped)}")
                st.rerun()

    if st.button("💾 Сохранить в файл", key="raw_save_btn"):
        path = st.session_state.get("editor_path")
        name = Path(path).stem if path else "editor_save.json"
        saved_path = write_output(scenes, name, collision_suffix=False)
        st.session_state.editor_path = saved_path
        st.session_state.editor_dirty = False
        st.success(f"Сохранено в {saved_path}")


def _start_reprocess(scenes: list[OutputScene], namespace: str = "") -> None:
    """Run `refine_scene` for every selected scene in a worker thread."""
    if _JOB["running"]:
        st.warning("Переобработка уже выполняется")
        return

    client = st.session_state.get("client")
    model = st.session_state.get("model")
    if client and not model:
        model = client.get_current_model()

    if not client or not model:
        st.error("Модель не выбрана. Откройте вкладку «Настройки» или «Генератор».")
        return

    indices = sorted(i for i in st.session_state.editor_selected if 0 <= i < len(scenes))
    if not indices:
        st.warning("Отметьте сцены галочкой «Выбрать».")
        return
    if not activity.acquire("editor", "редактор", model):
        st.warning(f"Другой процесс уже выполняется ({activity.active_label()}).")
        return

    payload = [
        {
            "index": i,
            "name": scenes[i].name,
            "positive": scenes[i].positive,
            "negative": scenes[i].negative,
        }
        for i in indices
    ]

    _PENDING.clear()
    _JOB["token"] = int(_JOB.get("token", 0)) + 1
    token = _JOB["token"]
    job = {
        "client": client,
        "model": model,
        "preset": dict(st.session_state.get("preset") or {}),
        "comment": (st.session_state.get("editor_reprocess_comment") or "").strip(),
        "profile_id": st.session_state.get("profile", "photoreal"),
        "namespace": namespace,
        "token": token,
        "payload": payload,
    }

    stop_event = threading.Event()
    job["stop_event"] = stop_event
    _JOB.update(
        {
            "running": True,
            "done": 0,
            "total": len(payload),
            "error": None,
            "namespace": namespace,
            "stop_event": stop_event,
            "stopped": False,
        }
    )

    try:
        threading.Thread(target=_reprocess_worker, args=(job,), daemon=True).start()
    except Exception:
        activity.release("editor")
        raise


def _reprocess_worker(job: dict) -> None:
    from converter.pipeline import refine_scene
    from converter.profiles import build_system_prompt, get_profile
    from converter.schema import InputScene

    client = job["client"]
    model = job["model"]
    preset = job["preset"]
    profile_id = job["profile_id"]
    profile_info = get_profile(profile_id) or {}
    comment = job["comment"]
    namespace = job.get("namespace", "")
    token = job.get("token")
    stop_event = job.get("stop_event")
    steps = len(job["payload"])

    def _is_current() -> bool:
        return _JOB.get("token") == token

    def _report(item: dict, refined: OutputScene, error: Optional[str] = None) -> None:
        if not _is_current():
            return
        _PENDING.append(_build_diff(item, refined, error=error, namespace=namespace))
        _JOB["done"] += 1

    done = 0
    try:
        try:
            client.ensure_model_loaded(model, preset)
        except Exception as e:
            if _is_current():
                _JOB["error"] = f"Не удалось загрузить модель: {e}"
                _JOB["done"] = 0
            return
        if _is_current() and _JOB.get("total") != steps:
            _JOB["total"] = steps

        for item in job["payload"]:
            if not _is_current() or (stop_event is not None and stop_event.is_set()):
                return
            idx = item["index"]
            current_violations = verify_scene({
                "name": item["name"],
                "positive": item["positive"],
                "negative": item["negative"],
            })
            violations_message = build_violations_message(current_violations)

            prefix = f"Fix these violations:\n{violations_message}\n" if violations_message else ""
            # The comment is passed as user_comment; appending it to the
            # violations prefix duplicated it in the system prompt.
            system_prompt = build_system_prompt(profile_id, comment, prefix)
            system_prompt += nudity_input_hint(item["positive"])

            scene = InputScene(
                name=item["name"],
                prompt=item["positive"],
                negative_prompt=item["negative"],
            )

            name_pin = item["name"] if rules_module.NAME_PATTERN.match(item["name"] or "") else None

            try:
                from converter.async_runner import run as run_async

                refined = run_async(refine_scene(
                    scene,
                    client,
                    system_prompt,
                    violations_message,
                    comment,
                    name_pin=name_pin,
                    model=model,
                    preset=preset,
                    previous_positive=item["positive"],
                    previous_negative=item["negative"],
                    index=idx,
                ))
            except Exception as e:
                refined = OutputScene(
                    name=item["name"],
                    positive="",
                    negative="",
                )
                _report(item, refined, error=str(e))
                done += 1
                continue

            if refined.positive:
                from converter.layer_repair import finalize_scene

                refined.positive, refined.negative = finalize_scene(
                    refined.positive,
                    refined.negative,
                    profile_info,
                )

            _report(item, refined)
            done += 1
    except Exception as e:
        if _is_current():
            _JOB["error"] = str(e)
    finally:
        activity.release("editor")
        if _is_current():
            _JOB["done"] = done
            _JOB["stopped"] = bool(stop_event is not None and stop_event.is_set())
            _JOB["running"] = False
            _JOB["stop_event"] = None


def _build_diff(
    item: dict,
    refined: OutputScene,
    error: Optional[str] = None,
    namespace: str = "",
) -> dict:
    if refined.positive:
        violations = verify_scene({
            "name": refined.name,
            "positive": refined.positive,
            "negative": refined.negative,
        })
        after = [str(v) for v in violations.violations]
    else:
        after = ["no_result"]

    return {
        "index": item["index"],
        "old_name": item["name"],
        "new_name": refined.name,
        "old_positive": item["positive"],
        "new_positive": refined.positive,
        "old_negative": item["negative"],
        "new_negative": refined.negative,
        "violations_after": after,
        "error": error,
        "namespace": namespace,
    }


@st.fragment(run_every="1s")
def _render_reprocess_panel(scenes: list[OutputScene], namespace: str) -> None:
    """Live progress of the reprocess job plus the pending diff review panel."""
    if _JOB["running"]:
        total = _JOB["total"] or 1
        st.progress(_JOB["done"] / total)
        st.caption(f"Переобработка: {_JOB['done']} из {_JOB['total']}")
        if st.button("⏹ Остановить переобработку", key=f"{namespace}|reprocess_stop_btn"):
            _request_reprocess_stop()
            st.info("Остановка после текущей сцены…")
    elif _JOB["stopped"]:
        st.info(f"Переобработка остановлена: {_JOB['done']} из {_JOB['total']}")
    elif _JOB["error"]:
        st.error(f"Ошибка переобработки: {_JOB['error']}")

    if not _PENDING:
        return

    st.subheader("Результаты переобработки")
    if st.button("✅ Принять все", key=f"{namespace}|accept_all_btn"):
        _push_undo(scenes)
        for pos in range(len(_PENDING) - 1, -1, -1):
            _accept_diff(scenes, pos, namespace)
        _PENDING.clear()
        _drop_scene_widgets(namespace, range(len(scenes)))
        st.session_state.editor_dirty = True
        st.rerun()

    if st.button("🚫 Отклонить все", key=f"{namespace}|reject_all_btn"):
        _PENDING.clear()
        st.rerun()

    for pos, diff in enumerate(list(_PENDING)):
        with st.expander(f"#{diff['index'] + 1} {diff['old_name']} → {diff['new_name']}"):
            if diff["error"]:
                st.error(f"Ошибка: {diff['error']}")
            elif diff["violations_after"]:
                st.warning("Остались нарушения: " + ", ".join(diff["violations_after"]))

            col_old, col_new = st.columns(2)
            with col_old:
                st.caption("Текущая версия")
                st.text(diff["old_positive"][:400])
                st.text(diff["old_negative"][:200])
            with col_new:
                st.caption("Новая версия")
                st.text(diff["new_positive"][:400])
                st.text(diff["new_negative"][:200])

            col_a, col_r = st.columns(2)
            # Keys are bound to the scene index, not the list position: after
            # a pop the remaining positions shift, and position-keyed buttons
            # could apply a stale diff.
            with col_a:
                if st.button("✅ Принять", key=f"{namespace}|accept_{diff['index']}"):
                    _push_undo(scenes)
                    _accept_diff(scenes, pos, namespace)
                    _drop_scene_widgets(namespace, range(len(scenes)))
                    st.rerun()
            with col_r:
                if st.button("🚫 Отклонить", key=f"{namespace}|reject_{diff['index']}"):
                    _PENDING.pop(pos)
                    st.rerun()


def _accept_diff(scenes: list[OutputScene], pos: int, namespace: str = "") -> None:
    diff = _PENDING.pop(pos)
    if diff.get("namespace") != namespace:
        return
    idx = diff["index"]
    if not (0 <= idx < len(scenes)) or not diff["new_positive"]:
        return

    scenes[idx] = OutputScene(
        name=diff["new_name"],
        positive=diff["new_positive"],
        negative=diff["new_negative"],
        _source=scenes[idx]._source,
    )
    st.session_state.editor_dirty = True
