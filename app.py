import streamlit as st
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Optional
from loguru import logger
import sys

BASE_DIR = Path(__file__).parent
STATUS_TTL = 5.0
sys.path.insert(0, str(BASE_DIR))

from config_manager import load_config, save_config
from converter.preset_manager import PresetManager, PRESETS
from converter.profiles import PROFILES
from converter.loaders import (
    decode_json_bytes,
    decode_text_bytes,
    read_text_file,
)
from converter.writer import resume_index_from_progress, get_output_path
from converter.llm_client import LMStudioClient
from converter.schema import InputScene
from converter.schema import scene_to_dict
from converter import generator_runner
from ui_generator import _estimate_run
import ui_components

if os.environ.get("SDXL_DISABLE_FILE_LOG") != "1":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(BASE_DIR / "logs" / "app.log", rotation="7 days", level="INFO")

if "client" not in st.session_state:
    st.session_state.client = None
if "model" not in st.session_state:
    st.session_state.model = ""
if "preset" not in st.session_state:
    st.session_state.preset = None
if "config" not in st.session_state:
    st.session_state.config = load_config()
if "server_status" not in st.session_state:
    st.session_state.server_status = None
if "models" not in st.session_state:
    st.session_state.models = []


def _invalidate_connection_cache() -> None:
    st.session_state.pop("_server_status_cache", None)
    st.session_state.pop("_loaded_models_cache", None)
    st.session_state.pop("_model_context_cache", None)
    st.session_state.pop("_client_failed", None)


def _cached_server_status(client: LMStudioClient) -> dict:
    """One status probe per TTL, shared by every tab in the same rerun."""
    now = time.time()
    cached = st.session_state.get("_server_status_cache")
    if (
        cached
        and cached.get("url") == client.base_url
        and now - cached.get("at", 0) < STATUS_TTL
    ):
        return cached["status"]

    status = client.get_server_status()
    st.session_state["_server_status_cache"] = {
        "at": now,
        "url": client.base_url,
        "status": status,
    }
    return status


def _cached_loaded_models(client: LMStudioClient) -> list[dict]:
    now = time.time()
    cached = st.session_state.get("_loaded_models_cache")
    if (
        cached
        and cached.get("url") == client.base_url
        and now - cached.get("at", 0) < STATUS_TTL
    ):
        return cached["models"]

    models = client.get_loaded_models()
    st.session_state["_loaded_models_cache"] = {
        "at": now,
        "url": client.base_url,
        "models": models,
    }
    return models


def _cached_model_context_length(client: LMStudioClient, model: str) -> int | None:
    now = time.time()
    cached = st.session_state.get("_model_context_cache")
    key = f"{client.base_url}:{model}"
    if (
        cached
        and cached.get("key") == key
        and now - cached.get("at", 0) < 60.0
    ):
        return cached.get("value")

    value = client.get_model_context_length(model)
    st.session_state["_model_context_cache"] = {
        "at": now,
        "key": key,
        "value": value,
    }
    return value


def init_client_from_config(force: bool = False) -> LMStudioClient | None:
    """Lazily create and validate the LM Studio client from saved config.

    A failed connection is cached for a few seconds: without this every tab
    (Converter, Generator, Chat, Settings) started its own retry storm on each
    Streamlit rerun when the server was offline.
    """
    current = st.session_state.get("client")
    if current and not force:
        # A previous session may have established a client while the model list
        # was empty (e.g. /v1/models returned []). Retry the list without
        # recreating the client so Settings can render its content.
        if not st.session_state.get("models") and current.test_connection():
            try:
                models = current.get_models()
            except Exception:
                models = []
            if models:
                st.session_state.models = models
        return current

    config = st.session_state.config
    if not config.lmstudio_url:
        return None

    now = time.time()
    failed = st.session_state.get("_client_failed")
    if (
        not force
        and failed
        and failed.get("url") == config.lmstudio_url
        and now - failed.get("at", 0) < STATUS_TTL
    ):
        return None

    client = LMStudioClient(base_url=config.lmstudio_url, api_key=config.api_key)
    if not client.test_connection():
        st.session_state["_client_failed"] = {
            "at": now,
            "url": config.lmstudio_url,
        }
        return None

    st.session_state.pop("_client_failed", None)
    if not st.session_state.get("models"):
        st.session_state.models = client.get_models()
    st.session_state.client = client
    st.session_state.pop("_server_status_cache", None)
    st.session_state.pop("_loaded_models_cache", None)
    st.session_state.pop("_model_context_cache", None)
    return client


def init_session_state():
    if "output_file" not in st.session_state:
        st.session_state.output_file = "result.json"
    if "comment" not in st.session_state:
        st.session_state.comment = ""
    if "profile" not in st.session_state:
        configured = st.session_state.config.profile
        st.session_state.profile = (
            configured
            if any(p["id"] == configured for p in PROFILES)
            else "photoreal"
        )
    if "processed_scenes" not in st.session_state:
        st.session_state.processed_scenes = []
    if "stats" not in st.session_state:
        st.session_state.stats = {"total": 0, "success": 0, "skipped": 0, "lora_dropped": 0}


def _output_stem(name: str) -> str:
    """Output file stem, case-insensitive on the extension (writer's rules)."""
    from converter.writer import get_output_path

    return get_output_path(name).stem


def _apply_connection_fields(config, new_url: str, api_key: str) -> None:
    """Copy the connection widgets into the config object (no save)."""
    if new_url and new_url != config.lmstudio_url:
        config.lmstudio_url = new_url
    if api_key != config.api_key:
        config.api_key = api_key


def ensure_preset_for_model() -> None:
    """Populate the preset for the selected model before any run.

    The Settings tab used to be the only place that matched a preset. Users who
    opened Converter/Generator directly ran with an empty preset, default
    context length and client-default sampling.
    """
    if st.session_state.get("preset"):
        return
    model = st.session_state.get("model") or st.session_state.config.model
    if not model:
        return
    st.session_state.model = model
    info = st.session_state.get("model_info") or {"id": model}
    st.session_state.preset = PresetManager().match_preset(info)


def render_server_status(client: LMStudioClient) -> None:
    """Показать статус LM Studio сервера и загруженную модель."""
    status = _cached_server_status(client)
    
    if status["online"]:
        st.success(f"✅ LM Studio сервер онлайн — {status['url']}")
        if status["loaded_model"]:
            st.info(f"📦 Загружена модель: **{status['loaded_model']}**")
        else:
            st.warning(
                "⚠️ Нет загруженной модели или native API недоступен "
                "(работает только /v1, без списка инстансов)."
            )
        if status["loaded_instances"] > 1:
            st.warning(f"⚠️ Загружено инстансов: {status['loaded_instances']} (при запуске генерации лишние будут выгружены)")
    else:
        st.error(f"❌ LM Studio сервер недоступен — {status.get('error') or 'нет ответа'}")


def _render_load_model_button():
    """Unload every loaded model on the server, then load the selected one."""
    client = st.session_state.get("client")
    model = st.session_state.get("model")

    if not client:
        st.warning("Нет подключения к LM Studio — нажмите «Проверить соединение»")
        return
    if not model:
        st.warning("Модель не выбрана")
        return

    col_load, col_unload = st.columns(2)
    with col_load:
        load_clicked = st.button(
            "⬇️ Загрузить модель",
            key="settings_load_model_btn",
            type="primary",
        )
    with col_unload:
        unload_clicked = st.button(
            "Выгрузить все из памяти",
            key="settings_unload_all_btn",
            help="Выгрузить из памяти LM Studio все загруженные модели",
        )

    if load_clicked:
        from converter import activity

        if activity.is_busy():
            st.warning(
                f"Идёт активный прогон ({activity.active_label()}) — дождитесь завершения."
            )
            return
        # deepcopy: `preset` is the shared presets.json entry, and the nested
        # load_params dict is mutated below — a shallow copy would rewrite the
        # defaults of the preset for the rest of the session.
        preset = deepcopy(st.session_state.get("preset") or {})
        load_params = preset.setdefault("load_params", {})

        try:
            load_params["context_length"] = int(st.session_state.get("settings_ctx_len", 4096))
        except (TypeError, ValueError):
            pass
        load_params["flash_attention"] = bool(st.session_state.get("settings_flash_attn", False))
        load_params["offload_kv_cache_to_gpu"] = bool(
            st.session_state.get("settings_offload_kv", True)
        )

        with st.status("Загрузка модели в LM Studio…", expanded=True) as status:
            loaded = client.get_loaded_models()

            if loaded:
                st.write(f"Выгружается {len(loaded)} ранее загруженная(ых) модель(ей)")
                for inst in loaded:
                    st.write(f" • `{inst['id']}`")
                client.unload_all_models()
            else:
                st.write("Загруженных моделей нет")

            st.write(f"Загрузка **{model}** (может занять до минуты)…")

            if not client.ensure_model_loaded(model, preset):
                st.error(f"Не удалось загрузить модель «{model}»")
                status.update(label="❌ Ошибка загрузки", state="error")
                return

            _invalidate_connection_cache()
            status.update(label="✅ Модель загружена", state="complete")
            st.success(f"Модель **{model}** загружена")

        # The page header was rendered before this button handler ran and may
        # still show "Нет загруженной модели". Re-run so it reads a fresh status.
        st.toast(f"Модель {model} загружена")
        st.rerun()

    if unload_clicked:
        from converter import activity

        if activity.is_busy():
            st.warning(
                f"Идёт активный прогон ({activity.active_label()}) — "
                "модель активного прогона не выгружается."
            )
            return
        # Bypass the status cache: this action must see the real current set.
        loaded = client.get_loaded_models()
        with st.status("Выгрузка моделей из памяти LM Studio…", expanded=True) as status:
            if not loaded:
                st.info("На сервере нет загруженных моделей")
                status.update(label="Моделей для выгрузки нет", state="complete")
            else:
                st.write(f"Выгружается {len(loaded)} модель(ей):")
                for inst in loaded:
                    st.write(f" • `{inst['id']}`")

                unloaded = client.unload_all_models()
                _invalidate_connection_cache()

                if unloaded == len(loaded):
                    status.update(label="Все модели выгружены", state="complete")
                    st.success(f"Выгружено моделей: {unloaded}")
                elif unloaded:
                    status.update(label="Выгружены не все модели", state="error")
                    st.warning(f"Выгружено {unloaded} из {len(loaded)}")
                else:
                    status.update(label="❌ Не удалось выгрузить модели", state="error")
                    st.error("LM Studio не подтвердил выгрузку")

        st.toast("Готово: модели выгружены из памяти LM Studio")
        st.rerun()

    _render_loaded_model_info()


def _render_loaded_model_info():
    client = st.session_state.get("client")
    if not client:
        return

    loaded = _cached_loaded_models(client)
    if not loaded:
        st.caption("На сервере нет загруженных моделей")
        return

    for inst in loaded:
        ctx = inst.get("context_length")
        suffix = f" — контекст {ctx}" if ctx else ""
        st.caption(f"Загружено на сервере: `{inst['id']}`{suffix}")
def _apply_sampling_to_preset() -> None:
    """Merge the manual sampling overrides into the preset used for every request."""

    preset = dict(st.session_state.get("preset") or {})

    sampling = dict(preset.get("sampling_params") or {})

    if "settings_temp" in st.session_state:
        sampling["temperature"] = float(st.session_state["settings_temp"])
    if "settings_top_p" in st.session_state:
        sampling["top_p"] = float(st.session_state["settings_top_p"])
    if "settings_top_k" in st.session_state:
        sampling["top_k"] = int(st.session_state["settings_top_k"])
    if "settings_repeat_penalty" in st.session_state:
        sampling["repeat_penalty"] = float(st.session_state["settings_repeat_penalty"])
    if "settings_presence_penalty" in st.session_state:
        sampling["presence_penalty"] = float(
            st.session_state["settings_presence_penalty"]
        )
    if "settings_max_tokens" in st.session_state:
        sampling["max_tokens"] = int(st.session_state["settings_max_tokens"])

    preset["sampling_params"] = sampling
    st.session_state.preset = preset


def _context_warning(context_length, vram_gb: float = 11.0) -> Optional[str]:
    """Warn when a large KV cache is unlikely to fit an 11 GB GPU."""
    try:
        ctx = int(str(context_length).strip())
    except (TypeError, ValueError):
        return None
    if ctx > 4096:
        return (
            f"Context Length {ctx} > 4096: KV-кэш может не поместиться в {vram_gb:g} ГБ VRAM. "
            "Для 11 ГБ GPU используйте 4096 или выключите «Выгружать KV-кэш на GPU»."
        )
    return None


def _apply_preset_widget_state(preset: dict) -> None:
    """Push a preset's load and sampling values into the widget state.

    The settings widgets are keyed, so Streamlit ignores `value=` on every
    re-render and keeps whatever is already in `st.session_state`. Overwriting
    the keys before the widgets are drawn is the only way a preset switch (or
    a new model adopting its recommended preset) becomes visible.

    Manual slider edits made afterwards are preserved: this runs only when the
    selected preset or the selected model changes, not on every rerun.
    """

    load_params = preset.get("load_params") or {}
    sampling = preset.get("sampling_params") or {}

    st.session_state.settings_ctx_len = str(load_params.get("context_length", 4096))
    st.session_state.settings_flash_attn = bool(load_params.get("flash_attention", False))
    st.session_state.settings_offload_kv = bool(
        load_params.get("offload_kv_cache_to_gpu", True)
    )
    st.session_state.settings_temp = float(sampling.get("temperature", 0.2))
    st.session_state.settings_top_p = float(sampling.get("top_p", 0.8))
    st.session_state.settings_top_k = int(sampling.get("top_k", 20))
    st.session_state.settings_repeat_penalty = float(
        sampling.get("repeat_penalty", 1.0)
    )
    st.session_state.settings_presence_penalty = float(
        sampling.get("presence_penalty", 0.0)
    )
    st.session_state.settings_max_tokens = int(sampling.get("max_tokens", 2048))


def _resolve_selected_preset(
    model_id: str, matching: dict, state: dict, chosen_preset_id: Optional[str] = None
) -> tuple:
    """Pick the preset to apply and report whether the widgets must be refreshed.

    Called twice per render: before the combobox exists (to move the combobox to
    the recommended preset of a newly selected model) and again afterwards with
    the combobox value, so a manual switch is detected.

    Returns (preset, widgets_must_be_refreshed).
    """

    model_changed = state.get("preset_auto_model") != model_id
    if model_changed:
        state["preset"] = matching
        state["preset_applied_id"] = matching.get("id")
        state["preset_auto_model"] = model_id
        if chosen_preset_id is None:
            # Still before the widget: selecting a model selects its preset.
            state["preset_selector"] = matching.get("id")
        return matching, True

    if chosen_preset_id is None:
        return matching, False

    if chosen_preset_id != state.get("preset_applied_id"):
        preset = next((p for p in PRESETS if p["id"] == chosen_preset_id), matching)
        state["preset"] = preset
        state["preset_applied_id"] = chosen_preset_id
        return preset, True

    return matching, False


def render_settings_tab():
    ui_components.page_header("Настройки", "модель, sampling, правила")
    config = st.session_state.config

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Модель", config.model or "—")
        c2.metric("Профиль", config.profile)
        c3.metric("Параллелизм", config.max_concurrency)
        c4.metric("Интерфейс", "sidebar" if config.ui_redesign else "tabs")

    st.subheader("Подключение к LM Studio")
    
    if not st.session_state.client:
        init_client_from_config()

    col1, col2 = st.columns(2)
    with col1:
        new_url = st.text_input("LM Studio URL", value=config.lmstudio_url, key="settings_url_input")
    with col2:
        api_key = st.text_input("API Key", value=config.api_key, type="password", key="settings_api_key_input")
    
    if st.button("🔌 Проверить соединение", key="settings_test_conn_btn"):
        old_url, old_key = config.lmstudio_url, config.api_key
        _apply_connection_fields(config, new_url, api_key)
        save_config(config)
        if new_url != old_url or api_key != old_key:
            st.session_state.models = []
        else:
            # "Check connection" should also refresh a stale model list.
            st.session_state.models = []
        _invalidate_connection_cache()

        client = init_client_from_config(force=True)
        if client and st.session_state.get("models"):
            st.success("✅ Соединение установлено")
        elif client:
            st.warning("✅ Сервер отвечает, но список моделей пуст")
        else:
            st.error("❌ Не удалось подключиться к LM Studio")
    
    st.subheader("Выбор модели")
    models = st.session_state.get("models") or []
    if not models and config.model:
        # Keep the settings controls usable even when /v1/models returns an
        # empty list; the model from config.json is still loadable.
        models = [{"id": config.model, "display_name": config.model}]
    if not models:
        st.warning(
            "Список моделей пуст. Проверьте соединение с LM Studio "
            "или загрузите модель вручную."
        )
        if st.button("Обновить список моделей", key="settings_refresh_models_btn"):
            _invalidate_connection_cache()
            st.session_state.models = []
            init_client_from_config(force=True)
            st.rerun()
    else:
        model_options = []
        for m in st.session_state.models:
            display_name = m.get("display_name") or m.get("name") or m.get("id", "")
            model_id = m.get("id", "")
            model_options.append((display_name, model_id, m))
        
        model_ids = [mid for _, mid, _ in model_options]
        selected_display = st.selectbox(
            "Модель",
            options=model_ids,
            format_func=lambda mid: next((d for d, m, _ in model_options if m == mid), mid),
            key="model_selector"
        )
        
        for display_name, model_id, info in model_options:
            if model_id == selected_display:
                st.session_state.model = model_id
                st.session_state.model_info = dict(info) if isinstance(info, dict) else {}
                st.session_state.model_info["id"] = model_id
                if st.session_state.config.model != model_id:
                    st.session_state.config.model = model_id
                    save_config(st.session_state.config)
                break
        
        model_info = st.session_state.get("model_info", {})
        if model_info:
            arch = model_info.get("architecture", "")
            params = model_info.get("params_string", "")
            size_mb = model_info.get("size_bytes", 0) // (1024 * 1024) if model_info.get("size_bytes") else 0
            info_text = f"Архитектура: **{arch}**"
            if params:
                info_text += f", Параметры: **{params}**"
            if size_mb:
                info_text += f", Размер: **{size_mb} МБ**"
            st.caption(info_text)
        
        preset_manager = PresetManager()
        matching = preset_manager.match_preset(st.session_state.get("model_info", {}))
        model_id = st.session_state.get("model")
        preset_options = [{"id": p["id"], "name": p["name"]} for p in PRESETS]

        # Pass 1 (before the combobox exists): a newly selected model selects its
        # recommended preset. Pass 2 (after it) applies a manual switch.
        matching, refresh_widgets = _resolve_selected_preset(
            model_id, matching, st.session_state
        )

        selected_preset_id = st.selectbox(
            "Пресет (рекомендуемый: {})".format(matching.get("name", "Generic")),
            options=[p["id"] for p in preset_options],
            format_func=lambda x: next((p["name"] for p in preset_options if p["id"] == x), x),
            key="preset_selector"
        )

        matching, preset_switched = _resolve_selected_preset(
            model_id, matching, st.session_state, selected_preset_id
        )
        if preset_switched:
            refresh_widgets = True

        if refresh_widgets:
            _apply_preset_widget_state(matching)

        st.info(f"Выбран пресет: **{matching.get('name', 'Generic')}**")

        st.subheader("Параметры загрузки модели")
        st.text_input("Context Length", key="settings_ctx_len")
        ctx_warning = _context_warning(st.session_state.get("settings_ctx_len"))
        if ctx_warning:
            st.warning(ctx_warning)
        st.checkbox("Flash Attention", key="settings_flash_attn")
        st.checkbox(
            "Выгружать KV-кэш на GPU",
            key="settings_offload_kv",
            help="offload_kv_cache_to_gpu. Выключите при нехватке VRAM.",
        )

        st.number_input(
            "Параллельные запросы (конвертер)",
            min_value=1,
            max_value=8,
            value=int(
                st.session_state.get(
                    "settings_max_concurrency",
                    getattr(config, "max_concurrency", 1),
                )
            ),
            step=1,
            key="settings_max_concurrency",
            help=(
                "Двухфазный конвейер конвертера: N ответов модели запрашиваются "
                "параллельно, пост-обработка идёт строго по порядку сцен. "
                "1 — последовательный режим. Выигрыш ограничен: инференс одной "
                "модели сериализуется на GPU."
            ),
        )

        _render_load_model_button()

        st.subheader("Параметры сэмплинга")
        st.slider("Temperature", 0.0, 1.0, step=0.05, key="settings_temp")
        st.slider("Top P", 0.0, 1.0, step=0.05, key="settings_top_p")
        st.number_input("Top K", key="settings_top_k")
        st.slider(
            "Repeat penalty",
            1.0,
            1.5,
            step=0.01,
            key="settings_repeat_penalty",
            help="1.0 — без штрафа; > 1.0 снижает повторы.",
        )
        st.slider(
            "Presence penalty",
            0.0,
            2.0,
            step=0.1,
            key="settings_presence_penalty",
            help="Штраф за уже встречавшиеся токены; 0.0 — выключен.",
        )
        st.number_input(
            "Max tokens",
            min_value=256,
            max_value=32768,
            step=256,
            key="settings_max_tokens",
            help="Максимум токенов на ответ; для reasoning-моделей — 8192+.",
        )
        _apply_sampling_to_preset()
    
    st.subheader("Сохранение настроек")
    config.ui_redesign = st.checkbox(
        "Новый sidebar-интерфейс",
        value=getattr(config, "ui_redesign", True),
        key="settings_ui_redesign",
        help="Экспериментальный app shell: навигация в sidebar и единая дизайн-система.",
    )
    if st.button("💾 Сохранить", key="settings_save_btn"):
        _apply_connection_fields(config, new_url, api_key)
        config.max_concurrency = int(
            st.session_state.get(
                "settings_max_concurrency", config.max_concurrency
            )
        )
        save_config(config)
        st.success("Настройки сохранены")
    
    with st.expander("📋 Лог приложения", expanded=False):
        log_path = BASE_DIR / "logs" / "app.log"
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            st.caption(f"Последние {min(40, len(lines))} записей из {len(lines)}")
            st.code("\n".join(lines[-40:]), language="text")
        else:
            st.caption("Лог пока пуст")


def render_rules_editor():
    st.header("Правила и промпты")
    st.caption(
        "Значения загружаются из `config/rules.json`, `config/prompts/base_system.txt` "
        "и `config/prompts/generator.txt`. Если файлов нет — используются встроенные значения."
    )

    target = st.radio(
        "Что редактируем",
        ["Конвертер (base_system)", "Генератор сцен (generator)"],
        horizontal=True,
        key="rules_prompt_target",
    )

    flash = st.session_state.pop("rules_reload_msg", None)
    if flash:
        st.success(flash)

    _render_banned_words_editor()
    st.divider()
    _render_limits_editor()
    st.divider()
    _render_reask_editor()
    st.divider()

    if target.startswith("Конвертер"):
        _render_system_prompt_editor("base_system")
    else:
        _render_system_prompt_editor("generator")
    st.divider()
    _render_hot_reload()


def _render_hot_reload():
    st.subheader("Применение изменений")

    st.caption(
        "Модули читают конфиги один раз при старте. Нажмите, чтобы перечитать "
        "без перезапуска приложения. Уже идущая генерация продолжит со старыми "
        "значениями — это ограничение текущей сессии."
    )

    if st.button("🔄 Перечитать rules.json, profiles.json и промпты", key="rules_reload_btn"):
        import importlib

        reloaded = []
        # Leaves first: these modules bind rules constants by value
        # (BASE_NEGATIVE, PLACEHOLDER_START, ...), so reloading only `rules`
        # left them with stale copies.
        for module_path in (
            "converter.rules",
            "converter.preprocessing",
            "converter.slot_dedup",
            "converter.layer_repair",
            "converter.response_parser",
            "converter.profiles",
            "converter.verification",
            "converter.editor_logic",
            "converter.pipeline",
        ):
            try:
                importlib.reload(__import__(module_path, fromlist=["*"]))
                reloaded.append(module_path)
            except Exception as e:
                st.error(f"Не удалось перезагрузить {module_path}: {e}")
                return

        st.session_state["rules_reload_msg"] = (
            f"Перечитано: {', '.join(reloaded)}. "
            "Новые значения применяются к следующим вызовам LLM."
        )
        # app.py and the UI modules bind providers/rules at import time; a rerun
        # re-executes the script against the reloaded modules so the list and
        # labels rendered below are fresh immediately.
        st.rerun()


def _rules_path() -> Path:
    return BASE_DIR / "config" / "rules.json"


def _load_rules_doc() -> dict:
    import json
    path = _rules_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    from converter import rules as rules_mod
    return {
        "banned_words": sorted(rules_mod.BANNED_WORDS),
        "banned_abstractions": sorted(rules_mod.BANNED_ABSTRACTIONS),
        "base_negative": rules_mod.BASE_NEGATIVE,
        "limits": rules_mod.LIMITS,
        "eye_contact_patterns": rules_mod.EYE_CONTACT_PATTERNS,
        "name_pattern": rules_mod.NAME_PATTERN.pattern,
    }


def _save_rules_doc(doc: dict) -> None:
    import json
    path = _rules_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")


def _render_banned_words_editor():
    st.subheader("Запрещённые слова")

    doc = _load_rules_doc()

    banned_text = ", ".join(doc.get("banned_words", []))
    abstractions_text = ", ".join(doc.get("banned_abstractions", []))
    negative_text = ", ".join(doc.get("base_negative", []))

    col_w, col_a = st.columns(2)
    with col_w:
        new_banned = st.text_area(
            "Banned words (через запятую)",
            value=banned_text,
            height=160,
            key="rules_banned_words",
        )
    with col_a:
        new_abstractions = st.text_area(
            "Banned abstractions (через запятую)",
            value=abstractions_text,
            height=160,
            key="rules_banned_abstractions",
        )

    new_base_negative = st.text_area(
        "Базовый negative (через запятую)",
        value=negative_text,
        height=90,
        key="rules_base_negative",
    )

    if st.button("💾 Сохранить списки", key="rules_save_lists_btn"):
        def _split(value: str) -> list[str]:
            return [x.strip() for x in value.split(",") if x.strip()]

        doc["banned_words"] = _split(new_banned)
        doc["banned_abstractions"] = _split(new_abstractions)
        doc["base_negative"] = _split(new_base_negative)
        _save_rules_doc(doc)
        if not doc["banned_words"]:
            st.warning(
                "Список banned_words пуст — запрещённые слова не будут "
                "отсекаться (включая safety-слова young/teen)."
            )
        if not doc["banned_abstractions"]:
            st.warning(
                "Список banned_abstractions пуст — абстракции не будут отсекаться."
            )
        st.success(f"Сохранено: {len(doc['banned_words'])} слов, {len(doc['banned_abstractions'])} абстракций")
        st.caption("Нажмите «Перечитать», чтобы применить без перезапуска.")


def _render_limits_editor():
    st.subheader("Лимиты проверки")

    st.caption(
        "Длина positive считается по описанию — всему, что после `{prompt}, ` "
        "(плейсхолдер пользователь заменит позже)."
    )

    doc = _load_rules_doc()
    limits = doc.get("limits", {})

    def _limit(new_key: str, legacy_key: str, default: int) -> int:
        return int(limits.get(new_key, limits.get(legacy_key, default)))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        min_chars = st.number_input(
            "Positive: мин. символов", 1, 1000,
            _limit("positive_min_chars", "positive_min_words", 180),
            key="limits_min_chars",
        )
    with col2:
        max_chars = st.number_input(
            "Positive: макс. символов", 1, 1000,
            _limit("positive_max_chars", "positive_max_words", 300),
            key="limits_max_chars",
        )
    with col3:
        min_tags = st.number_input(
            "Negative: мин. тегов", 1, 50,
            _limit("negative_min_tags", "negative_min_tags", 10),
            key="limits_min_tags",
        )
    with col4:
        max_tags = st.number_input(
            "Negative: макс. тегов", 1, 50,
            _limit("negative_max_tags", "negative_max_tags", 20),
            key="limits_max_tags",
        )

    if st.button("💾 Сохранить лимиты", key="rules_save_limits_btn"):
        if min_chars > max_chars:
            st.error("Минимум символов не может быть больше максимума.")
        elif min_tags > max_tags:
            st.error("Минимум тегов не может быть больше максимума.")
        else:
            doc["limits"] = {
                "positive_min_chars": min_chars,
                "positive_max_chars": max_chars,
                "negative_min_tags": min_tags,
                "negative_max_tags": max_tags,
            }
            _save_rules_doc(doc)
            st.success("Лимиты сохранены. Нажмите «Перечитать» ниже или перезапустите приложение.")


def _clamp_reask(value) -> int:
    """Clamp a stored re-ask count into the supported 0..5 range."""
    try:
        value = int(value)
    except (TypeError, ValueError):
        return 1
    return max(0, min(value, 5))


def _render_reask_editor():
    st.subheader("Повторный запрос (re-ask)")

    st.caption(
        "Если после обработки остаются нарушения, модель переспрашивается ещё раз. "
        "На маломощном CPU это удваивает время на сцену — поставьте 0 для отключения."
    )

    doc = _load_rules_doc()
    current = _clamp_reask(doc.get("max_reask_attempts", 1))

    choice = st.radio(
        "Количество повторных запросов",
        options=[0, 1, 2, 3, 4, 5],
        index=current,
        format_func=lambda x: {
            0: "0 — отключить (быстрее, нарушения только логируются)",
            1: "1 — один повтор",
            2: "2 — два повтора (медленнее, чище результат)",
        }.get(x, f"{x} — {x} повторов"),
        key="reask_attempts_radio",
    )

    # Saving is explicit: an out-of-range stored value must never be silently
    # rewritten just because the tab was opened.
    if st.button("💾 Сохранить количество повторов", key="reask_save_btn"):
        if choice == current:
            st.info("Значение не изменилось")
        else:
            doc["max_reask_attempts"] = choice
            _save_rules_doc(doc)
            st.success(f"Сохранено: повторов {choice}. Нажмите «Перечитать» для применения.")


def _system_prompt_path(kind: str = "base_system") -> Path:
    if kind == "generator":
        return BASE_DIR / "config" / "prompts" / "generator.txt"
    return BASE_DIR / "config" / "prompts" / "base_system.txt"


def _render_system_prompt_editor(kind: str = "base_system"):
    is_generator = kind == "generator"
    st.subheader("Системный промпт генератора" if is_generator else "Системный промпт конвертера")

    path = _system_prompt_path(kind)

    if path.exists():
        current = path.read_text(encoding="utf-8")
    else:
        from converter.profiles import (
            DEFAULT_BASE_SYSTEM,
            DEFAULT_GENERATOR_SYSTEM,
        )
        current = DEFAULT_GENERATOR_SYSTEM if is_generator else DEFAULT_BASE_SYSTEM

    help_text = (
        "Плейсхолдеры {{BAN_LIST}}, {{ABSTRACTION_LIST}}, {{BASE_NEGATIVE}} "
        "заменяются актуальными значениями из rules.json"
    )
    if is_generator:
        help_text += ". Маркеры NAME/ROLE/ACTION/PLACE/POSITIVE/NEGATIVE разбираются парсером — не переименовывайте их."

    edited = st.text_area(
        "Системный промпт",
        value=current,
        height=300,
        key=f"rules_system_prompt_{kind}",
        help=help_text,
    )

    col_reset, col_save = st.columns([1, 1])
    with col_reset:
        if st.button("↩️ Сбросить к встроенному", key=f"rules_reset_prompt_{kind}"):
            from converter.profiles import DEFAULT_BASE_SYSTEM, DEFAULT_GENERATOR_SYSTEM
            default = DEFAULT_GENERATOR_SYSTEM if is_generator else DEFAULT_BASE_SYSTEM
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(default, encoding="utf-8")
            st.success("Сброшено к встроенному промпту")
            st.rerun()
    with col_save:
        if st.button("💾 Сохранить промпт", key=f"rules_save_prompt_{kind}"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(edited, encoding="utf-8")
            try:
                from converter.prompt_history import record_snapshot

                record_snapshot(kind, edited, metadata={"source": "rules_editor"})
            except Exception:
                pass
            st.success("Промпт сохранён. Нажмите «Перечитать» ниже, чтобы применить без перезапуска.")


class _EstimateCount:
    """Minimal config stand-in for the shared _estimate_run helper."""

    def __init__(self, count: int):
        self.count = count


@st.fragment(run_every="1s")
def _render_converter_estimate(scenes_count: int) -> None:
    """Live top estimate of the converter tab.

    The old caption was rendered once per full script run and froze for the
    whole batch; as a fragment it re-reads the run state every second and
    converges to the observed per-scene time.
    """
    state = generator_runner.get_state()
    client = st.session_state.client

    if generator_runner.is_running() or state.loading_model:
        remaining = max(0, state.total - state.processed)
        if state.avg_seconds:
            eta_min = remaining * state.avg_seconds / 60.0
            st.caption(
                f"Идёт прогон: {state.processed}/{state.total} · "
                f"наблюдаемое среднее ~{state.avg_seconds:.0f} с/сцену · "
                f"осталось ~{eta_min:.1f} мин"
            )
        else:
            st.caption(
                f"Идёт прогон: {state.processed}/{state.total} — "
                "наблюдаемое среднее появится после первых сцен"
            )
        return

    estimate_minutes, per_scene_min, backend = _estimate_run(
        _EstimateCount(scenes_count), client, mode="conversion"
    )
    st.session_state.converter_est_per_scene_min = per_scene_min
    observed = bool(state.conversion_avg_seconds)
    st.caption(
        f"Оценка: ~{estimate_minutes:.0f} мин всего "
        f"({scenes_count} сцен × ~{per_scene_min * 60:.0f} с/сцену на {backend}"
        + ("; по наблюдаемому среднему последнего прогона" if observed else "; грубая оценка, уточнится после первых сцен")
        + "). Прогресс сохраняется — прогон можно прервать и продолжить."
    )


def render_main_tab():
    ui_components.page_header(
        "Конвертация промптов",
        "пакетная обработка через LM Studio",
        status="ok" if st.session_state.get("client") else "warn",
    )

    if not st.session_state.client:
        init_client_from_config()

    input_col, output_col = st.columns([2, 3])
    with input_col:
        input_scenes = _render_converter_input()
    if input_scenes:
        with output_col:
            _render_converter_output(input_scenes)


def _render_converter_input() -> list[InputScene]:
    init_session_state()
    ensure_preset_for_model()

    input_scenes: list[InputScene] = []
    st.subheader("Источник данных")
    input_mode = st.radio("Тип входа", ["JSON файл", "Папка с TXT файлами"], key="main_input_mode")
    
    scenes = []
    
    if input_mode == "JSON файл":
        uploaded = st.file_uploader(
            "Загрузить JSON файл",
            type="json",
            accept_multiple_files=False,
            key="main_json_uploader",
        )
        if uploaded:
            cache_key = f"{uploaded.name}:{uploaded.size}"
            cached = st.session_state.get("_conv_json_cache")
            if cached and cached.get("key") == cache_key:
                scenes = list(cached["scenes"])
            else:
                try:
                    data = decode_json_bytes(uploaded.getvalue())
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    st.error(f"Не удалось прочитать JSON: {exc}")
                    data = []
                if isinstance(data, dict):
                    data = [data]
                if not isinstance(data, list):
                    st.error("JSON должен содержать массив сцен или один объект сцены.")
                    data = []
                for idx, item in enumerate(data):
                    if not isinstance(item, dict):
                        continue
                    prompt = item.get("prompt") or item.get("positive") or ""
                    if not prompt:
                        continue
                    scenes.append(
                        {
                            "name": item.get("name") or f"{idx + 1:03d}_scene",
                            "prompt": prompt,
                            "negative_prompt": item.get("negative_prompt")
                            or item.get("negative")
                            or "",
                        }
                    )
                st.session_state["_conv_json_cache"] = {
                    "key": cache_key,
                    "scenes": scenes,
                }
    else:
        input_type = st.radio("Режим ввода", ["Локальный путь", "Загрузка файлов"], key="main_txt_input_type")
        if input_type == "Локальный путь":
            path = st.text_input(
                "Путь к папке с TXT",
                value="",
                key="main_txt_path_input",
                placeholder="path/to/txt_folder",
            )
            txt_path = Path(path)
            if txt_path.exists():
                txt_files = sorted(txt_path.glob("*.txt"))
                sig = (
                    str(txt_path),
                    tuple((f.name, f.stat().st_mtime_ns) for f in txt_files),
                )
                cached = st.session_state.get("_conv_txt_cache")
                if cached and cached.get("key") == sig:
                    scenes = list(cached["scenes"])
                else:
                    for tf in txt_files:
                        content = read_text_file(tf).strip()
                        if content:
                            scenes.append({"name": tf.stem, "prompt": content, "negative_prompt": ""})
                    st.session_state["_conv_txt_cache"] = {
                        "key": sig,
                        "scenes": scenes,
                    }
        else:
            uploaded = st.file_uploader("Загрузить TXT файлы", type="txt", accept_multiple_files=True, key="main_txt_uploader")
            sig = tuple((uf.name, uf.size) for uf in uploaded)
            cached = st.session_state.get("_conv_txt_upload_cache")
            if cached and cached.get("key") == sig:
                scenes = list(cached["scenes"])
            else:
                for uf in uploaded:
                    content = decode_text_bytes(uf.getvalue()).strip()
                    if content:
                        scenes.append({"name": uf.name.rsplit(".", 1)[0], "prompt": content, "negative_prompt": ""})
                st.session_state["_conv_txt_upload_cache"] = {
                    "key": sig,
                    "scenes": scenes,
                }
    
    if scenes:
        st.success(f"Найдено {len(scenes)} сцен")

        _render_converter_estimate(len(scenes))

        with st.expander("👁 Предпросмотр сцен", expanded=False):
            preview_count = st.slider("Сколько показать", 1, min(50, len(scenes)), min(5, len(scenes)), key="main_preview_slider")
            for idx, scene in enumerate(scenes[:preview_count]):
                text = scene.get("prompt", scene.get("positive", ""))
                neg = scene.get("negative_prompt", scene.get("negative", ""))
                st.markdown(f"**{idx + 1}. `{scene.get('name', '?')}`** — {len(text)} симв.")
                st.caption(text[:220] + ("…" if len(text) > 220 else ""))
                if neg:
                    st.caption(f"Negative: {neg[:160]}")
                st.divider()

        with st.container(border=True):
            s1, s2, s3 = st.columns(3)
            s1.metric("Модель", st.session_state.get("model") or "не выбрана")
            s2.metric("Профиль", st.session_state.get("profile", "photoreal"))
            s3.metric("Сцен", len(scenes))

        st.subheader("Re-ask при нарушениях")
        c1, c2, c3, c4 = st.columns(4)
        c1.checkbox(
            "Environment",
            value=bool(st.session_state.get("conv_reask_env", True)),
            key="conv_reask_env",
        )
        c2.checkbox(
            "Light",
            value=bool(st.session_state.get("conv_reask_light", True)),
            key="conv_reask_light",
        )
        c3.checkbox(
            "Exposure area",
            value=bool(st.session_state.get("conv_reask_area", True)),
            key="conv_reask_area",
        )
        c4.checkbox(
            "Outfit",
            value=bool(st.session_state.get("conv_reask_outfit", True)),
            key="conv_reask_outfit",
        )

        st.subheader("Параметры обработки")
        st.session_state.output_file = st.text_input("Имя выходного файла", value="result.json", key="main_output_name_input")
        st.session_state.comment = st.text_area("Комментарий для LLM", placeholder="Добавьте особенности стиля...", key="main_comment_input")
        profile_labels = {
            "photoreal": "Фотореализм",
            "sdxl_base": "База SDXL",
            "anime_booru": "Anime Booru",
            "hybrid": "Гибрид",
            "nsfw": "NSFW (мотивированное обнажение)",
        }
        profile_ids = [profile["id"] for profile in PROFILES]
        st.session_state.profile = st.selectbox(
            "Профиль",
            options=profile_ids,
            format_func=lambda pid: profile_labels.get(pid, pid),
            key="main_profile_select",
        )
        st.checkbox(
            "Дописать в существующий файл (не перезаписывать)",
            value=False,
            key="main_continue_checkbox",
            help="Новые сцены добавляются в конец выходного файла вместо его очистки.",
        )

        try:
            input_scenes = [InputScene(**s) for s in scenes]
        except Exception as e:
            st.error(f"Ошибка валидации сцен: {e}")
            return []

        state = generator_runner.get_state()
        cols = st.columns(4)
        cols[0].metric("Сцен", len(input_scenes))
        cols[1].metric("Готово", state.processed)
        cols[2].metric("С нарушениями", state.failed_checks_total)
        cols[3].metric(
            "Среднее",
            f"{state.avg_seconds:.0f} с" if state.avg_seconds else "—",
        )

    return input_scenes


def _render_converter_output(input_scenes: list[InputScene]) -> None:
    if not input_scenes:
        return

    _render_resume_panel(
        input_scenes,
        output_name=_output_stem(st.session_state.output_file),
    )

    state = generator_runner.get_state()
    if generator_runner.is_running() or state.loading_model:
        if state.mode == "conversion":
            _render_generation_status()
        else:
            st.info("Идёт генерация сцен — откройте вкладку «Генератор».")
    elif state.started and state.mode == "conversion":
        _render_generation_result_panel(state)

    if not generator_runner.is_running():
        if st.button("🚀 Запустить генерацию", key="main_run_btn"):
            if not st.session_state.client:
                st.error("LLM клиент не инициализирован")
                return

            if not st.session_state.model and st.session_state.config.model:
                st.session_state.model = st.session_state.config.model

            if not st.session_state.model:
                st.error("Модель не выбрана. Выберите модель во вкладке «Настройки».")
                return

            model = st.session_state.model
            preset = st.session_state.preset or {}
            output_stem = _output_stem(st.session_state.output_file)

            started = generator_runner.start_conversion(
                scenes=input_scenes,
                output_name=output_stem,
                comment=st.session_state.comment,
                profile=st.session_state.profile,
                client=st.session_state.client,
                preset=preset,
                model=model,
                resume_index=int(st.session_state.get("resume_index", 0)),
                continue_file=bool(st.session_state.get("main_continue_checkbox", False)),
                max_concurrency=int(st.session_state.get("settings_max_concurrency", 1)),
                reask_environment=bool(st.session_state.get("conv_reask_env", True)),
                reask_light=bool(st.session_state.get("conv_reask_light", True)),
                reask_exposure_area=bool(
                    st.session_state.get("conv_reask_area", True)
                ),
                reask_outfit=bool(st.session_state.get("conv_reask_outfit", True)),
            )

            if started:
                st.rerun()
            else:
                from converter import activity

                st.error(
                    f"Не удалось запустить конвертацию: {activity.describe() or 'прогон уже выполняется'}."
                )

        if st.button("🔍 Проверить без LLM (dry-run)", key="main_dryrun_btn"):
            st.session_state.dryrun_report = _dry_run_report(input_scenes)

    _render_dryrun_report()


def _dry_run_report(scenes: list[InputScene]) -> dict:
    """Validate input scenes with the deterministic checks only (no LLM).

    Raw inputs are *expected* to violate the rules — the report shows which
    scenes are malformed and what the converter will have to repair, before
    spending any generation time.
    """
    from converter.rules import verify_scene, nudity_input_hint

    rows = []
    for idx, scene in enumerate(scenes):
        violations = verify_scene({
            "name": scene.name,
            "positive": scene.prompt,
            "negative": scene.negative_prompt,
        })
        rows.append({
            "index": idx,
            "name": scene.name,
            "blocked": [v.value for v in violations.violations],
            "soft": [v.value for v in violations.soft_violations],
            "implied_nudity": bool(nudity_input_hint(scene.prompt)),
        })
    return {"rows": rows}


def _render_dryrun_report() -> None:
    report = st.session_state.get("dryrun_report")
    if not report:
        return

    rows = report["rows"]
    flagged = [r for r in rows if r["blocked"]]
    st.subheader("Dry-run проверка (без LLM)")
    st.caption(
        f"Проверено {len(rows)} сцен: {len(flagged)} с нарушениями правил. "
        "Нарушения на сырых входах ожидаемы — конвертер будет чинить их через LLM."
    )

    st.dataframe(
        [
            {
                "#": r["index"] + 1,
                "name": r["name"],
                "нарушений": len(r["blocked"]),
                "мягких": len(r["soft"]),
                "обнажение из входа": "да" if r["implied_nudity"] else "",
            }
            for r in rows
        ],
        width="stretch",
        hide_index=True,
    )

    if flagged:
        with st.expander(f"Детали нарушений ({len(flagged)} сцен)"):
            for r in flagged[:50]:
                st.markdown(f"**#{r['index'] + 1} `{r['name'] or '(без имени)'}`**")
                if r["blocked"]:
                    st.text("Блокирующие: " + ", ".join(r["blocked"]))
                if r["soft"]:
                    st.text("Мягкие: " + ", ".join(r["soft"]))
        if len(flagged) > 50:
            st.caption(f"Показаны первые 50 из {len(flagged)}")

    if st.button("Скрыть отчёт", key="dryrun_hide_btn"):
        st.session_state.dryrun_report = None
        st.rerun()


def _render_resume_panel(
    scenes: list[InputScene], output_name: Optional[str] = None
) -> None:
    """Offer to continue an interrupted run of the same input + output."""
    resume_index = resume_index_from_progress(scenes, output_name=output_name)

    if resume_index <= 0 or resume_index >= len(scenes):
        st.session_state.resume_index = 0
        return

    st.session_state.resume_index = resume_index
    st.warning(
        f"Найден незавершённый прогон того же входа: обработано {resume_index} "
        f"из {len(scenes)} сцен."
    )
    st.info("Запустите генерацию — она продолжит с первой необработанной сцены.")


@st.fragment(run_every="1s")
def _render_generation_status():
    """Auto-refreshing status panel with a Stop button."""
    state = generator_runner.get_state()

    if state.error:
        st.error(f"❌ Ошибка генерации: {state.error}")
        return

    if not state.running or state.done:
        st.rerun()
        return

    if state.loading_model or not state.model_ready:
        label = f"⏳ Загрузка модели {state.model} в LM Studio…"
    else:
        label = f"⏳ Обработка сцен {state.processed} из {state.total}…"

    with st.status(label, expanded=True):
        if state.loading_model or not state.model_ready:
            st.caption("Загрузка модели может занять до минуты…")
        else:
            st.progress(state.progress)
            remaining = max(0, state.total - state.processed)
            if state.avg_seconds:
                per_scene_seconds = state.avg_seconds
                eta = remaining * per_scene_seconds
                st.caption(
                    f"Наблюдаемое среднее: {per_scene_seconds:.0f} с/сцену · "
                    f"осталось ~{eta / 60:.1f} мин"
                )
            else:
                per_scene = st.session_state.get("converter_est_per_scene_min") or 1.5
                st.caption(
                    f"Оценка до первых сцен: ~{per_scene:.1f} мин на сцену · "
                    f"осталось ~{remaining * per_scene:.0f} мин"
                )
            if state.last_scene_seconds:
                st.caption(f"Последняя сцена: {state.last_scene_seconds:.0f} с")
            if state.last_scene:
                st.caption(f"Последняя сцена: `{state.last_scene}`")

        st.caption("Панель обновляется автоматически раз в секунду.")

        if st.button("🛑 Остановить генерацию", type="primary", key="converter_stop_btn"):
            generator_runner.request_stop()
            st.warning("Останавливаю после текущей сцены…")

    return


def _render_generation_result_panel(state):
    """Static panel shown after generation finished, stopped or failed."""
    if state.error:
        st.error(f"❌ Ошибка генерации: {state.error}")
        if st.button("🗑 Очистить результаты", key="converter_error_clear_btn"):
            generator_runner.reset()
            st.rerun()
        return

    total = state.total or 0
    processed = state.processed or len(state.results)
    file_count = len(state.results)
    suffix = f" | в файле {file_count} сцен" if file_count != processed else ""
    if state.stopped:
        st.warning(
            f"Остановлено пользователем — обработано {processed} из {total}{suffix}"
        )
    else:
        st.success(f"Генерация завершена — обработано {processed} из {total}{suffix}")

    _render_generation_results(state, stopped=state.stopped)


def _render_generation_results(state, stopped: bool = False):
    results = state.results
    if not results:
        if stopped:
            st.info("Нет сохранённых результатов — файл был очищен при запуске.")
        else:
            st.error("Результатов нет. Проверьте подключение к LM Studio и загрузку модели.")
        return

    processed = [scene_to_dict(r) for r in results]
    success = sum(1 for r in processed if r.get("prompt"))

    # Aggregates come from the worker (GeneratorState): the on-disk records
    # carry neither _source nor failed_checks, so they cannot be recomputed
    # with the pipeline's exact rule context here.
    col1, col2, col3 = st.columns(3)
    col1.metric("Обработано", f"{success}/{state.total}")
    col2.metric("Удалено LoRA", state.lora_dropped_total)
    col3.metric("С нарушениями", state.failed_checks_total)

    output_name = state.output_name or "result.json"
    st.caption(f"Сохранено в `{get_output_path(output_name)}`")

    if stopped:
        st.warning("Частичный результат — недостающие сцены не обработаны.")

    download_name = (
        output_name if output_name.lower().endswith(".json") else f"{_output_stem(output_name)}.json"
    )

    st.download_button(
        "📥 Скачать JSON",
        data=json.dumps(processed, indent=2, ensure_ascii=False),
        file_name=download_name,
        key="converter_download_btn",
    )

    if st.button("🗑 Очистить результаты", key="converter_clear_btn"):
        generator_runner.reset()
        st.rerun()


def render_editor_tab():
    from ui_editor import render_editor_ui
    render_editor_ui()


def render_chat_ui_tab():
    from ui_chat import render_chat_tab
    render_chat_tab()


def render_generator_tab_ui():
    from ui_generator import render_generator_tab
    render_generator_tab()


def main():
    st.set_page_config(
        page_title="SDXL Prompt Studio",
        page_icon="🎨",
        layout="wide",
    )
    ui_components.inject_theme()

    if not st.session_state.client:
        init_client_from_config()

    pages = [
        "Конвертер",
        "Генератор сцен",
        "Чат",
        "Редактор",
        "Правила",
        "Настройки",
    ]

    renderers = {
        "Конвертер": render_main_tab,
        "Генератор сцен": render_generator_tab_ui,
        "Чат": render_chat_ui_tab,
        "Редактор": render_editor_tab,
        "Правила": render_rules_editor,
        "Настройки": render_settings_tab,
    }

    if getattr(st.session_state.config, "ui_redesign", True):
        with st.sidebar:
            ui_components.page_header(
                "SDXL Prompt Studio", "локальный конвейер промптов"
            )
            if st.session_state.client:
                render_server_status(st.session_state.client)
            st.divider()
            active = st.radio(
                "Раздел",
                pages,
                key="active_page",
                label_visibility="collapsed",
            )
            st.caption("Модель, sampling и правила — в разделе «Настройки».")
            st.caption(f"Сборка {ui_components.BUILD}")
        renderers[active]()
    else:
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(pages)
        with tab1:
            render_main_tab()
        with tab2:
            render_generator_tab_ui()
        with tab3:
            render_chat_ui_tab()
        with tab4:
            render_editor_tab()
        with tab5:
            render_rules_editor()
        with tab6:
            render_settings_tab()


if __name__ == "__main__":
    main()
