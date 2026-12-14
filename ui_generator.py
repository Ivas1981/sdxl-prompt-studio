"""Generator tab — invents N original scenes and writes them as a prompt file."""


import streamlit as st

import ui_components

from converter.generator_runner import (
    GeneratorConfig,
    GeneratorState,
    get_state,
    is_running,
    request_stop,
    reset as reset_generator,
    start_generation,
)
from converter import profiles as profiles_module
from converter.rules import description_length
from converter.schema import scene_to_dict

THEME_PLACEHOLDER = (
    "night office\nsubway platform\nbeach at dawn\nhotel room\n"
)

PROFILE_LABELS = {
    "photoreal": "Фотореализм",
    "sdxl_base": "База SDXL",
    "anime_booru": "Anime Booru",
    "hybrid": "Гибрид",
    "nsfw": "NSFW (мотивированное обнажение)",
}


def _init_state():
    st.session_state.setdefault("gen_themes_text", "")
    st.session_state.setdefault("gen_count", 10)
    st.session_state.setdefault("gen_profile", "nsfw")
    st.session_state.setdefault("gen_output", "generated.json")
    st.session_state.setdefault("gen_comment", "")
    st.session_state.setdefault("gen_continue", False)
    st.session_state.setdefault("gen_temperature", 0.2)


def _persist(key: str, target: str) -> None:
    """Copy a widget value to a non-widget session key.

    Streamlit drops widget state when the widget is not rendered (e.g. after
    switching to another sidebar page). Keeping a mirror in a plain session key
    lets the page restore the user's input when it is rendered again.
    """
    if key in st.session_state:
        st.session_state[target] = st.session_state[key]


def render_generator_tab():
    ui_components.page_header(
        "Генератор сцен",
        "авторские сцены по темам",
        status="ok" if st.session_state.get("client") else "warn",
    )
    _init_state()

    if not st.session_state.client:
        from app import init_client_from_config
        init_client_from_config()
    if not st.session_state.client:
        st.error("Нет подключения к LM Studio. Проверьте настройки.")
        return

    if not st.session_state.model and st.session_state.config.model:
        st.session_state.model = st.session_state.config.model

    from app import ensure_preset_for_model

    ensure_preset_for_model()

    st.caption(f"Модель: {st.session_state.model or 'не выбрана'}")

    _render_controls()

    state = get_state()
    cols = st.columns(4)
    cols[0].metric("Запрошено", state.requested)
    cols[1].metric("Готово", state.generated)
    cols[2].metric("Дубли", state.skipped_duplicates)
    cols[3].metric("С нарушениями", state.failed_checks)

    if is_running():
        _render_status(state)
    elif state.started:
        _render_result_panel(state)


def _render_controls():
    st.subheader("Темы")

    st.caption(
        "По одной теме на строку. Сцены распределяются по темам по кругу. "
        "Оставьте пустым — тема придумывается моделью."
    )
    st.text_area(
        "Темы",
        value=st.session_state.gen_themes_text,
        height=120,
        key="gen_themes_input",
        placeholder=THEME_PLACEHOLDER,
        label_visibility="collapsed",
        on_change=lambda: _persist("gen_themes_input", "gen_themes_text"),
    )

    col_count, col_profile = st.columns(2)
    with col_count:
        st.number_input(
            "Количество сцен",
            min_value=1,
            max_value=1000,
            value=st.session_state.gen_count,
            step=1,
            key="gen_count_input",
            on_change=lambda: _persist("gen_count_input", "gen_count"),
        )
    with col_profile:
        profile_ids = [p["id"] for p in profiles_module.PROFILES]
        default_profile = st.session_state.get("gen_profile", "nsfw")
        st.selectbox(
            "Профиль",
            options=profile_ids,
            index=(
                profile_ids.index(default_profile)
                if default_profile in profile_ids
                else 0
            ),
            format_func=lambda x: PROFILE_LABELS.get(x, x),
            key="gen_profile_input",
            on_change=lambda: _persist("gen_profile_input", "gen_profile"),
        )

    col_file, col_temp = st.columns(2)
    with col_file:
        st.text_input(
            "Имя выходного файла",
            value=st.session_state.gen_output,
            key="gen_output_input",
            on_change=lambda: _persist("gen_output_input", "gen_output"),
        )
    with col_temp:
        st.slider(
            "Рандомизация (temperature)",
            0.0,
            1.2,
            float(st.session_state.gen_temperature),
            0.05,
            key="gen_temperature_input",
            help="Выше — более неожиданные сцены, ниже — предсказуемее",
            on_change=lambda: _persist(
                "gen_temperature_input", "gen_temperature"
            ),
        )

    st.text_area(
        "Дополнительные указания",
        value=st.session_state.gen_comment,
        height=80,
        key="gen_comment_input",
        placeholder="Например: избегать воды, только интерьеры",
        on_change=lambda: _persist("gen_comment_input", "gen_comment"),
    )

    st.checkbox(
        "Продолжить существующий файл",
        value=st.session_state.gen_continue,
        key="gen_continue_input",
        help="Дописать сцены в конец файла, продолжить нумерацию и учесть уже занятые слоты",
        on_change=lambda: _persist("gen_continue_input", "gen_continue"),
    )

    st.write("Re-ask при нарушениях:")
    c1, c2, c3, c4 = st.columns(4)
    c1.checkbox(
        "Environment",
        value=bool(st.session_state.get("gen_reask_env_saved", True)),
        key="gen_reask_env",
        on_change=lambda: _persist(
            "gen_reask_env", "gen_reask_env_saved"
        ),
    )
    c2.checkbox(
        "Light",
        value=bool(st.session_state.get("gen_reask_light_saved", True)),
        key="gen_reask_light",
        on_change=lambda: _persist(
            "gen_reask_light", "gen_reask_light_saved"
        ),
    )
    c3.checkbox(
        "Exposure area",
        value=bool(st.session_state.get("gen_reask_area_saved", True)),
        key="gen_reask_area",
        on_change=lambda: _persist(
            "gen_reask_area", "gen_reask_area_saved"
        ),
    )
    c4.checkbox(
        "Outfit",
        value=bool(st.session_state.get("gen_reask_outfit_saved", True)),
        key="gen_reask_outfit",
        on_change=lambda: _persist(
            "gen_reask_outfit", "gen_reask_outfit_saved"
        ),
    )
    st.caption(
        "Текущие: "
        f"env={st.session_state.get('gen_reask_env_saved', True)}, "
        f"light={st.session_state.get('gen_reask_light_saved', True)}, "
        f"area={st.session_state.get('gen_reask_area_saved', True)}, "
        f"outfit={st.session_state.get('gen_reask_outfit_saved', True)}"
    )

    _render_run_button()


def _collect_config() -> GeneratorConfig:
    themes = [
        line.strip()
        for line in st.session_state.get("gen_themes_input", "").splitlines()
        if line.strip()
    ]

    output_name = st.session_state.get("gen_output_input", "generated.json") or "generated.json"
    if not output_name.lower().endswith(".json"):
        output_name += ".json"

    return GeneratorConfig(
        themes=themes,
        count=int(st.session_state.get("gen_count_input", 10)),
        profile=st.session_state.get("gen_profile_input", "nsfw"),
        output_name=output_name,
        comment=st.session_state.get("gen_comment_input", ""),
        continue_file=bool(st.session_state.get("gen_continue_input", False)),
        temperature=float(st.session_state.get("gen_temperature_input", 0.2)),
        preset=dict(st.session_state.get("preset") or {}),
        model=st.session_state.get("model", ""),
        reask_environment=bool(
            st.session_state.get(
                "gen_reask_env_saved",
                st.session_state.get("gen_reask_env", True),
            )
        ),
        reask_light=bool(
            st.session_state.get(
                "gen_reask_light_saved",
                st.session_state.get("gen_reask_light", True),
            )
        ),
        reask_exposure_area=bool(
            st.session_state.get(
                "gen_reask_area_saved",
                st.session_state.get("gen_reask_area", True),
            )
        ),
        reask_outfit=bool(
            st.session_state.get(
                "gen_reask_outfit_saved",
                st.session_state.get("gen_reask_outfit", True),
            )
        ),
    )


# Rough per-scene defaults when no measurement exists yet. The GPU value is an
# approximation — real speed depends on the card; the last run's measured average
# overrides it via get_state().
CPU_PER_SCENE_MIN = 1.5
GPU_PER_SCENE_MIN = 0.4


def _estimate_run(config: GeneratorConfig, client, mode: str = "generation") -> tuple:
    """Estimate run length and label the backend.

    LM Studio only exposes whether a loaded model offloads its KV cache to a GPU
    (see LMStudioClient.get_model_backend), not the actual compute device, so the
    backend is reported from the load configuration. The per-scene time comes from
    the last run's measured average when available; otherwise from a rough default
    scaled by the backend label.

    `mode` selects which average to use: "conversion" or "generation". This
    prevents a fast generator run from making the converter estimate look too
    optimistic (and vice versa).
    """
    backend = "CPU"
    if client is not None:
        model = st.session_state.get("model", "")
        try:
            from app import _cached_loaded_models

            loaded = _cached_loaded_models(client)
            match = next((m for m in loaded if m["id"] == model), None)
            backend = "GPU" if match and match.get("offload_kv_cache_to_gpu") else "CPU"
        except Exception:
            # Lightweight clients used in tests only expose get_model_backend.
            try:
                backend = client.get_model_backend(model)
            except Exception:
                backend = "CPU"

    state = get_state()
    if mode == "conversion":
        observed = getattr(state, "conversion_avg_seconds", 0.0) or 0.0
    else:
        observed = getattr(state, "generation_avg_seconds", 0.0) or 0.0
    if not observed:
        observed = getattr(state, "avg_seconds", 0.0) or 0.0

    per_scene = observed / 60.0 if observed > 0 else (
        GPU_PER_SCENE_MIN if backend == "GPU" else CPU_PER_SCENE_MIN
    )
    return config.count * per_scene, per_scene, backend


def _render_interrupted_hint(config: GeneratorConfig) -> None:
    """Offer to continue an interrupted generation on the same output file.

    A generation leaves two traces (appended scenes + slots sidecar). Without
    this hint the natural recovery is to notice the file afterwards — or to
    silently overwrite it with a fresh run.
    """
    try:
        from converter.generator_runner import detect_interrupted_generation

        interrupted = detect_interrupted_generation(config.output_name)
    except Exception:
        return

    if not interrupted:
        return

    slots_note = "sidecar найден" if interrupted["known_slots"] else "sidecar отсутствует"
    st.info(
        f"Обнаружен незавершённый прогон: в `outputs/{config.output_name}` уже "
        f"{interrupted['scene_count']} сцен ({slots_note}, последняя "
        f"{interrupted['last_number']:04d}). Включите «Продолжить существующий файл», "
        "чтобы дописать их — иначе файл будет перезаписан."
    )


def _render_run_button():
    config = _collect_config()
    client = st.session_state.client

    if config.continue_file:
        st.info(
            f"Режим продолжения: новые сцены допишутся в `outputs/{config.output_name}`, "
            "нумерация продолжится с последней, дедуп учтёт уже существующие слоты."
        )
    else:
        st.warning(
            f"Режим новой генерации: `outputs/{config.output_name}` будет перезаписан."
        )
        _render_interrupted_hint(config)

    estimate_minutes, per_scene, backend = _estimate_run(config, client)
    st.caption(
        f"Оценка: ~{estimate_minutes:.0f} мин ({config.count} сцен × ~{per_scene:.1f} мин {backend}). "
        "Прогресс сохраняется после каждой сцены — генерацию можно прервать и продолжить."
    )

    overlay = profiles_module.get_profile(config.profile).get("system_overlay") or ""
    if "LOGIC OF EXPOSURE" in overlay:
        st.caption("Профиль: правило обнажения активно.")
    else:
        st.warning(
            f"Профиль `{config.profile}` не содержит правила обнажения — темы и комментарии "
            "про наготу/интимность не будут работать. Выберите профиль `nsfw`."
        )

    if is_running():
        st.button("⏳ Генерация идёт…", disabled=True, key="gen_run_disabled")
        return

    if st.button("🚀 Сгенерировать", type="primary", key="gen_run_btn"):
        if not config.count:
            st.error("Укажите количество сцен")
            return

        if not st.session_state.model:
            st.error("Модель не выбрана. Выберите её во вкладке «Настройки».")
            return

        reset_generator()
        started = start_generation(config, client)
        if started:
            st.rerun()
        else:
            from converter import activity

            st.error(
                f"Не удалось запустить генерацию: {activity.describe() or 'прогон уже выполняется'}."
            )


@st.fragment(run_every="1s")
def _render_status(state: GeneratorState):
    if not is_running():
        st.rerun()
        return

    if state.loading_model or not state.model_ready:
        st.status(
            f"⏳ Загрузка модели {state.model or 'в LM Studio'}…",
            state="running",
            expanded=True,
        )
        st.caption("Загрузка может занять до минуты. Если она длится дольше — сбросьте прогон.")
        if st.button("🔄 Сбросить зависшую загрузку", key="gen_reset_loading_btn"):
            reset_generator()
            st.rerun()
        return

    eta_text = _format_eta(state.eta_seconds)

    with st.status(
        f"⏳ Сгенерировано {state.generated} из {state.requested} — осталось ~{eta_text}",
        expanded=True,
    ):
        st.progress(state.progress)

        col1, col2, col3 = st.columns(3)
        col1.caption(f"Готово: **{state.generated}**")
        col2.caption(f"Пропущено дубликатов: **{state.skipped_duplicates}**")
        avg_seconds = state.generation_avg_seconds or state.avg_seconds
        col3.caption(f"Среднее на сцену: **{avg_seconds:.0f}с**")

        if state.last_scene_seconds:
            st.caption(f"Последняя сцена: {state.last_scene_seconds:.0f}с")
        if state.current_scene_elapsed:
            st.caption(f"Текущая сцена: {state.current_scene_elapsed:.0f}с")
        if state.elapsed_seconds:
            st.caption(f"Прошло: {state.elapsed_seconds / 60:.1f} мин")

        if state.last_name:
            st.caption(f"Последняя сцена: `{state.last_name}`")

        st.caption("Панель обновляется раз в секунду.")

        if st.button("🛑 Остановить", type="primary", key="gen_stop_btn"):
            request_stop()
            st.warning("Останавливаю после текущей сцены…")

        if st.button("🔄 Сбросить зависший прогон", key="gen_reset_stuck_btn"):
            reset_generator()
            st.rerun()


def _render_result_panel(state: GeneratorState):
    if state.error:
        st.error(f"❌ Ошибка генерации: {state.error}")
        if st.button("🗑 Очистить", key="gen_error_clear_btn"):
            reset_generator()
            st.rerun()
        return

    if state.stopped:
        st.warning(
            f"🛑 Остановлено. Сгенерировано {state.generated} из {state.requested}."
        )
    else:
        st.success(
            f"✅ Готово: {state.generated} сцен"
            + (f", пропущено дубликатов: {state.skipped_duplicates}" if state.skipped_duplicates else "")
        )

    if state.requested and state.generated < state.requested and not state.stopped:
        st.info(
            f"Запрошено {state.requested}, сгенерировано {state.generated} — "
            f"{state.skipped_duplicates} сцен пропущено из-за повторов. "
            "Запустите снова с тем же именем файла и включённым «Продолжить», чтобы добить количество."
        )

    if not state.preview:
        st.info("Нет сгенерированных сцен")
        return

    rows = state.preview
    st.caption(f"Сцен в этом запуске: {len(rows)}")

    st.dataframe(
        [
            {
                "name": r["name"],
                "role": r["role"],
                "action": r["action"],
                "place": r["place"],
                "chars": description_length(r["prompt"]),
                "status": "⚠️ " + ", ".join(r["violations"]) if r["violations"] else "OK",
            }
            for r in rows
        ],
        width="stretch",
        hide_index=True,
    )

    payload = [scene_to_dict(r) for r in rows]
    st.download_button(
        "📥 Скачать JSON",
        data=_json_dump(payload),
        file_name=state.output_name or "generated.json",
        mime="application/json",
        key="gen_download_btn",
    )

    if st.button("🗑 Очистить результаты", key="gen_clear_btn"):
        reset_generator()
        st.rerun()


def _format_eta(seconds: float) -> str:
    if seconds <= 0:
        return "—"
    if seconds < 60:
        return f"{seconds:.0f}с"
    if seconds < 3600:
        return f"{seconds / 60:.0f} мин"
    return f"{seconds / 3600:.1f} ч"


def _json_dump(payload) -> str:
    import json
    return json.dumps(payload, indent=2, ensure_ascii=False)
