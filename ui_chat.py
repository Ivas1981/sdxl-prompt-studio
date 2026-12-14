"""
Chat UI - free-form chat with the loaded local model.
Pure UI, model management via converter.llm_client.LMStudioClient.
"""

import threading
import time

import streamlit as st

import ui_components

from converter import activity

# Stream job shared between the script run and the worker thread. Streamlit
# processes widget events (the Stop button) only between script runs, so a
# synchronous stream made the Stop button dead: the flag was written by the
# very same run that was blocked on the stream. The stream now lives in a
# thread, a fragment polls this dict every second, and a full rerun commits
# the finished answer into the history.
_CHAT_JOB: dict = {
    "running": False,
    "loading": False,
    "stop": False,
    "done": False,
    "committed": False,
    "stopped": False,
    "error": None,
    "buffer": "",
    "stats": None,
    "client": None,
    "model": "",
    "messages": [],
    "sampling": {},
    "reasoning": "off",
    "preset": {},
}

def _system_prompt_templates() -> dict:
    """Chat templates. The SDXL one pulls limits from rules.json at render time."""
    from converter.rules import LIMITS

    return {
        "💬 Обычный ассистент": "Ты полезный ассистент. Отвечай кратко и по делу на языке запроса.",
        "🎨 SDXL промпт-инженер": (
            "Ты профессиональный инженер промптов для SDXL.\n"
            "Отвечай на языке запроса. Всегда начинай positive с '{prompt}, '.\n"
            "Не используй слова: woman, girl, person, human, female, 1girl.\n"
            f"Описание positive (после '{{prompt}}, '): "
            f"{LIMITS['positive_min_chars']}-{LIMITS['positive_max_chars']} символов. "
            f"Negative: {LIMITS['negative_min_tags']}-{LIMITS['negative_max_tags']} тегов через запятую."
        ),
        "🌐 Переводчик": "Ты профессиональный технический переводчик. Переводи точный текст, ничего не добавляя.",
        "🧮 Код-ассистент": "Ты senior software engineer. Объясняй кратко, приводи рабочий код и указывай язык.",
        "🔧 Свой промпт": "",
    }

DEFAULT_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "max_tokens": 1024,
}


def _init_chat_state():
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "chat_system_prompt" not in st.session_state:
        st.session_state.chat_system_prompt = _system_prompt_templates()["💬 Обычный ассистент"]
    if "chat_template_choice" not in st.session_state:
        st.session_state.chat_template_choice = "💬 Обычный ассистент"
    if "chat_sampling" not in st.session_state:
        st.session_state.chat_sampling = dict(DEFAULT_SAMPLING)
    if "chat_stats" not in st.session_state:
        st.session_state.chat_stats = None
    if "chat_stats" not in st.session_state:
        st.session_state.chat_stats = None


def _resolve_model(client):
    """Pick the model to chat with: selected, config, or already loaded."""
    model = st.session_state.get("model") or st.session_state.config.model
    if not model:
        from app import _cached_loaded_models

        loaded = _cached_loaded_models(client)
        if loaded:
            model = loaded[0]["id"]
            st.session_state.model = model
    return model


def render_chat_tab():
    ui_components.page_header("Чат с моделью", "диалог с LM Studio")
    _init_chat_state()

    if not st.session_state.client:
        from app import init_client_from_config
        init_client_from_config()
    if not st.session_state.client:
        st.error("Нет подключения к LM Studio. Проверьте настройки и нажмите «Проверить соединение».")
        return

    client = st.session_state.client
    model = _resolve_model(client)

    from app import _cached_server_status

    status = _cached_server_status(client)

    if not status["online"]:
        st.error("LM Studio сервер недоступен")
        return

    if not model:
        st.warning("Модель не выбрана. Выберите её во вкладке «Настройки».")
        return

    _render_model_bar(client, model)
    chat_col, settings_col = st.columns([3, 1])
    with chat_col:
        _render_history()
    with settings_col:
        _render_settings_panel(model)


def _render_model_bar(client, model: str):
    col_status, col_loaded, col_regen, col_stop, col_clear = st.columns([2, 2, 1, 1, 1])

    with col_status:
        st.markdown(f"**Модель:** `{model}`")

    with col_loaded:
        from app import _cached_loaded_models

        loaded = any(m["id"] == model for m in _cached_loaded_models(client))
        if loaded:
            st.success("Загружена")
        else:
            st.warning("Не загружена — загрузится при отправке")

    with col_regen:
        if st.button(
            "🔄",
            disabled=not _can_regenerate(),
            key="chat_regen_btn",
            help="Сгенерировать ответ заново",
        ):
            _regenerate_last()

    with col_stop:
        if st.button(
            "⏹ Стоп",
            disabled=not _is_generating(),
            key="chat_stop_btn",
            help="Остановить генерацию",
        ):
            _CHAT_JOB["stop"] = True

    with col_clear:
        if st.button(
            "🗑 Очистить",
            key="chat_clear_btn",
            help="Очистить историю чата",
        ):
            st.session_state.chat_messages = []
            st.session_state.chat_stats = None
            st.session_state.chat_stop = False
            st.rerun()

    _render_context_meter(client, model)


def _render_context_meter(client, model: str):
    """Rough context-window usage indicator."""
    from app import _cached_model_context_length

    limit = _cached_model_context_length(client, model) or 4096

    est_tokens = 0
    for m in st.session_state.chat_messages:
        est_tokens += len(m.get("content", "")) // 3
    system = st.session_state.chat_system_prompt
    est_tokens += len(system) // 3
    est_tokens += 64

    usage = min(est_tokens / limit, 1.0) if limit else 0.0

    col_bar, col_pct = st.columns([6, 1])
    with col_bar:
        st.progress(usage, text=f"Контекст: ~{est_tokens} / {limit} токенов")
    with col_pct:
        if usage > 0.9:
            st.error(f"{usage * 100:.0f}%")
        elif usage > 0.7:
            st.warning(f"{usage * 100:.0f}%")
        else:
            st.caption(f"{usage * 100:.0f}%")


def _can_regenerate() -> bool:
    msgs = st.session_state.chat_messages
    return (
        not _is_generating()
        and len(msgs) >= 2
        and msgs[-1]["role"] == "assistant"
        and any(m["role"] == "user" for m in msgs)
    )


def _regenerate_last() -> None:
    """Drop last assistant reply and re-run generation from the same user turn."""
    if _is_generating() or _job_pending_commit():
        return

    msgs = st.session_state.chat_messages
    if not msgs or msgs[-1]["role"] != "assistant":
        return

    last_user = None
    for message in reversed(msgs[:-1]):
        if message["role"] == "user":
            last_user = message["content"]
            break
    if last_user is None:
        return

    # Resolve the model BEFORE popping: a missing model must leave the history
    # untouched instead of losing the last reply for nothing.
    client = st.session_state.get("client")
    model = _resolve_model(client) if client is not None else None
    if not client or not model:
        st.error("Модель не выбрана")
        return
    if activity.is_busy():
        st.warning(f"Другой процесс уже выполняется ({activity.active_label()}).")
        return

    previous_stats = st.session_state.get("chat_stats")
    popped = msgs.pop()
    st.session_state["chat_regenerate_restore"] = popped
    st.session_state["chat_regenerate_stats"] = previous_stats
    st.session_state.chat_stats = None
    st.session_state.chat_rollback = len(msgs)
    if not _start_generation_job(client, model):
        msgs.append(popped)
        st.session_state.chat_stats = previous_stats
        st.session_state.chat_rollback = None
        st.session_state["chat_regenerate_restore"] = None
        st.session_state["chat_regenerate_stats"] = None


def _is_generating() -> bool:
    return bool(_CHAT_JOB["running"] or _CHAT_JOB["loading"])


def _job_pending_commit() -> bool:
    return bool(_CHAT_JOB["done"] and not _CHAT_JOB["committed"])


def _render_settings_panel(model: str):
    with st.expander("⚙️ Системный промпт и параметры", expanded=False):
        templates = _system_prompt_templates()
        template = st.selectbox(
            "Шаблон системного промпта",
            options=list(templates.keys()),
            key="chat_template_select",
        )

        if template != st.session_state.chat_template_choice:
            st.session_state.chat_template_choice = template
            if templates[template]:
                st.session_state.chat_system_prompt = templates[template]
                # A keyed widget ignores `value=` on later reruns; update the
                # widget state before it is instantiated this run.
                st.session_state.chat_system_prompt_input = templates[template]
            st.rerun()

        system_prompt = st.text_area(
            "Системный промпт",
            value=st.session_state.chat_system_prompt,
            height=140,
            key="chat_system_prompt_input",
            help="Инструкция, определяющая поведение модели на протяжении всего чата",
        )
        st.session_state.chat_system_prompt = system_prompt

        col_t, col_p, col_k = st.columns(3)
        s = st.session_state.chat_sampling
        with col_t:
            s["temperature"] = st.slider("Temperature", 0.0, 1.5, float(s["temperature"]), 0.05, key="chat_temp")
        with col_p:
            s["top_p"] = st.slider("Top P", 0.0, 1.0, float(s["top_p"]), 0.05, key="chat_topp")
        with col_k:
            s["top_k"] = st.number_input("Top K", 1, 200, int(s["top_k"]), key="chat_topk")

        col_r, col_m = st.columns(2)
        with col_r:
            s["repeat_penalty"] = st.slider("Repeat penalty", 1.0, 2.0, float(s["repeat_penalty"]), 0.05, key="chat_rep")
        with col_m:
            s["max_tokens"] = st.number_input("Max tokens", 64, 8192, int(s["max_tokens"]), 64, key="chat_maxtok")

        st.caption(
            "Параметры применяются к новым сообщениям. "
            f"История передаётся модели полностью ({len(st.session_state.chat_messages)} сообщ.)."
        )


def _render_history():
    messages = st.session_state.chat_messages

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    stats = st.session_state.chat_stats
    if stats and stats.get("tokens"):
        st.caption(
            f"Последний ответ: {stats['tokens']} токенов за {stats['elapsed']:.1f}с "
            f"({stats['tokens_per_second']:.1f} tok/s)"
        )

    if messages:
        _render_export_button(messages)

    # A finished job is committed first: this appends (or rolls back) the
    # turn and reruns the page before anything else is rendered.
    _commit_finished_job()

    # Start a stream job for a trailing unanswered user message, then mount
    # the polling fragment in the same run — otherwise the job would run
    # without any UI until the next user interaction.
    _render_pending()

    if _is_generating():
        _render_stream_panel()

    prompt = st.chat_input("Напишите сообщение…")

    if prompt:
        if _is_generating():
            st.warning("Дождитесь завершения текущего ответа или нажмите «Стоп».")
        elif activity.is_busy():
            st.warning(
                f"Другой процесс уже выполняется ({activity.active_label()}). "
                "Дождитесь его завершения."
            )
        else:
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            st.session_state.chat_stats = None
            st.rerun()


def _render_export_button(messages: list) -> None:
    lines = ["# Чат с моделью", ""]

    system = st.session_state.chat_system_prompt.strip()
    if system:
        lines += ["## Системный промпт", "", "```", system, "```", ""]

    for msg in messages:
        title = "Пользователь" if msg["role"] == "user" else "Модель"
        body = msg["content"]
        meta = msg.get("meta", "")
        lines += [f"## {title}", "", body, ""]
        if meta:
            lines += [f"*{meta}*", ""]

    st.download_button(
        "📥 Экспорт чата (.md)",
        data="\n".join(lines),
        file_name=f"chat_{int(time.time())}.md",
        mime="text/markdown",
    )


def _pending_user_message() -> str | None:
    """A trailing user message that has not been answered yet."""
    messages = st.session_state.chat_messages
    if messages and messages[-1]["role"] == "user":
        return messages[-1]["content"]
    return None


def _render_pending() -> None:
    """Start a stream job for a trailing unanswered user message."""
    if _is_generating() or _job_pending_commit():
        return

    pending = _pending_user_message()
    if pending is None:
        return

    client = st.session_state.client
    model = _resolve_model(client)
    if not model:
        st.warning("Модель не выбрана. Выберите её во вкладке «Настройки».")
        return
    if activity.is_busy():
        st.warning(f"Другой процесс уже выполняется ({activity.active_label()}).")
        return

    st.session_state["chat_regenerate_restore"] = None
    st.session_state["chat_regenerate_stats"] = None
    st.session_state.chat_rollback = len(st.session_state.chat_messages) - 1
    if not _start_generation_job(client, model):
        st.session_state.chat_rollback = None


def _start_generation_job(client, model: str) -> bool:
    """Snapshot the turn parameters and stream the answer in a worker thread.

    Everything the worker needs is copied into the job dict up front: reading
    st.session_state from a background thread is not supported.
    """
    if not activity.acquire("chat", "чат", model):
        st.warning(f"Другой процесс уже выполняется ({activity.active_label()}).")
        return False
    _CHAT_JOB.update(
        {
            "running": True,
            "loading": True,
            "stop": False,
            "done": False,
            "committed": False,
            "stopped": False,
            "error": None,
            "buffer": "",
            "stats": None,
            "client": client,
            "model": model,
            "messages": _build_messages(),
            "sampling": dict(st.session_state.chat_sampling),
            "reasoning": (st.session_state.get("preset") or {}).get("reasoning", "off"),
            "preset": dict(st.session_state.get("preset") or {}),
        }
    )
    try:
        threading.Thread(target=_chat_worker, daemon=True).start()
    except Exception:
        activity.release("chat")
        raise
    return True


def _chat_worker() -> None:
    client = _CHAT_JOB["client"]
    model = _CHAT_JOB["model"]
    stats: dict = {}
    try:
        if not client.is_model_loaded(model):
            if not client.ensure_model_loaded(model, _CHAT_JOB["preset"]):
                _CHAT_JOB["error"] = "Не удалось загрузить модель"
                return

        for chunk in client.stream_chat_completion(
            model=model,
            messages=_CHAT_JOB["messages"],
            sampling=_CHAT_JOB["sampling"],
            reasoning=_CHAT_JOB["reasoning"],
            should_stop=lambda: bool(_CHAT_JOB["stop"]),
            stats=stats,
        ):
            if _CHAT_JOB["stop"]:
                break
            _CHAT_JOB["buffer"] += chunk
    except Exception as e:
        _CHAT_JOB["error"] = str(e)
    finally:
        activity.release("chat")
        _CHAT_JOB["stats"] = stats
        _CHAT_JOB["loading"] = False
        _CHAT_JOB["running"] = False
        _CHAT_JOB["done"] = True
        _CHAT_JOB["stopped"] = bool(_CHAT_JOB["stop"]) and not _CHAT_JOB["error"]


@st.fragment(run_every="1s")
def _render_stream_panel():
    """Live view of the running stream job.

    The fragment polls the shared job dict while the script run has already
    ended — that is what keeps the Stop button functional.
    """
    job = _CHAT_JOB

    if job["loading"]:
        with st.chat_message("assistant"):
            st.status(f"⏳ Загрузка модели {job['model']}…", state="running", expanded=True)
        return

    if job["running"]:
        with st.chat_message("assistant"):
            st.markdown(job["buffer"] or "…")
            if st.button("⏹ Стоп", key="chat_stream_stop_btn", type="primary"):
                job["stop"] = True
                st.toast("Останавливаю…")
        return

    # Job finished: a full rerun lets the script-run commit path append the
    # answer (or roll the failed turn back) and clean the panel away.
    st.rerun()


def _commit_finished_job() -> None:
    """Move a finished stream job into the chat history (script-run context)."""
    job = _CHAT_JOB
    if job["running"] or job["loading"] or not job["done"] or job["committed"]:
        return
    job["committed"] = True
    stats = job["stats"] or {}

    if job["error"]:
        _rollback_turn()
        st.error(f"⚠️ Ошибка генерации: {job['error']}")
        _clear_job()
        st.rerun()
        return

    answer = job["buffer"] or "_(пустой ответ)_"
    st.session_state.chat_messages.append(
        {"role": "assistant", "content": answer, "meta": _stats_meta(stats)}
    )
    st.session_state.chat_stats = stats
    _clear_job()
    st.session_state.chat_rollback = None
    st.session_state["chat_regenerate_restore"] = None
    st.session_state["chat_regenerate_stats"] = None
    st.rerun()


def _clear_job() -> None:
    _CHAT_JOB.update(
        {
            "running": False,
            "loading": False,
            "stop": False,
            "done": False,
            "committed": False,
            "stopped": False,
            "error": None,
            "buffer": "",
            "stats": None,
        }
    )


def _rollback_turn() -> None:
    """Restore the history to the state before the failed turn.

    A normal turn appended a user message, so the recorded restore point drops
    it. A failed regeneration had already popped the previous assistant reply:
    that reply (and its stats) is put back instead, so the history is exactly
    what it was and the trailing message is not an unanswered user turn that
    would auto-restart generation.
    """
    msgs = st.session_state.chat_messages
    target = st.session_state.get("chat_rollback")
    restore = st.session_state.get("chat_regenerate_restore")
    restore_stats = st.session_state.get("chat_regenerate_stats")
    st.session_state.chat_rollback = None
    st.session_state["chat_regenerate_restore"] = None
    st.session_state["chat_regenerate_stats"] = None

    if not (isinstance(target, int) and 0 <= target <= len(msgs)):
        return
    if restore is not None:
        msgs[target:] = [restore]
        st.session_state.chat_stats = restore_stats
    else:
        del msgs[target:]


def _build_messages() -> list[dict]:
    messages = []
    system_prompt = st.session_state.chat_system_prompt.strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    for msg in st.session_state.chat_messages:
        messages.append({"role": msg["role"], "content": msg["content"]})

    return messages


def _stats_meta(stats: dict) -> str:
    if not stats:
        return ""
    if stats.get("error"):
        return f"⚠️ {stats['error']}"
    if stats.get("stopped"):
        return "⏹ Остановлено пользователем"
    if stats.get("tokens"):
        return (
            f"{stats['tokens']} токенов · {stats['elapsed']:.1f}с · "
            f"{stats['tokens_per_second']:.1f} tok/s"
        )
    return ""
