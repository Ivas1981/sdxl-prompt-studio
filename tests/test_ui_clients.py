import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

OUTPUT_FIELDS = {"name", "prompt", "negative_prompt"}
INTERNAL_FIELDS = {"name", "positive", "negative"}

from converter.preset_manager import PresetManager
from converter.llm_client import LMStudioClient


class TestPresetMatching:
    def setup_method(self):
        self.pm = PresetManager()

    def test_gemma_12b_matches_dense(self):
        result = self.pm.match_preset({"id": "gemma4-12b-uncensored-hauhaucs-1m"})
        assert result["id"] == "gemma-dense"

    def test_params_string_with_suffix(self):
        result = self.pm.match_preset({
            "id": "hy-mt2-30b-a3b-uncensored-heretic-apex",
            "params_string": "30B-A3B",
        })
        assert result["id"] == "hybrid-moe"

    def test_qwen_72b(self):
        result = self.pm.match_preset({"id": "qwen3-72b-2509"})
        assert result["id"] == "qwen-instruct"

    def test_unknown_falls_back_to_generic(self):
        result = self.pm.match_preset({"id": "some-unknown-model"})
        assert result["id"] == "generic"

    def test_arch_match_not_overridden_by_display_name(self):
        """gemma-4-e4b has 'Instruct' in its display name — must not become qwen."""
        result = self.pm.match_preset({
            "id": "gemma-4-e4b-it-heretic",
            "architecture": "gemma4",
            "params_string": "7.5B",
            "display_name": "Gemma 4 E4B Instruct Heretic",
        })
        assert result["id"] == "generic"

    def test_arch_match_wins_over_id_substring(self):
        result = self.pm.match_preset({
            "id": "qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive",
            "architecture": "qwen35moe",
            "params_string": "35B-A3B",
        })
        assert result["id"] in ("qwen-instruct", "generic")

    def test_small_model_of_known_family_uses_generic(self):
        result = self.pm.match_preset({
            "id": "gemma-4-e4b-it", "architecture": "gemma4", "params_string": "7.5B"
        })
        assert result["id"] == "generic"

    def test_get_generic_preset(self):
        result = self.pm.get_generic_preset()
        assert result["id"] == "generic"

    def test_params_parsing(self):
        assert self.pm._parse_params_b("12B", "x") == 12
        assert self.pm._parse_params_b("30B-A3B", "x") == 30
        assert self.pm._parse_params_b("7.5B", "x") == 7.5
        assert self.pm._parse_params_b("", "gemma4-12b-uncensored") == 12
        assert self.pm._parse_params_b("", "unknown") == 7.0

    def test_get_matching_preset_string(self):
        result = self.pm.match_preset({"id": "gemma4-12b"})
        assert result["id"] == "gemma-dense"

    def test_ministral_instruct_not_qwen(self):
        for model_id in ("ministral-3-8b-instruct-2512", "ministral-3-14b-instruct-2512"):
            result = self.pm.match_preset({
                "id": model_id,
                "architecture": "ministral3",
                "params_string": "8B" if "8b" in model_id else "14B",
            })
            assert result["id"] == "ministral-instruct"
            result_no_arch = self.pm.match_preset({"id": model_id})
            assert result_no_arch["id"] == "ministral-instruct"

    def test_qwen25_vl_matches_vl(self):
        for info in (
            {"id": "qwen2.5-vl-7b-instruct", "architecture": "qwen2vl", "params_string": "7B"},
            {"id": "qwen2.5-vl-7b-instruct"},
        ):
            assert self.pm.match_preset(info)["id"] == "qwen-vl"

    def test_qwen3_4b_matches_small(self):
        result = self.pm.match_preset({
            "id": "qwen3-4b-instruct",
            "architecture": "qwen3",
            "params_string": "4B",
        })
        assert result["id"] == "qwen-small"

    def test_gemma3_4b_matches_small(self):
        result = self.pm.match_preset({
            "id": "gemma-3-4b-it",
            "architecture": "gemma3",
            "params_string": "4B",
        })
        assert result["id"] == "gemma-small"

    def test_gemma_thinking_with_arch(self):
        result = self.pm.match_preset({
            "id": "gemma-3-12b-thinking",
            "architecture": "gemma3",
            "params_string": "12B",
        })
        assert result["id"] == "gemma-thinking"

    def test_ministral_reasoning_split_by_size(self):
        result8 = self.pm.match_preset({
            "id": "ministral-3-8b-reasoning-2512",
            "architecture": "ministral3",
            "params_string": "8B",
        })
        assert result8["id"] == "ministral-reasoning"
        result14 = self.pm.match_preset({
            "id": "ministral-3-14b-reasoning-2512",
            "architecture": "ministral3",
            "params_string": "14B",
        })
        assert result14["id"] == "ministral-reasoning-14b"

    def test_llama_3b_matches_vl(self):
        result = self.pm.match_preset({
            "id": "llama-3.2-3b-instruct",
            "architecture": "llama",
            "params_string": "3B",
        })
        assert result["id"] == "llama-vl"


class TestEstimate:
    def test_estimate_run_uses_mode_average(self, monkeypatch):
        import ui_generator
        from converter.generator_runner import GeneratorConfig, GeneratorState

        state = GeneratorState(
            conversion_avg_seconds=12.0,
            generation_avg_seconds=6.0,
            avg_seconds=12.0,
        )
        monkeypatch.setattr(ui_generator, "get_state", lambda: state)
        config = GeneratorConfig(count=2)
        _, conv, _ = ui_generator._estimate_run(
            config, None, mode="conversion"
        )
        _, gen, _ = ui_generator._estimate_run(
            config, None, mode="generation"
        )
        assert conv == 12.0 / 60.0
        assert gen == 6.0 / 60.0


class TestPresetSampling:
    def test_all_presets_have_required_sampling_keys(self):
        from converter.preset_manager import PRESETS

        required = {
            "temperature",
            "top_p",
            "top_k",
            "repeat_penalty",
            "presence_penalty",
            "max_tokens",
        }
        for preset in PRESETS:
            sampling = preset.get("sampling_params") or {}
            assert required <= set(sampling), preset["id"]
            assert 0.0 <= sampling["temperature"] <= 1.0, preset["id"]
            assert 0.0 <= sampling["top_p"] <= 1.0, preset["id"]
            assert 1 <= sampling["top_k"] <= 1000, preset["id"]
            assert 1.0 <= sampling["repeat_penalty"] <= 1.5, preset["id"]
            assert 0.0 <= sampling["presence_penalty"] <= 2.0, preset["id"]
            assert 256 <= sampling["max_tokens"] <= 32768, preset["id"]

    def test_reasoning_presets_have_large_max_tokens(self):
        from converter.preset_manager import PRESETS

        for preset in PRESETS:
            if preset.get("reasoning") in ("low", "medium", "high"):
                assert preset["sampling_params"]["max_tokens"] >= 8192, preset["id"]

    def test_apply_sampling_merges_new_fields(self):
        import app

        st.session_state.preset = {
            "id": "x",
            "sampling_params": {
                "temperature": 0.2,
                "top_p": 0.8,
                "top_k": 20,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.5,
                "max_tokens": 1024,
            },
        }
        st.session_state.settings_temp = 0.6
        st.session_state.settings_top_p = 0.9
        st.session_state.settings_top_k = 40
        st.session_state.settings_repeat_penalty = 1.05
        st.session_state.settings_presence_penalty = 0.2
        st.session_state.settings_max_tokens = 4096

        app._apply_sampling_to_preset()

        sampling = st.session_state.preset["sampling_params"]
        assert sampling["temperature"] == 0.6
        assert sampling["top_p"] == 0.9
        assert sampling["top_k"] == 40
        assert sampling["repeat_penalty"] == 1.05
        assert sampling["presence_penalty"] == 0.2
        assert sampling["max_tokens"] == 4096


class _FakeDelta:
    def __init__(self, content=None, reasoning=None):
        self.content = content
        self.reasoning = reasoning
        self.reasoning_content = reasoning


class _FakeChoice:
    def __init__(self, delta):
        self.delta = delta


class _FakeChunk:
    def __init__(self, content=None, reasoning=None):
        self.choices = [_FakeChoice(_FakeDelta(content, reasoning))]


class TestStreamChatCompletion:
    def setup_method(self):
        self.client = LMStudioClient(base_url="http://localhost:1234", api_key="")

        class _Completions:
            def __init__(self, client):
                self.client = client

            def create(self, **kwargs):
                return [
                    _FakeChunk(content="Hello"),
                    _FakeChunk(content=" "),
                    _FakeChunk(reasoning="ignored thought"),
                    _FakeChunk(content="world"),
                ]

        class _Chat:
            completions = None

        fake_chat = _Chat()
        fake_chat.completions = _Completions(self.client)

        class _InnerClient:
            chat = fake_chat

        self.client.client = _InnerClient()

    def test_yields_content_and_skips_reasoning(self):
        stats = {}
        chunks = list(self.client.stream_chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            stats=stats,
        ))
        assert chunks == ["Hello", " ", "world"]
        assert stats["tokens"] == 3
        assert stats["error"] is None
        assert stats["tokens_per_second"] >= 0.0

    def test_stop_halts_stream(self):
        stats = {}
        calls = {"n": 0}

        def _stop():
            calls["n"] += 1
            return calls["n"] > 1

        chunks = list(self.client.stream_chat_completion(
            model="m",
            messages=[],
            should_stop=_stop,
            stats=stats,
        ))
        assert chunks == ["Hello"]
        assert stats["stopped"] is True


class TestPresetSelectionUi:
    """Settings tab: a new model picks its recommended preset, a switch refreshes widgets.

    Streamlit keeps keyed widgets at their stored value and ignores `value=`, so
    the preset switch must rewrite the widget state itself — see
    app._apply_preset_widget_state.
    """

    @staticmethod
    def _app():
        import app

        return app

    def _preset(self, preset_id: str) -> dict:
        app = self._app()
        return next(p for p in app.PRESETS if p["id"] == preset_id)

    def test_new_model_selects_recommended_preset(self):
        app = self._app()
        state = {"preset_auto_model": "other-model", "preset_applied_id": "generic"}
        recommended = self._preset("gemma-dense")

        preset, refresh = app._resolve_selected_preset("new-model", recommended, state)

        assert preset["id"] == "gemma-dense"
        assert refresh is True
        assert state["preset_selector"] == "gemma-dense"
        assert state["preset_applied_id"] == "gemma-dense"
        assert state["preset_auto_model"] == "new-model"

    def test_manual_switch_changes_preset_and_marks_refresh(self):
        app = self._app()
        state = {
            "preset_auto_model": "m",
            "preset_applied_id": "generic",
            "preset_selector": "qwen-instruct",
        }

        preset, refresh = app._resolve_selected_preset(
            "m", self._preset("gemma-dense"), state, "qwen-instruct"
        )

        assert preset["id"] == "qwen-instruct"
        assert refresh is True
        assert state["preset_applied_id"] == "qwen-instruct"

    def test_same_preset_keeps_manual_slider_values(self):
        app = self._app()
        state = {
            "preset_auto_model": "m",
            "preset_applied_id": "gemma-dense",
            "settings_temp": 0.55,
        }

        preset, refresh = app._resolve_selected_preset(
            "m", self._preset("gemma-dense"), state, "gemma-dense"
        )

        assert refresh is False
        assert preset["id"] == "gemma-dense"
        # The untouched slider value must not be overwritten by the preset.
        assert state["settings_temp"] == 0.55

    def test_pass_before_combobox_does_not_touch_a_kept_preset(self):
        app = self._app()
        state = {
            "preset_auto_model": "m",
            "preset_applied_id": "generic",
            "settings_temp": 0.55,
        }

        preset, refresh = app._resolve_selected_preset("m", self._preset("qwen-instruct"), state)

        # Same model: no re-apply and no widget reset, so manual edits survive.
        assert preset["id"] == "qwen-instruct"
        assert refresh is False
        assert state.get("preset_selector") is None

    def test_widget_state_is_filled_from_preset(self):
        app = self._app()
        preset = self._preset("gemma-dense")

        for key in (
            "settings_ctx_len",
            "settings_flash_attn",
            "settings_temp",
            "settings_top_p",
            "settings_top_k",
            "settings_repeat_penalty",
            "settings_presence_penalty",
            "settings_max_tokens",
        ):
            st.session_state[key] = "untouched"

        app._apply_preset_widget_state(preset)

        assert st.session_state.settings_ctx_len == "8192"
        assert st.session_state.settings_flash_attn is True
        assert st.session_state.settings_temp == 0.6
        assert st.session_state.settings_top_p == 0.95
        assert st.session_state.settings_top_k == 64
        assert st.session_state.settings_repeat_penalty == 1.0
        assert st.session_state.settings_presence_penalty == 0.0
        assert st.session_state.settings_max_tokens == 2048

    def test_widget_state_falls_back_to_defaults(self):
        app = self._app()

        app._apply_preset_widget_state({"id": "x"})

        assert st.session_state.settings_ctx_len == "4096"
        assert st.session_state.settings_flash_attn is False
        assert st.session_state.settings_temp == 0.2
        assert st.session_state.settings_top_p == 0.8
        assert st.session_state.settings_top_k == 20
        assert st.session_state.settings_repeat_penalty == 1.0
        assert st.session_state.settings_presence_penalty == 0.0
        assert st.session_state.settings_max_tokens == 2048


class TestChatStreamJob:
    """The chat stream worker must honor the stop flag (audit 1.4)."""

    @staticmethod
    def _fake_client():
        class _Client:
            def is_model_loaded(self, model):
                return True

            def get_loaded_models(self):
                return []

            def ensure_model_loaded(self, *a, **k):
                return True

            def stream_chat_completion(self, **kwargs):
                should_stop = kwargs["should_stop"]
                stats = kwargs["stats"]
                stats.update(
                    {
                        "tokens": 0,
                        "reasoning_tokens": 0,
                        "tokens_per_second": 0.0,
                        "elapsed": 0.0,
                        "stopped": False,
                        "error": None,
                        "chars": 0,
                    }
                )
                for word in ("Hello ", "brave ", "new ", "world"):
                    if should_stop():
                        stats["stopped"] = True
                        return
                    yield word

        return _Client()

    def _prepare_job(self):
        from ui_chat import _CHAT_JOB

        _CHAT_JOB.update(
            {
                "running": True,
                "loading": False,
                "stop": False,
                "done": False,
                "committed": False,
                "stopped": False,
                "error": None,
                "buffer": "",
                "stats": None,
                "client": self._fake_client(),
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "sampling": {},
                "reasoning": "off",
                "preset": {},
            }
        )

    def test_worker_streams_into_buffer(self):
        from ui_chat import _chat_worker, _CHAT_JOB

        self._prepare_job()
        _chat_worker()
        assert _CHAT_JOB["buffer"] == "Hello brave new world"
        assert _CHAT_JOB["done"] is True
        assert _CHAT_JOB["running"] is False
        assert _CHAT_JOB["error"] is None
        assert _CHAT_JOB["stopped"] is False

    def test_worker_stops_on_flag(self):
        from ui_chat import _chat_worker, _CHAT_JOB

        self._prepare_job()
        _CHAT_JOB["stop"] = True
        _chat_worker()
        assert _CHAT_JOB["buffer"] == ""
        assert _CHAT_JOB["stopped"] is True
        assert _CHAT_JOB["done"] is True
        assert _CHAT_JOB["running"] is False

    def test_clear_job_resets_state(self):
        from ui_chat import _clear_job, _CHAT_JOB

        self._prepare_job()
        _CHAT_JOB["buffer"] = "partial"
        _CHAT_JOB["stop"] = True
        _clear_job()
        assert _CHAT_JOB["running"] is False
        assert _CHAT_JOB["buffer"] == ""
        assert _CHAT_JOB["stop"] is False
        assert _CHAT_JOB["done"] is False
