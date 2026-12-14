"""Regression tests for the P2 fixes from audit1.md (stage 3)."""

import json
from pathlib import Path
from types import SimpleNamespace



class TestLlmClientUrlAndStats:
    def test_base_url_with_trailing_slash_has_no_double_slash(self):
        from converter.llm_client import LMStudioClient

        client = LMStudioClient(base_url="http://localhost:1234/", api_key="")
        assert "//v1" not in str(client.client.base_url)
        assert str(client.client.base_url).rstrip("/").endswith("/v1")

    def test_stream_stats_finalized_on_early_stop(self):
        from converter.llm_client import LMStudioClient

        client = LMStudioClient(base_url="http://localhost:1234", api_key="")
        chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hello "))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
        ]
        client.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: iter(chunks))
            )
        )
        stats = {}
        stream = client.stream_chat_completion(
            model="m", messages=[], stats=stats
        )
        assert next(stream) == "hello "
        stream.close()
        assert stats["chars"] == len("hello ")
        assert stats["tokens"] >= 1
        assert stats["elapsed"] >= 0.0


class TestPresetFixes:
    def test_params_unknown_is_zero(self):
        from converter.preset_manager import PresetManager

        pm = PresetManager()
        assert pm._parse_params_b("", "unknown-model") == 0.0

    def test_qwen_vl_excluded_with_word_boundary(self):
        from converter.preset_manager import PresetManager

        pm = PresetManager()
        vl = pm.match_preset({"id": "qwen2.5-vl-7b-instruct", "params_string": "7B"})
        assert vl["id"] == "qwen-vl"
        # "vllm" contains "vl" only as a substring; it must not exclude qwen-instruct.
        other = pm.match_preset(
            {"id": "qwen3-8b-vllm", "params_string": "8B"}
        )
        assert other["id"] == "qwen-instruct"

    def test_qwen_small_and_instruct_narrowed(self):
        from converter.preset_manager import PresetManager

        pm = PresetManager()
        assert pm.match_preset(
            {"id": "qwen3-4b-instruct", "params_string": "4B"}
        )["id"] == "qwen-small"
        assert pm.match_preset(
            {"id": "qwen3-14b-instruct", "params_string": "14B"}
        )["id"] == "qwen-instruct"

    def test_presets_include_mistral_nemo(self):
        from converter.preset_manager import PRESETS

        ids = [p["id"] for p in PRESETS]
        assert "mistral-nemo" in ids
        assert len(PRESETS) == 13


class TestNameDigits:
    def test_max_scene_number_supports_five_digits(self):
        from converter.writer import max_scene_number

        assert max_scene_number(["00001_a", "10000_b", "9999_c"]) == 10000

    def test_name_pattern_accepts_five_digits(self):
        from converter.rules import check_name_pattern

        assert check_name_pattern("00001_test_scene")
        assert check_name_pattern("001_test_scene")

    def test_validator_message_uses_four_digits(self):
        from converter.rules import verify_scene

        v = verify_scene({"name": "bad", "positive": "{prompt}, x", "negative": "lowres"})
        assert "NNNN_theme_location_action" in v.details.get("name_pattern", "")


class TestConfigExampleAndSecurity:
    def test_config_example_matches_default_keys(self):
        import config_manager

        data = json.loads(Path("config.example.json").read_text(encoding="utf-8"))
        assert set(data) == set(config_manager.DEFAULT_CONFIG)
        for key in (
            "reask_environment",
            "reask_light",
            "reask_exposure_area",
            "reask_outfit",
        ):
            assert data[key] is True
        assert data["lmstudio_url"] == config_manager.DEFAULT_CONFIG["lmstudio_url"]

    def test_save_config_sets_0600_on_posix(self, tmp_path, monkeypatch):
        import config_manager
        from config_manager import LMStudioConfig

        monkeypatch.setattr(config_manager, "CONFIG_FILE", tmp_path / "config.json")
        monkeypatch.setattr(config_manager.os, "name", "posix")
        modes = []
        monkeypatch.setattr(
            config_manager.os, "chmod", lambda path, mode: modes.append((path, mode))
        )
        config_manager.save_config(LMStudioConfig())
        assert modes and modes[0][1] == 0o600


class TestNegativeTruncation:
    def test_scene_specific_tags_survive_max_tags(self):
        from converter.preprocessing import sanitize_negative
        from converter.rules import BASE_NEGATIVE

        negative = ", ".join(
            list(BASE_NEGATIVE) + ["anime", "illustration", "sketch", "watercolor"]
        )
        out, _ = sanitize_negative(negative, max_tags=10)
        tags = [t.strip().lower() for t in out.split(",")]
        assert len(tags) <= 10
        assert "anime" in tags
        assert "illustration" in tags
        # Base floor is not wiped either.
        assert "lowres" in tags


class TestEditorExportsAndCache:
    def test_export_subset_txt_contains_names(self, tmp_path):
        from converter.editor_logic import export_subset
        from converter.schema import OutputScene

        scenes = [
            OutputScene(name="0001_test", positive="{prompt}, a scene", negative="lowres")
        ]
        out = tmp_path / "export.txt"
        export_subset(scenes, str(out), "txt")
        text = out.read_text(encoding="utf-8")
        assert "NAME: 0001_test" in text
        assert "{prompt}, a scene" in text
        assert "NEGATIVE: lowres" in text

    def test_export_subset_json_atomic(self, tmp_path):
        from converter.editor_logic import export_subset
        from converter.schema import OutputScene

        scenes = [
            OutputScene(name="0001_test", positive="{prompt}, a scene", negative="lowres")
        ]
        out = tmp_path / "export.json"
        export_subset(scenes, str(out), "json")
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data[0]["name"] == "0001_test"
        assert not list(tmp_path.glob("*.tmp"))

    def test_check_file_revalidates_only_changed_scene(self, monkeypatch):
        import converter.editor_logic as el
        from converter.schema import OutputScene

        el.clear_check_cache()
        calls = []
        original = el.verify_scene

        def counting(*args, **kwargs):
            calls.append(args[0].get("name"))
            return original(*args, **kwargs)

        monkeypatch.setattr(el, "verify_scene", counting)
        scenes = [
            OutputScene(name="0001_a", positive="{prompt}, first", negative="lowres"),
            OutputScene(name="0002_b", positive="{prompt}, second", negative="lowres"),
        ]
        el.check_file(scenes)
        assert len(calls) == 2
        scenes[1].positive = "{prompt}, changed"
        el.check_file(scenes)
        assert len(calls) == 3
        assert calls[-1] == "0002_b"
