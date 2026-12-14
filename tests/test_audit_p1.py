"""Regression tests for the P1 fixes from audit1.md (2.1-2.18)."""

import json
from pathlib import Path



# ---------------------------------------------------------------------------
# 2.1 CLI Ctrl+C
# ---------------------------------------------------------------------------

class TestCliInterrupt:
    def test_stop_and_wait_requests_stop_and_awaits_future(self, monkeypatch):
        import main
        from converter import generator_runner

        calls = {}

        class FakeFuture:
            def result(self, timeout=None):
                calls["waited"] = timeout

        monkeypatch.setattr(
            generator_runner, "request_stop", lambda: calls.__setitem__("stop", True)
        )
        monkeypatch.setattr(generator_runner, "_future", FakeFuture())
        main._stop_generator_and_wait(timeout=2.5)
        assert calls == {"stop": True, "waited": 2.5}

    def test_keyboard_interrupt_calls_stop_handler(self, monkeypatch):
        import main

        called = []

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def test_connection(self):
                return True

        def fake_run(coro):
            coro.close()
            raise KeyboardInterrupt

        monkeypatch.setattr(main, "LMStudioClient", FakeClient)
        monkeypatch.setattr(main.asyncio, "run", fake_run)
        monkeypatch.setattr(main, "_stop_generator_and_wait", lambda: called.append(True))
        monkeypatch.setattr(
            "sys.argv", ["main.py", "--generate", "--count", "1"]
        )
        main.main()
        assert called == [True]


# ---------------------------------------------------------------------------
# 2.2 Busy gate
# ---------------------------------------------------------------------------

class TestBusyGate:
    def teardown_method(self):
        from converter import activity

        activity.reset()

    def test_second_owner_is_rejected(self):
        from converter import activity

        assert activity.acquire("editor", "редактор", "m1") is True
        assert activity.acquire("chat", "чат", "m2") is False
        assert activity.is_busy() is True
        assert activity.active_models() == {"m1"}
        activity.release("editor")
        assert activity.acquire("chat", "чат", "m2") is True
        activity.release("chat")

    def test_unload_all_keeps_active_model(self, monkeypatch):
        from converter import activity
        from converter.llm_client import LMStudioClient

        client = LMStudioClient(base_url="http://localhost:1234", api_key="")
        monkeypatch.setattr(
            client,
            "get_loaded_models",
            lambda: [
                {"id": "m1", "instance_id": "i1"},
                {"id": "m2", "instance_id": "i2"},
            ],
        )
        unloaded = []
        monkeypatch.setattr(
            client, "unload_model", lambda iid: unloaded.append(iid) or True
        )
        activity.acquire("editor", "редактор", "m1")
        assert client.unload_all_models() == 1
        assert unloaded == ["i2"]

    def test_ensure_model_loaded_refuses_to_switch_active_model(self, monkeypatch):
        from converter import activity
        from converter.llm_client import LMStudioClient

        client = LMStudioClient(base_url="http://localhost:1234", api_key="")
        monkeypatch.setattr(client, "get_loaded_models", lambda: [])
        monkeypatch.setattr(client, "load_model", lambda *a: True)
        activity.acquire("editor", "редактор", "m1")
        assert client.ensure_model_loaded("m2", {}) is False

    def test_generator_start_rejected_while_other_tab_busy(self):
        from converter import activity, generator_runner

        activity.acquire("editor", "редактор", "m1")
        config = generator_runner.GeneratorConfig(count=1, model="m1")
        assert generator_runner.start_generation(config, object()) is False
        assert generator_runner.get_state().running is False

    def test_chat_start_rejected_while_other_tab_busy(self, monkeypatch):
        import ui_chat
        from converter import activity

        activity.acquire("editor", "редактор", "m1")
        monkeypatch.setattr(ui_chat.st, "warning", lambda *a, **k: None)
        assert ui_chat._start_generation_job(object(), "m2") is False
        assert ui_chat._CHAT_JOB["running"] is False


# ---------------------------------------------------------------------------
# 2.4 Unified file encodings
# ---------------------------------------------------------------------------

class TestUnifiedEncodings:
    def test_json_with_utf8_bom_is_decoded(self):
        from converter.loaders import decode_json_bytes

        raw = b"\xef\xbb\xbf" + json.dumps([{"name": "x"}]).encode("utf-8")
        assert decode_json_bytes(raw) == [{"name": "x"}]

    def test_cp1251_text_is_decoded(self):
        from converter.loaders import decode_text_bytes, read_text_file

        raw = "сцена в кодировке Windows".encode("cp1251")
        assert "сцена" in decode_text_bytes(raw)
        tmp = Path(__file__).resolve().parent / "_tmp_cp1251.txt"
        try:
            tmp.write_bytes(raw)
            assert "сцена" in read_text_file(tmp)
        finally:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 2.5-2.6 World coherence and templates
# ---------------------------------------------------------------------------

class TestWorldFixes:
    def test_single_weak_word_does_not_conflict(self):
        from converter.rules import check_world_coherence

        ok, _ = check_world_coherence(
            "modern", "{prompt}, a modern office desk with a neon sign"
        )
        assert ok is True

    def test_strong_conflict_still_reported(self):
        from converter.rules import check_world_coherence

        ok, msg = check_world_coherence(
            "fantasy", "{prompt}, LED visor neon skyscraper"
        )
        assert ok is False
        assert "cyberpunk" in msg

    def test_infer_world_tie_break_is_deterministic(self):
        from converter.rules import infer_world

        assert infer_world("castle neon") == infer_world("castle neon") == "cyberpunk"

    def test_world_templates_cover_all_listed_worlds(self):
        from converter.layer_repair import _WORLD_TEMPLATES

        for world in (
            "fantasy", "cyberpunk", "modern", "historical", "post-apocalyptic",
        ):
            assert len(_WORLD_TEMPLATES[world]) >= 3, world

    def test_rewrite_keeps_consistent_or_undetected_scene(self):
        from converter.layer_repair import rewrite_world_conflict

        pos = "{prompt}, nurse standing in a bright clinic with soft window light"
        assert rewrite_world_conflict(pos, "nurse", "modern", "standing") == pos

    def test_rewrite_modern_conflict(self):
        from converter.layer_repair import rewrite_world_conflict

        out = rewrite_world_conflict(
            "{prompt}, a mage in a dragon castle", "mage", "modern", "standing"
        )
        assert "dragon" not in out.lower()
        assert "photorealistic" in out.lower() or "photography" in out.lower()


# ---------------------------------------------------------------------------
# 2.7 Length trimming protects mandatory layers
# ---------------------------------------------------------------------------

class TestTrimProtectsLayers:
    def test_trim_drops_decorative_details_not_layers(self):
        from converter.layer_repair import _trim_description

        text = (
            "nurse, wearing a red dress, embroidered ribbon detail on the sleeve, "
            "golden buckle detail on the belt, standing near a wooden counter, "
            "in the foreground, soft window light from the left, "
            "direct eye contact with viewer, medium shot, photorealistic"
        )
        core = (
            "nurse, wearing a red dress, standing near a wooden counter, "
            "in the foreground, soft window light from the left, "
            "direct eye contact with viewer, medium shot, photorealistic"
        )
        out = _trim_description(text, len(core) + 5)
        assert len(out) <= len(core) + 5
        assert "embroidered ribbon detail" not in out
        for layer in (
            "in the foreground",
            "soft window light from the left",
            "direct eye contact with viewer",
            "medium shot",
            "photorealistic",
        ):
            assert layer in out, layer


# ---------------------------------------------------------------------------
# 2.8-2.9 Generator violations format and final verify arguments
# ---------------------------------------------------------------------------

class TestGeneratorViolations:
    def test_report_violations_only_blocking_dict(self):
        from converter.generator_runner import _report_violations
        from converter.schema import RuleViolations, ViolationType

        v = RuleViolations()
        v.add(ViolationType.MISSING_ENVIRONMENT, "env")
        v.add_soft(ViolationType.MISSING_STYLE_LAYER, "style")
        assert _report_violations(v) == {"missing_environment": "env"}

    def test_best_verify_passes_full_context(self, tmp_path, monkeypatch):
        from converter import generator_runner as gr
        from converter.slot_dedup import SlotLedger

        monkeypatch.chdir(tmp_path)
        Path("outputs").mkdir(exist_ok=True)
        gr._stop_event.clear()

        class FakeClient:
            async def chat_completion(self, **kwargs):
                return (
                    "NAME: 0001_nurse_clinic_standing\n"
                    "ROLE: nurse\n"
                    "WORLD: modern\n"
                    "ACTION: standing\n"
                    "PLACE: clinic\n"
                    "POSITIVE: {prompt}, nurse, wearing a red dress, standing, "
                    "direct eye contact with viewer, face close-up with 85mm lens, "
                    "photorealistic\n"
                    "NEGATIVE: " + _negative() + "\n"
                )

        def _negative():
            return (
                "lowres, blurry, bad anatomy, watermark, text, signature, "
                "worst quality, deformed, anime, illustration"
            )

        calls = []
        original_verify = gr.verify_scene

        def recording_verify(scene, **kwargs):
            calls.append(kwargs)
            return original_verify(scene, **kwargs)

        monkeypatch.setattr(gr, "verify_scene", recording_verify)
        config = gr.GeneratorConfig(
            count=1,
            model="m",
            profile="anime_booru",
            output_name="gen.json",
            preset={},
        )
        ledger = SlotLedger(output_name="gen.json")
        result, _slots, _attempts = gr._generate_one_scene(
            client=FakeClient(),
            config=config,
            ledger=ledger,
            theme=None,
            number=1,
        )
        assert result is not None
        last = calls[-1]
        assert "used_outfits" in last
        assert last.get("camera_terms_to_avoid")
        assert last.get("role") == "nurse"
        assert last.get("world")
        assert last.get("name_evidence")
        assert isinstance(result["violations"], dict)
        assert "soft_violations" in result


# ---------------------------------------------------------------------------
# 2.10 Appearance words only in subject context
# ---------------------------------------------------------------------------

class TestAppearanceWhitelist:
    def test_objects_keep_their_appearance_words(self):
        from converter.preprocessing import sanitize_positive

        out, _ = sanitize_positive(
            "{prompt}, wearing a short skirt by tall windows, "
            "old wooden door behind, thin straps on the shoulders"
        )
        low = out.lower()
        for phrase in ("short skirt", "tall windows", "old wooden door", "thin straps"):
            assert phrase in low, phrase

    def test_subject_looks_are_still_removed(self):
        from converter.rules import strip_subject_appearance

        out, removed = strip_subject_appearance("old woman with short hair, slim figure")
        low = out.lower()
        assert removed >= 2
        assert "old" not in low and "short" not in low and "slim" not in low


# ---------------------------------------------------------------------------
# 2.11 Response parser
# ---------------------------------------------------------------------------

class TestParserFixes:
    def test_multiline_negative_keeps_all_lines(self):
        from converter.response_parser import parse_marked_response

        raw = (
            "NAME: 0001_x\n"
            "POSITIVE: {prompt}, a nurse standing in a clinic\n"
            "NEGATIVE: lowres, blurry,\nbad anatomy, watermark,\ncropped, extra fingers"
        )
        r = parse_marked_response(raw)
        assert "bad anatomy" in r.negative
        assert "cropped" in r.negative
        assert "extra fingers" in r.negative

    def test_markers_on_one_line_are_parsed(self):
        from converter.response_parser import parse_marked_response

        raw = (
            "NAME: 0001_x ROLE: nurse WORLD: modern ACTION: standing "
            "PLACE: clinic POSITIVE: {prompt}, a nurse in a clinic "
            "NEGATIVE: lowres, blurry"
        )
        r = parse_marked_response(raw)
        assert r.name == "0001_x"
        assert r.role == "nurse"
        assert r.world == "modern"
        assert r.action == "standing"
        assert r.place == "clinic"
        assert "a nurse in a clinic" in r.positive
        assert r.negative == "lowres, blurry"


# ---------------------------------------------------------------------------
# 2.12 Placeholders anywhere
# ---------------------------------------------------------------------------

class TestPlaceholders:
    def test_placeholders_removed_anywhere(self):
        from converter.preprocessing import force_placeholder_start

        out = force_placeholder_start("a {subject} in {scene} with {concept} light")
        assert out.startswith("{prompt}, ")
        for token in ("{subject}", "{scene}", "{concept}"):
            assert token not in out
        assert "in" in out and "light" in out

    def test_leading_alternative_placeholder_becomes_canonical(self):
        from converter.preprocessing import force_placeholder_start

        assert force_placeholder_start("{subject}, nurse in a clinic") == (
            "{prompt}, nurse in a clinic"
        )

    def test_placeholders_list_has_no_dataset_hack(self):
        from converter.preprocessing import PLACEHOLDERS

        assert "{ scientist}" not in PLACEHOLDERS


# ---------------------------------------------------------------------------
# 2.13 Prompt contradictions
# ---------------------------------------------------------------------------

class TestPromptContradictions:
    def test_base_prompt_has_no_optional_mandatory_layers(self):
        from converter.profiles import build_system_prompt

        prompt = build_system_prompt("photoreal")
        assert "optional gaze" not in prompt
        assert "optional spatial" not in prompt
        assert "optional shot" not in prompt

    def test_generator_rule_8_no_longer_forbids_skeleton_strings(self):
        from converter.profiles import build_generator_prompt

        prompt = build_generator_prompt("photoreal")
        assert "Do not repeat the skeleton wording" not in prompt
        assert "Keep the exact mandatory layer strings" in prompt

    def test_skeleton_style_follows_profile(self):
        from converter.profiles import build_generator_prompt, build_system_prompt

        assert "medium shot, anime" in build_generator_prompt("anime_booru")
        assert "medium shot, anime" in build_system_prompt("anime_booru")
        assert "medium shot, photorealistic" in build_generator_prompt("photoreal")
        assert "{{STYLE}}" not in build_generator_prompt("anime_booru")

    def test_label_counts_are_seven(self):
        from converter.generator_runner import _build_user_message
        from converter.pipeline import build_reask_user_message

        user = _build_user_message(None, 1, 1)
        assert "seven labels" in user
        reask = build_reask_user_message("{}")
        assert "seven labels" in reask

    def test_nsfw_overlay_has_no_random_exposure_contradiction(self):
        from converter.profiles import get_profile

        text = get_profile("nsfw")["compact_overlay"]
        assert "Random exposure is allowed" not in text
        assert "ALREADY USED" in text

    def test_default_base_system_uses_marker_protocol(self):
        from converter.profiles import DEFAULT_BASE_SYSTEM

        assert "valid JSON" not in DEFAULT_BASE_SYSTEM
        assert "seven labelled lines" in DEFAULT_BASE_SYSTEM
        assert "NEGATIVE:" in DEFAULT_BASE_SYSTEM


# ---------------------------------------------------------------------------
# 2.14 prompt_tweaks defaults match config
# ---------------------------------------------------------------------------

class TestPromptTweaksDefaults:
    def test_defaults_match_config_file(self):
        from converter.prompt_tweaks import DEFAULTS

        data = json.loads(
            Path("config/prompt_tweaks.json").read_text(encoding="utf-8")
        )
        for key, value in DEFAULTS.items():
            assert data[key] == value, key


# ---------------------------------------------------------------------------
# 2.15 Russian theme markers
# ---------------------------------------------------------------------------

class TestThemeMarkers:
    def test_russian_markers_are_recognized(self):
        from converter.generator_runner import _theme_requires_override

        assert _theme_requires_override(["всегда в одной комнате"]) is True
        assert _theme_requires_override(["только в отеле"]) is True
        assert _theme_requires_override(["косплей в примерочной"]) is False


# ---------------------------------------------------------------------------
# 2.16 Duplicate key / 2.17 eval tools
# ---------------------------------------------------------------------------

class TestRulesAndEval:
    def test_banned_inflections_man_is_complete(self):
        from converter.rules import BANNED_INFLECTIONS

        assert BANNED_INFLECTIONS["man"] == ("men", "mans", "man's")

    def test_eval_prompt_load_config_has_fallback(self):
        import importlib.util

        path = Path("tools/eval_prompt.py").resolve()
        spec = importlib.util.spec_from_file_location("eval_prompt_mod", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = module.load_config()
        assert "lmstudio_url" in cfg
        assert isinstance(cfg, dict)

    def test_eval_metrics_normalize_booru_tags(self):
        import importlib.util

        path = Path("tools/eval_prompt.py").resolve()
        spec = importlib.util.spec_from_file_location("eval_prompt_mod2", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        metrics = module.scene_metrics(
            {
                "name": "0001_x",
                "prompt": "{prompt}, upper_body, looking_at_viewer, in_foreground, anime_illustration",
                "negative_prompt": "lowres, blurry, bad anatomy, watermark, text, signature, worst quality, deformed, anime",
            }
        )
        assert metrics["spatial"] is True
        assert metrics["shot"] is True
        assert metrics["style"] is True
