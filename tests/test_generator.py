import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import streamlit as st

OUTPUT_FIELDS = {"name", "prompt", "negative_prompt"}
INTERNAL_FIELDS = {"name", "positive", "negative"}

from converter.schema import InputScene


class TestGeneratorPersist:
    def test_persist_copies_widget_value(self):
        import ui_generator

        st.session_state["gen_themes_input"] = "office\ncafe"
        ui_generator._persist("gen_themes_input", "gen_themes_text")
        assert st.session_state.gen_themes_text == "office\ncafe"

    def test_persist_reask_toggles(self):
        import ui_generator

        st.session_state["gen_reask_env"] = False
        st.session_state["gen_reask_outfit"] = False
        ui_generator._persist("gen_reask_env", "gen_reask_env_saved")
        ui_generator._persist("gen_reask_outfit", "gen_reask_outfit_saved")
        assert st.session_state.gen_reask_env_saved is False
        assert st.session_state.gen_reask_outfit_saved is False


class TestNsfwOverlay:
    def test_nsfw_overlay_contains_families(self):
        from converter.profiles import get_profile

        profile = get_profile("nsfw")
        text = (profile.get("compact_overlay") or "").lower()
        for family in (
            "fastened open",
            "strap/neckline",
            "hem/waistband",
            "fabric",
            "pose",
            "removed",
        ):
            assert family in text, family
        assert "partial exposure is the default" in text
        assert "LOGIC OF EXPOSURE" in (profile.get("system_overlay") or "")

    def test_generator_prompt_rule_9_mentions_families(self):
        from converter.profiles import build_generator_prompt

        low = build_generator_prompt("nsfw").lower()
        for family in (
            "fastened open",
            "strap/neckline",
            "hem/waistband",
            "fabric",
            "pose",
            "removed",
        ):
            assert family in low, family
        assert "previous two scenes" in low


class TestGeneratorPrompt:
    def test_build_generator_prompt_includes_ban_lists(self):
        from converter.profiles import build_generator_prompt
        prompt = build_generator_prompt("nsfw")
        assert "{{" not in prompt
        assert "BANNED WORDS" in prompt
        assert "ROLE" in prompt and "PLACE" in prompt

    def _with_split(self, enabled: bool):
        """Context manager forcing static_dynamic_split on/off."""
        import json
        from contextlib import contextmanager
        from pathlib import Path

        @contextmanager
        def _ctx():
            path = Path("config/prompt_tweaks.json")
            original = path.read_text(encoding="utf-8")
            data = json.loads(original)
            data["static_dynamic_split"] = enabled
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            try:
                yield
            finally:
                path.write_text(original, encoding="utf-8")

        return _ctx()

    def test_build_generator_prompt_includes_used_slots(self):
        from converter.profiles import build_generator_prompt

        with self._with_split(False):
            prompt = build_generator_prompt(
                "nsfw",
                used_slots="office worker / typing / office\nbarista / wiping counter / cafe",
                place_summary="office, cafe",
            )
            assert "ALREADY USED" in prompt
            assert "office worker / typing / office" in prompt
            assert "LOCATIONS ALREADY USED" in prompt

    def test_run_context_moves_to_user_message_when_split(self):
        from converter.generator_runner import _build_user_message
        from converter.profiles import build_generator_prompt

        with self._with_split(True):
            system = build_generator_prompt(
                "nsfw",
                used_slots="office worker / typing / office",
                place_summary="office, cafe",
                used_outfits="navy uniform",
            )
            assert "ALREADY USED (do not repeat role + action + place)" not in system
            assert "OUTFITS ALREADY USED (each scene" not in system
            assert "LOCATIONS ALREADY USED (avoid repeating)" not in system

            user = _build_user_message(
                "office day", 3, 1,
                used_slots="office worker / typing / office",
                place_summary="office, cafe",
                used_outfits="navy uniform",
            )
            assert "ALREADY USED" in user
            assert "office worker / typing / office" in user
            assert "LOCATIONS ALREADY USED" in user
            assert "OUTFITS ALREADY USED" in user
            assert "navy uniform" in user

    def test_used_slots_capped_at_60(self):
        from converter.profiles import build_generator_prompt

        with self._with_split(False):
            many = "\n".join(f"role{i} / action{i} / place{i}" for i in range(100))
            prompt = build_generator_prompt("nsfw", used_slots=many)
            block = prompt.split("ALREADY USED (do not repeat role + action + place):\n")[1]
            lines = [l for l in block.splitlines() if " / " in l and "action" in l]
            assert len(lines) == 60, len(lines)
            assert "role99 / action99 / place99" in lines
            assert "role0 / action0 / place0" not in lines

    def test_used_slots_capped_at_60_in_user_message(self):
        from converter.generator_runner import _build_user_message

        with self._with_split(True):
            many = "\n".join(f"role{i} / action{i} / place{i}" for i in range(100))
            user = _build_user_message("office day", 3, 1, used_slots=many)
            block = user.split("ALREADY USED (do not repeat role + action + place):\n")[1]
            lines = [l for l in block.splitlines() if l.startswith("role")]
            assert len(lines) == 60, len(lines)

    def test_theme_override_subordinates_the_avoid_lists(self):
        from converter.profiles import build_generator_prompt

        prompt = build_generator_prompt("nsfw", theme_override=True)
        assert "PRIORITY NOTE" in prompt
        assert "follow the THEME" in prompt

        plain = build_generator_prompt("nsfw")
        assert "PRIORITY NOTE" not in plain

    def test_nsfw_profile_applies_exposure_rule(self):
        from converter.profiles import build_generator_prompt
        prompt = build_generator_prompt("nsfw")
        assert "LOGIC OF EXPOSURE" in prompt
        assert "exposure is required" in prompt.lower()
        assert "Random exposure is allowed" not in prompt
        assert "ALREADY USED" in prompt

    def test_nsfw_profile_demands_intimate_exposure(self):
        from converter.profiles import build_generator_prompt
        prompt = build_generator_prompt("nsfw")
        assert "breasts, buttocks, pubic area, vulva/vagina, anus, or full nudity" in prompt
        assert "do not default to bare breasts or full nudity" in prompt.lower()
        assert "Never cover or soften an exposure" in prompt

    def test_nsfw_profile_rejects_mild_displacement(self):
        from converter.profiles import build_generator_prompt
        prompt = build_generator_prompt("nsfw")
        assert "Collarbone, upper chest, shoulder, midriff and thigh alone" in prompt

    def test_nudity_input_hint(self):
        from converter.rules import nudity_input_hint

        assert nudity_input_hint("completely nude, standing in the shower") != ""
        assert nudity_input_hint("topless, tattoed back, beach") != ""
        assert nudity_input_hint("1girl, bottomless, sitting") != ""
        assert nudity_input_hint("wearing a blue dress, office") == ""
        assert nudity_input_hint("") == ""

    def test_input_implies_nudity(self):
        from converter.rules import input_implies_nudity

        assert input_implies_nudity("fully nude woman lying on bed")
        assert input_implies_nudity("exposed breasts, close-up")
        assert input_implies_nudity("undressing in a change room")
        assert not input_implies_nudity("wearing a school uniform, classroom")
        assert not input_implies_nudity("wet shirt clinging to skin")

    def test_nsfw_profile_exposure_is_mandatory_not_conditional(self):
        from converter.profiles import build_generator_prompt
        prompt = build_generator_prompt("nsfw")
        assert "must be 100% motivated" not in prompt
        assert "'Just because' is a failure" not in prompt

    def test_outfits_section_appears_only_when_used(self):
        from converter.profiles import build_generator_prompt
        section = "OUTFITS ALREADY USED (each scene must use a different outfit"
        with self._with_split(False):
            assert section not in build_generator_prompt("nsfw")
            prompt = build_generator_prompt("nsfw", used_outfits="navy-blue uniform with white stripes")
            assert section in prompt
            assert "navy-blue uniform with white stripes" in prompt


class TestProfiles:
    def test_nsfw_profile_has_exposure_rule(self):
        from converter.profiles import PROFILES
        nsfw = next((p for p in PROFILES if p["id"] == "nsfw"), None)
        assert nsfw is not None
        assert "LOGIC OF EXPOSURE" in nsfw["system_overlay"]
        assert "exposure is required" in nsfw["system_overlay"]

    def test_every_profile_has_positive_structure(self):
        from converter.profiles import PROFILES
        allowed = {"layered", "booru_tags", "hybrid", "natural"}
        for p in PROFILES:
            assert "positive_structure" in p, f"{p['id']} missing positive_structure"
            assert p["positive_structure"] in allowed, f"{p['id']} bad structure"

    def test_booru_profile_forbids_subject_identity_tags(self):
        from converter.profiles import PROFILES
        booru = next(p for p in PROFILES if p["id"] == "anime_booru")
        assert "1girl" not in booru["system_overlay"]
        assert "Do NOT describe the subject identity" in booru["system_overlay"]

    def test_build_system_prompt_for_every_profile(self):
        from converter.profiles import build_system_prompt, PROFILES
        for p in PROFILES:
            prompt = build_system_prompt(p["id"])
            assert "{prompt}, " in prompt
            assert "{{" not in prompt
            assert "BANNED WORDS" in prompt
            assert len(prompt) > 1500

    def test_base_prompt_has_analysis_and_repair_blocks(self):
        from converter.profiles import BASE_SYSTEM
        assert "ANALYSE THE INPUT SCENE" in BASE_SYSTEM
        assert "REPAIR WITH MINIMAL CHANGES" in BASE_SYSTEM
        assert "SEMANTIC LAYERS" in BASE_SYSTEM
        assert "REPAIR PRIORITY" in BASE_SYSTEM or "priority order" in BASE_SYSTEM

    def test_base_prompt_forbids_quality_filler(self):
        from converter.profiles import BASE_SYSTEM
        for word in ["masterpiece", "8k", "best quality", "ultra detailed"]:
            assert word in BASE_SYSTEM

    def test_base_prompt_requires_relationships(self):
        from converter.profiles import BASE_SYSTEM
        assert "RELATIONSHIPS" in BASE_SYSTEM
        assert "foreground" in BASE_SYSTEM
        assert "visible results" in BASE_SYSTEM

    def test_base_prompt_forbids_adding_clothing_to_nude_input(self):
        from converter.profiles import BASE_SYSTEM
        assert "NEVER add clothing the input did not have" in BASE_SYSTEM
        assert "topless" in BASE_SYSTEM
        assert "bottomless" in BASE_SYSTEM
        assert "that exposure MUST survive the repair" in BASE_SYSTEM
        assert "never cover the intimate areas with a garment you invented" in BASE_SYSTEM
        assert "the clothing layer describes the exposure" in BASE_SYSTEM

    def test_nsfw_overlay_reaches_converter_prompt(self):
        from converter.profiles import build_system_prompt
        prompt = build_system_prompt("nsfw")
        assert "LOGIC OF EXPOSURE" in prompt
        assert "breasts, buttocks, pubic area, vulva/vagina, anus, or full nudity" in prompt


class TestGenerationStopFlag:
    """`should_stop` must abort the batch before the next scene starts."""

    def test_stop_before_first_scene(self):
        from converter.pipeline import GenerationStopped, process_scenes

        calls = {"n": 0}

        def _stop():
            calls["n"] += 1
            return True

        scenes = [InputScene(name="001_a", prompt="p", negative_prompt="")]

        with pytest.raises(GenerationStopped):
            asyncio.run(
                process_scenes(
                    scenes=scenes,
                    output_name="stop_test",
                    comment="",
                    profile="photoreal",
                    client=None,
                    preset={},
                    model="m",
                    should_stop=_stop,
                )
            )
        assert calls["n"] >= 1

    def test_no_stop_when_flag_clear(self):
        from converter.pipeline import _check_stop

        _check_stop(lambda: False, 0, 1)  # must not raise

    def test_check_stop_message_mentions_scene(self):
        from converter.pipeline import _check_stop, GenerationStopped

        with pytest.raises(GenerationStopped, match="scene 2/5"):
            _check_stop(lambda: True, 1, 5)


class TestGeneratorRunnerConsolidation:
    """Both engines live in converter.generator_runner now; the root module is gone.

    There must be a single module, a single GeneratorState, and two entry points:
    start_generation (scene generation) and start_conversion (scene conversion).
    """

    def test_single_module_exports_both_entry_points(self):
        from converter import generator_runner as gr

        assert hasattr(gr, "start_generation")
        assert hasattr(gr, "start_conversion")
        assert hasattr(gr, "GeneratorState")

    def test_generator_state_has_conversion_and_generation_fields(self):
        from converter.generator_runner import GeneratorState

        # Dataclass fields declared with `default_factory` (e.g. results) are not
        # exposed as class attributes, so check the dataclass field metadata instead.
        declared = set(GeneratorState.__dataclass_fields__)

        # conversion-mode fields (came from the old root module)
        for field in ("total", "processed", "results", "loading_model", "model_ready", "model", "last_scene"):
            assert field in declared, field
        # generation-mode fields (came from the converter module)
        for field in ("requested", "generated", "skipped_duplicates", "preview", "avg_seconds"):
            assert field in declared, field

        # The default_factory field must still be available on instances.
        assert GeneratorState().results == []

    def test_progress_uses_conversion_counters(self):
        from converter.generator_runner import GeneratorState

        state = GeneratorState(total=10, processed=4)
        assert state.completed == 4
        assert state.total_count == 10
        assert state.progress == 0.4

    def test_progress_uses_generation_counters(self):
        from converter.generator_runner import GeneratorState

        state = GeneratorState(requested=10, generated=6, skipped_duplicates=0, avg_seconds=15.0)
        assert state.completed == 6
        assert state.total_count == 10
        assert state.progress == 0.6
        assert state.eta_seconds == 60.0

    def test_conversion_overwrite_vs_append_does_not_unlink_when_appending(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        from converter import generator_runner, writer

        # Point the conversion output at a temp dir and record every unlink on Path.
        tmpdir = Path(tempfile.mkdtemp())
        output_path = tmpdir / "result.json"
        output_path.write_text("[1,2,3]", encoding="utf-8")

        original_outputs_dir = writer.OUTPUTS_DIR
        calls = {"unlink": 0}
        real_unlink = Path.unlink

        def fake_unlink(self, *a, **k):
            calls["unlink"] += 1
            real_unlink(self, *a, **k)

        # A fake client that fails to load a model so the worker raises before any
        # file write; the overwrite/append branch is exercised via continue_file.
        class _Client:
            def get_loaded_models(self):
                return []

            def unload_model(self, *a, **k):
                return False

            def ensure_model_loaded(self, *a, **k):
                return False

            def get_models(self):
                return []

        try:
            writer.OUTPUTS_DIR = tmpdir
            with mock.patch.object(Path, "unlink", fake_unlink, create=True):
                assert generator_runner.start_conversion(
                    scenes=[],
                    output_name="result",
                    comment="",
                    profile="nsfw",
                    client=_Client(),
                    preset={},
                    model="m",
                    continue_file=True,
                )
                # The worker runs in a background thread; wait for it so the unlink
                # count is settled before we assert.
                future = generator_runner._future
                if future is not None:
                    future.result(timeout=10)
        finally:
            writer.OUTPUTS_DIR = original_outputs_dir

        # continue_file=True must not truncate the output file.
        assert calls["unlink"] == 0
        assert output_path.exists()
        output_path.unlink()
