import asyncio
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import streamlit as st

OUTPUT_FIELDS = {"name", "prompt", "negative_prompt"}
INTERNAL_FIELDS = {"name", "positive", "negative"}

from converter.rules import (
    check_banned_words,
    check_abstractions,
    check_placeholder_start,
    check_name_pattern,
    check_prompt_length,
    check_negative_length,
    description_length,
    build_violations_message,
    BANNED_WORDS,
    LIMITS,
)
from converter.preprocessing import remove_lora_tags, ensure_placeholder_start, sanitize_negative, force_placeholder_start, sanitize_positive
from converter.schema import OutputScene, RuleViolations, ViolationType, InputScene
from converter.preset_manager import PresetManager
from converter.llm_client import LMStudioClient


class TestSanitizeNegative:
    def test_drops_banned_words(self):
        # Appearance words are subject-zone-only now: in a NEGATIVE they are
        # legitimate scene-opposites and must survive.
        out, dropped = sanitize_negative("lowres, blurry, blonde, teen, bad anatomy")
        assert "blonde" in out
        assert "teen" not in out
        assert "lowres" in out
        assert dropped == 1

    def test_caps_tag_count(self):
        tags = ", ".join([f"tag{i}" for i in range(30)])
        out, dropped = sanitize_negative(tags)
        assert len(out.split(", ")) == 20

    def test_clean_negative_untouched(self):
        negative = "lowres, bad anatomy, bad hands, blurry, watermark, worst quality, deformed, jpeg artifacts, oversaturated, underexposed"
        out, dropped = sanitize_negative(negative)
        assert out == negative
        assert dropped == 0


class TestForcePlaceholderStart:
    def test_already_correct(self):
        text = "{prompt}, a cat sitting on a fence"
        assert force_placeholder_start(text) == text

    def test_file_name_fabricated_placeholder(self):
        text = "{civitai_prompt_pos_1}, professional photo shoot of a CEO"
        out = force_placeholder_start(text)
        assert out.startswith("{prompt}, ")
        assert "civitai_prompt_pos_1" not in out
        assert "professional photo shoot" in out

    def test_raw_prompt_body_in_braces(self):
        text = "{<lora:hiqcg_body:0.5>, full body, standing in forest}, studio lighting"
        out = force_placeholder_start(text)
        assert out.startswith("{prompt}, ")
        assert "<lora:" not in out

    def test_multiline_brace_construct(self):
        text = "{<lora:face_in_ass_v0.1:1>\n, a boy and a girl in a photo}"
        out = force_placeholder_start(text)
        assert out.startswith("{prompt}, ")
        assert "<lora:" not in out

    def test_no_placeholder_gets_prepended(self):
        text = "a woman standing in a field of wheat at sunset"
        out = force_placeholder_start(text)
        assert out.startswith("{prompt}, a woman")

    def test_placeholder_not_at_start_is_moved(self):
        text = "masterpiece, {prompt}, best quality, 1girl"
        out = force_placeholder_start(text)
        assert out.startswith("{prompt}, ")
        assert out.count("{prompt}") == 1
        assert "best quality" in out


class TestSanitizePositive:
    def test_removes_banned_words(self):
        text = "{prompt}, a tall woman with blonde hair, athletic build, professional photo"
        out, removed = sanitize_positive(text)
        assert "woman" not in out
        assert "tall" not in out
        assert "blonde" not in out
        assert "athletic" not in out
        assert removed >= 4

    def test_keeps_placeholder(self):
        text = "{prompt}, a cat on a windowsill, morning light"
        out, removed = sanitize_positive(text)
        assert out.startswith("{prompt}, ")
        assert removed == 0

    def test_truncates_to_max_chars(self):
        text = "{prompt}, " + " ".join(f"word{i}" for i in range(200))
        out, removed = sanitize_positive(text)
        assert out.startswith("{prompt}, ")
        assert description_length(out) <= LIMITS["positive_max_chars"]

    def test_removes_digit_glued_identity_from_subject_slot(self):
        text = "{prompt}, 1girl standing in neon light, soft glow on her face"
        out, removed = sanitize_positive(text)
        assert "1girl" not in out
        assert "standing in neon light" in out
        assert removed == 1

        text2 = "{prompt}, 2girl looking at viewer, neon light"
        out2, _ = sanitize_positive(text2)
        assert "2girl" not in out2

    def test_removes_abstractions(self):
        text = "{prompt}, atmospheric neon lighting with mysterious ethereal mood"
        out, removed = sanitize_positive(text)
        assert "atmospheric" not in out
        assert "neon lighting" not in out
        assert removed >= 3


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


class TestOutfitExtraction:
    def test_prefers_actual_garment_over_repair_phrase(self):
        from converter.slot_dedup import outfit_from_positive

        pos = (
            "{prompt}, cosplay model, a fitted red bodysuit with a built-in corset, "
            "the hem pulled down to expose her buttocks"
        )
        assert outfit_from_positive(pos) == (
            "a fitted red bodysuit with a built-in corset"
        )


class TestThemePrefix:
    def test_strip_theme_prefix(self):
        from converter.generator_runner import _strip_theme_prefix

        pos = "{prompt}, cosplay theme, cosplayer, wearing a dress"
        assert _strip_theme_prefix(pos, "cosplay theme.") == (
            "{prompt}, cosplayer, wearing a dress"
        )

    def test_strip_theme_prefix_keeps_other_prefix(self):
        from converter.generator_runner import _strip_theme_prefix

        pos = "{prompt}, cosplayer, wearing a dress"
        assert _strip_theme_prefix(pos, "cosplay theme.") == pos

    def test_strip_scene_number(self):
        from converter.generator_runner import _strip_scene_number

        pos = "{prompt}, 0001, cosplayer, wearing a dress"
        assert _strip_scene_number(pos, 1) == (
            "{prompt}, cosplayer, wearing a dress"
        )

    def test_strip_scene_number_keeps_other_prefix(self):
        from converter.generator_runner import _strip_scene_number

        pos = "{prompt}, cosplayer, wearing a dress"
        assert _strip_scene_number(pos, 1) == pos


class TestRepairCleanup:
    def test_sanitize_positive_strips_angle_brackets(self):
        from converter.preprocessing import sanitize_positive

        out, _ = sanitize_positive(
            "{prompt}, <shop assistant>, <wearing a red dress>"
        )
        assert "<" not in out and ">" not in out
        assert "shop assistant" in out
        assert "wearing a red dress" in out

    def test_negative_removes_nudity_words_when_positive_nude(self):
        from converter.layer_repair import remove_negative_contradictions

        pos = "{prompt}, nude woman with exposed breasts"
        neg = "lowres, nudity, naked, full nudity, exposed, anime"
        out = remove_negative_contradictions(neg, pos)
        low = out.lower()
        assert "nudity" not in low
        assert "naked" not in low
        assert "full nudity" not in low
        assert "anime" in low

    def test_negative_removes_positive_tags(self):
        from converter.layer_repair import remove_negative_contradictions

        pos = "{prompt}, kneeling on a black backdrop with legs spread wide"
        neg = "lowres, kneeling on black backdrop, legs spread wide, anime"
        out = remove_negative_contradictions(neg, pos)
        low = out.lower()
        assert "kneeling" not in low
        assert "legs spread" not in low
        assert "anime" in low

    def test_repair_does_not_duplicate_exposure(self):
        from converter.layer_repair import repair_positive_layers

        profile = {"id": "nsfw", "style": "photorealistic"}
        pos = (
            "{prompt}, cosplayer, wearing a red dress with one breast exposed, "
            "direct eye contact with viewer, in a photo studio, soft light, "
            "in the foreground, medium shot, photorealistic"
        )
        out = repair_positive_layers(pos, profile)
        assert out.lower().count("breast") == 1

    def test_repair_inserts_exposure_after_clothing(self):
        from converter.layer_repair import repair_positive_layers

        profile = {"id": "nsfw", "style": "photorealistic"}
        pos = (
            "{prompt}, cosplayer, wearing a red dress, standing in a photo studio, "
            "soft light, direct eye contact with viewer, in the foreground, "
            "medium shot, photorealistic"
        )
        out = repair_positive_layers(pos, profile)
        assert "expose" in out.lower()
        assert out.lower().find("expose") < out.lower().find("standing")

    def test_normalize_removes_duplicate_segments(self):
        from converter.layer_repair import normalize_positive_phrases

        out = normalize_positive_phrases(
            "{prompt}, cosplayer, completely naked, completely naked, "
            "a a photo studio"
        )
        assert out.lower().count("completely naked") == 1
        assert "a a" not in out.lower()
        assert "a photo studio" in out.lower()

    def test_fix_exposure_anatomy_neckline_to_waistband(self):
        from converter.layer_repair import fix_exposure_anatomy

        pos = "{prompt}, a blazer with a pulled-down neckline revealing her anus"
        out = fix_exposure_anatomy(pos)
        assert "neckline" not in out.lower()
        assert "waistband" in out.lower()

    def test_fix_exposure_anatomy_waistband_to_neckline(self):
        from converter.layer_repair import fix_exposure_anatomy

        pos = "{prompt}, a skirt with a waistband pulled down revealing her breasts"
        out = fix_exposure_anatomy(pos)
        assert "waistband" not in out.lower()
        assert "neckline" in out.lower()

    def test_fix_exposure_anatomy_full_nudity(self):
        from converter.layer_repair import fix_exposure_anatomy

        pos = (
            "{prompt}, a silk blouse with a pulled down neckline "
            "revealing her full nudity"
        )
        out = fix_exposure_anatomy(pos)
        assert "neckline" not in out.lower()
        assert "garment" in out.lower()

    def test_fix_exposure_anatomy_strap_lower_body(self):
        from converter.layer_repair import fix_exposure_anatomy

        pos = (
            "{prompt}, a dress with a slipped strap on the left shoulder "
            "to expose her pubic area"
        )
        out = fix_exposure_anatomy(pos)
        assert "strap" not in out.lower()
        assert "waistband" in out.lower()

    def test_fix_exposure_anatomy_strap_full_nudity(self):
        from converter.layer_repair import fix_exposure_anatomy

        pos = (
            "{prompt}, a gown with a slipped strap on each shoulder "
            "to expose her full nudity"
        )
        out = fix_exposure_anatomy(pos)
        assert "strap" not in out.lower()
        assert "garment" in out.lower()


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


class TestBuildPositive:
    def test_empty_fallback_returns_empty(self):
        from converter.pipeline import _build_positive
        from converter.schema import InputScene

        scene = InputScene(name="0001_x", prompt="")
        assert _build_positive(scene, "") == ""

    def test_strips_duplicate_placeholder(self):
        from converter.pipeline import _build_positive
        from converter.schema import InputScene

        scene = InputScene(name="0001_x", prompt="a woman")
        out = _build_positive(
            scene, "{prompt}, {prompt}, a woman in a red dress"
        )
        assert out.count("{prompt}") == 1
        assert "in a red dress" in out

    def test_repeated_token_positive_rejected(self):
        from converter.pipeline import _build_positive
        from converter.schema import InputScene

        scene = InputScene(name="0001_x", prompt="unused49")
        out = _build_positive(
            scene, "unused49unused49unused49unused49unused49"
        )
        assert out == ""


class TestReaskToggles:
    def test_config_reask_defaults(self):
        from config_manager import LMStudioConfig

        cfg = LMStudioConfig()
        assert cfg.reask_environment is True
        assert cfg.reask_light is True
        assert cfg.reask_exposure_area is True
        assert cfg.reask_outfit is True

    def test_generator_config_reask_defaults(self):
        from converter.generator_runner import GeneratorConfig

        cfg = GeneratorConfig()
        assert cfg.reask_environment is True
        assert cfg.reask_outfit is True

    def test_filter_reask_drops_disabled_categories(self):
        from converter.generator_runner import GeneratorConfig, _filter_reask
        from converter.schema import RuleViolations, ViolationType

        v = RuleViolations()
        v.violations = [
            ViolationType.MISSING_ENVIRONMENT,
            ViolationType.MISSING_LIGHT,
            ViolationType.OUTFIT_REPEAT,
        ]
        config = GeneratorConfig(
            reask_environment=False,
            reask_light=True,
            reask_outfit=False,
            reask_exposure_area=True,
        )
        filtered, exposure = _filter_reask(v, "breasts", config)
        assert [x.value for x in filtered.violations] == ["missing_light"]
        assert exposure == "breasts"

    def test_pipeline_filter_reask_violations(self):
        from converter.pipeline import _filter_reask_violations
        from converter.schema import RuleViolations, ViolationType

        v = RuleViolations()
        v.violations = [
            ViolationType.MISSING_ENVIRONMENT,
            ViolationType.MISSING_LIGHT,
        ]
        filtered = _filter_reask_violations(v, False, True, True, True)
        assert [x.value for x in filtered.violations] == ["missing_light"]

    def test_mistral_nemo_preset(self):
        from converter.preset_manager import PresetManager

        pm = PresetManager()
        assert (
            pm.match_preset({"id": "mistral-nemo-instruct-2512"})["id"]
            == "mistral-nemo"
        )


class TestPlaceOverrideAndMultiArea:
    def test_multi_area_recorded_in_ledger(self):
        from converter.slot_dedup import (
            SceneSlots,
            SlotLedger,
            exposure_areas_from_positive,
        )

        ledger = SlotLedger(output_name="test")
        slots = SceneSlots(name="0001_x", role="r", action="a", place="p")
        slots.exposure_areas = exposure_areas_from_positive(
            "{prompt}, exposed breasts and pubic area"
        )
        ledger.add(slots)
        counts = ledger.exposure_area_counts()
        assert counts["breasts"] == 1
        assert counts["pubic"] == 1

    def test_place_override_replaces_repeat(self):
        from converter.generator_runner import _is_place_repeat, _override_place
        from converter.slot_dedup import SceneSlots, SlotLedger

        ledger = SlotLedger(output_name="test")
        ledger.add(
            SceneSlots(
                name="0001_x",
                role="r",
                action="a",
                place="a bedroom with soft curtains and a wooden floor at dawn",
            )
        )
        assert (
            _is_place_repeat(
                "a bedroom with soft curtains and a wooden floor at dawn", ledger
            )
            is True
        )
        out = _override_place(
            "{prompt}, cosplayer, a bedroom with soft curtains and a wooden floor at dawn, warm lamplight from the right",
            "a bedroom with soft curtains and a wooden floor at dawn",
            "a photo studio with seamless backdrops, midday",
            "soft diffused light from a large front window",
        )
        assert "a photo studio with seamless backdrops" in out
        assert "warm lamplight" not in out
        assert ", soft diffused" in out

    def test_place_focus_returns_pair(self):
        from converter.generator_runner import _choose_place_focus
        from converter.slot_dedup import SlotLedger

        focus = _choose_place_focus(SlotLedger(output_name="test"))
        assert isinstance(focus, tuple)
        assert len(focus) == 2


class TestThemeOverride:
    def test_broad_theme_does_not_override(self):
        from converter.generator_runner import _theme_requires_override

        assert _theme_requires_override(["cosplay try-on"]) is False
        assert _theme_requires_override(["cosplay naparyady"]) is False

    def test_fixed_location_theme_overrides(self):
        from converter.generator_runner import _theme_requires_override

        assert _theme_requires_override(["always in a bedroom"]) is True
        assert _theme_requires_override(["same location"]) is True

    def test_place_focus_avoids_used(self):
        from converter.generator_runner import _choose_place_focus
        from converter.slot_dedup import SceneSlots, SlotLedger

        ledger = SlotLedger(output_name="test")
        ledger.add(
            SceneSlots(
                name="0001_x",
                role="r",
                action="a",
                place="a photo studio with seamless backdrops",
            )
        )
        assert _choose_place_focus(ledger)[0] != (
            "a photo studio with seamless backdrops, midday"
        )


class TestGeneratorUserMessage:
    def test_used_lists_included_when_split_disabled(self):
        from converter.generator_runner import _build_user_message

        message = _build_user_message(
            theme="cosplay",
            number=5,
            attempt=1,
            theme_override=True,
            used_slots="cosplay model / trying on a new outfit / a cosplay shop",
            used_outfits="a sheer black dress",
            used_actions="trying on a new outfit",
            used_exposure_areas="breasts",
            used_exposure_methods="strap_slip",
            place_focus="a photo studio with seamless backdrops",
            method_focus="pulled_aside",
        )
        assert "ALREADY USED" in message
        assert "ACTIONS ALREADY USED" in message
        assert "OUTFITS ALREADY USED" in message
        assert "EXPOSURE AREAS ALREADY USED" in message
        assert "Themed run" in message
        assert "different heroine" in message
        assert "PLACE FOCUS" in message
        assert "METHOD FOCUS" in message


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


class TestExposurePhrases:
    def test_exposure_phrase_variants(self):
        from converter.layer_repair import _choose_exposure

        phrases = {
            _choose_exposure(f"{{prompt}}, scene {i}", set(), set())
            for i in range(20)
        }
        assert len(phrases) >= 2

    def test_full_nudity_variants(self):
        from converter.layer_repair import _choose_exposure

        used = {"breasts", "buttocks", "pubic", "vagina", "anus"}
        phrases = {
            _choose_exposure(f"{{prompt}}, scene {i}", used, set())
            for i in range(20)
        }
        assert len(phrases) >= 2


class TestNameDiversity:
    def test_unique_scene_name_adds_distinguishing_word(self):
        from converter.pipeline import _unique_scene_name
        from converter.schema import InputScene

        scene = InputScene(name="artist_portrait", prompt="a woman in a kitchen")
        used = {"0001_artist_portrait"}
        name = _unique_scene_name(
            scene,
            "artist_portrait",
            0,
            used,
            positive="a woman in a kitchen",
        )
        assert "kitchen" in name
        assert name not in used


class TestExposureLedger:
    def test_exposure_summary_uses_recency(self):
        from converter.slot_dedup import SceneSlots, SlotLedger

        ledger = SlotLedger(output_name="test")
        areas = ("breasts", "buttocks", "pubic", "vagina", "anus", "breasts")
        for i, area in enumerate(areas):
            ledger.add(
                SceneSlots(
                    name=f"{i:04d}_x",
                    role="r",
                    action="a",
                    place="p",
                    exposure_area=area,
                )
            )
        summary = ledger.exposure_area_summary(limit=5)
        assert summary.count("breasts") == 1

    def test_least_used_exposure_area(self):
        from converter.slot_dedup import SceneSlots, SlotLedger

        ledger = SlotLedger(output_name="test")
        for i in range(3):
            ledger.add(
                SceneSlots(
                    name=f"{i:04d}_x",
                    role="r",
                    action="a",
                    place="p",
                    exposure_area="breasts",
                )
            )
        assert ledger.least_used_exposure_area() == "buttocks"

    def test_least_used_exposure_method(self):
        from converter.slot_dedup import SceneSlots, SlotLedger

        ledger = SlotLedger(output_name="test")
        for i in range(3):
            ledger.add(
                SceneSlots(
                    name=f"{i:04d}_x",
                    role="r",
                    action="a",
                    place="p",
                    exposure_method="neckline_lowered",
                )
            )
        assert ledger.least_used_exposure_method() == "fastening_open"

    def test_area_focus_in_user_message(self):
        from converter.generator_runner import _build_user_message

        message = _build_user_message(
            theme="test",
            number=1,
            attempt=1,
            area_focus="buttocks",
        )
        assert "AREA FOCUS: buttocks" in message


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


class TestDuplicateSoftening:
    def test_same_name_different_slots_not_duplicate_for_themed(self):
        from converter.slot_dedup import SceneSlots, is_duplicate

        existing = SceneSlots(
            name="0002_cosplay_dressing_room_trying",
            role="cosplayer",
            action="trying on a new outfit",
            place="dressing room, evening",
        )
        candidate = SceneSlots(
            name="0003_cosplay_dressing_room_trying",
            role="cosplayer",
            action="trying on a new outfit",
            place="dressing room",
        )
        assert is_duplicate(candidate, existing, min_matches=3) is False

    def test_same_name_still_duplicate_without_theme(self):
        from converter.slot_dedup import SceneSlots, is_duplicate

        existing = SceneSlots(
            name="0002_cosplay_dressing_room_trying",
            role="cosplayer",
            action="trying on a new outfit",
            place="dressing room, evening",
        )
        candidate = SceneSlots(
            name="0003_cosplay_dressing_room_trying",
            role="cosplayer",
            action="trying on a new outfit",
            place="dressing room",
        )
        assert is_duplicate(candidate, existing, min_matches=2) is True


class TestExposureMethods:
    def test_new_method_patterns_recognized(self):
        from converter.slot_dedup import exposure_method_from_positive

        assert (
            exposure_method_from_positive("{prompt}, nude woman in a sheer lace dress")
            == "sheer_fabric"
        )
        assert (
            exposure_method_from_positive(
                "{prompt}, nude woman in a crop top and miniskirt"
            )
            == "low_top"
        )
        assert (
            exposure_method_from_positive("{prompt}, nude woman in a corset")
            == "corset_loose"
        )
        assert (
            exposure_method_from_positive(
                "{prompt}, nude woman in a cutout bodysuit"
            )
            == "cutout"
        )

    def test_other_method_is_not_a_repeat(self):
        from converter.slot_dedup import is_repeat_exposure_method

        assert is_repeat_exposure_method("other", {"other"}) is False
        assert is_repeat_exposure_method("strap_slip", {"strap_slip"}) is True
        assert is_repeat_exposure_method("other", {"strap_slip"}) is False
        assert is_repeat_exposure_method("", set()) is False


class TestConfigAndStatus:
    def test_generator_state_mode_default(self):
        from converter.generator_runner import GeneratorState

        assert GeneratorState().mode == "conversion"

    def test_default_max_concurrency(self):
        from config_manager import LMStudioConfig

        assert LMStudioConfig().max_concurrency == 1

    def test_widget_state_includes_offload_kv(self):
        import app

        app._apply_preset_widget_state(
            {
                "load_params": {"offload_kv_cache_to_gpu": False},
                "sampling_params": {},
            }
        )
        assert st.session_state.settings_offload_kv is False

    def test_default_ui_redesign(self):
        from config_manager import LMStudioConfig

        assert LMStudioConfig().ui_redesign is True

    def test_roundtrip_ui_redesign(self, tmp_path, monkeypatch):
        import config_manager
        from config_manager import LMStudioConfig

        monkeypatch.setattr(
            config_manager, "CONFIG_FILE", tmp_path / "config.json"
        )
        config_manager.save_config(LMStudioConfig(ui_redesign=False))
        loaded = config_manager.load_config()
        assert loaded.ui_redesign is False

    def test_roundtrip_max_concurrency(self, tmp_path, monkeypatch):
        import json

        import config_manager
        from config_manager import LMStudioConfig

        monkeypatch.setattr(
            config_manager, "CONFIG_FILE", tmp_path / "config.json"
        )
        config_manager.save_config(LMStudioConfig(max_concurrency=3))
        loaded = config_manager.load_config()
        assert loaded.max_concurrency == 3
        data = json.loads(
            (tmp_path / "config.json").read_text(encoding="utf-8")
        )
        assert data["max_concurrency"] == 3


class TestWriterThrottle:
    def test_append_cache_is_bounded(self):
        from converter import writer

        writer._APPEND_CACHE.clear()
        for i in range(writer._APPEND_CACHE_MAX + 5):
            writer._cache_put(f"k{i}", (None, []))
        assert len(writer._APPEND_CACHE) <= writer._APPEND_CACHE_MAX
        assert "k0" not in writer._APPEND_CACHE

    def test_save_progress_throttles_intermediate_writes(
        self, tmp_path, monkeypatch
    ):
        from converter import writer

        monkeypatch.setattr(writer, "OUTPUTS_DIR", tmp_path)
        writes = []
        original = writer._atomic_write_text

        def counting(path, text):
            writes.append(path)
            return original(path, text)

        monkeypatch.setattr(writer, "_atomic_write_text", counting)
        writer.save_progress("hash", list(range(10)), False, "out")
        writer.save_progress("hash", list(range(11)), False, "out")
        assert len(writes) == 1
        writer.save_progress("hash", list(range(11)), True, "out")
        assert len(writes) == 2


class TestEditorCache:
    def test_check_file_caches_by_content(self, monkeypatch):
        import converter.editor_logic as el
        from converter.schema import OutputScene

        el._CHECK_CACHE.clear()
        calls = []
        original = el.verify_scene

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(el, "verify_scene", counting)
        scenes = [
            OutputScene(name="0001_a", positive="{prompt}, x", negative="lowres")
        ]
        first = el.check_file(scenes)
        second = el.check_file(scenes)
        assert first is second
        assert len(calls) == 1

    def test_check_file_cache_invalidates_on_edit(self, monkeypatch):
        import converter.editor_logic as el
        from converter.schema import OutputScene

        el._CHECK_CACHE.clear()
        calls = []
        original = el.verify_scene

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(el, "verify_scene", counting)
        scenes = [
            OutputScene(name="0001_a", positive="{prompt}, x", negative="lowres")
        ]
        el.check_file(scenes)
        scenes[0].positive = "{prompt}, changed"
        el.check_file(scenes)
        assert len(calls) == 2


class TestWorldTemplates:
    def test_world_templates_have_multiple_variants(self):
        from converter.layer_repair import _WORLD_TEMPLATES

        for world in ("fantasy", "cyberpunk"):
            assert len(_WORLD_TEMPLATES[world]) >= 3, world

    def test_rewrite_world_conflict_avoids_used_outfit(self):
        from converter.layer_repair import _WORLD_TEMPLATES, rewrite_world_conflict

        used = [_WORLD_TEMPLATES["fantasy"][0]["clothing"]]
        out = rewrite_world_conflict(
            "{prompt}, a cat in a modern office",
            role="cat",
            world="fantasy",
            name="0001_cat",
            used_outfits=used,
        )
        assert "dark hooded robe" not in out.lower()

    def test_rewrite_world_conflict_keeps_multiple_area(self):
        from converter.layer_repair import rewrite_world_conflict

        out = rewrite_world_conflict(
            "{prompt}, a cat in a modern office",
            role="cat",
            world="fantasy",
            name="0001_cat",
            exposure_area="multiple",
        )
        assert "multiple intimate areas" in out.lower()


class TestSmallFixes:
    def test_renumber_scenes_handles_3_digit_names(self):
        from converter.editor_logic import renumber_scenes
        from converter.schema import OutputScene

        scenes = [
            OutputScene(
                name="001_old_name",
                positive="{prompt}, x",
                negative="lowres",
            )
        ]
        result = renumber_scenes(scenes)
        assert result[0].name == "0001_old_name"

    def test_save_config_is_atomic_and_valid(self, tmp_path, monkeypatch):
        import json

        import config_manager
        from config_manager import LMStudioConfig

        monkeypatch.setattr(config_manager, "CONFIG_FILE", tmp_path / "config.json")
        cfg = LMStudioConfig(
            lmstudio_url="http://x", api_key="k", model="m", profile="p"
        )
        config_manager.save_config(cfg)
        assert (tmp_path / "config.json").exists()
        assert not (tmp_path / "config.json.tmp").exists()
        assert (
            json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))[
                "model"
            ]
            == "m"
        )

    def test_start_generation_rejects_zero_count(self):
        from converter.generator_runner import GeneratorConfig, start_generation

        assert start_generation(GeneratorConfig(count=0), None) is False


class TestPromptDefaults:
    def test_defaults_come_from_defaults_files(self):
        from pathlib import Path

        from converter import profiles

        base_default = Path(profiles.DEFAULT_BASE_SYSTEM_FILE)
        gen_default = Path(profiles.DEFAULT_GENERATOR_SYSTEM_FILE)
        assert base_default.exists()
        assert gen_default.exists()
        assert profiles.DEFAULT_BASE_SYSTEM == base_default.read_text(encoding="utf-8")
        assert (
            profiles.DEFAULT_GENERATOR_SYSTEM
            == gen_default.read_text(encoding="utf-8")
        )

    def test_reset_restores_edited_prompt(self):
        from pathlib import Path

        from converter import profiles

        active = Path(profiles.GENERATOR_SYSTEM_FILE)
        original = active.read_text(encoding="utf-8")
        try:
            active.write_text("BROKEN PROMPT", encoding="utf-8")
            assert profiles.load_generator_system() == "BROKEN PROMPT"
            active.write_text(
                profiles.DEFAULT_GENERATOR_SYSTEM, encoding="utf-8"
            )
            assert (
                active.read_text(encoding="utf-8")
                == profiles.DEFAULT_GENERATOR_SYSTEM
            )
        finally:
            active.write_text(original, encoding="utf-8")


class TestLayerPatterns:
    def test_environment_recognizes_new_places(self):
        from converter.rules import check_environment_layer

        for text in (
            "on a rooftop",
            "before a mirror",
            "a clothing rack",
            "in a museum",
            "a backstage area",
            "a gravel path",
            "an open locker",
        ):
            assert check_environment_layer(text), text

    def test_light_recognizes_new_sources(self):
        from converter.rules import check_light_layer

        for text in (
            "warm bulbs",
            "cool skylight",
            "overhead spotlights",
            "candlelight",
            "twilight",
            "sunset",
        ):
            assert check_light_layer(text), text


class TestTimeOfDay:
    def test_daytime_synonyms_recognized(self):
        from converter.layer_repair import is_daytime

        for word in (
            "morning",
            "noon",
            "midday",
            "afternoon",
            "dawn",
            "dusk",
            "evening",
            "sunset",
            "twilight",
        ):
            assert is_daytime(f"a {word} scene"), word

    def test_nighttime_synonyms_recognized(self):
        from converter.layer_repair import is_nighttime

        for word in ("night", "midnight", "darkness", "moonlight", "moonlit"):
            assert is_nighttime(f"a {word} scene"), word

    def test_ensure_negative_specificity_uses_daytime_for_morning(self):
        from converter.layer_repair import ensure_negative_specificity

        negative = (
            "lowres, blurry, bad anatomy, watermark, text, signature, "
            "worst quality, deformed"
        )
        positive = (
            "{prompt}, a woman in a sunlit morning kitchen, direct eye contact "
            "with viewer, in the foreground, medium shot, photorealistic"
        )
        out = ensure_negative_specificity(negative, positive)
        assert "night" in out.lower()

    def test_indoor_outdoor_contradiction_removal(self):
        from converter.layer_repair import remove_negative_contradictions

        indoor = remove_negative_contradictions(
            "lowres, indoor", "{prompt}, an office interior"
        )
        assert "indoor" not in [t.strip() for t in indoor.split(",")]
        outdoor = remove_negative_contradictions(
            "lowres, outdoor", "{prompt}, a city street"
        )
        assert "outdoor" not in [t.strip() for t in outdoor.split(",")]


class TestFinalizeScene:
    def test_finalize_scene_repairs_negative_template(self):
        from converter.layer_repair import finalize_scene
        from converter.rules import verify_scene

        profile = {"id": "nsfw", "style": "photorealistic"}
        positive = (
            "{prompt}, nude woman with exposed breasts, direct eye contact with "
            "viewer, in a dim bedroom, soft window light, in the foreground, "
            "medium shot, photorealistic"
        )
        negative = (
            "lowres, blurry, bad anatomy, watermark, text, signature, "
            "worst quality, deformed"
        )
        pos, neg = finalize_scene(positive, negative, profile)
        assert "clothed" in neg.lower()
        violations = verify_scene({"name": "0001_x", "positive": pos, "negative": neg})
        assert "negative_template" not in {v.value for v in violations.violations}

    def test_finalize_scene_repairs_missing_layers(self):
        from converter.layer_repair import finalize_scene

        profile = {"id": "photoreal", "style": "photorealistic"}
        pos, _ = finalize_scene(
            "{prompt}, a woman standing at a desk", "lowres", profile
        )
        low = pos.lower()
        assert "direct eye contact with viewer" in low
        assert "in the foreground" in low
        assert "medium shot" in low
        assert "photorealistic" in low

    def test_finalize_scene_idempotent(self):
        from converter.layer_repair import finalize_scene

        profile = {"id": "nsfw", "style": "photorealistic"}
        positive = (
            "{prompt}, nude woman with exposed breasts, direct eye contact with "
            "viewer, in a dim bedroom, soft window light, in the foreground, "
            "medium shot, photorealistic"
        )
        negative = (
            "lowres, blurry, bad anatomy, watermark, text, signature, "
            "worst quality, deformed"
        )
        pos1, neg1 = finalize_scene(positive, negative, profile)
        pos2, neg2 = finalize_scene(pos1, neg1, profile)
        assert pos2 == pos1
        assert neg2 == neg1


class TestCleanOutput:
    def test_model_dump_excludes_internal_fields(self):
        from converter.schema import OutputScene
        from converter.writer import append_scene_to_output

        scene = OutputScene(
            name="001_test",
            positive="{prompt}, test scene description with enough words " + "word " * 60,
            negative="lowres, blurry",
            _source={"index": 0, "original_name": "test", "dropped_lora_count": 6},
        )
        scene.failed_checks = True

        dumped = scene.model_dump()
        assert "source" not in dumped
        assert "_source" not in dumped
        assert "failed_checks" not in dumped
        assert set(dumped.keys()) == {"name", "positive", "negative"}

    def test_write_output_has_only_three_keys(self, tmp_path=None):
        import json
        import tempfile
        from pathlib import Path
        from converter.schema import OutputScene
        from converter.writer import write_output

        scene = OutputScene(
            name="001_test",
            positive="{prompt}, test scene",
            negative="lowres",
            _source={"index": 0, "original_name": "t", "dropped_lora_count": 3},
        )
        scene.failed_checks = True

        with tempfile.TemporaryDirectory() as td:
            import converter.writer as w
            original_dir = w.OUTPUTS_DIR
            w.OUTPUTS_DIR = Path(td)
            try:
                path = write_output([scene], "clean_out.json")
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            finally:
                w.OUTPUTS_DIR = original_dir

        assert len(data) == 1
        assert set(data[0].keys()) == OUTPUT_FIELDS
        assert data[0]["prompt"] == scene.positive
        assert data[0]["negative_prompt"] == scene.negative

    def test_write_output_from_dicts_only_three_keys(self):
        import json
        import tempfile
        from pathlib import Path
        import converter.writer as w
        from converter.writer import write_output

        raw = [
            {"name": "001_a", "positive": "{prompt}, x", "negative": "lowres",
             "_source": {"index": 0}, "failed_checks": True},
        ]

        with tempfile.TemporaryDirectory() as td:
            original_dir = w.OUTPUTS_DIR
            w.OUTPUTS_DIR = Path(td)
            try:
                path = write_output(raw, "clean_dict.json")
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            finally:
                w.OUTPUTS_DIR = original_dir

        assert set(data[0].keys()) == OUTPUT_FIELDS
        assert "_source" not in data[0]

    def test_append_scene_to_output_only_three_keys(self):
        import json
        import tempfile
        from pathlib import Path
        from converter.schema import OutputScene
        from converter.writer import append_scene_to_output

        scene = OutputScene(
            name="001_test", positive="{prompt}, x", negative="lowres",
            _source={"index": 0, "dropped_lora_count": 4},
        )

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "inc.json"
            append_scene_to_output(scene, str(target))
            data = json.loads(target.read_text(encoding="utf-8"))

        assert set(data[0].keys()) == OUTPUT_FIELDS
        assert "prompt" in data[0]
        assert "negative_prompt" in data[0]
        assert "_source" not in data[0]


    def test_write_field_names_match_docs_result(self):
        from converter.schema import scene_to_dict
        from converter.schema import OutputScene

        scene = OutputScene(name="001_x", positive="{prompt}", negative="lowres")
        d = scene_to_dict(scene)
        assert d == {"name": "001_x", "prompt": "{prompt}", "negative_prompt": "lowres"}

    def test_round_trip_through_editor_loader(self, tmp_path=None):
        import json
        import tempfile
        from pathlib import Path
        from converter.schema import OutputScene, scene_to_dict
        from converter.writer import write_output
        from ui_editor import _load_scenes

        scene = OutputScene(name="001_round_trip", positive="{prompt}, text", negative="lowres, blurry")

        with tempfile.TemporaryDirectory() as td:
            import converter.writer as w
            original = w.OUTPUTS_DIR
            w.OUTPUTS_DIR = Path(td)
            try:
                path = write_output([scene], "rt.json")
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            finally:
                w.OUTPUTS_DIR = original

        loaded, skipped = _load_scenes(data)
        assert skipped == []
        assert len(loaded) == 1
        assert loaded[0].name == scene.name
        assert loaded[0].positive == scene.positive
        assert loaded[0].negative == scene.negative

    def test_to_raw_json_uses_output_field_names(self):
        import json
        from converter.editor_logic import to_raw_json
        from converter.schema import OutputScene

        scene = OutputScene(name="001_x", positive="{prompt}, a", negative="lowres")
        raw = to_raw_json([scene])
        data = json.loads(raw)
        assert set(data[0].keys()) == OUTPUT_FIELDS


class TestSlotDedup:
    def test_exact_duplicate_detected(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        a = SceneSlots(name="001_a", role="night-shift office worker", action="leaning over a desk", place="high-rise office at 11pm")
        b = SceneSlots(name="016_b", role="night shift office worker", action="leaning over a desk", place="high-rise office at 11pm")
        assert is_duplicate(a, b) is True

    def test_near_duplicate_detected(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        a = SceneSlots(role="night-shift office worker", action="leaning over a cluttered desk", place="glass-walled office at night")
        b = SceneSlots(role="night shift office worker", action="leaning over a cluttered desk", place="glass walled office at night")
        assert is_duplicate(a, b) is True

    def test_different_action_not_duplicate(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        a = SceneSlots(role="office worker", action="leaning over a desk", place="office at 11pm")
        b = SceneSlots(role="office worker", action="sleeping on the keyboard", place="warehouse at 3am")
        assert is_duplicate(a, b) is False

    def test_same_role_and_place_is_duplicate(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        a = SceneSlots(
            name="001_office_admin_shift_files",
            role="office administrative assistant with filing department responsibilities",
            action="fumbling to straighten a stack of files",
            place="fluorescent-lit corporate office at 3pm",
        )
        b = SceneSlots(
            name="006_office_admin_shift_files",
            role="office administrative assistant with filing department responsibilities",
            action="adjusting a loose sleeve on her uniform",
            place="fluorescent-lit corporate office at 1pm",
        )
        assert is_duplicate(a, b) is True

    def test_identical_descriptive_name_is_duplicate(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        a = SceneSlots(name="006_office_admin_shift_rearranging_files", role="office admin",
                       action="straightening files", place="office at 1pm")
        b = SceneSlots(name="009_office_admin_shift_rearranging_files", role="office admin",
                       action="sorting paperwork", place="office at 2pm")
        assert is_duplicate(a, b) is True

    def test_min_matches_three_keeps_on_theme_scenes(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        # Same role + place (a themed set of bedroom photos) with a different
        # action is NOT a duplicate when the theme is allowed to repeat slots.
        a = SceneSlots(name="001_bedroom_mirror_pose", role="photographer",
                       action="adjusting a camera", place="cozy bedroom at night")
        b = SceneSlots(name="002_bedroom_window_recline", role="photographer",
                       action="lying on the bed", place="cozy bedroom at night")
        assert is_duplicate(a, b) is True            # default guard
        assert is_duplicate(a, b, min_matches=3) is False
        # An identical scene is still a duplicate under either rule.
        c = SceneSlots(name="003_bedroom_mirror_pose", role="photographer",
                       action="adjusting a camera", place="cozy bedroom at night")
        assert is_duplicate(a, c, min_matches=3) is True

    def test_incomplete_candidate_never_duplicate(self):
        from converter.slot_dedup import SceneSlots, is_duplicate
        a = SceneSlots(role="office worker", action="", place="office")
        b = SceneSlots(role="office worker", action="leaning over a desk", place="office")
        assert is_duplicate(a, b) is False

    def test_slots_from_name_recovery(self):
        from converter.slot_dedup import slots_from_name
        s = slots_from_name("007_nightshift_office_desk_lean")
        assert s.role == "nightshift"
        assert s.place == "office"
        assert "desk" in s.action

    def test_slots_from_name_4digit_prefix(self):
        from converter.slot_dedup import slots_from_name
        s = slots_from_name("0001_nightshift_office_desk_lean")
        assert s.role == "nightshift"
        assert s.place == "office"
        assert "desk" in s.action

    def test_name_key_strips_4digit_prefix(self):
        from converter.slot_dedup import _name_key
        assert _name_key("0001_ab") == "ab"
        assert _name_key("001_ab") == "ab"
        assert _name_key("0012_cyber_alley") == "cyber_alley"

    def test_normalize_slot(self):
        from converter.slot_dedup import normalize_slot
        assert normalize_slot("  High-Rise,  Office at 11pm ") == "high rise office at 11pm"

    def test_ledger_round_trip(self):
        import json
        import os
        import tempfile
        from converter.slot_dedup import SceneSlots, SlotLedger

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                Path("outputs").mkdir(exist_ok=True)

                ledger = SlotLedger(output_name="ledger_test.json")
                ledger.add(SceneSlots(name="001_x", role="worker", action="typing", place="office"))
                ledger.save()

                assert ledger.slots_path.exists()

                loaded = SlotLedger(output_name="ledger_test.json")
                loaded.load()

                assert len(loaded) == 1
                assert loaded.slots[0].role == "worker"

                payload = json.loads(ledger.slots_path.read_text(encoding="utf-8"))
                assert payload["count"] == 1
                assert set(payload["slots"][0].keys()) == {"name", "role", "world", "action", "place", "outfit", "exposure_area", "exposure_method", "exposure_areas"}
            finally:
                os.chdir(original_cwd)

    def test_ledger_fallback_from_names(self):
        import os
        import tempfile
        from converter.slot_dedup import SlotLedger

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                Path("outputs").mkdir(exist_ok=True)
                ledger = SlotLedger(output_name="fallback.json")
                ledger.load(fallback_names=["007_nightshift_office_desk_lean"])
                assert len(ledger) == 1
                assert ledger.slots[0].role == "nightshift"
            finally:
                os.chdir(original_cwd)


class TestSceneNumbering:
    """`_resolve_name` keeps numbering sequential and unique per run."""

    def _scene(self, name: str) -> "InputScene":
        from converter.schema import InputScene
        return InputScene(name=name, prompt="x", negative_prompt="")

    def test_model_invented_prefix_is_replaced_by_the_index(self):
        from converter.pipeline import _resolve_name
        # The model invented 012_ for six of ten scenes in one real run.
        name = _resolve_name(self._scene("civitai_prompt_pos_1"), "012_bedroom_nightview", index=0)
        assert name == "0001_bedroom_nightview"

    def test_repeated_invented_number_yields_distinct_names(self):
        from converter.pipeline import _resolve_name
        names = [
            _resolve_name(self._scene(f"civitai_prompt_pos_{i}"), f"012_theme_location_{i}", index=i)
            for i in range(3)
        ]
        assert names == ["0001_theme_location_0", "0002_theme_location_1", "0003_theme_location_2"]

    def test_canonical_input_name_is_repeated_exactly(self):
        from converter.pipeline import _resolve_name
        scene = self._scene("042_bedroom_morning_undressing")
        # HARD RULE 5: an already canonical input name is not renumbered —
        # this is what the editor reprocess path relies on.
        assert _resolve_name(scene, "042_bedroom_morning_undressing", index=4) == "042_bedroom_morning_undressing"

    def test_plain_input_name_is_derived(self):
        from converter.pipeline import _resolve_name
        name = _resolve_name(self._scene("civitai_prompt_pos_5"), "", index=4)
        assert name == "0005_civitai_pos_5"

    def test_missing_names_fall_back_to_scene(self):
        from converter.pipeline import _resolve_name
        assert _resolve_name(self._scene(""), "", index=2) == "0003_scene"

    def test_ledger_find_duplicate(self):
        from converter.slot_dedup import SceneSlots, SlotLedger
        ledger = SlotLedger(output_name="x.json")
        ledger.add(SceneSlots(name="001_a", role="nurse", action="checking a monitor", place="hospital ward at night"))
        assert ledger.find_duplicate(
            SceneSlots(role="nurse", action="checking a monitor", place="hospital ward at night")
        ) == "001_a"
        assert ledger.find_duplicate(
            SceneSlots(role="pilot", action="checking instruments", place="cockpit at dawn")
        ) is None


class TestMarkedResponseParserSlots:
    def test_slot_markers_parsed(self):
        from converter.response_parser import parse_marked_response
        raw = (
            "NAME: 007_nightshift_office_desk_lean\n"
            "ROLE: night-shift office worker\n"
            "ACTION: leaning over a cluttered desk\n"
            "PLACE: glass-walled high-rise office at 11pm\n"
            "POSITIVE: {prompt}, loose ponytail, white shirt, leaning over a desk\n"
            "NEGATIVE: lowres, bad anatomy"
        )
        r = parse_marked_response(raw)
        assert r.role == "night-shift office worker"
        assert r.action == "leaning over a cluttered desk"
        assert r.place == "glass-walled high-rise office at 11pm"
        assert r.has_markers is True

    def test_missing_slots_are_empty(self):
        from converter.response_parser import parse_marked_response
        r = parse_marked_response("POSITIVE: {prompt}, x\n\nNEGATIVE: lowres")
        assert r.role == ""
        assert r.action == ""
        assert r.place == ""

    def test_slot_markers_with_prose(self):
        from converter.response_parser import parse_marked_response
        raw = (
            "Here you go:\n\n"
            "role: hotel maid     <- the role\n"
            "action: folding towels on a bed\n"
            "place: hotel room at noon\n"
            "positive: {prompt}, neat uniform, folding towels\n"
            "negative: lowres, blurry"
        )
        r = parse_marked_response(raw)
        assert r.role == "hotel maid"
        assert r.action == "folding towels on a bed"
        assert r.place == "hotel room at noon"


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
        assert "Random exposure is allowed" in prompt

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


class TestRulesConfig:
    def test_banned_words_loaded_from_config(self):
        import json
        from converter import rules

        # The module list must mirror config/rules.json exactly.
        doc = json.loads(rules.RULES_FILE.read_text(encoding="utf-8"))
        assert set(rules.BANNED_WORDS) == set(doc["banned_words"])
        # Person-identity AND appearance words live in the subject-zone sets now.
        assert "blonde" not in rules.BANNED_WORDS
        assert "woman" not in rules.BANNED_WORDS
        assert "teen" in rules.BANNED_WORDS
        assert "blonde" in rules.SUBJECT_APPEARANCE_WORDS

    def test_limits_from_config(self):
        import json
        from pathlib import Path
        from converter import rules

        doc = json.loads(Path("config/rules.json").read_text(encoding="utf-8"))
        assert rules.LIMITS["positive_min_chars"] == doc["limits"]["positive_min_chars"]
        assert rules.LIMITS["positive_max_chars"] == doc["limits"]["positive_max_chars"]
        assert rules.LIMITS["negative_min_tags"] == doc["limits"]["negative_min_tags"]

    def test_legacy_word_keys_still_map(self):
        from converter import rules

        limits = rules._normalize_limits({"positive_min_words": 55, "positive_max_words": 95})
        assert limits["positive_min_chars"] == 55
        assert limits["positive_max_chars"] == 95

    def test_max_reask_from_config(self):
        from converter import rules
        assert isinstance(rules.MAX_REASK_ATTEMPTS, int)
        assert rules.MAX_REASK_ATTEMPTS >= 0

    def test_name_pattern_from_config(self):
        from converter import rules
        assert rules.NAME_PATTERN.pattern.startswith("^\\d{3,4}_")

    def test_defaults_available_as_fallback(self):
        from converter import rules
        # Safety words only: minors-typing (young/teen) + ethnicity.
        assert len(rules.DEFAULT_BANNED_WORDS) >= 7
        assert "teen" in rules.DEFAULT_BANNED_WORDS
        assert "young" in rules.DEFAULT_BANNED_WORDS
        # Identity AND appearance words moved into the subject-zone sets.
        assert len(rules.SUBJECT_IDENTITY_WORDS) >= 20
        assert "woman" in rules.SUBJECT_IDENTITY_WORDS
        assert "man" in rules.SUBJECT_IDENTITY_WORDS
        assert len(rules.SUBJECT_APPEARANCE_WORDS) >= 20
        assert "blonde" in rules.SUBJECT_APPEARANCE_WORDS
        assert "slim" in rules.SUBJECT_APPEARANCE_WORDS
        assert rules.DEFAULT_LIMITS["positive_max_chars"] == 300
        assert "Professional SDXL" in __import__("converter.profiles", fromlist=["x"]).DEFAULT_BASE_SYSTEM

    def test_build_system_prompt_includes_ban_lists(self):
        from converter.profiles import build_system_prompt
        prompt = build_system_prompt("photoreal")
        assert "BANNED WORDS" in prompt
        assert "BANNED ABSTRACTIONS" in prompt
        assert "BASE NEGATIVE" in prompt
        assert "{{" not in prompt  # no unresolved placeholders
        assert "STYLE OVERLAY" in prompt

    def test_build_system_prompt_with_violations(self):
        from converter.profiles import build_system_prompt
        prompt = build_system_prompt("photoreal", user_comment="noir style", violations="X: bad")
        assert "USER COMMENT" in prompt
        assert "noir style" in prompt
        assert "VIOLATIONS TO FIX" in prompt
        assert "X: bad" in prompt
    def setup_method(self):
        self.client = LMStudioClient(base_url="http://localhost:1234", api_key="")

    def test_standard_params_stay_top_level(self):
        kwargs = self.client._chat_kwargs(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            sampling={"temperature": 0.5, "top_p": 0.8, "max_tokens": 256},
        )
        assert kwargs["temperature"] == 0.5
        assert kwargs["top_p"] == 0.8
        assert kwargs["max_tokens"] == 256
        assert "top_k" not in kwargs

    def test_lmstudio_params_go_to_extra_body(self):
        kwargs = self.client._chat_kwargs(
            model="m",
            messages=[],
            sampling={"top_k": 40, "repeat_penalty": 1.2, "min_p": 0.05},
            reasoning="low",
        )
        assert kwargs["extra_body"]["top_k"] == 40
        assert kwargs["extra_body"]["repeat_penalty"] == 1.2
        assert kwargs["extra_body"]["min_p"] == 0.05
        assert kwargs["extra_body"]["reasoning"] == "low"
        assert "top_k" not in kwargs

    def test_reasoning_off_not_sent(self):
        kwargs = self.client._chat_kwargs(model="m", messages=[], sampling={}, reasoning="off")
        assert "extra_body" not in kwargs

    def _fake_native(self, offload: bool):
        self.client._get_all_native_models = lambda: [
            {
                "key": "m",
                "id": "m",
                "loaded_instances": [
                    {"id": "m", "config": {"offload_kv_cache_to_gpu": offload, "context_length": 8192}}
                ],
            }
        ]

    def test_get_loaded_models_reports_offload(self):
        self._fake_native(True)
        loaded = self.client.get_loaded_models()
        assert loaded and loaded[0]["offload_kv_cache_to_gpu"] is True
        assert loaded[0]["context_length"] == 8192

    def test_get_model_backend_gpu_when_offloaded(self):
        self._fake_native(True)
        assert self.client.get_model_backend("m") == "GPU"

    def test_get_model_backend_cpu_when_not_offloaded(self):
        self._fake_native(False)
        assert self.client.get_model_backend("m") == "CPU"

    def test_get_model_backend_cpu_when_not_loaded(self):
        self.client._get_all_native_models = lambda: []
        assert self.client.get_model_backend("missing") == "CPU"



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
        from converter.pipeline import _check_stop, GenerationStopped

        _check_stop(lambda: False, 0, 1)  # must not raise

    def test_check_stop_message_mentions_scene(self):
        from converter.pipeline import _check_stop, GenerationStopped

        with pytest.raises(GenerationStopped, match="scene 2/5"):
            _check_stop(lambda: True, 1, 5)


class TestBannedWords:
    def test_banned_age_word_found(self):
        ok, found = check_banned_words("a young woman standing")
        assert not ok
        assert "young" in found

    def test_banned_word_digit_glued_normalized(self):
        ok, found = check_banned_words("((1teen)) posing")
        assert not ok
        assert "1teen" in found or "teen" in found

    def test_person_identity_words_are_not_globally_banned(self):
        # Secondary characters are legitimate content; identity words are
        # stripped from the subject slot only (see TestSubjectSlotCleanup).
        ok, found = check_banned_words("a man and a woman in the park")
        assert ok, found

    def test_appearance_words_are_not_globally_banned(self):
        ok, found = check_banned_words("a blonde with a rifle, an old house")
        assert ok, found

    def test_clean_text_passes(self):
        ok, found = check_banned_words("a beautiful scene with soft light")
        assert ok, found


class TestPlaceholderStart:
    def test_missing_placeholder_fails(self):
        ok, msg = check_placeholder_start("a beautiful scene")
        assert not ok
        assert "{prompt}" in msg
    
    def test_valid_placeholder_starts(self):
        ok, msg = check_placeholder_start("{prompt}, a beautiful scene")
        assert ok


class TestNamePattern:
    def test_valid_name(self):
        assert check_name_pattern("001_cyberpunk_alley_wind_lift")
    
    def test_invalid_name_no_prefix(self):
        assert not check_name_pattern("cyberpunk_alley_wind_lift")
    
    def test_invalid_name_spaces(self):
        assert not check_name_pattern("001 cyberpunk alley")


class TestPreprocessing:
    def test_remove_lora_tags(self):
        text = "scene with <lora:model:0.5> content"
        cleaned, count = remove_lora_tags(text)
        assert count == 1
        assert "<lora" not in cleaned
    
    def test_ensure_placeholder_start(self):
        text = "beautiful scene"
        result = ensure_placeholder_start(text)
        assert result.startswith("{prompt}, ")


class TestPromptLength:
    def test_valid_length(self):
        from converter.rules import LIMITS

        length = int(LIMITS["positive_min_chars"]) + 20
        text = "x" * length
        ok, count = check_prompt_length(text)
        assert ok
        assert count == length

    def test_placeholder_not_counted(self):
        from converter.rules import LIMITS

        length = int(LIMITS["positive_min_chars"]) + 20
        text = "{prompt}, " + "x" * length
        ok, count = check_prompt_length(text)
        assert ok
        assert count == length

    def test_too_short(self):
        text = "x" * 100
        ok, count = check_prompt_length(text)
        assert not ok
        assert count == 100

    def test_too_long(self):
        from converter.rules import LIMITS

        text = "x" * (int(LIMITS["positive_max_chars"]) + 10)
        ok, count = check_prompt_length(text)
        assert not ok


class TestNegativeLength:
    def test_valid_tags(self):
        tags = "tag1, tag2, tag3, tag4, tag5, tag6, tag7, tag8, tag9, tag10"
        ok, count = check_negative_length(tags)
        assert ok

    def test_twenty_tags_still_valid(self):
        tags = ", ".join(f"tag{i}" for i in range(1, 21))
        ok, count = check_negative_length(tags)
        assert ok
        assert count == 20


class TestOutputScene:
    def test_output_scene_creation(self):
        scene = OutputScene(
            name="001_test_scene",
            positive="{prompt}, test positive",
            negative="lowres, blurry"
        )
        assert scene.name == "001_test_scene"
        assert "{prompt}, " in scene.positive
    
    def test_with_source_meta(self):
        scene = OutputScene(
            name="001_test_scene",
            positive="{prompt}, test positive",
            negative="lowres",
            _source={"index": 0, "original_name": "original", "dropped_lora_count": 2}
        )
        assert scene._source["dropped_lora_count"] == 2


class TestMarkedResponseParser:
    def test_all_three_markers(self):
        from converter.response_parser import parse_marked_response
        raw = (
            "NAME: 001_office_overtime_worker\n\n"
            "POSITIVE: {prompt}, tired smile at desk, glass-walled office at 11pm\n\n"
            "NEGATIVE: lowres, bad anatomy, blurry"
        )
        r = parse_marked_response(raw)
        assert r.has_markers is True
        assert r.name == "001_office_overtime_worker"
        assert r.positive.startswith("{prompt}, ")
        assert "tired smile at desk" in r.positive
        assert "lowres" in r.negative

    def test_lowercase_and_extra_prose(self):
        from converter.response_parser import parse_marked_response
        raw = (
            "Sure, here is the corrected prompt:\n\n"
            "name: 002_test_scene\n\n"
            "positive: {prompt}, a cat on a windowsill, soft morning light\n\n"
            "negative: lowres, blurry, deformed\n\n"
            "Let me know if you need changes."
        )
        r = parse_marked_response(raw)
        assert r.name == "002_test_scene"
        assert "a cat on a windowsill" in r.positive
        assert r.negative == "lowres, blurry, deformed"

    def test_multiline_positive_joined(self):
        from converter.response_parser import parse_marked_response
        raw = "POSITIVE: {prompt}, a long description\nthat continues on the next line\nand a third line\n\nNEGATIVE: lowres"
        r = parse_marked_response(raw)
        assert "\n" not in r.positive
        assert "continues on the next line" in r.positive
        assert "a third line" in r.positive

    def test_missing_negative_uses_base(self):
        from converter.response_parser import parse_marked_response
        from converter.rules import BASE_NEGATIVE
        r = parse_marked_response("NAME: 001_x\n\nPOSITIVE: {prompt}, something")
        assert r.negative == ", ".join(BASE_NEGATIVE)

    def test_missing_name_is_empty(self):
        from converter.response_parser import parse_marked_response
        r = parse_marked_response("POSITIVE: {prompt}, something\n\nNEGATIVE: lowres")
        assert r.name == ""
        assert r.has_markers is True

    def test_no_markers_treats_all_as_positive(self):
        from converter.response_parser import parse_marked_response
        r = parse_marked_response("A plain reply with no labels at all, just text")
        assert r.has_markers is False
        assert r.positive.startswith("{prompt}, ")
        assert "plain reply" in r.positive
        assert r.name == ""

    def test_placeholder_added_when_absent(self):
        from converter.response_parser import parse_marked_response
        r = parse_marked_response("POSITIVE: a description without placeholder\n\nNEGATIVE: lowres")
        assert r.positive.startswith("{prompt}, a description")

    def test_markdown_fences_stripped(self):
        from converter.response_parser import parse_marked_response
        raw = "```\nPOSITIVE: {prompt}, fenced content\n\nNEGATIVE: lowres\n```"
        r = parse_marked_response(raw)
        assert "fenced content" in r.positive
        assert "```" not in r.positive

    def test_empty_input(self):
        from converter.response_parser import parse_marked_response
        r = parse_marked_response("")
        assert r.positive == ""
        assert r.has_markers is False

    def test_marker_tolerant_of_colon_and_spacing(self):
        from converter.response_parser import parse_marked_response
        raw = "NAME   :    001_x\n\npositive:\n{prompt}, spacing test\n\nnegative :   lowres"
        r = parse_marked_response(raw)
        assert r.name == "001_x"
        assert "spacing test" in r.positive
        assert r.negative == "lowres"

class TestLengthLimitsIntegration:
    """Editor and pipeline must agree — these checks used to drift apart."""

    def _scene(self, positive: str) -> OutputScene:
        tags = ", ".join(f"tag{i}" for i in range(1, 13))
        return OutputScene(name="001_test_scene", positive=positive, negative=tags)

    def test_editor_and_pipeline_agree_on_length(self):
        from converter.editor_logic import check_file

        for chars in (50, 135, 400):
            positive = "{prompt}, " + "x" * chars
            scene = self._scene(positive)

            editor_violations = check_file([scene])[0].violations
            pipeline_violations = __import__(
                "converter.verification", fromlist=["verify_scene"]
            ).verify_scene({
                "name": scene.name,
                "positive": scene.positive,
                "negative": scene.negative,
            }).violations

            assert editor_violations == pipeline_violations

    def test_prompt_files_state_the_length_rule(self):
        from converter.profiles import BASE_SYSTEM, GENERATOR_SYSTEM

        base = Path("config/prompts/base_system.txt").read_text(encoding="utf-8")
        generator = Path("config/prompts/generator.txt").read_text(encoding="utf-8")

        # Raw text (files and module constants) carries placeholders; the numbers
        # are substituted per call from rules.json — the single source of truth.
        for raw in (base, generator, BASE_SYSTEM, GENERATOR_SYSTEM):
            assert "{{POSITIVE_MIN_CHARS}}-{{POSITIVE_MAX_CHARS}}" in raw
            assert "{{NEGATIVE_MIN_TAGS}}-{{NEGATIVE_MAX_TAGS}}" in raw
            assert "180-300" not in raw and "10-20" not in raw

    def test_limits_from_rules_json_reach_the_prompt_text(self):
        from converter import rules
        from converter.profiles import build_system_prompt, build_generator_prompt

        rules.LIMITS["positive_min_chars"] = 240
        rules.LIMITS["positive_max_chars"] = 400
        try:
            converter_prompt = build_system_prompt("photoreal")
            generator_prompt = build_generator_prompt("nsfw")
            for prompt in (converter_prompt, generator_prompt):
                assert "240-400" in prompt
                assert "180-300" not in prompt
                assert "{{" not in prompt
        finally:
            rules.LIMITS["positive_min_chars"] = 180
            rules.LIMITS["positive_max_chars"] = 300

    def test_removed_layers_are_gone(self):
        from converter.profiles import BASE_SYSTEM, GENERATOR_SYSTEM

        for prompt in (BASE_SYSTEM, GENERATOR_SYSTEM):
            assert "[hair and makeup]" not in prompt
            assert "[hair state and makeup]" not in prompt
            assert "[composition and shot type]" not in prompt
            assert "[camera and lens]" not in prompt
            assert "[colour palette and mood]" not in prompt
            assert "[shot type and lens]" in prompt

    def test_hair_is_excluded_from_positive(self):
        base = Path("config/prompts/base_system.txt").read_text(encoding="utf-8")
        generator = Path("config/prompts/generator.txt").read_text(encoding="utf-8")
        for prompt in (base, generator):
            assert "hair and makeup are not parts of the prompt" in prompt.lower()

    def test_profiles_have_no_length_overlay(self):
        import json
        from converter.profiles import PROFILES

        doc = json.loads(Path("profiles.json").read_text(encoding="utf-8"))
        for profile in doc:
            assert "Length:" not in profile["system_overlay"]

    def test_legacy_config_keys_migrate(self):
        from converter import rules
        limits = rules._normalize_limits({
            "positive_min_words": 60,
            "positive_max_words": 100,
            "negative_min_tags": 8,
            "negative_max_tags": 12,
        })
        assert limits["positive_min_chars"] == 60
        assert limits["positive_max_chars"] == 100
        assert limits["negative_min_tags"] == 8
        assert limits["negative_max_tags"] == 12


class TestBannedPhraseMatching:
    def test_multi_word_phrase_is_detected(self, monkeypatch):
        # Appearance phrases left the global ban list (subject-zone rule), so
        # the phrase mechanism is exercised on a custom banned phrase.
        from converter import rules as rules_module

        monkeypatch.setattr(
            rules_module, "BANNED_WORDS", set(rules_module.BANNED_WORDS) | {"black hair"}
        )
        monkeypatch.setattr(rules_module, "_BANNED_FORMS_CACHE", None)

        ok, found = check_banned_words("{prompt}, light black hair softly lit")
        assert not ok
        assert "black hair" in found

    def test_inflected_and_possessive_forms_are_detected(self, monkeypatch):
        # Regression from a real run: possessive forms passed the ban check
        # because e.g. "girl's" matched neither the word nor its digit-stripped
        # form. The mechanism is exercised on a custom banned word with its own
        # inflections (person/appearance words live in the subject-zone sets).
        from converter import rules as rules_module

        monkeypatch.setattr(
            rules_module,
            "BANNED_INFLECTIONS",
            {**rules_module.BANNED_INFLECTIONS, "teen": ("teens", "teen's")},
        )
        monkeypatch.setattr(rules_module, "_BANNED_FORMS_CACHE", None)

        ok, found = check_banned_words("{prompt}, cat perched on a teen's shoulder")
        assert not ok
        assert any("teen" in f for f in found)

        ok, found = check_banned_words("{prompt}, two teens standing")
        assert not ok
        assert any(f.startswith("teen") for f in found)

    def test_legitimate_tags_are_not_banned_by_inflection(self):
        # "short" is banned, "shorts" is a garment tag and must survive.
        ok, found = check_banned_words("{prompt}, black shorts and white tights")
        assert ok, found

    def test_sanitizer_removes_inflected_banned_words(self):
        cleaned, removed = sanitize_positive("{prompt}, cat perched on a girl's shoulder, red dress")
        assert "girl" not in cleaned
        assert "red dress" in cleaned
        assert removed >= 1

    def test_single_words_still_detected(self):
        ok, found = check_banned_words("{prompt}, asian teen posing")
        assert not ok
        assert "teen" in found
        assert "asian" in found

    def test_clean_text_passes(self):
        ok, found = check_banned_words("{prompt}, red wool coat, rain on pavement")
        assert ok


class TestProgressResume:
    def test_roundtrip_and_resume_index(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.writer import calculate_input_hash

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        scenes = [
            InputScene(name="001_a", prompt="a"),
            InputScene(name="002_b", prompt="b"),
            InputScene(name="003_c", prompt="c"),
        ]

        assert writer.resume_index_from_progress(scenes) == 0

        input_hash = calculate_input_hash(scenes)
        writer.save_progress(input_hash, [0, 1], False, "run.json")
        assert writer.resume_index_from_progress(scenes) == 2

        writer.save_progress(input_hash, [0, 1, 2], True, "run.json")
        assert writer.resume_index_from_progress(scenes) == 0

    def test_write_output_append_keeps_existing(self, tmp_path, monkeypatch):
        import converter.writer as writer

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        first = [OutputScene(name="001_a", positive="{prompt}, x", negative="lowres")]
        second = [OutputScene(name="002_b", positive="{prompt}, y", negative="blurry")]

        writer.write_output(first, "run.json")
        writer.write_output(second, "run.json", collision_suffix=False, append=True)

        data = json.loads(Path("outputs/run.json").read_text(encoding="utf-8"))
        assert [s["name"] for s in data] == ["001_a", "002_b"]

    def test_append_scene_after_external_delete(self, tmp_path, monkeypatch):
        import converter.writer as writer

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        scene = OutputScene(name="001_a", positive="{prompt}, x", negative="lowres")
        writer.append_scene_to_output(scene, "outputs/run.json")
        Path("outputs/run.json").unlink()
        writer.append_scene_to_output(scene, "outputs/run.json")

        data = json.loads(Path("outputs/run.json").read_text(encoding="utf-8"))
        assert len(data) == 1


class TestAppendNumbering:
    """Appending to an existing output file must continue numbering, not restart."""

    def _client(self):
        class _Client:
            async def chat_completion(self, *a, **k):
                return "NAME: 000_x\nPOSITIVE: {prompt}, a person\nNEGATIVE: lowres"

            def get_current_model(self):
                return "m"
        return _Client()

    def test_append_continues_numbering_from_existing_count(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.pipeline import process_scenes

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        # Existing file already holds three scenes.
        for i in range(1, 4):
            writer.append_scene_to_output(
                OutputScene(name=f"{i:03d}_a", positive="{prompt}, x", negative="lowres"),
                "outputs/run.json",
            )

        existing = json.loads(Path("outputs/run.json").read_text(encoding="utf-8"))

        scenes = [
            InputScene(name="civitai_prompt_pos_1", prompt="p", negative_prompt=""),
            InputScene(name="civitai_prompt_pos_2", prompt="p", negative_prompt=""),
        ]
        results = asyncio.run(
            process_scenes(
                scenes=scenes,
                output_name="run.json",
                comment="",
                profile="photoreal",
                client=self._client(),
                preset={},
                model="m",
                output_offset=len(existing),
            )
        )

        # Numbering must continue from the existing count (3) -> 004, 005;
        # the theme now comes from the final content, not the raw "000_x".
        assert [r.name[:4] for r in results] == ["0004", "0005"]
        assert all(check_name_pattern(r.name) for r in results)

    def test_fresh_run_restarts_numbering(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.pipeline import process_scenes

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        scenes = [
            InputScene(name="civitai_prompt_pos_1", prompt="p", negative_prompt=""),
            InputScene(name="civitai_prompt_pos_2", prompt="p", negative_prompt=""),
        ]
        results = asyncio.run(
            process_scenes(
                scenes=scenes,
                output_name="run.json",
                comment="",
                profile="photoreal",
                client=self._client(),
                preset={},
                model="m",
            )
        )

        # Numbering restarts at 001; the theme is content-derived.
        assert [r.name[:4] for r in results] == ["0001", "0002"]
        assert all(check_name_pattern(r.name) for r in results)


class TestNegativeSanitizeIntegration:
    """Negatives must come out ban-clean and long enough — the model dumps the
    ban lists into the negative instead of the positive."""

    def test_banned_phrase_in_negative_removed(self, monkeypatch):
        # Hair-phrase tags are legitimate scene-opposites now (subject-zone
        # rule) — the phrase-removal mechanism is checked on a custom phrase.
        from converter import rules as rules_module
        from converter.preprocessing import sanitize_negative

        monkeypatch.setattr(
            rules_module, "BANNED_WORDS", set(rules_module.BANNED_WORDS) | {"black hair"}
        )
        monkeypatch.setattr(rules_module, "_BANNED_FORMS_CACHE", None)

        out, dropped = sanitize_negative("black hair, teen, lowres, blurry")
        assert "black hair" not in out
        assert "teen" not in out
        assert "lowres" in out
        assert dropped == 2

    def test_appearance_phrase_in_negative_survives(self):
        from converter.preprocessing import sanitize_negative

        out, dropped = sanitize_negative("black hair, brown hair, red hair, lowres, blurry")
        assert "black hair" in out
        assert "brown hair" in out
        assert "red hair" in out
        assert "lowres" in out
        assert dropped == 0

    def test_abstractions_and_filler_removed(self):
        from converter.preprocessing import sanitize_negative
        out, dropped = sanitize_negative(
            "atmospheric, cinematic mood, mysterious, neon lighting, masterpiece, best quality, "
            "HDR, elegant, masterpiece quality, lowres, bad anatomy"
        )
        for bad in ("atmospheric", "cinematic mood", "mysterious", "neon lighting",
                    "masterpiece", "best quality", "hdr", "elegant"):
            assert bad not in out
        assert "lowres" in out

    def test_short_negative_is_topped_up_from_base(self):
        from converter.preprocessing import sanitize_negative
        from converter.rules import LIMITS, BASE_NEGATIVE

        out, dropped = sanitize_negative("lowres, blurry")
        tags = out.split(", ")
        assert len(tags) == LIMITS["negative_min_tags"]
        assert all(tag in BASE_NEGATIVE for tag in tags)

    def test_duplicate_tags_collapsed(self):
        from converter.preprocessing import sanitize_negative
        out, dropped = sanitize_negative("lowres, lowres, blurry, blurry")
        assert out.count("lowres") == 1
        assert out.count("blurry") == 1

    def test_scene_specific_tags_are_kept(self):
        from converter.preprocessing import sanitize_negative
        out, dropped = sanitize_negative(
            "lowres, bad anatomy, blurry, daytime sunlight, outdoor, nature"
        )
        assert "daytime sunlight" in out
        assert "outdoor" in out
        assert "nature" in out

    def test_previous_broken_output_is_now_valid(self):
        from converter.preprocessing import sanitize_negative
        from converter.rules import check_negative_length

        for negative in [
            "black hair, brown hair, atmospheric, cinematic mood, ethereal, mysterious, neon lighting",
            "slender, beautiful, best quality, ultra detailed, cartoonish, dramatic lighting, neon lighting",
            "red hair, black hair, mysterious, atmospheric, neon lighting, daytime sunlight, outdoor, nature",
        ]:
            out, _ = sanitize_negative(negative)
            ok, count = check_negative_length(out)
            assert ok, f"{out!r} still invalid ({count} tags)"


class TestReaskContext:
    """A re-ask must hand the model what it got wrong AND what it wrote."""

    VIOLATIONS = (
        "Rule violations detected:\n"
        "  - missing_shot_layer: No shot type / lens layer (e.g. 'medium shot with 35mm lens')\n"
        "  - negative_template: Negative repeats the base list only"
    )

    def test_generator_user_message_carries_rejected_output(self):
        from converter.generator_runner import _build_user_message

        first = _build_user_message(None, 7, 1)
        assert "REJECTED OUTPUT" not in first

        retry = _build_user_message(
            None, 7, 2,
            previous_positive="{prompt}, white shirt, leaning forward",
            previous_negative="lowres, bad anatomy",
            violation_reason=self.VIOLATIONS,
        )
        assert "VIOLATIONS TO FIX" in retry
        assert "missing_shot_layer" in retry
        assert "YOUR REJECTED OUTPUT" in retry
        assert "POSITIVE: {prompt}, white shirt, leaning forward" in retry
        assert "NEGATIVE: lowres, bad anatomy" in retry
        assert "attempt 2" in retry

    def test_generator_user_message_without_previous_output_stays_clean(self):
        from converter.generator_runner import _build_user_message

        retry = _build_user_message("office", 3, 2)
        assert "YOUR REJECTED OUTPUT" not in retry
        assert "THEME (must match this scene): office" in retry

    def test_generator_user_message_carries_comment(self):
        from converter.generator_runner import _build_user_message

        message = _build_user_message("office", 1, 1, comment="partial exposure of chest")
        assert "USER COMMENT (obey exactly): partial exposure of chest" in message

    def test_generator_user_message_omits_comment_when_empty(self):
        from converter.generator_runner import _build_user_message

        message = _build_user_message("office", 1, 1, comment=" - ")
        assert "USER COMMENT" not in message

    def test_generator_user_message_restates_exposure_rule(self):
        from converter.generator_runner import _build_user_message

        message = _build_user_message("bathroom", 1, 1, exposure_required=True)
        assert "MUST show a clothing-state change that exposes intimate areas" in message
        assert "rolled sleeve or an undone button alone" in message

        plain = _build_user_message("bathroom", 1, 1)
        assert "exposes intimate areas" not in plain

    def test_generator_user_message_theme_overrides_avoid_lists(self):
        from converter.generator_runner import _build_user_message

        message = _build_user_message("home photos", 1, 1, theme_override=True)
        assert "follow the THEME — it is the primary requirement" in message

        without = _build_user_message("home photos", 1, 1)
        assert "follow the THEME" not in without

    def test_reask_user_message_includes_input_and_fixes(self):
        from converter.pipeline import build_reask_user_message

        message = build_reask_user_message(
            "{'name': '001_x', 'prompt': '...', 'negative_prompt': '...'}",
            violations_message=self.VIOLATIONS,
            previous_positive="{prompt}, white shirt",
            previous_negative="lowres",
        )
        assert "Fix exactly these violations" in message
        assert "missing_shot_layer" in message
        assert "ORIGINAL INPUT SCENE" in message
        assert "{'name': '001_x'" in message
        assert "POSITIVE: {prompt}, white shirt" in message
        assert "NEGATIVE: lowres" in message
        assert message.index("REJECTED OUTPUT") < message.index("ORIGINAL INPUT SCENE")

    def test_reask_user_message_without_history(self):
        from converter.pipeline import build_reask_user_message

        message = build_reask_user_message("{'name': '001_x'}")
        assert "REJECTED OUTPUT" not in message
        assert "ORIGINAL INPUT SCENE" in message
        assert "Reply again" in message

    def test_refine_scene_sends_rejected_output_to_model(self):
        import asyncio
        from converter import pipeline
        from converter.schema import InputScene

        captured = {}

        class _Client:
            def get_current_model(self):
                return "m"

            async def chat_completion(self, **kwargs):
                captured.update(kwargs)
                return "NAME: 001_x\nPOSITIVE: {prompt}, ok\nNEGATIVE: lowres, outdoor"

        scene = InputScene(name="001_x", prompt="input", negative_prompt="lowres")

        asyncio.run(pipeline.refine_scene(
            scene,
            _Client(),
            "SYSTEM",
            self.VIOLATIONS,
            "",
            name_pin="001_x",
            previous_positive="{prompt}, white shirt, leaning forward",
            previous_negative="lowres, bad anatomy",
        ))

        user_message = captured["user_message"]
        assert "missing_shot_layer" in user_message
        assert "POSITIVE: {prompt}, white shirt, leaning forward" in user_message
        assert "NEGATIVE: lowres, bad anatomy" in user_message


class TestLayerCheckModes:
    """missing_spatial/shot/style_layer must be advisory, never a 3x re-ask loop."""

    NEGATIVE = "lowres, bad anatomy, bad hands, missing fingers, extra fingers, blurry, daytime, outdoor, skyline, crowd"

    FULL = (
        "{prompt}, white shirt with rolled-up sleeves, leaning forward, direct eye contact with viewer, "
        "in the foreground, dim office at night, medium shot with 35mm lens, "
        "blue light from a laptop on the left, editorial photography"
    )

    @staticmethod
    def _run_client_response() -> str:
        """A model answer that satisfies every rule except the style layer."""
        return (
            "NAME: 001_x\nROLE: nurse\nACTION: checking a chart\nPLACE: ward at noon\n"
            "POSITIVE: {prompt}, nurse in a white scrub top with a rolled-up sleeve and visible cleavage, checking a clipboard, "
            "direct eye contact with viewer, in the foreground, bright ward with three beds, "
            "medium shot with 50mm lens, daylight from tall windows on the left\n"
            f"NEGATIVE: {TestLayerCheckModes.NEGATIVE}"
        )

    def test_soft_mode_reports_without_blocking(self):
        from converter import rules
        from converter.rules import build_violations_message, verify_scene
        from converter.schema import ViolationType

        original_mode = rules.LAYER_CHECK_MODE
        rules.LAYER_CHECK_MODE = "soft"
        try:
            without_style = self.FULL.replace(", editorial photography", "")
            violations = verify_scene({"name": "001_x", "positive": without_style, "negative": self.NEGATIVE})
            assert not violations.has_violations
            assert violations.has_soft_violations
            assert violations.has_any_violations
            assert ViolationType.MISSING_STYLE_LAYER in violations.soft_violations
            assert build_violations_message(violations) == ""
        finally:
            rules.LAYER_CHECK_MODE = original_mode

    def test_soft_mode_generates_once(self):
        """A style-less scene must be accepted on the first attempt."""
        import os
        import tempfile

        from converter import rules
        from converter.generator_runner import GeneratorConfig, _generate_one_scene
        from converter.slot_dedup import SlotLedger

        class _Client:
            def __init__(self):
                self.calls = 0

            def get_current_model(self):
                return "fake"

            async def chat_completion(self, **kwargs):
                self.calls += 1
                return TestLayerCheckModes._run_client_response()

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                client = _Client()
                config = GeneratorConfig(profile="nsfw", count=1, output_name="soft_mode_test.json", comment="")
                ledger = SlotLedger(output_name="soft_mode_test.json")
                result, slots, attempts = _generate_one_scene(client, config, ledger, None, 1)
            finally:
                os.chdir(original_cwd)

        assert attempts == 1, attempts
        assert client.calls == 1, client.calls
        # The deterministic layer repair adds the cheap missing style/shot/
        # spatial tokens before validation, so this is clean on the first pass.
        assert "missing_style_layer" not in result["violations"], result["violations"]

    def test_retry_once_mode_gives_one_extra_attempt(self):
        import os
        import tempfile

        from converter import rules
        from converter.generator_runner import GeneratorConfig, _generate_one_scene
        from converter.slot_dedup import SlotLedger

        original_mode = rules.LAYER_CHECK_MODE
        rules.LAYER_CHECK_MODE = "retry_once"

        class _Client:
            def __init__(self):
                self.calls = 0

            def get_current_model(self):
                return "fake"

            async def chat_completion(self, **kwargs):
                self.calls += 1
                return TestLayerCheckModes._run_client_response()

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                client = _Client()
                config = GeneratorConfig(profile="nsfw", count=1, output_name="retry_once_test.json", comment="")
                ledger = SlotLedger(output_name="retry_once_test.json")
                result, slots, attempts = _generate_one_scene(client, config, ledger, None, 1)
            finally:
                os.chdir(original_cwd)
                rules.LAYER_CHECK_MODE = original_mode

        # Deterministic repair removes the soft-layer trigger, so retry_once
        # must not burn a second expensive local-model call.
        assert attempts == 1, attempts
        assert client.calls == 1, client.calls
        assert result is not None

    def test_strict_mode_blocks_like_any_rule(self):
        from converter import rules
        from converter.rules import build_violations_message, verify_scene
        from converter.schema import ViolationType

        rules.LAYER_CHECK_MODE = "strict"
        try:
            violations = verify_scene(
                {"name": "001_x", "positive": "{prompt}, white shirt, leaning", "negative": self.NEGATIVE}
            )
            assert violations.has_violations
            assert ViolationType.MISSING_STYLE_LAYER in violations.violations
            assert "missing_style_layer" in build_violations_message(violations)
        finally:
            rules.LAYER_CHECK_MODE = "soft"

    def test_config_defaults_to_soft(self):
        from converter.rules import LAYER_CHECK_MODE, LAYER_CHECK_MODES

        assert LAYER_CHECK_MODE in LAYER_CHECK_MODES
        assert LAYER_CHECK_MODE == "soft"


class TestRequiredLayers:
    """Layer checks: the base rules make the shot, spatial and style layers mandatory."""

    FULL = (
        "{prompt}, white shirt with rolled-up sleeves, leaning over a cluttered desk, "
        "direct eye contact with viewer, in the foreground, glass-walled office at night, "
        "medium shot with 35mm lens, blue light from a laptop on the left, editorial photography"
    )

    def test_full_prompt_has_every_layer(self):
        from converter.rules import (
            check_spatial_layer,
            check_shot_layer,
            check_style_layer,
        )

        assert check_spatial_layer(self.FULL)
        assert check_shot_layer(self.FULL)
        assert check_style_layer(self.FULL)

    def test_missing_shot_layer_detected(self):
        from converter.rules import check_shot_layer

        assert not check_shot_layer("{prompt}, white shirt, leaning forward, editorial photography")
        assert not check_shot_layer("{prompt}, white shirt, leaning at her desk, shot with friends")

    def test_missing_style_layer_detected(self):
        from converter.rules import check_style_layer

        assert not check_style_layer("{prompt}, white shirt, leaning forward, in the foreground")
        assert check_style_layer("{prompt}, white shirt, booru tag style, anime illustration")

    def test_missing_spatial_layer_detected(self):
        from converter.rules import check_spatial_layer

        assert not check_spatial_layer("{prompt}, white shirt, leaning forward, 35mm lens")
        assert check_spatial_layer("{prompt}, white shirt, behind a stack of crates, 35mm lens")

    def test_shot_layer_respects_profile_avoid_list(self):
        from converter.rules import check_shot_layer

        booru_text = "{prompt}, white shirt, upper body, in_foreground, anime illustration"
        assert check_shot_layer(booru_text, camera_terms_to_avoid=["lens", "f/", "depth of field"])
        assert not check_shot_layer(booru_text, camera_terms_to_avoid=["lens", "upper body"])
        assert not check_shot_layer(booru_text, camera_terms_to_avoid=["lens", "anime illustration"])

    def test_verify_scene_reports_missing_layers(self):
        from converter.schema import ViolationType
        from converter.rules import LAYER_CHECK_MODE, verify_scene

        negative = "lowres, bad anatomy, bad hands, missing fingers, extra fingers, daytime, outdoor, skyline, crowd, trees"
        full = (
            "{prompt}, white shirt with rolled-up sleeves, leaning forward, direct eye contact with viewer, "
            "in the foreground, dim office at night, medium shot with 35mm lens, "
            "blue light from a laptop on the left, editorial photography"
        )
        violations = verify_scene({"name": "001_x", "positive": full, "negative": negative})
        assert not violations.has_violations

        partial = verify_scene(
            {"name": "001_x", "positive": full.replace(", editorial photography", ""), "negative": negative}
        )
        assert ViolationType.MISSING_STYLE_LAYER in partial.soft_violations
        assert not partial.has_violations, "layer violations must be soft by default"

        # three missing layers at once
        all_missing = verify_scene(
            {"name": "001_x", "positive": "{prompt}, white shirt, leaning", "negative": negative}
        )
        soft_values = {v.value for v in all_missing.soft_violations}
        assert "missing_spatial_layer" in soft_values
        assert "missing_shot_layer" in soft_values
        assert "missing_style_layer" in soft_values
        assert LAYER_CHECK_MODE == "soft"

    def test_layer_strict_mode_blocks(self):
        from converter import rules
        from converter.schema import ViolationType
        from converter.rules import verify_scene

        original = rules.LAYER_CHECK_MODE
        rules.LAYER_CHECK_MODE = "strict"
        try:
            negative = ",".join(
                ["lowres", "bad anatomy", "bad hands", "missing fingers", "extra fingers", "daytime", "outdoor"]
            )
            violations = verify_scene(
                {"name": "001_x", "positive": "{prompt}, white shirt, leaning", "negative": negative}
            )
            assert violations.has_violations
            assert ViolationType.MISSING_STYLE_LAYER in violations.violations
            assert violations.has_any_violations
        finally:
            rules.LAYER_CHECK_MODE = original

    def test_build_violations_message_excludes_soft_by_default(self):
        from converter.rules import verify_scene, build_violations_message

        negative = "lowres, bad anatomy, bad hands, missing fingers, extra fingers, daytime, outdoor, skyline, crowd, trees"
        full = (
            "{prompt}, white shirt with rolled-up sleeves, leaning forward, direct eye contact with viewer, "
            "in the foreground, dim office at night, medium shot with 35mm lens, "
            "blue light from a laptop on the left"
        )
        violations = verify_scene({"name": "001_x", "positive": full, "negative": negative})
        assert build_violations_message(violations) == "", "only soft layer violations remain"
        assert "missing_style_layer" in build_violations_message(violations, include_soft=True)

    def test_verify_scene_accepts_complete_scene(self):
        from converter.rules import verify_scene

        negative = (
            "lowres, bad anatomy, bad hands, missing fingers, extra fingers, blurry, "
            "daytime, outdoor, skyline, crowd"
        )
        violations = verify_scene(
            {"name": "001_x", "positive": self.FULL, "negative": negative}
        )
        assert not violations.has_violations, [v.value for v in violations.violations]

    def test_negative_copy_of_base_is_rejected(self):
        from converter.schema import ViolationType
        from converter.rules import BASE_NEGATIVE, verify_scene

        violations = verify_scene(
            {"name": "001_x", "positive": self.FULL, "negative": ", ".join(BASE_NEGATIVE)}
        )
        assert ViolationType.NEGATIVE_TEMPLATE.value in {v.value for v in violations.violations}

        extra = ", ".join(BASE_NEGATIVE + ["daytime sunlight", "outdoor"])
        ok = verify_scene({"name": "001_x", "positive": self.FULL, "negative": extra})
        assert ViolationType.NEGATIVE_TEMPLATE.value not in {v.value for v in ok.violations}


class TestOutfitRepeat:
    OUTFIT = (
        "{prompt}, navy-blue uniform with white stripes, adjusting a clipboard, "
        "direct eye contact with viewer, in the foreground, hospital corridor at noon, "
        "medium shot with 50mm lens, fluorescent panels overhead, editorial photography"
    )

    def test_gaze_first_prompt_still_finds_real_outfit(self):
        from converter.slot_dedup import outfit_from_positive

        gaze_first = (
            "{prompt}, direct eye contact with viewer, navy-blue uniform with white stripes, "
            "typing at a cluttered desk, in the foreground, glass-walled office at night, "
            "medium shot with 35mm lens, blue light from a laptop on the left"
        )
        assert outfit_from_positive(gaze_first) == "navy-blue uniform with white stripes"

    def test_gaze_only_prompt_cannot_repeat_an_outfit(self):
        from converter.slot_dedup import outfit_from_positive

        assert outfit_from_positive("{prompt}, direct eye contact with viewer, medium shot with 50mm lens") == ""
        assert outfit_from_positive("{prompt}, looking into camera with strong eye contact") == ""

    def test_real_outfit_is_detected(self):
        from converter.slot_dedup import outfit_from_positive

        assert outfit_from_positive("{prompt}, navy-blue uniform with white stripes, typing") == "navy-blue uniform with white stripes"
        assert outfit_from_positive("{prompt}, dark olive green jumpsuit covered in dust, inspecting") == "dark olive green jumpsuit covered in dust"
        assert outfit_from_positive("{prompt}, crisp navy apron tied loosely around the waist, kneading dough") == "crisp navy apron tied loosely around the waist"

    def test_gaze_first_scenes_compare_actual_outfits(self):
        """A leading gaze no longer hides the clothing layer from de-duplication."""
        from converter.slot_dedup import outfit_from_positive
        from converter.rules import check_outfit_repeat

        gaze_first = (
            "{prompt}, direct eye contact with viewer, navy-blue uniform with white stripes, "
            "typing at a cluttered desk, in the foreground, glass-walled office at night, "
            "medium shot with 35mm lens, blue light from a laptop on the left"
        )
        other_gaze_first = (
            "{prompt}, direct eye contact with viewer, white scrub top, checking a clipboard, "
            "in the foreground, ward at noon, medium shot with 50mm lens\n"
        )
        used = [outfit_from_positive(p) for p in (gaze_first, other_gaze_first)]
        assert used == [
            "navy-blue uniform with white stripes",
            "white scrub top",
        ]
        ok, _ = check_outfit_repeat(other_gaze_first, used[:1])
        assert ok

    def test_outfit_repeat_from_positive(self):
        from converter.slot_dedup import outfit_from_positive

        assert outfit_from_positive(self.OUTFIT) == "navy-blue uniform with white stripes"
        assert outfit_from_positive("{prompt}, ") == ""
        assert outfit_from_positive("") == ""

    def test_marker_leaks_dropped_from_positive(self):
        from converter.pipeline import _drop_marker_leaks

        leaked = (
            "direct eye contact with viewer, 003_everyday_office_worker_lean, "
            "loose fitting top revealing midriff slightly, direct eye contact with viewer"
        )
        cleaned = _drop_marker_leaks(leaked)
        assert "003_everyday_office_worker_lean" not in cleaned
        assert cleaned == "direct eye contact with viewer, loose fitting top revealing midriff slightly"

        slots_leak = "office worker / typing / office, loose linen shirt"
        assert _drop_marker_leaks(slots_leak) == "loose linen shirt"

    def test_repeated_outfit_detected(self):
        from converter.schema import ViolationType
        from converter.rules import verify_scene

        negative = "lowres, bad anatomy, daytime, outdoor, crowd"
        used = ["white shirt with rolled-up sleeves", "navy blue uniform with white stripe"]
        violations = verify_scene(
            {"name": "002_x", "positive": self.OUTFIT, "negative": negative},
            used_outfits=used,
        )
        assert ViolationType.OUTFIT_REPEAT.value in {v.value for v in violations.violations}

    def test_different_outfit_accepted(self):
        from converter.schema import ViolationType
        from converter.rules import verify_scene

        negative = (
            "lowres, bad anatomy, bad hands, missing fingers, extra fingers, blurry, "
            "daytime, outdoor, skyline"
        )
        used = ["white shirt with rolled-up sleeves", "gray coveralls with blue apron"]
        violations = verify_scene(
            {"name": "002_x", "positive": self.OUTFIT, "negative": negative},
            used_outfits=used,
        )
        assert ViolationType.OUTFIT_REPEAT.value not in {v.value for v in violations.violations}

    def test_outfit_missing_layer_is_not_a_repeat(self):
        from converter.rules import check_outfit_repeat

        ok, _ = check_outfit_repeat("{prompt}, ", ["navy-blue uniform with white stripes"])
        assert ok

    def test_ledger_outfit_round_trip(self):
        from converter.slot_dedup import SlotLedger, SceneSlots

        ledger = SlotLedger(output_name="outfit_test.json")
        ledger.add(SceneSlots(name="001_x", role="nurse", action="typing", place="clinic", outfit="navy-blue uniform"))
        ledger.add(SceneSlots(name="002_x", role="driver", action="driving", place="bus", outfit="blue uniform"))
        summary = ledger.outfit_summary()
        assert "navy blue uniform" in summary
        assert "blue uniform" in summary


class TestPositiveLayerStructure:
    def test_layer_chain_order(self):
        import re as _re
        from converter.profiles import BASE_SYSTEM, GENERATOR_SYSTEM

        expected = [
            "[ROLE/profession]",
            "[clothing and its current state]",
            ("[action or pose]", "[the concrete action or pose]"),
            ("[environment/location]", "[environment with foreground and background]"),
            ("[concrete light sources and",),
            "[gaze direction and eye contact",
            ("[spatial relationship: who is where", "[spatial relationship: where the character stands"),
            "[shot type and lens]",
            ("[one-word visual style]", "[visual style]"),
        ]
        for prompt in (BASE_SYSTEM, GENERATOR_SYSTEM):
            flat = _re.sub(r"\s+", " ", prompt)
            positions = []
            for variants in expected:
                if isinstance(variants, str):
                    variants = (variants,)
                found = -1
                for variant in variants:
                    found = flat.find(variant)
                    if found >= 0:
                        break
                assert found >= 0, f"missing layer {variants[0]}"
                positions.append(found)
            assert positions == sorted(positions)

    def test_is_forbidden_tag(self):
        from converter.rules import is_forbidden_tag

        assert is_forbidden_tag("teen")
        assert is_forbidden_tag("asian")
        assert is_forbidden_tag("cinematic mood")
        assert is_forbidden_tag("neon lighting")
        assert is_forbidden_tag("best quality")
        assert is_forbidden_tag("masterpiece")
        # Person/appearance words are not in the tag ban list anymore: they
        # are a subject-zone concern, not a negative-tag concern (a negative
        # "blonde" is a legitimate scene-opposite).
        assert not is_forbidden_tag("1girl")
        assert not is_forbidden_tag("man")
        assert not is_forbidden_tag("blonde")
        assert not is_forbidden_tag("black hair")
        assert not is_forbidden_tag("daytime sunlight")
        assert not is_forbidden_tag("outdoor, nature")
        assert not is_forbidden_tag("bad anatomy")


class TestEvalCompare:
    """The comparison table must not confuse sampling values with prompt flags."""

    def _import(self):
        import importlib.util
        from pathlib import Path as _Path

        path = _Path(__file__).resolve().parent.parent / "tools" / "eval_compare.py"
        spec = importlib.util.spec_from_file_location("eval_compare", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_sampling_keys_are_not_listed_as_flags(self):
        module = self._import()
        cfg = module._cfg(
            {
                "temperature": 0.25,
                "repeat_penalty": 1.1,
                "overlay_position": "start",
                "profile_contract_line": True,
            },
            0.25,
        )
        assert cfg == "temp 0.25 overlay_position+profile_contract_line"

    def test_baseline_config_when_no_flag_is_on(self):
        module = self._import()
        cfg = module._cfg({}, None)
        assert cfg == "temp 0.8 baseline"

    def test_render_stays_within_ascii_and_keeps_rows(self):
        module = self._import()
        rows = [
            {
                "tag": "r1", "cfg": "temp 0.8 overlay_position", "mode": "soft", "style": 33.3, "shot": 100.0,
                "spatial": 100.0, "exposure": 90.0, "intimate": 100.0, "chars_ok": 100.0,
                "tags_ok": 100.0, "contradictions": 5, "soft": 7, "soft_kinds": "style",
                "blocking": 0, "avg_s": 111.6, "scenes": 10,
            },
            {
                "tag": "r2-longer-tag", "cfg": "temp 0.8 baseline", "mode": "retry_once", "style": 10.0, "shot": 80.0,
                "spatial": 100.0, "exposure": 90.0, "intimate": 80.0, "chars_ok": 100.0,
                "tags_ok": 100.0, "contradictions": 2, "soft": 11, "soft_kinds": "shot,style",
                "blocking": 0, "avg_s": 127.2, "scenes": 10,
            },
        ]
        table = module.render(rows)
        assert table.isascii()
        assert "r1" in table and "r2-longer-tag" in table
        lines = [line for line in table.splitlines() if line.strip()]
        assert len(lines) == 4  # header, separator, two rows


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


class TestGeneratorEstimateBackend:
    """The run estimate labels the backend and uses the last run's average.

    get_state is patched via monkeypatch: a bare assignment would persist on
    the ui_generator module and poison every later estimate test.
    """

    def _app(self):
        import ui_generator

        return ui_generator

    def _fake_client(self, backend: str) -> object:
        class _Client:
            def get_model_backend(self, model_name):  # noqa: ANN001, ANN202
                return backend

        return _Client()

    def test_cpu_backend_without_measurement(self, monkeypatch):
        app = self._app()
        monkeypatch.setattr(app, "get_state", lambda: type("S", (), {"avg_seconds": 0.0})())
        st.session_state.model = "m"
        total, per_scene, backend = app._estimate_run(
            type("C", (), {"count": 10})(), self._fake_client("CPU")
        )
        assert backend == "CPU"
        assert per_scene == app.CPU_PER_SCENE_MIN
        assert total == 10 * app.CPU_PER_SCENE_MIN

    def test_gpu_backend_without_measurement(self, monkeypatch):
        app = self._app()
        monkeypatch.setattr(app, "get_state", lambda: type("S", (), {"avg_seconds": 0.0})())
        st.session_state.model = "m"
        _, per_scene, backend = app._estimate_run(
            type("C", (), {"count": 10})(), self._fake_client("GPU")
        )
        assert backend == "GPU"
        assert per_scene == app.GPU_PER_SCENE_MIN

    def test_observed_average_overrides_backend_default(self, monkeypatch):
        app = self._app()
        # 150 s/scene from the previous run; it must win over the rough defaults.
        monkeypatch.setattr(app, "get_state", lambda: type("S", (), {"avg_seconds": 150.0})())
        st.session_state.model = "m"
        _, per_scene, backend = app._estimate_run(
            type("C", (), {"count": 4})(), self._fake_client("GPU")
        )
        assert backend == "GPU"
        assert abs(per_scene - 2.5) < 1e-6  # 150 s = 2.5 min, regardless of backend default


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

class TestRegressionFixes:
    def test_progress_is_scoped_to_output(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")
        scenes = [InputScene(name="001_a", prompt="a"), InputScene(name="002_b", prompt="b")]
        h = writer.calculate_input_hash(scenes)
        writer.save_progress(h, [0], False, "a.json")
        assert writer.resume_index_from_progress(scenes, output_name="a") == 1
        # Same input, different output must not inherit the other file's progress.
        assert writer.resume_index_from_progress(scenes, output_name="b") == 0

    def test_corrupt_output_is_not_silently_replaced(self, tmp_path, monkeypatch):
        import pytest
        import converter.writer as writer
        from converter.schema import OutputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")
        path = Path("outputs/broken.json")
        path.parent.mkdir()
        path.write_text("[{broken", encoding="utf-8")

        with pytest.raises(writer.OutputCorruptionError):
            writer.append_scene_to_output(
                OutputScene(name="001_x", positive="{prompt}, x", negative="lowres"),
                str(path),
            )
        assert path.read_text(encoding="utf-8") == "[{broken"

    def test_partial_output_reads_prompt_contract(self, tmp_path, monkeypatch):
        from converter.generator_runner import _read_partial_output
        from converter.writer import append_scene_to_output

        monkeypatch.chdir(tmp_path)
        path = Path("outputs/partial.json")
        append_scene_to_output(
            {"name": "001_x", "prompt": "{prompt}, x", "negative_prompt": "lowres"},
            str(path),
        )
        rows = _read_partial_output(path)
        assert rows == [
            {"name": "001_x", "prompt": "{prompt}, x", "negative_prompt": "lowres"}
        ]

    def test_static_dynamic_split_keeps_profile_contract(self, monkeypatch):
        from converter import prompt_tweaks
        from converter.profiles import build_generator_prompt

        original = prompt_tweaks._load

        def fake():
            return {
                "static_dynamic_split": True,
                "profile_contract_line": True,
                "overlay_position": "start",
            }

        monkeypatch.setattr(prompt_tweaks, "_load", fake)
        prompt = build_generator_prompt("nsfw", used_slots="nurse / ward / leaning")
        assert "PROFILE=nsfw" in prompt
        assert "nurse / ward / leaning" not in prompt

    def test_booru_tags_satisfy_layer_checks(self):
        from converter.rules import (
            check_eye_contact,
            check_shot_layer,
            check_spatial_layer,
            check_style_layer,
        )

        text = (
            "{prompt}, white_shirt, upper_body, looking_at_viewer, "
            "in_foreground, anime_illustration"
        )
        assert check_eye_contact(text)
        assert check_spatial_layer(text)
        assert check_shot_layer(text, ["lens", "photorealistic"])
        assert check_style_layer(text)

    def test_compact_prompts_do_not_contain_the_old_concrete_example(self):
        from pathlib import Path

        for name in ("base_system.txt", "generator.txt"):
            text = (Path("config/prompts") / name).read_text(encoding="utf-8")
            assert "glass-walled office" not in text
            assert "bright daylight, outdoor, skyline, busy crowd" not in text
            assert "white shirt" not in text.lower()

    def test_layer_repair_pads_nsfw_exposure_and_length(self):
        from converter.layer_repair import repair_positive_layers
        from converter.profiles import get_profile
        from converter.rules import description_length

        short = (
            "{prompt}, denim overalls with a strap undone, wiping grease, "
            "direct eye contact with viewer, in the foreground, medium shot, photorealistic"
        )
        out = repair_positive_layers(short, get_profile("nsfw"))
        from converter.slot_dedup import exposure_area_from_positive

        assert description_length(out) >= 180
        assert exposure_area_from_positive(out)
        assert "with one breast exposed" not in out.lower()
        assert "medium shot" in out
        assert "photorealistic" in out

    def test_exposure_repair_chooses_a_different_area(self):
        from converter.layer_repair import repair_positive_layers
        from converter.profiles import get_profile
        from converter.slot_dedup import exposure_area_from_positive

        profile = get_profile("nsfw")
        base = (
            "{prompt}, linen shirt, reaching upward, direct eye contact with viewer, "
            "in the foreground, medium shot, photorealistic"
        )
        first = repair_positive_layers(base, profile)
        first_area = exposure_area_from_positive(first)
        assert first_area

        second = repair_positive_layers(
            base,
            profile,
            used_exposure_areas=[first_area],
        )
        second_area = exposure_area_from_positive(second)
        assert second_area
        assert second_area != first_area
        assert "with one breast exposed" not in second.lower()

    def test_positive_structure_is_applied_per_profile(self):
        from converter.profiles import build_generator_prompt, build_system_prompt

        booru = build_generator_prompt("anime_booru")
        assert "STRUCTURE: booru tag stream" in booru
        assert "looking_at_viewer" in booru

        photoreal = build_system_prompt("photoreal")
        assert "layered natural language" in photoreal
        assert "environment" in photoreal.lower()
        assert "light" in photoreal.lower()

    def test_exposure_area_and_method_are_inclusive(self):
        from converter.slot_dedup import (
            exposure_area_from_positive,
            exposure_method_from_positive,
        )

        assert exposure_area_from_positive("bare buttocks") == "buttocks"
        assert exposure_area_from_positive("exposed pubic area") == "pubic"
        assert exposure_area_from_positive("visible vagina") == "vagina"
        assert exposure_area_from_positive("anus visible") == "anus"
        assert exposure_area_from_positive("upper chest and collarbone") == ""
        assert exposure_method_from_positive("with the waistband pulled down") == "neckline_lowered"
        assert exposure_method_from_positive("with the strap slipping") == "strap_slip"

    def test_exposure_area_requires_blocking_in_nsfw_verify(self):
        from converter.rules import verify_scene

        bad = verify_scene(
            {"name": "001_x", "positive": "{prompt}, " + "collarbone and upper chest " * 12, "negative": "lowres, bad anatomy, bad hands, missing fingers, extra fingers, blurry, watermark, text, signature, worst quality, deformed, daytime"},
            require_exposure=True,
        )
        assert "exposure_missing" in {v.value for v in bad.violations}

        good = verify_scene(
            {"name": "001_x", "positive": "{prompt}, " + "bare buttocks " * 12, "negative": "lowres, bad anatomy, bad hands, missing fingers, extra fingers, blurry, watermark, text, signature, worst quality, deformed, daytime"},
            require_exposure=True,
        )
        assert "exposure_missing" not in {v.value for v in good.violations}

    def test_placeholder_name_is_not_used_as_theme(self):
        from converter.preprocessing import normalize_name

        assert normalize_name("NNN_healthcare_hospital_walking") == "healthcare_hospital_walking"
class TestWorldContract:
    def test_world_is_parsed(self):
        from converter.response_parser import parse_marked_response

        r = parse_marked_response(
            "NAME: 001_x\nROLE: mage\nWORLD: fantasy\nACTION: standing\n"
            "PLACE: cathedral\nPOSITIVE: {prompt}, mage\nNEGATIVE: lowres"
        )
        assert r.world == "fantasy"
        assert r.role == "mage"

    def test_world_rewrite_keeps_role_and_replaces_cyberpunk(self):
        from converter.layer_repair import rewrite_world_conflict

        out = rewrite_world_conflict(
            "{prompt}, LED visor, glass skyscraper, neon signs, night",
            "fantasy mage",
            "fantasy",
            action="standing",
            name="001_fantasy_mage_stand_cathedral",
        )
        assert "fantasy mage" in out
        assert "robe" in out
        assert "cathedral" in out
        assert "led" not in out.lower()
        assert "skyscraper" not in out.lower()
        assert "neon" not in out.lower()

    def test_name_and_world_checks(self):
        from converter.rules import check_name_world, check_role_in_positive, check_world_coherence

        assert check_role_in_positive("fantasy mage", "a fantasy mage in a robe")[0]
        assert not check_role_in_positive("fantasy mage", "glass skyscraper and LED")[0]
        assert not check_world_coherence("fantasy", "LED visor neon skyscraper")[0]
        assert check_world_coherence("fantasy", "robe cathedral candlelight")[0]
        assert not check_name_world("001_mage_glass_skyscraper", "fantasy")[0]

class TestPlanImplementation:
    def test_append_numbering_uses_max_existing(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.pipeline import _unique_scene_name
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")
        assert writer.max_scene_number(["001_a", "010_b", "x"]) == 10
        used = {"001_a", "010_b"}
        scene = InputScene(name="001_new", prompt="")
        assert _unique_scene_name(scene, "001_new", 10, used, force_number=True) == "0011_new"

        used = {"001_a", "0011_new"}
        assert _unique_scene_name(scene, "001_new", 10, used, force_number=True) == "0012_new"

    def test_environment_light_and_name_validation(self):
        from converter.rules import (
            check_environment_layer,
            check_light_layer,
            check_name_content,
            verify_scene,
        )

        assert check_environment_layer("cluttered office with metal shelves")
        assert not check_environment_layer("white shirt")
        assert check_light_layer("fluorescent light from above")
        assert not check_light_layer("dramatic mood")
        assert check_name_content("001_office_desk", "office desk with papers")[0]
        assert not check_name_content("001_fantasy_mage", "office desk with papers")[0]

        base_negative = "lowres, blurry, bad anatomy, watermark, text, signature, worst quality, deformed, daytime"
        v = verify_scene(
            {"name": "001_office_desk", "positive": "white shirt", "negative": base_negative},
            require_environment=True,
            require_light=True,
            require_name_content=True,
        )
        assert {"missing_environment", "missing_light"} <= {x.value for x in v.violations}

    def test_eta_uses_recent_median(self):
        from converter.generator_runner import GeneratorState

        state = GeneratorState(
            requested=10,
            generated=2,
            scene_times=[10.0, 20.0, 30.0],
            avg_seconds=99.0,
        )
        assert state.eta_seconds == 160.0


class TestGeneratorContinueNumbering:
    """Continue mode must continue the 4-digit numbering, not restart at 0001 (audit 1.1)."""

    NSFW_RESPONSE = (
        "NAME: 001_x\nROLE: nurse\nACTION: checking a chart\nPLACE: ward at noon\n"
        "POSITIVE: {prompt}, nurse in a white scrub top with a rolled-up sleeve and visible cleavage, checking a clipboard, "
        "direct eye contact with viewer, in the foreground, bright ward with three beds, "
        "medium shot with 50mm lens, daylight from tall windows on the left\n"
        "NEGATIVE: lowres, bad anatomy, bad hands, missing fingers, extra fingers, blurry, daytime, outdoor, skyline, crowd"
    )

    def test_continue_mode_continues_4digit_numbering(self, tmp_path, monkeypatch):
        import json
        from converter import generator_runner as gr
        from converter import writer
        from converter.generator_runner import GeneratorConfig

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        Path("outputs").mkdir(exist_ok=True)
        existing = [
            {"name": f"{i:04d}_scene_x", "prompt": "{prompt}, x", "negative_prompt": "lowres"}
            for i in range(1, 11)
        ]
        Path("outputs/generated.json").write_text(json.dumps(existing), encoding="utf-8")

        class _Client:
            def get_loaded_models(self):
                return []

            def ensure_model_loaded(self, *a, **k):
                return True

            def get_current_model(self):
                return "fake"

            async def chat_completion(self, **kwargs):
                return self.response

        client = _Client()
        client.response = self.NSFW_RESPONSE

        gr.reset()
        try:
            config = GeneratorConfig(
                count=1,
                profile="nsfw",
                output_name="generated.json",
                continue_file=True,
                model="fake",
                preset={},
            )
            assert gr.start_generation(config, client)
            gr._future.result(timeout=30)

            state = gr.get_state()
            assert state.error is None, state.error
            assert state.generated == 1

            data = json.loads(Path("outputs/generated.json").read_text(encoding="utf-8"))
            assert len(data) == 11
            assert data[-1]["name"].startswith("0011_"), data[-1]["name"]
        finally:
            gr.reset()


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


class TestReaskClamp:
    def test_clamp(self):
        from app import _clamp_reask

        assert _clamp_reask(0) == 0
        assert _clamp_reask(3) == 3
        assert _clamp_reask(5) == 5
        assert _clamp_reask(10) == 5
        assert _clamp_reask(-2) == 0
        assert _clamp_reask(None) == 1
        assert _clamp_reask("x") == 1


class TestResolveOutput:
    """Explicit -o must win in both modes (audit 1.6)."""

    def test_explicit_output_wins(self):
        from main import _resolve_output

        assert _resolve_output(True, "result.json") == "result.json"
        assert _resolve_output(False, "custom.json") == "custom.json"

    def test_defaults_per_mode(self):
        from main import _resolve_output

        assert _resolve_output(True, None) == "generated.json"
        assert _resolve_output(False, None) == "result.json"


class TestConversionAggregates:
    """LoRA/failed_checks metrics come from the worker, not the output file (audit 2.1)."""

    def test_conversion_aggregates_lora_and_failed_checks(self, tmp_path, monkeypatch):
        from converter import generator_runner as gr
        from converter import writer
        from converter.generator_runner import GeneratorConfig
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        class _Client:
            def get_loaded_models(self):
                return []

            def ensure_model_loaded(self, *a, **k):
                return True

            def get_current_model(self):
                return "fake"

            async def chat_completion(self, **kwargs):
                # LoRA tag in the model output -> dropped_lora_count >= 1;
                # the reply has no environment/light -> blocking violations
                # survive all re-asks -> failed_checks.
                return self.response

        client = _Client()
        client.response = (
            "NAME: 001_x\nPOSITIVE: {prompt}, <lora:test:0.8> nurse checking a chart\n"
            "NEGATIVE: lowres"
        )

        gr.reset()
        try:
            config_result = gr.start_conversion(
                scenes=[InputScene(name="001_a", prompt="p")],
                output_name="agg_test",
                comment="",
                profile="photoreal",
                client=client,
                preset={},
                model="fake",
            )
            assert config_result
            gr._future.result(timeout=30)

            state = gr.get_state()
            assert state.error is None, state.error
            assert state.lora_dropped_total == 1
            assert state.failed_checks_total == 1
        finally:
            gr.reset()


class TestDayNightWordBoundaries:
    """'day' must not match inside 'birthday' (audit 2.4)."""

    def test_birthday_night_keeps_daylight_opposites(self):
        # 'birthday' contains the substring 'day': the old check classified
        # this night scene as daytime and stripped the correct
        # scene-opposite tags (daylight/sunlight) from the negative.
        from converter.layer_repair import remove_negative_contradictions

        positive = "{prompt}, birthday party at night, candlelight"
        negative = "lowres, daylight, sunlight"
        out = remove_negative_contradictions(negative, positive)
        assert "daylight" in out
        assert "sunlight" in out

    def test_real_day_scene_removes_daylight_contradictions(self):
        from converter.layer_repair import remove_negative_contradictions

        positive = "{prompt}, sunny beach at noon, bright daylight"
        negative = "lowres, daylight, sunlight"
        out = remove_negative_contradictions(negative, positive)
        assert "daylight" not in out
        assert "sunlight" not in out

    def test_night_contradiction_not_triggered_by_knight(self):
        import importlib.util

        path = Path(__file__).resolve().parent.parent / "tools" / "eval_prompt.py"
        spec = importlib.util.spec_from_file_location("eval_prompt", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        m = module.scene_metrics(
            {
                "name": "001_x",
                "prompt": "{prompt}, a knight in armor, medieval castle",
                "negative_prompt": "lowres, night, darkness",
            }
        )
        assert m["neg_contradictions"] == []

        m2 = module.scene_metrics(
            {
                "name": "001_x",
                "prompt": "{prompt}, bright daylight on the beach",
                "negative_prompt": "lowres, daylight",
            }
        )
        assert m2["neg_contradictions"] == ["daylight vs daylight/bright daylight/bright sunlight"]


class TestExposureMethodPatterns:
    """Method heuristics must not fire on unrelated words (audit 2.5)."""

    def test_wet_ground_is_not_wet_fabric(self):
        from converter.slot_dedup import exposure_method_from_positive

        assert exposure_method_from_positive("wet asphalt on the street at night") == ""
        assert exposure_method_from_positive("shirt soaked by the rain") == "wet_fabric"
        assert exposure_method_from_positive("wet fabric clinging to her") == "wet_fabric"

    def test_buttoned_up_is_not_fastening_open(self):
        from converter.slot_dedup import exposure_method_from_positive

        assert exposure_method_from_positive("buttoned-up wool coat") == ""
        assert exposure_method_from_positive("coat unbuttoned to the navel") == "fastening_open"

    def test_collar_alone_is_not_neckline_lowered(self):
        from converter.slot_dedup import exposure_method_from_positive

        assert exposure_method_from_positive("leather collar around her neck") == ""
        assert exposure_method_from_positive("with the waistband pulled down") == "neckline_lowered"


class TestReaskSkipForNameOnlyViolations:
    """A pinned name cannot change on a re-ask — do not burn attempts (audit 2.6)."""

    def test_name_only_violations_cannot_be_fixed(self):
        from converter.pipeline import _reask_cannot_fix
        from converter.schema import RuleViolations, ViolationType

        v = RuleViolations()
        v.add(ViolationType.NAME_PATTERN, "bad name")
        assert _reask_cannot_fix(v)

        v2 = RuleViolations()
        v2.add(ViolationType.NAME_PATTERN, "x")
        v2.add(ViolationType.PROMPT_LENGTH, "short")
        assert not _reask_cannot_fix(v2)

        assert not _reask_cannot_fix(RuleViolations())


class TestProgressBeforeAppend:
    """Progress must be committed before the scene hits the file (audit 2.3)."""

    def test_order_progress_then_append(self, tmp_path, monkeypatch):
        from converter import pipeline
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        import converter.writer as writer
        writer.OUTPUTS_DIR = Path("outputs")

        order = []
        monkeypatch.setattr(pipeline, "append_scene_to_output", lambda *a, **k: order.append("append"))
        monkeypatch.setattr(pipeline, "save_progress", lambda *a, **k: order.append("progress"))

        class _Client:
            def get_current_model(self):
                return "m"

            async def chat_completion(self, **kwargs):
                return "NAME: 001_x\nPOSITIVE: {prompt}, nurse checking a chart\nNEGATIVE: lowres"

        asyncio.run(
            pipeline.process_scenes(
                scenes=[InputScene(name="001_a", prompt="p")],
                output_name="order_test",
                comment="",
                profile="photoreal",
                client=_Client(),
                preset={},
                model="m",
                input_hash="testhash",
            )
        )
        assert order[:2] == ["progress", "append"]


class TestSafeStem:
    """Output stem must be case-insensitive on the extension (audit 3.4)."""

    def test_case_insensitive_extension(self):
        from converter.writer import get_output_path

        assert get_output_path("Result.JSON").name == "Result.json"
        assert get_output_path("result.json").name == "result.json"
        assert get_output_path("0001_scene").name == "0001_scene.json"

    def test_path_traversal_is_contained(self):
        from converter.writer import get_output_path

        assert get_output_path("../evil").name == "evil.json"
        assert get_output_path("outputs/../evil").name == "evil.json"

    def test_empty_name_falls_back(self):
        from converter.writer import get_output_path

        assert get_output_path("").name == "output.json"


class TestLoadersEdgeCases:
    def test_load_json_file_accepts_single_object(self, tmp_path):
        from converter.loaders import load_json_file

        path = tmp_path / "single.json"
        path.write_text('{"name": "001_x", "prompt": "p", "negative_prompt": "n"}', encoding="utf-8")
        scenes = load_json_file(str(path))
        assert len(scenes) == 1
        assert scenes[0].name == "001_x"

    def test_load_json_file_tolerates_bom(self, tmp_path):
        from converter.loaders import load_json_file

        path = tmp_path / "bom.json"
        path.write_bytes('[{"name": "001_x", "prompt": "p"}]'.encode("utf-8-sig"))
        scenes = load_json_file(str(path))
        assert len(scenes) == 1

    def test_load_txt_files_accepts_single_file(self, tmp_path):
        from converter.loaders import load_txt_files

        path = tmp_path / "one.txt"
        path.write_text("scene text", encoding="utf-8")
        scenes = load_txt_files(str(path))
        assert len(scenes) == 1
        assert scenes[0].name == "one"

    def test_load_txt_files_cp1251_fallback(self, tmp_path):
        from converter.loaders import load_txt_files

        path = tmp_path / "ru.txt"
        path.write_text("сцена в кодировке Windows", encoding="cp1251")
        scenes = load_txt_files(str(path))
        assert len(scenes) == 1
        assert "сцена" in scenes[0].prompt


class TestEvalCompareDefaults:
    """Default-valued flags must not show as ON in the config column (audit 3.7)."""

    def _import(self):
        import importlib.util

        path = Path(__file__).resolve().parent.parent / "tools" / "eval_compare.py"
        spec = importlib.util.spec_from_file_location("eval_compare", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_default_overlay_position_is_not_a_flag(self):
        module = self._import()
        tweaks = {
            "temperature": None,
            "repeat_penalty": None,
            "overlay_position": "end",
            "profile_contract_line": False,
            "layer_template": False,
            "self_check_line": False,
            "static_dynamic_split": False,
            "rules_diet": False,
        }
        assert module._cfg(tweaks, 0.2) == "temp 0.2 baseline"

    def test_enabled_flags_still_shown(self):
        module = self._import()
        tweaks = {
            "temperature": None,
            "repeat_penalty": None,
            "overlay_position": "start",
            "profile_contract_line": True,
        }
        assert module._cfg(tweaks, 0.25) == "temp 0.25 overlay_position+profile_contract_line"


class TestPromptTweaksCache:
    """The mtime cache must pick up file edits immediately (audit 4.3)."""

    def test_cache_picks_up_edits(self, tmp_path, monkeypatch):
        from converter import prompt_tweaks

        path = tmp_path / "tweaks.json"
        monkeypatch.setattr(prompt_tweaks, "TWEAKS_PATH", path)
        path.write_text('{"overlay_position": "start"}', encoding="utf-8")
        assert prompt_tweaks.get("overlay_position") == "start"

        # Different size guarantees a changed signature even with coarse mtime.
        path.write_text('{"overlay_position": "end", "note": 1}', encoding="utf-8")
        assert prompt_tweaks.get("overlay_position") == "end"

    def test_missing_file_uses_defaults(self, tmp_path, monkeypatch):
        from converter import prompt_tweaks

        monkeypatch.setattr(prompt_tweaks, "TWEAKS_PATH", tmp_path / "missing.json")
        assert prompt_tweaks.get("overlay_position") == "end"
        assert prompt_tweaks.get("profile_contract_line") is False


class TestProgressPruning:
    """Done progress records are pruned to a bounded newest window (audit 4.4)."""

    def test_old_done_records_pruned(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.writer import save_progress, load_progress, calculate_input_hash

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")
        Path("outputs").mkdir(exist_ok=True)

        for i in range(25):
            save_progress(f"hash{i:03d}", list(range(i)), True, "run.json")
            # distinct timestamps for deterministic ordering
            import time
            time.sleep(0.01)

        doc = json.loads((Path("outputs") / ".progress.json").read_text(encoding="utf-8"))
        done = [k for k, r in doc["runs"].items() if r.get("done")]
        assert len(done) <= 21  # newest 20 + the just-written one

        # The newest record is still resumable-by-hash.
        record = load_progress("hash024", output_name="run.json")
        assert record is not None and record.get("done") is True


class TestEditorUndoAndSearch:
    def test_push_undo_bounds_depth(self):
        import streamlit as st
        from converter.editor_logic import MAX_UNDO
        from converter.schema import OutputScene
        from ui_editor import _push_undo

        st.session_state.pop("editor_undo", None)
        for i in range(MAX_UNDO + 5):
            _push_undo([OutputScene(name=f"{i:04d}_x", positive="p", negative="n")])

        stack = st.session_state["editor_undo"]
        assert len(stack) == MAX_UNDO
        assert stack[-1][0].name == f"{MAX_UNDO + 4:04d}_x"
        assert stack[0][0].name == f"0005_x"

    def test_undo_snapshot_is_deep_copy(self):
        import streamlit as st
        from converter.schema import OutputScene
        from ui_editor import _push_undo

        st.session_state.pop("editor_undo", None)
        scene = OutputScene(name="001_a", positive="before", negative="n")
        _push_undo([scene])
        scene.positive = "after"
        assert st.session_state["editor_undo"][-1][0].positive == "before"

    def test_matches_search(self):
        from converter.schema import OutputScene
        from ui_editor import _matches_search

        scene = OutputScene(name="001_kitchen_cook", positive="chef at the stove", negative="lowres")
        assert _matches_search(scene, "")
        assert _matches_search(scene, "KITCHEN")
        assert _matches_search(scene, "stove")
        assert _matches_search(scene, "lowres")
        assert not _matches_search(scene, "office")


class TestTwoPhaseConcurrency:
    """The two-phase pipeline must keep scene order with parallel fetches (audit 5.5)."""

    def test_concurrency_preserves_scene_order(self, tmp_path, monkeypatch):
        from converter import pipeline
        from converter import writer
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        calls = {"n": 0}

        class _Client:
            def get_current_model(self):
                return "m"

            async def chat_completion(self, **kwargs):
                calls["n"] += 1
                return (
                    "NAME: 001_x\n"
                    "POSITIVE: {prompt}, marker for the scene\n"
                    "NEGATIVE: lowres"
                )

        scenes = [
            InputScene(name=f"{i:04d}_scene_{i}", prompt=f"input {i}", negative_prompt="")
            for i in range(1, 4)
        ]
        results = asyncio.run(
            pipeline.process_scenes(
                scenes=scenes,
                output_name="conc_test",
                comment="",
                profile="photoreal",
                client=_Client(),
                preset={},
                model="m",
                max_concurrency=3,
            )
        )

        # 3 initial fetches (possibly parallel) + re-asks for violations.
        assert calls["n"] >= 3
        assert [r.name[:4] for r in results] == ["0001", "0002", "0003"]
        # The response's own marker text must map to the FIRST scene: phase 2
        # processes the window strictly in order.
        assert "marker for the scene" in results[0].positive
        assert "marker for the scene" in results[1].positive
        assert "marker for the scene" in results[2].positive

        data = json.loads((Path("outputs") / "conc_test.json").read_text(encoding="utf-8"))
        assert [d["name"] for d in data] == [r.name for r in results]


class TestDetectInterruptedGeneration:
    """The generator offers to continue an interrupted run (audit 5.3)."""

    def test_detect_interrupted_generation(self, tmp_path, monkeypatch):
        import json as _json
        from converter import generator_runner as gr
        from converter import writer

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        assert gr.detect_interrupted_generation("generated.json") is None

        Path("outputs").mkdir(exist_ok=True)
        data = [
            {"name": f"{i:04d}_scene_x", "prompt": "{prompt}, nurse checking a chart", "negative_prompt": "lowres"}
            for i in range(1, 6)
        ]
        (Path("outputs") / "generated.json").write_text(_json.dumps(data), encoding="utf-8")

        info = gr.detect_interrupted_generation("generated.json")
        assert info is not None
        assert info["scene_count"] == 5
        assert info["last_number"] == 5


class TestSceneTimingIncludesFetch:
    """Per-scene time must include the parallel fetch share (regression: ETA showed 0)."""

    def test_scene_time_includes_fetch_share(self, tmp_path, monkeypatch):
        from converter import pipeline
        from converter import writer
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")

        class _Client:
            def get_current_model(self):
                return "m"

            async def chat_completion(self, **kwargs):
                await asyncio.sleep(0.06)
                return "NAME: 001_x\nPOSITIVE: {prompt}, nurse checking a chart\nNEGATIVE: lowres"

        times = []

        def _done(idx, result, seconds=0.0):
            times.append(seconds)

        scenes = [
            InputScene(name=f"{i:04d}_scene_{i}", prompt=f"input {i}", negative_prompt="")
            for i in range(1, 4)
        ]
        asyncio.run(
            pipeline.process_scenes(
                scenes=scenes,
                output_name="timing_test",
                comment="",
                profile="photoreal",
                client=_Client(),
                preset={},
                model="m",
                max_concurrency=3,
                on_scene_done=_done,
            )
        )

        assert len(times) == 3
        # 0.06s fetch share + post-processing; a post-processing-only measure
        # would be ~0.
        assert all(t >= 0.05 for t in times), times


class TestConverterEstimate:
    """The top estimate must use the observed per-scene average (regression: frozen 0.4 GPU default)."""

    def test_estimate_uses_observed_average(self):
        from converter import generator_runner as gr
        from ui_generator import _estimate_run
        from app import _EstimateCount

        state = gr.get_state()
        original = state.avg_seconds
        try:
            state.avg_seconds = 6.0
            total_min, per_scene_min, backend = _estimate_run(_EstimateCount(100), None)
            assert per_scene_min == pytest.approx(0.1)
            assert total_min == pytest.approx(10.0)
            assert backend == "CPU"
        finally:
            state.avg_seconds = original

    def test_estimate_falls_back_to_backend_default(self):
        from converter import generator_runner as gr
        from ui_generator import _estimate_run, CPU_PER_SCENE_MIN, GPU_PER_SCENE_MIN
        from app import _EstimateCount

        state = gr.get_state()
        original = state.avg_seconds
        try:
            state.avg_seconds = 0.0
            total_min, per_scene_min, backend = _estimate_run(_EstimateCount(10), None)
            assert per_scene_min == CPU_PER_SCENE_MIN
            assert total_min == pytest.approx(10 * CPU_PER_SCENE_MIN)
        finally:
            state.avg_seconds = original


class TestConverterNamingFromContent:
    """Junk input names (TXT file stems) must not become the name theme (user report)."""

    RESPONSE = (
        "NAME: 001_x\n"
        "ROLE: man\n"
        "ACTION: staring in pain, bleeding\n"
        "PLACE: war-torn wasteland\n"
        "POSITIVE: {prompt}, man in torn clothing, exposed skin from below, direct eye contact with viewer, "
        "staring with intense pain and suffering, surrounded by ruins and debris, soft cinematic light from above, "
        "in the foreground, medium shot, dramatic shadows\n"
        "NEGATIVE: lowres, blurry, bad anatomy, watermark, text, signature, worst quality, deformed"
    )

    def _convert(self, name):
        from converter.pipeline import process_scene
        from converter.schema import InputScene

        class _Client:
            def get_current_model(self):
                return "m"

            async def chat_completion(self, **kwargs):
                return self.response

        client = _Client()
        client.response = self.RESPONSE
        scene = InputScene(name=name, prompt="junk source tags, (a man:1.2), blood, sweat", negative_prompt="")
        return asyncio.run(process_scene(scene, client, "SYS", 13))

    def test_file_stem_does_not_leak_into_name(self):
        result = self._convert("civitai_prompt_pos_20")
        # The theme comes from the parsed content (place/action), not the file stem.
        assert "civitai" not in result.name
        assert not result.name.startswith("0014_civitai")
        assert check_name_pattern(result.name), result.name

    def test_canonical_input_name_is_preserved(self):
        result = self._convert("0012_nightshift_office_desk_lean")
        assert result.name == "0012_nightshift_office_desk_lean"

    def test_male_identity_words_are_subject_slot_only(self):
        from converter.rules import is_banned_token, is_subject_identity_word

        # Not globally banned: secondary characters are legitimate content.
        for token in ("man", "men", "male", "boy", "guy"):
            assert not is_banned_token(token), token
        # But the subject slot must not name a person.
        for token in ("man", "men", "male", "boy", "guy", "woman", "girl", "1girl"):
            assert is_subject_identity_word(token), token
        # Whole-word matching: these must stay legal.
        for token in ("policeman", "manual", "manor", "spokesman"):
            assert not is_subject_identity_word(token), token

    def test_male_identity_removed_from_positive(self):
        result = self._convert("civitai_prompt_pos_20")
        # {prompt} supplies the subject; 'man in torn clothing' must not bake
        # 'man' into the description.
        assert "man" not in result.positive.lower().replace("{prompt}, ", "", 1).split(",")[0]
        assert "in torn clothing" in result.positive

    def test_secondary_character_is_preserved(self):
        from converter.preprocessing import sanitize_positive

        text = (
            "{prompt}, nurse checking a chart, a man in casual outfit sitting on a bench "
            "on background, direct eye contact with viewer, in the foreground, medium shot"
        )
        cleaned, removed = sanitize_positive(text)
        assert "a man in casual outfit sitting on a bench" in cleaned
        assert removed == 0

    def test_subject_slot_cleanup_variants(self):
        from converter.preprocessing import sanitize_positive

        # Identity word alone in the first segment -> segment dropped.
        cleaned, _ = sanitize_positive("{prompt}, man, in torn clothing, medium shot")
        assert cleaned.startswith("{prompt}, in torn clothing")

        # Dangling article before a preposition is dropped too.
        cleaned, _ = sanitize_positive("{prompt}, a man in torn clothing, medium shot")
        assert cleaned.startswith("{prompt}, in torn clothing")

        # Identity phrase as the whole first segment with more segments after.
        cleaned, _ = sanitize_positive("{prompt}, woman dancing, park at noon, medium shot")
        assert "woman" not in cleaned
        assert "dancing" in cleaned

        # No placeholder -> no-op.
        text = "man walking a dog"
        assert sanitize_positive(text)[0] == text


class TestSubjectAppearanceZone:
    """Appearance words are stripped from the subject zone, kept for secondary characters."""

    def test_subject_looks_across_segments_stripped(self):
        from converter.preprocessing import sanitize_positive

        text = (
            "{prompt}, woman in a red dress, blonde hair, slim figure, dancing in the kitchen, "
            "daylight from the window, direct eye contact with viewer, in the foreground, medium shot"
        )
        cleaned, removed = sanitize_positive(text)
        assert "blonde" not in cleaned
        assert "slim" not in cleaned
        assert "woman" not in cleaned
        assert "in a red dress" in cleaned
        assert "dancing in the kitchen" in cleaned
        assert removed >= 3

    def test_secondary_character_keeps_appearance(self):
        from converter.preprocessing import sanitize_positive

        text = (
            "{prompt}, nurse checking a chart, a blonde with a rifle standing on background, "
            "an old house behind her, direct eye contact with viewer, in the foreground, medium shot"
        )
        cleaned, removed = sanitize_positive(text)
        assert "a blonde with a rifle standing on background" in cleaned
        assert "an old house behind her" in cleaned
        assert removed == 0

    def test_secondary_blonde_not_mangled(self):
        from converter.preprocessing import sanitize_positive

        cleaned, _ = sanitize_positive(
            "{prompt}, a beautiful dress on display, a blonde woman looking at it on background, medium shot"
        )
        assert "a blonde woman looking at it on background" in cleaned

    def test_appearance_words_not_in_names(self):
        from converter.rules import is_subject_word
        from converter.slot_dedup import SceneSlots, name_theme_from_slots

        assert is_subject_word("blonde")
        assert is_subject_word("slim")
        assert not is_subject_word("ward")

        slots = SceneSlots(role="blonde", place="wasteland", action="staring in pain")
        theme = name_theme_from_slots(slots, "{prompt}, blonde staring in the wasteland")
        assert "blonde" not in theme
        assert theme == "wasteland_staring_pain" or "wasteland" in theme
