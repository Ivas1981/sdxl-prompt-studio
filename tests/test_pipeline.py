import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import streamlit as st

OUTPUT_FIELDS = {"name", "prompt", "negative_prompt"}
INTERNAL_FIELDS = {"name", "positive", "negative"}

from converter.rules import (
    check_name_pattern,
)
from converter.schema import InputScene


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

            from converter.writer import read_output

            data = read_output("outputs/generated.json")
            assert len(data) == 11
            assert data[-1]["name"].startswith("0011_"), data[-1]["name"]
        finally:
            gr.reset()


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


class TestConversionAggregates:
    """LoRA/failed_checks metrics come from the worker, not the output file (audit 2.1)."""

    def test_conversion_aggregates_lora_and_failed_checks(self, tmp_path, monkeypatch):
        from converter import generator_runner as gr
        from converter import writer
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

        from converter.writer import read_output

        data = read_output("outputs/conc_test.json")
        assert [d["name"] for d in data] == [r.name for r in results]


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
        from ui_generator import _estimate_run, CPU_PER_SCENE_MIN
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
