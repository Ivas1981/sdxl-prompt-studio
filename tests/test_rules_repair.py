import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


OUTPUT_FIELDS = {"name", "prompt", "negative_prompt"}
INTERNAL_FIELDS = {"name", "positive", "negative"}

from converter.rules import (
    check_banned_words,
    check_placeholder_start,
    check_name_pattern,
    check_prompt_length,
    check_negative_length,
    description_length,
    LIMITS,
)
from converter.preprocessing import remove_lora_tags, ensure_placeholder_start, sanitize_negative, force_placeholder_start, sanitize_positive
from converter.schema import OutputScene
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
