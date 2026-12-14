"""Regression tests for the P0 fixes from audit1.md (1.1-1.8)."""

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# 1.1 Editor reprocess worker
# ---------------------------------------------------------------------------

class TestEditorReprocessWorker:
    def _item(self):
        return {
            "index": 0,
            "name": "0001_nurse_clinic_standing",
            "positive": "{prompt}, nurse standing in a clinic",
            "negative": "lowres, blurry, bad anatomy",
        }

    def test_worker_passes_profile_dict_and_clears_running(self, monkeypatch):
        import ui_editor
        from converter.schema import OutputScene

        captured = {}

        def fake_finalize(positive, negative, profile, **kwargs):
            captured["profile"] = profile
            return positive, negative

        async def fake_refine(scene, *args, **kwargs):
            return OutputScene(
                name=scene.name,
                positive=(
                    "{prompt}, nurse, wearing a white uniform dress, standing in a "
                    "bright clinic, direct eye contact with viewer, in the foreground, "
                    "medium shot, photorealistic"
                ),
                negative="lowres, blurry, bad anatomy, watermark, text, signature",
            )

        class FakeClient:
            def ensure_model_loaded(self, model, preset):
                return True

        monkeypatch.setattr("converter.layer_repair.finalize_scene", fake_finalize)
        monkeypatch.setattr("converter.pipeline.refine_scene", fake_refine)

        token = int(ui_editor._JOB.get("token", 0)) + 1
        ui_editor._JOB.update(
            {
                "running": True,
                "done": 0,
                "total": 1,
                "error": None,
                "namespace": "file:a",
                "token": token,
            }
        )
        ui_editor._PENDING.clear()

        job = {
            "client": FakeClient(),
            "model": "m",
            "preset": {},
            "comment": "",
            "profile_id": "photoreal",
            "namespace": "file:a",
            "token": token,
            "payload": [self._item()],
        }
        ui_editor._reprocess_worker(job)

        assert ui_editor._JOB["running"] is False
        assert ui_editor._JOB["error"] is None
        assert isinstance(captured.get("profile"), dict)
        assert len(ui_editor._PENDING) == 1
        diff = ui_editor._PENDING[0]
        assert diff["namespace"] == "file:a"
        assert diff["new_positive"]

    def test_worker_failure_sets_error_and_stops_running(self, monkeypatch):
        import ui_editor

        class FakeClient:
            def ensure_model_loaded(self, model, preset):
                raise RuntimeError("load failed")

        token = int(ui_editor._JOB.get("token", 0)) + 1
        ui_editor._JOB.update(
            {
                "running": True,
                "done": 0,
                "total": 1,
                "error": None,
                "namespace": "file:a",
                "token": token,
            }
        )
        job = {
            "client": FakeClient(),
            "model": "m",
            "preset": {},
            "comment": "",
            "profile_id": "photoreal",
            "namespace": "file:a",
            "token": token,
            "payload": [self._item()],
        }
        ui_editor._reprocess_worker(job)
        assert ui_editor._JOB["running"] is False
        assert "load failed" in (ui_editor._JOB["error"] or "")


# ---------------------------------------------------------------------------
# 1.2 Chat regeneration
# ---------------------------------------------------------------------------

class TestChatRegenerate:
    def _reset_job(self):
        import ui_chat

        ui_chat._clear_job()
        ui_chat._CHAT_JOB.update(
            {"running": False, "loading": False, "done": False, "committed": False}
        )

    def test_failed_regeneration_restores_history_and_does_not_restart(
        self, monkeypatch
    ):
        import streamlit as st
        import ui_chat

        self._reset_job()
        old_stats = {"tokens": 5, "elapsed": 1.0, "tokens_per_second": 5.0}
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "old answer"},
        ]
        st.session_state.chat_messages = [dict(m) for m in history]
        st.session_state.chat_stats = old_stats
        st.session_state.client = object()
        st.session_state.model = "m"

        started = []
        monkeypatch.setattr(
            ui_chat,
            "_start_generation_job",
            lambda client, model: started.append((client, model)),
        )
        monkeypatch.setattr(ui_chat.st, "error", lambda *a, **k: None)
        monkeypatch.setattr(ui_chat.st, "rerun", lambda *a, **k: None)

        ui_chat._regenerate_last()
        assert len(started) == 1
        assert st.session_state.chat_messages == [dict(history[0])]

        # Simulate the worker failing.
        ui_chat._CHAT_JOB.update(
            {
                "running": False,
                "loading": False,
                "done": True,
                "committed": False,
                "error": "boom",
                "buffer": "",
                "stats": {},
            }
        )
        ui_chat._commit_finished_job()

        assert st.session_state.chat_messages == [dict(m) for m in history]
        assert st.session_state.chat_stats == old_stats
        assert ui_chat._CHAT_JOB["done"] is False

        started.clear()
        ui_chat._render_pending()
        assert started == []

    def test_missing_model_leaves_history_untouched(self, monkeypatch):
        import streamlit as st
        import ui_chat

        self._reset_job()
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "old answer"},
        ]
        st.session_state.chat_messages = [dict(m) for m in history]
        st.session_state.client = None
        st.session_state.model = ""
        monkeypatch.setattr(ui_chat.st, "error", lambda *a, **k: None)

        ui_chat._regenerate_last()
        assert st.session_state.chat_messages == [dict(m) for m in history]


# ---------------------------------------------------------------------------
# 1.3 Converter exposure-area repeat
# ---------------------------------------------------------------------------

_POSITIVE_REPEAT = (
    "{prompt}, nurse, wearing a white uniform dress with one breast exposed, "
    "standing beside a wooden desk in a bright clinic, clean medical cabinets "
    "along the back wall, pale blue curtains beside the examination table, a "
    "stethoscope resting on a folded chart, direct eye contact with viewer, "
    "soft window light from the right, in the foreground, medium shot, photorealistic"
)
_NEGATIVE_GOOD = (
    "lowres, blurry, bad anatomy, watermark, text, signature, worst quality, "
    "deformed, anime, illustration"
)


class TestConverterExposureArea:
    def test_exposure_repeat_violation_type_exists(self):
        from converter.schema import ViolationType

        assert ViolationType.EXPOSURE_REPEAT.value == "exposure_repeat"

    def test_verify_scene_reports_repeat(self):
        from converter.rules import verify_scene
        from converter.schema import ViolationType

        result = verify_scene(
            {"name": "0002_nurse_clinic_standing", "positive": _POSITIVE_REPEAT},
            used_exposure_areas={"breasts"},
        )
        assert ViolationType.EXPOSURE_REPEAT in result.violations

    def test_filter_reask_drops_exposure_repeat_when_disabled(self):
        from converter.pipeline import _filter_reask_violations
        from converter.schema import RuleViolations, ViolationType

        violations = RuleViolations()
        violations.add(ViolationType.EXPOSURE_REPEAT, "repeat")
        assert _filter_reask_violations(
            violations, True, True, False, True
        ).violations == []

        violations2 = RuleViolations()
        violations2.add(ViolationType.EXPOSURE_REPEAT, "repeat")
        assert _filter_reask_violations(
            violations2, True, True, True, True
        ).violations == [ViolationType.EXPOSURE_REPEAT]

    def _run_pipeline(self, tmp_path, monkeypatch, reask_exposure_area):
        from converter.pipeline import process_scenes
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        outputs = Path("outputs")
        outputs.mkdir(exist_ok=True)
        existing = [
            {
                "name": "0001_nurse_clinic_standing",
                "prompt": _POSITIVE_REPEAT,
                "negative_prompt": _NEGATIVE_GOOD,
            }
        ]
        (outputs / "out.json").write_text(
            json.dumps(existing, ensure_ascii=False), encoding="utf-8"
        )

        calls = []

        class FakeClient:
            async def chat_completion(self, **kwargs):
                calls.append(kwargs)
                return (
                    "NAME: 0002_nurse_clinic_standing\n"
                    "ROLE: nurse\n"
                    "WORLD: modern\n"
                    "ACTION: standing\n"
                    "PLACE: clinic\n"
                    f"POSITIVE: {_POSITIVE_REPEAT}\n"
                    f"NEGATIVE: {_NEGATIVE_GOOD}\n"
                )

        scene = InputScene(
            name="0002_nurse_clinic_standing",
            prompt="a nurse standing in a clinic",
            negative_prompt="lowres, blurry",
        )
        results = asyncio.run(
            process_scenes(
                [scene],
                "out.json",
                "",
                "photoreal",
                FakeClient(),
                {},
                "m",
                reask_exposure_area=reask_exposure_area,
                reask_outfit=False,
            )
        )
        return results, calls

    def test_toggle_on_reasks_repeated_area(self, tmp_path, monkeypatch):
        results, calls = self._run_pipeline(
            tmp_path, monkeypatch, reask_exposure_area=True
        )
        assert len(results) == 1
        assert len(calls) > 1

    def test_toggle_off_accepts_without_reask(self, tmp_path, monkeypatch):
        results, calls = self._run_pipeline(
            tmp_path, monkeypatch, reask_exposure_area=False
        )
        assert len(results) == 1
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# 1.4 Negative contradiction repairs
# ---------------------------------------------------------------------------

class TestNegativeContradictions:
    def test_text_survives_texture_and_clothed_survives_unclothed(self):
        from converter.layer_repair import remove_negative_contradictions

        out = remove_negative_contradictions(
            "lowres, text, blurry, clothed",
            "{prompt}, a texture wall, an unclothed figure",
        )
        tags = [t.strip().lower() for t in out.split(",")]
        assert "text" in tags
        assert "clothed" in tags

    def test_finalize_keeps_clothed_and_fabric(self):
        from converter.layer_repair import finalize_scene
        from converter.rules import verify_scene

        profile = {"id": "nsfw", "style": "photorealistic"}
        positive = (
            "{prompt}, nude figure with exposed breasts, direct eye contact with "
            "viewer, in a room with fabric drapes, soft window light, in the "
            "foreground, medium shot, photorealistic"
        )
        negative = (
            "lowres, blurry, bad anatomy, watermark, text, signature, "
            "worst quality, deformed"
        )
        pos, neg = finalize_scene(positive, negative, profile)
        tags = [t.strip().lower() for t in neg.split(",")]
        assert "clothed" in tags
        assert "fabric" in tags
        violations = verify_scene({"name": "0001_x", "positive": pos, "negative": neg})
        assert "negative_template" not in {v.value for v in violations.violations}


# ---------------------------------------------------------------------------
# 1.5 slots_from_name with two-word names
# ---------------------------------------------------------------------------

class TestSlotsFromName:
    def test_two_word_name_has_place_and_is_complete(self):
        from converter.slot_dedup import slots_from_name

        slots = slots_from_name("0007_maid_kitchen")
        assert slots.role == "maid"
        assert slots.place == "kitchen"
        assert slots.is_complete()

    def test_continue_dedup_sees_two_word_scene(self):
        from converter.slot_dedup import SceneSlots, SlotLedger

        ledger = SlotLedger(output_name="x")
        ledger.load(fallback_names=["0007_maid_kitchen"])
        candidate = SceneSlots(role="maid", action="kitchen", place="kitchen")
        assert ledger.find_duplicate(candidate) == "0007_maid_kitchen"


# ---------------------------------------------------------------------------
# 1.6 Empty LLM answer
# ---------------------------------------------------------------------------

class TestEmptyAnswer:
    def test_repair_positive_layers_empty_stays_empty(self):
        from converter.layer_repair import repair_positive_layers

        profile = {"id": "nsfw", "style": "photorealistic"}
        assert repair_positive_layers("", profile) == ""
        assert repair_positive_layers("{prompt}, ", profile) == ""

    def test_finalize_scene_empty_stays_empty(self):
        from converter.layer_repair import finalize_scene

        profile = {"id": "photoreal", "style": "photorealistic"}
        assert finalize_scene("", "", profile) == ("", "")

    def test_pipeline_empty_response_does_not_create_synthetic_scene(
        self, tmp_path, monkeypatch
    ):
        from converter.pipeline import process_scenes
        from converter.schema import InputScene

        monkeypatch.chdir(tmp_path)
        Path("outputs").mkdir(exist_ok=True)

        class FakeClient:
            async def chat_completion(self, **kwargs):
                return ""

        scene = InputScene(name="0001_nurse_clinic_standing", prompt="a nurse")
        results = asyncio.run(
            process_scenes(
                [scene],
                "empty.json",
                "",
                "photoreal",
                FakeClient(),
                {},
                "m",
            )
        )
        assert len(results) == 1
        assert results[0].positive == ""
        data = json.loads(
            Path("outputs/empty.json").read_text(encoding="utf-8")
        )
        assert data[-1]["prompt"] == ""


# ---------------------------------------------------------------------------
# 1.7 Generator reset stops the old worker
# ---------------------------------------------------------------------------

class TestGeneratorReset:
    def test_reset_stops_active_worker_before_new_state(self, tmp_path, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        from converter import generator_runner as gr

        monkeypatch.chdir(tmp_path)
        Path("outputs").mkdir(exist_ok=True)
        executor = ThreadPoolExecutor(max_workers=1)
        monkeypatch.setattr(gr, "_executor", executor)
        monkeypatch.setattr(gr, "RESET_TIMEOUT", 10.0)

        entered = threading.Event()

        class FakeClient:
            def get_loaded_models(self):
                return [{"id": "m", "instance_id": "1"}]

            def get_current_model(self):
                return "m"

            async def chat_completion(self, **kwargs):
                entered.set()
                while not gr.should_stop():
                    await asyncio.sleep(0.01)
                return ""

        gr.reset()
        config = gr.GeneratorConfig(
            count=1,
            model="m",
            profile="photoreal",
            output_name="reset_test.json",
            preset={},
        )
        assert gr.start_generation(config, FakeClient()) is True
        assert entered.wait(timeout=5.0)
        old_future = gr._future
        assert old_future is not None

        assert gr.reset(timeout=10.0) is True
        assert old_future.done()
        state = gr.get_state()
        assert state.running is False
        assert state.done is False
        assert gr._future is None
        assert gr.should_stop() is False
        executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 1.8 Pending diffs are scoped to the open file
# ---------------------------------------------------------------------------

class TestEditorPendingNamespace:
    def test_source_reset_clears_pending(self):
        import ui_editor

        ui_editor._PENDING.append(
            {
                "index": 0,
                "old_name": "0001_a",
                "new_name": "0001_a",
                "old_positive": "old",
                "new_positive": "new",
                "old_negative": "",
                "new_negative": "",
                "violations_after": [],
                "error": None,
                "namespace": "file:a",
            }
        )
        ui_editor._JOB.update({"running": True, "done": 1, "token": 7})
        ui_editor._reset_reprocess_state("file:b")
        assert ui_editor._PENDING == []
        assert ui_editor._JOB["running"] is False
        assert ui_editor._JOB["namespace"] == "file:b"
        assert ui_editor._JOB["token"] == 8

    def test_foreign_diff_cannot_be_applied(self):
        import ui_editor
        from converter.schema import OutputScene

        scenes = [OutputScene(name="0001_a", positive="old", negative="")]
        ui_editor._PENDING[:] = [
            {
                "index": 0,
                "old_name": "0001_a",
                "new_name": "0001_b",
                "old_positive": "old",
                "new_positive": "new",
                "old_negative": "",
                "new_negative": "",
                "violations_after": [],
                "error": None,
                "namespace": "file:a",
            }
        ]
        ui_editor._accept_diff(scenes, 0, "file:b")
        assert scenes[0].positive == "old"
        assert ui_editor._PENDING == []
