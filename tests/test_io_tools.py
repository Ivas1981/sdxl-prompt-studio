import asyncio
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

OUTPUT_FIELDS = {"name", "prompt", "negative_prompt"}
INTERNAL_FIELDS = {"name", "positive", "negative"}

from converter.rules import (
    check_name_pattern,
)
from converter.schema import OutputScene, InputScene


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


class TestCleanOutput:
    def test_model_dump_excludes_internal_fields(self):
        from converter.schema import OutputScene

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
        from converter.schema import OutputScene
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

        from converter.writer import read_output

        existing = read_output("outputs/run.json")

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
                "overlay_position": "end",
                "profile_contract_line": False,
            },
            0.25,
        )
        assert cfg == "temp 0.25 overlay_position+profile_contract_line"

    def test_baseline_config_when_no_flag_is_on(self):
        module = self._import()
        cfg = module._cfg({}, None)
        assert cfg == "temp 0.2 baseline"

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
            "overlay_position": "start",
            "profile_contract_line": True,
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
            "overlay_position": "end",
            "profile_contract_line": False,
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
        assert prompt_tweaks.get("overlay_position") == "start"
        assert prompt_tweaks.get("profile_contract_line") is True


class TestProgressPruning:
    """Done progress records are pruned to a bounded newest window (audit 4.4)."""

    def test_old_done_records_pruned(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.writer import save_progress, load_progress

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
