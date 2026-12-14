"""Regression tests for the P3 features (stage 4)."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


class TestJournalAndMeta:
    def test_journal_merges_until_compaction(self, tmp_path):
        import converter.writer as writer
        from converter.schema import OutputScene

        target = tmp_path / "out.json"
        for i in range(1, 4):
            writer.append_scene_to_output(
                OutputScene(name=f"000{i}_x", positive="{prompt}, x", negative="lowres"),
                str(target),
            )
        # Base file holds the first compacted scene only; journal adds the rest.
        assert len(json.loads(target.read_text(encoding="utf-8"))) == 1
        assert len(writer.read_output(target)) == 3
        assert writer._journal_path(target).exists()

        for i in range(4, writer.JOURNAL_COMPACT_EVERY + 2):
            writer.append_scene_to_output(
                OutputScene(name=f"{i:03d}_x", positive="{prompt}, x", negative="lowres"),
                str(target),
            )
        assert not writer._journal_path(target).exists()
        assert len(writer.read_output(target)) == writer.JOURNAL_COMPACT_EVERY + 1

    def test_partial_last_journal_line_is_ignored(self, tmp_path):
        import converter.writer as writer
        from converter.schema import OutputScene

        target = tmp_path / "out.json"
        writer.append_scene_to_output(
            OutputScene(name="001_x", positive="{prompt}, x", negative="lowres"),
            str(target),
        )
        writer.append_scene_to_output(
            OutputScene(name="002_y", positive="{prompt}, y", negative="lowres"),
            str(target),
        )
        journal = writer._journal_path(target)
        with open(journal, "a", encoding="utf-8") as handle:
            handle.write('{"name": "broken"')
        rows = writer.read_output(target)
        assert [r["name"] for r in rows] == ["001_x", "002_y"]

    def test_meta_sidecar_keeps_source_and_schema_version(self, tmp_path):
        import converter.writer as writer
        from converter.schema import OutputScene

        target = tmp_path / "out.json"
        scene = OutputScene(
            name="001_x",
            positive="{prompt}, x",
            negative="lowres",
            _source={"index": 0, "dropped_lora_count": 2},
            failed_checks=True,
        )
        writer.append_scene_to_output(scene, str(target))
        meta = writer.read_scene_meta(target)
        assert meta["schema_version"] == writer.META_SCHEMA_VERSION
        assert meta["scenes"][0]["_source"]["dropped_lora_count"] == 2
        assert meta["scenes"][0]["failed_checks"] is True

    def test_reset_removes_journal_and_meta(self, tmp_path, monkeypatch):
        import converter.writer as writer
        from converter.schema import OutputScene

        monkeypatch.chdir(tmp_path)
        writer.OUTPUTS_DIR = Path("outputs")
        target = Path("outputs/run.json")
        writer.append_scene_to_output(
            OutputScene(name="001_x", positive="{prompt}, x", negative="lowres"),
            str(target),
        )
        writer.append_scene_to_output(
            OutputScene(name="002_y", positive="{prompt}, y", negative="lowres"),
            str(target),
        )
        writer.reset_output("run.json")
        assert not writer._journal_path(target).exists()
        assert not writer._meta_path(target).exists()
        assert writer.read_output(target) == []


class TestClientCacheAndLoop:
    def test_native_models_cached_and_invalidated(self):
        from converter.llm_client import LMStudioClient

        client = LMStudioClient(base_url="http://localhost:1234", api_key="")
        calls = {"get": 0}

        class FakeResponse:
            status_code = 200

            def json(self):
                return {"models": [{"key": "model-a"}]}

        def fake_get(*args, **kwargs):
            calls["get"] += 1
            return FakeResponse()

        client._http = SimpleNamespace(get=fake_get, post=lambda *a, **k: FakeResponse())
        assert client._get_all_native_models()[0]["id"] == "model-a"
        assert client._get_all_native_models()[0]["id"] == "model-a"
        assert calls["get"] == 1
        client._invalidate_native_cache()
        client._get_all_native_models()
        assert calls["get"] == 2

    def test_async_runner_reuses_thread_loop(self):
        from converter import async_runner

        async def value():
            return 42

        assert async_runner.run(value()) == 42
        first_loop = async_runner.get_loop()
        assert async_runner.run(value()) == 42
        assert async_runner.get_loop() is first_loop
        async_runner.close_thread_loop()
        assert async_runner.get_loop() is not first_loop


class TestLowVramWarning:
    def test_context_warning_threshold(self):
        import app

        assert app._context_warning("4096") is None
        warning = app._context_warning("8192")
        assert warning and "4096" in warning
        assert app._context_warning("bad") is None


class TestSlotLedgerVersion:
    def test_slots_sidecar_has_schema_version(self, tmp_path, monkeypatch):
        from converter.slot_dedup import SceneSlots, SlotLedger

        monkeypatch.chdir(tmp_path)
        Path("outputs").mkdir()
        ledger = SlotLedger(output_name="x.json")
        ledger.add(SceneSlots(name="001_a", role="nurse", action="standing", place="clinic"))
        ledger.save()
        data = json.loads(ledger.slots_path.read_text(encoding="utf-8"))
        assert data["schema_version"] == 1


class TestClipTokens:
    def test_count_and_chunks(self):
        from converter.clip_tokens import count_tokens, split_chunks, token_stats

        assert count_tokens("a b c") == 3
        text = " ".join(f"w{i}" for i in range(160))
        chunks = split_chunks(text)
        assert len(chunks) == 3
        stats = token_stats(text)
        assert stats["tokens"] == 160
        assert stats["chunks"] == 3


class TestImageBackends:
    def test_substitute_subject(self):
        from converter.image_backends import substitute_subject

        assert substitute_subject("{prompt}, nurse in clinic", "a tall woman") == (
            "a tall woman, nurse in clinic"
        )
        assert substitute_subject("{prompt}, nurse", "") == "{prompt}, nurse"

    def test_automatic1111_saves_png(self, tmp_path, monkeypatch):
        from converter import image_backends

        png = b"\x89PNG\r\n\x1a\nfake"
        payload = {"images": [base64.b64encode(png).decode("ascii")]}
        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return payload

        def fake_post(url, json=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            return FakeResponse()

        monkeypatch.setattr(image_backends.httpx, "post", fake_post)
        path = image_backends.generate_automatic1111(
            "http://127.0.0.1:7860",
            "{prompt}, nurse in clinic",
            subject="a woman",
            output_dir=tmp_path,
            filename="scene",
        )
        assert Path(path).read_bytes() == png
        assert captured["url"].endswith("/sdapi/v1/txt2img")
        assert captured["json"]["prompt"] == "a woman, nurse in clinic"

    def test_comfyui_submits_and_downloads(self, tmp_path, monkeypatch):
        from converter import image_backends

        png = b"\x89PNG\r\n\x1a\ncomfy"
        calls = []

        class FakeResponse:
            def __init__(self, data=None, content=b""):
                self._data = data
                self.content = content

            def raise_for_status(self):
                pass

            def json(self):
                return self._data

        def fake_post(url, json=None, timeout=None):
            calls.append(("post", url, json))
            return FakeResponse({"prompt_id": "p1"})

        def fake_get(url, params=None, timeout=None):
            calls.append(("get", url, params))
            if "/history/" in url:
                return FakeResponse({
                    "p1": {"outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}}}
                })
            return FakeResponse(content=png)

        monkeypatch.setattr(image_backends.httpx, "post", fake_post)
        monkeypatch.setattr(image_backends.httpx, "get", fake_get)
        workflow = {"3": {"inputs": {"text": "{{PROMPT}} | {{NEGATIVE}}", "seed": 1}}}
        path = image_backends.generate_comfyui(
            "http://127.0.0.1:8188",
            workflow,
            "positive text",
            "negative text",
            output_dir=tmp_path,
            filename="comfy",
        )
        assert Path(path).read_bytes() == png
        submitted = calls[0][2]["prompt"]["3"]["inputs"]["text"]
        assert submitted == "positive text | negative text"

    def test_comfyui_requires_placeholder(self):
        from converter.image_backends import generate_comfyui

        with pytest.raises(ValueError):
            generate_comfyui("http://x", {"1": {"inputs": {}}}, "p")


class TestFeatureLibraries:
    def test_lora_registry_crud_and_triggers(self, tmp_path):
        from converter import lora_registry

        path = tmp_path / "loras.json"
        lora_registry.add_lora("style_a", ["styleA", "blue"], registry_path=path, weight=0.7)
        lora_registry.add_lora("style_a", ["styleA", "cyan"], registry_path=path, weight=0.6)
        assert len(lora_registry.load_registry(path)["loras"]) == 1
        assert lora_registry.get_lora("style_a", path)["triggers"] == ["styleA", "cyan"]
        out = lora_registry.apply_triggers("{prompt}, nurse, stylea", ["styleA", "cyan"])
        assert out == "{prompt}, nurse, stylea, cyan"
        assert lora_registry.remove_lora("style_a", path) is True
        assert lora_registry.remove_lora("style_a", path) is False

    def test_subject_presets_versioning(self, tmp_path):
        from converter import subject_presets

        path = tmp_path / "subjects.json"
        data = subject_presets.load_presets(path)
        assert data["presets"]
        saved = subject_presets.save_presets(data, path)
        assert saved["revision"] == 1
        subject_presets.add_preset("nurse", "Nurse", "a nurse in scrubs", path=path)
        loaded = subject_presets.load_presets(path)
        assert loaded["revision"] == 2
        assert loaded["history"]
        assert subject_presets.get_preset("nurse", path)["subject"] == "a nurse in scrubs"

    def test_prompt_history_skips_identical_and_filters(self, tmp_path):
        from converter import prompt_history

        path = tmp_path / "history.json"
        first = prompt_history.record_snapshot("base_system", "v1", path=path)
        assert first is not None
        assert prompt_history.record_snapshot("base_system", "v1", path=path) is None
        prompt_history.record_snapshot("generator", "g1", path=path)
        assert len(prompt_history.list_snapshots(path=path)) == 2
        assert len(prompt_history.list_snapshots(kind="generator", path=path)) == 1


class TestSemanticDedup:
    def test_reordered_text_is_similar(self):
        from converter.semantic_dedup import semantic_similarity

        assert semantic_similarity(
            "night shift office worker", "office worker night shift"
        ) > 0.85
        assert semantic_similarity(
            "leaning over a desk", "sleeping on the keyboard"
        ) < 0.5


class TestCsvExport:
    def test_export_subset_csv(self, tmp_path):
        import csv

        from converter.editor_logic import export_subset
        from converter.schema import OutputScene

        scenes = [
            OutputScene(name="0001_a", positive="{prompt}, x", negative="lowres"),
            OutputScene(name="0002_b", positive="{prompt}, y", negative="blurry"),
        ]
        out = tmp_path / "export.csv"
        export_subset(scenes, str(out), "csv")
        rows = list(csv.DictReader(out.read_text(encoding="utf-8").splitlines()))
        assert [r["name"] for r in rows] == ["0001_a", "0002_b"]
        assert rows[0]["positive"] == "{prompt}, x"


class TestRussianEyeContact:
    def test_russian_gaze_pattern(self):
        from converter.rules import check_eye_contact

        assert check_eye_contact("{prompt}, смотрит прямо в камеру")
        assert check_eye_contact("{prompt}, взгляд в камеру")


class TestEditorExtras:
    def test_positive_only_export(self, tmp_path):
        from converter.editor_logic import export_subset
        from converter.schema import OutputScene

        out = tmp_path / "pos.txt"
        export_subset(
            [
                OutputScene(name="0001_a", positive="{prompt}, one", negative="lowres"),
                OutputScene(name="0002_b", positive="{prompt}, two", negative="lowres"),
            ],
            str(out),
            "positive",
        )
        assert out.read_text(encoding="utf-8").splitlines() == [
            "{prompt}, one",
            "{prompt}, two",
        ]

    def test_dry_run_reports_without_llm(self):
        from converter.editor_logic import dry_run_scenes
        from converter.schema import OutputScene

        rows = dry_run_scenes(
            [OutputScene(name="bad", positive="{prompt}, x", negative="lowres")]
        )
        assert rows[0]["index"] == 0
        assert rows[0]["blocking"]

    def test_reprocess_stop_sets_event(self):
        import threading

        import ui_editor

        event = threading.Event()
        ui_editor._JOB["stop_event"] = event
        assert ui_editor._request_reprocess_stop() is True
        assert event.is_set()
        ui_editor._JOB["stop_event"] = None
        assert ui_editor._request_reprocess_stop() is False


class TestRestApi:
    def test_validate_scenes(self):
        from converter.rest_api import validate_scenes

        result = validate_scenes(
            [{"name": "bad", "positive": "{prompt}, x", "negative": "lowres"}]
        )
        assert result["count"] == 1
        assert "placeholder_start" in result["scenes"][0]["blocking"] or result["scenes"][0]["blocking"]

    def test_http_health_and_validate(self):
        import json
        import threading
        import urllib.request

        from converter.rest_api import make_server

        server = make_server("127.0.0.1", 0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                assert json.loads(resp.read())["status"] == "ok"
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/validate",
                data=json.dumps([{"name": "x", "positive": "{prompt}, a", "negative": "lowres"}]).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            assert data["count"] == 1
        finally:
            server.shutdown()
            server.server_close()


class TestEvalMatrixFile:
    def test_build_runs(self):
        import importlib.util

        path = Path("tools/eval_matrix.py").resolve()
        spec = importlib.util.spec_from_file_location("eval_matrix_mod", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        runs = module.build_runs(["m1"], ["0.2", "0.5"], ["soft", "strict"], "t")
        assert [r["layer_mode"] for r in runs] == ["soft", "strict", "soft", "strict"]
        assert all(r["tag"].startswith("t_m1_") for r in runs)


class TestEvalMatrix:
    def test_matrix_helpers(self):
        import importlib.util

        path = Path("tools/eval_prompt.py").resolve()
        spec = importlib.util.spec_from_file_location("eval_prompt_matrix", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        runs = module.matrix_runs("a,b", "0.2,0.7", "base", None)
        assert runs == [("a", "0.2"), ("a", "0.7"), ("b", "0.2"), ("b", "0.7")]
        assert module.strip_matrix_flags(
            ["--count", "5", "--models", "a,b", "--temperatures=0.2", "--tag", "x"]
        ) == ["--count", "5", "--tag", "x"]
