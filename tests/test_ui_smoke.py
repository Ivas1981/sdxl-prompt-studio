from pathlib import Path

import pytest

PAGES = ["Генератор сцен", "Чат", "Редактор", "Правила", "Настройки"]


def test_app_renders_all_pages_without_exception():
    app_test = pytest.importorskip("streamlit.testing.v1")
    AppTest = app_test.AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    for page in PAGES:
        at.radio(key="active_page").set_value(page).run()
        assert not at.exception, f"{page}: {[str(e) for e in at.exception]}"