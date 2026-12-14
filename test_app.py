"""Drives the real Streamlit script headlessly (offline: fake embedder + fake LLM)."""
from pathlib import Path

import pytest
from conftest import FakeLLM, HashEmbedder
from streamlit.testing.v1 import AppTest

import rag
import rag.pipeline


ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(rag.pipeline, "SentenceTransformerEmbedder", HashEmbedder)
    monkeypatch.setattr(rag, "get_llm", lambda backend="api", **kw: FakeLLM())


def make_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    return at


def test_starts_with_prompt_to_load_document():
    at = make_app()
    assert not at.exception
    assert any("Upload a document" in i.value for i in at.info)


def test_sample_then_question():
    at = make_app()
    at.button[0].click().run()
    assert not at.exception
    assert any("Indexed" in s.value for s in at.success)
    at.text_input[0].set_value("What are the attendance requirements?").run()
    assert not at.exception
    assert [s.value for s in at.subheader] == ["Answer"]
    assert any("75% attendance" in str(m.value) for m in at.markdown)  # FakeLLM echoes top chunk
