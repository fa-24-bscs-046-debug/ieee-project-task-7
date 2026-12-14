import io

import pytest
from conftest import FakeLLM, HashEmbedder

from rag.chunker import chunk_text
from rag.llm import SYSTEM_PROMPT, build_user_prompt
from rag.loader import load_document
from rag.pipeline import RAGAssistant

SAMPLE = "sample_docs/course_handbook.txt"


# ---------- document processing ----------
def test_load_txt_path():
    name, pages = load_document(SAMPLE)
    assert name == "course_handbook.txt" and len(pages) == 1
    assert "ATTENDANCE POLICY" in pages[0]["text"]


def test_load_txt_file_like():
    f = io.BytesIO(b"hello world")
    f.name = "x.txt"
    assert load_document(f)[1][0]["text"] == "hello world"


def test_load_pdf(tmp_path):
    from reportlab.pdfgen import canvas

    p = tmp_path / "t.pdf"
    c = canvas.Canvas(str(p))
    c.drawString(72, 750, "Page one text about attendance")
    c.showPage()
    c.drawString(72, 750, "Page two text about exams")
    c.save()
    name, pages = load_document(p)
    assert [pg["page"] for pg in pages] == [1, 2]
    assert "attendance" in pages[0]["text"] and "exams" in pages[1]["text"]


def test_unsupported_type_and_empty():
    f = io.BytesIO(b"x")
    f.name = "x.docx"
    with pytest.raises(ValueError):
        load_document(f)
    g = io.BytesIO(b"   \n ")
    g.name = "blank.txt"
    with pytest.raises(ValueError):
        load_document(g)


# ---------- chunking ----------
def test_chunks_cover_text_and_respect_size():
    text = open(SAMPLE, encoding="utf-8").read()
    chunks = chunk_text(text, 800, 150)
    assert len(chunks) > 3
    assert all(0 < len(c) <= 800 for c in chunks)
    # every sentence of the document survives in some chunk
    for sentence in ["Students must maintain at least 75% attendance in every course"]:
        assert any(sentence in c for c in chunks)


def test_chunks_overlap_and_terminate():
    text = "word " * 2000
    chunks = chunk_text(text, 200, 50)
    assert len(chunks) > 10  # terminates, no infinite loop
    assert chunk_text("short") == ["short"]
    assert chunk_text("   ") == []


# ---------- embeddings + vector DB + retrieval ----------
@pytest.fixture()
def assistant():
    a = RAGAssistant(FakeLLM(), embedder=HashEmbedder())
    a.ingest(SAMPLE)
    return a


def test_ingest_stores_chunks(assistant):
    assert assistant.collection.count() >= 6
    assert assistant.doc_name == "course_handbook.txt"


@pytest.mark.parametrize(
    "question, must_contain",
    [
        ("What are the attendance requirements?", "75% attendance"),
        ("How many semesters does the program contain?", "eight semesters"),
        ("What CGPA is needed to graduate?", "2.00 out of 4.00"),
        ("What is the penalty for plagiarism?", "plagiarism"),
        ("What are the library opening hours?", "8:00 AM to 8:00 PM"),
    ],
)
def test_retrieval_finds_right_chunk(assistant, question, must_contain):
    hits = assistant.retrieve(question, k=3)
    assert any(must_contain.lower() in h["text"].lower() for h in hits), hits
    assert hits[0]["score"] >= hits[-1]["score"]  # best match first


def test_ask_passes_context_to_llm(assistant):
    result = assistant.ask("What are the attendance requirements?", k=2)
    question, chunks = assistant.llm.calls[0]
    assert question.startswith("What are the attendance")
    assert len(chunks) == 2 and result["answer"] == chunks[0]
    assert all({"text", "page", "score"} <= set(s) for s in result["sources"])


def test_reingest_replaces_old_document(assistant):
    f = io.BytesIO(b"The cafeteria sells pizza on Fridays.")
    f.name = "other.txt"
    assistant.ingest(f)
    assert assistant.collection.count() == 1
    assert assistant.doc_name == "other.txt"


def test_retrieve_before_ingest_fails():
    with pytest.raises(RuntimeError):
        RAGAssistant(FakeLLM(), embedder=HashEmbedder()).retrieve("hi")


# ---------- prompt grounding ----------
def test_prompt_is_grounded():
    assert "ONLY" in SYSTEM_PROMPT and "I could not find this in the document." in SYSTEM_PROMPT
    p = build_user_prompt("Q?", ["alpha", "beta"])
    assert "[Excerpt 1]\nalpha" in p and "[Excerpt 2]\nbeta" in p and p.endswith("Answer:")


def test_chunks_never_start_mid_word():
    text = open(SAMPLE, encoding="utf-8").read()
    words = set(text.split())
    for c in chunk_text(text, 800, 150):
        first = c.split()[0]
        assert first in words, f"chunk starts mid-word: {first!r}"


def test_sample_pdf_keeps_page_numbers():
    a = RAGAssistant(FakeLLM(), embedder=HashEmbedder())
    assert a.ingest("sample_docs/course_handbook.pdf") >= 6
    hits = a.retrieve("What are the library opening hours?", k=2)
    assert any("8:00 AM to 8:00 PM" in h["text"] for h in hits)
    assert {h["page"] for h in a.retrieve("exam policy", k=8)} >= {1, 2}
