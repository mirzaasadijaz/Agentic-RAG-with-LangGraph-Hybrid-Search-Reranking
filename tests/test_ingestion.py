"""Adding documents at runtime: checks, all-or-nothing writes, rollback and re-indexing."""
import io
import zipfile

import pytest

from src import config, ingestion, retrieval
from src.ingestion import FileExists, IngestError, add_files, add_web_pages, list_sources
from src.webpages import WebPage


def _docx(xml=b"<w:document/>", **extra):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", xml)
        for name, data in extra.items():
            z.writestr(name, data)
    return buffer.getvalue()


def _names(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def test_added_file_is_indexed_and_searchable(knowledge_base, monkeypatch):
    monkeypatch.setattr(config, "RERANK_ENABLED", False)
    before = retrieval.get_retriever()
    result = add_files([("refunds.txt", b"Refunds take 30 days.")])
    assert result.files == ["refunds.txt"] and result.replaced == [] and result.chunks == 2
    assert retrieval.get_retriever() is not before
    assert "refunds.txt" in {d.metadata["source"] for d in retrieval.get_retriever().invoke("refunds days")}
    assert retrieval.index_status(retrieval.load_and_split_documents())["state"] == "ok"
    assert [s[0] for s in list_sources()] == ["pricing.md", "refunds.txt"]


@pytest.mark.parametrize("name", ["../../evil.md", "..\\..\\evil.md", "/etc/evil.md", "a/b/evil.md", "ev\x00il.md"])
def test_folder_parts_and_control_characters_are_dropped(knowledge_base, name):
    assert add_files([(name, b"text")]).files == ["evil.md"]
    assert _names(knowledge_base) == ["evil.md", "pricing.md"]


@pytest.mark.parametrize("name", ["", None, ".env", ".md", "run.exe", "noextension", "a.md/", "x" * 300 + ".md"])
def test_bad_names_are_refused(knowledge_base, name):
    with pytest.raises(IngestError):
        add_files([(name, b"text")])


@pytest.mark.parametrize("name,data", [
    ("fake.pdf", b"MZ not a pdf"), ("broken.pdf", b"%PDF-1.7 broken"), ("fake.docx", b"hello"),
    ("zip.docx", _docx().replace(b"word/document.xml", b"word/documen_.xml")), ("empty.md", b""), ("blank.txt", b"  \n "),
])
def test_unreadable_content_is_refused(knowledge_base, name, data):
    with pytest.raises(IngestError):
        add_files([(name, data)])
    assert _names(knowledge_base) == ["pricing.md"]


def test_size_limits(knowledge_base, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 1)
    with pytest.raises(IngestError, match="1 MB limit"):
        add_files([("big.txt", b"x" * (1024 * 1024 + 1))])
    monkeypatch.setattr(ingestion, "MAX_DOCX_UNPACKED_BYTES", 50_000)
    with pytest.raises(IngestError, match="once unpacked"):
        add_files([("bomb.docx", _docx(padding=b"0" * 60_000))])
    monkeypatch.setattr(config, "MAX_UPLOAD_FILES", 1)
    with pytest.raises(IngestError, match="at most 1"):
        add_files([("a.txt", b"a"), ("b.txt", b"b")])


def test_one_bad_file_means_nothing_is_written(knowledge_base):
    with pytest.raises(IngestError):
        add_files([("good.txt", b"fine"), ("bad.pdf", b"nope")])
    assert _names(knowledge_base) == ["pricing.md"]


def test_existing_file_needs_overwrite(knowledge_base):
    with pytest.raises(FileExists):
        add_files([("pricing.md", b"# New\n\nNew text")])
    assert "$15" in (knowledge_base / "pricing.md").read_text()
    result = add_files([("pricing.md", b"# Pricing\n\nNow $20.")], overwrite=True)
    assert result.replaced == ["pricing.md"]
    assert "$20" in (knowledge_base / "pricing.md").read_text()


def test_failed_indexing_restores_files_and_reports_a_missing_index(knowledge_base, monkeypatch):
    class Broken:
        def embed_documents(self, texts):
            raise RuntimeError("model unavailable")

    monkeypatch.setattr(retrieval, "get_embeddings", Broken)
    with pytest.raises(RuntimeError):
        add_files([("pricing.md", b"changed"), ("new.txt", b"new")], overwrite=True)
    assert _names(knowledge_base) == ["pricing.md"]
    assert "$15" in (knowledge_base / "pricing.md").read_text()
    # The old collection is already dropped, so status must not claim it is healthy.
    assert retrieval.index_status()["state"] == "missing"


def test_web_pages_are_saved_and_refreshed(knowledge_base, monkeypatch):
    pages = [WebPage(f"https://example.com/{i}", f"Page {i}", "Some text") for i in range(12)]
    monkeypatch.setattr(ingestion.webpages, "fetch_pages", lambda *a, **k: pages)
    result = add_web_pages("https://example.com/0", crawl=True)
    assert len(result.files) == 12 and result.replaced == []
    assert all(n.startswith(config.WEB_PAGES_FOLDER) for n in _names(knowledge_base) if n != "pricing.md")
    assert {u for _, u, _ in list_sources()} == {None} | {p.url for p in pages}
    assert len(add_web_pages("https://example.com/0").replaced) == 12


def test_auto_ingest_builds_only_when_needed(knowledge_base, monkeypatch):
    calls = []
    monkeypatch.setattr(ingestion, "rebuild_index", lambda: calls.append(1))
    ingestion.prepare_index()
    monkeypatch.setattr(config, "AUTO_INGEST", True)
    ingestion.prepare_index()
    assert calls == []
    (knowledge_base / "late.md").write_text("added by hand")
    ingestion.prepare_index()
    assert calls == [1]
