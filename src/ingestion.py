"""
Adding documents to the knowledge base while the app is running. Shared by the
Streamlit UI (app.py) and the HTTP API (api.py), so both apply the same checks.

Every file in a batch is checked and test-loaded in a temporary folder first.
Only then is anything written to DATA_DIR, and if indexing fails the previous
files are put back.
"""
import functools
import re
import tempfile
import threading
import unicodedata
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Iterable, List, NamedTuple, Tuple

from . import config, webpages
from .logging_utils import get_logger, log_event
from .retrieval import (
    SUPPORTED_EXTENSIONS,
    _load_file,
    build_vectorstore,
    get_retriever,
    index_status,
    load_and_split_documents,
)

logger = get_logger(__name__)

# A .docx is a zip archive: refuse one that unpacks to far more than any real
# document would (a "zip bomb").
MAX_DOCX_UNPACKED_BYTES = 100 * 1024 * 1024

# One rebuild at a time: a rebuild drops and recreates the collection.
_rebuild_lock = threading.Lock()


class IngestError(ValueError):
    """The documents were refused. The message is safe to show to the user."""


class FileExists(IngestError):
    """A file with that name is already in the knowledge base."""


class IngestResult(NamedTuple):
    files: List[str]
    replaced: List[str]
    chunks: int  # total chunks in the index afterwards


def safe_filename(name: str) -> str:
    """Drop any folder part and control characters; refuse unsupported types."""
    name = unicodedata.normalize("NFC", (name or "").replace("\\", "/").rsplit("/", 1)[-1])
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or name.startswith(".") or len(name.encode("utf-8")) > 200:
        raise IngestError("That file name is not supported.")
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise IngestError(f"Unsupported file type: {name}. Use {', '.join(SUPPORTED_EXTENSIONS)}.")
    return name


def check_content(name: str, data: bytes):
    """Size limit, plus a check that PDF and Word files are what they claim to be."""
    if not data:
        raise IngestError(f"{name} is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise IngestError(f"{name} is over the {config.MAX_UPLOAD_MB} MB limit.")
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf" and b"%PDF-" not in data[:1024]:
        raise IngestError(f"{name} is not a valid PDF file.")
    if suffix == ".docx":
        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                entries = archive.infolist()
        except zipfile.BadZipFile:
            entries = []
        if "word/document.xml" not in {e.filename for e in entries}:
            raise IngestError(f"{name} is not a valid Word (.docx) file.")
        if sum(e.file_size for e in entries) > MAX_DOCX_UNPACKED_BYTES:
            raise IngestError(f"{name} is too large once unpacked.")


def _check_loads(name: str, data: bytes, folder: Path):
    path = folder / name
    path.write_bytes(data)
    try:
        documents, _, _ = _load_file(path)
    except Exception as e:
        logger.warning("test load failed for an upload: %s", type(e).__name__)
        raise IngestError(f"{name} could not be read.") from None
    if not documents:
        raise IngestError(f"{name} has no readable text (a scanned PDF needs OCR first).")


def rebuild_index() -> int:
    """Re-index DATA_DIR and make this process use the new index. Returns the chunk count."""
    chunks = load_and_split_documents(config.DATA_DIR)
    build_vectorstore(chunks, persist_directory=config.CHROMA_DIR)
    get_retriever.cache_clear()
    list_sources.cache_clear()
    return len(chunks)


def prepare_index():
    """With AUTO_INGEST on, build the index at startup if it is missing or stale."""
    if not config.AUTO_INGEST:
        return
    with _rebuild_lock:
        if index_status(load_and_split_documents(config.DATA_DIR))["state"] != "ok":
            logger.info("AUTO_INGEST: building the dense index")
            rebuild_index()


def add_files(files: Iterable[Tuple[str, bytes]], overwrite: bool = False, subfolder: str = "",
              max_files: int = None) -> IngestResult:
    """
    Check (name, content) pairs, store them in DATA_DIR and rebuild the index.
    All or nothing: raises IngestError without changing DATA_DIR if any file
    is refused, and restores DATA_DIR if indexing fails.
    """
    batch = {}
    for raw_name, data in files:
        name = safe_filename(raw_name)
        if name in batch:
            raise IngestError(f"{name} was sent twice.")
        check_content(name, data)
        batch[name] = bytes(data)
    if not batch:
        raise IngestError("No files were sent.")
    max_files = max_files or config.MAX_UPLOAD_FILES
    if len(batch) > max_files:
        raise IngestError(f"Send at most {max_files} files at a time.")

    with tempfile.TemporaryDirectory() as tmp:
        for name, data in batch.items():
            _check_loads(name, data, Path(tmp))

    folder = Path(config.DATA_DIR, subfolder)
    with _rebuild_lock:
        previous = {n: (folder / n).read_bytes() for n in batch if (folder / n).is_file()}
        if previous and not overwrite:
            raise FileExists(f"Already in the knowledge base: {', '.join(sorted(previous))}.")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for name, data in batch.items():
                (folder / name).write_bytes(data)
            chunks = rebuild_index()
        except Exception:
            for name in batch:
                if name in previous:
                    (folder / name).write_bytes(previous[name])
                else:
                    (folder / name).unlink(missing_ok=True)
            get_retriever.cache_clear()
            raise
    log_event(logger, "documents added", files=len(batch), replaced=len(previous), chunks=chunks)
    return IngestResult(sorted(batch), sorted(previous), chunks)


def add_web_pages(url: str, crawl: bool = False, max_pages: int = None) -> IngestResult:
    """Fetch public web pages, save them as Markdown in DATA_DIR and rebuild the index."""
    pages = webpages.fetch_pages(url, crawl=crawl, max_pages=max_pages)
    files = [(webpages.page_filename(p.url), webpages.page_to_markdown(p).encode("utf-8")) for p in pages]
    return add_files(files, overwrite=True, subfolder=config.WEB_PAGES_FOLDER, max_files=len(files))


@functools.lru_cache(maxsize=1)
def list_sources() -> tuple:
    """(source, url, chunk count) for each indexed document; cached until the next rebuild."""
    try:
        chunks = load_and_split_documents(config.DATA_DIR)
    except FileNotFoundError:
        return ()
    counts = Counter((c.metadata["source"], c.metadata.get("url")) for c in chunks
                     if not c.metadata.get("is_metadata"))
    return tuple((source, url, n) for (source, url), n in sorted(counts.items(), key=lambda i: i[0][0]))
