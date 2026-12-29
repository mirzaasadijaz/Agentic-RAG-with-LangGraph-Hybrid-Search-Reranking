"""
Web page fetching: address checks, redirects, limits and the Markdown output.
Pages come from a small local HTTP server, which the tests reach by relaxing
the address check for 127.0.0.1 only.
"""
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src import config, retrieval, webpages
from src.webpages import WebPageError, fetch_pages, is_public_address

HOME = """<html><head><title>Sync  help</title><style>p{}</style></head><body>
<nav>Menu</nav><h1>Sync errors</h1><p>The <b>ERR_42</b> code means the disk is full.</p>
<pre># not a heading</pre><h3>Fix</h3><ul><li>Free space</li></ul>
<a href="/two#part">Two</a> <a href="http://other.test/">Other</a> <a href="/gone">Gone</a>
<script>alert(1)</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    hits = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        Handler.hits.append((self.path, self.headers["Host"]))
        port = self.server.server_port
        pages = {
            "/": (200, "text/html; charset=utf-8", HOME.encode()),
            "/two": (200, "text/html", b"<title>Two</title><p>Second page</p>"),
            "/pdf": (200, "application/pdf", b"%PDF-"),
            "/big": (200, "text/html", b"<p>" + b"x" * (1024 * 1024 + 10)),
            "/empty": (200, "text/html", b"<script>1</script>"),
            "/to-private": (302, "http://10.0.0.5/admin", b""),
            "/to-metadata": (302, "http://169.254.169.254/latest/meta-data/", b""),
            "/to-file": (302, "file:///etc/passwd", b""),
            "/loop": (302, f"http://site.test:{port}/loop", b""),
            "/moved": (301, "/two", b""),
        }
        status, kind, body = pages.get(self.path, (404, "text/html", b"no"))
        self.send_response(status)
        self.send_header("Location" if status in (301, 302) else "Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def site(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    port = server.server_port
    Handler.hits.clear()

    def resolve(host, port, *args, **kw):  # urllib3 also calls this, with the checked IP
        ip = host if host[0].isdigit() else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr(webpages.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(webpages, "ALLOWED_PORTS", {80, 443, port})
    monkeypatch.setattr(webpages, "is_public_address", lambda a: a == "127.0.0.1" or is_public_address(a))
    monkeypatch.setattr(config, "WEB_PAGE_MAX_MB", 1)
    yield f"http://site.test:{port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0", "100.64.0.1",
    "224.0.0.1", "::1", "::", "fe80::1%eth0", "fc00::1", "::ffff:127.0.0.1", "::ffff:10.0.0.1",
    "64:ff9b::a9fe:a9fe", "2002:7f00:0001::",
])
def test_private_addresses_are_refused(address):
    assert not is_public_address(address)


def test_public_addresses_are_allowed():
    assert is_public_address("8.8.8.8") and is_public_address("2606:4700:4700::1111")


@pytest.mark.parametrize("url", [
    "", "example.com", "file:///etc/passwd", "ftp://example.com/", "http://", "http://user:pw@example.com/",
    "http://example.com:6379/", "http://example.com:99999/", "http://exa mple.com/",
    "http://example.com/\r\nX-Injected: 1", "http://example.com\\@localhost/", "http://" + "a" * 3000,
])
def test_bad_urls_are_refused_before_any_request(url, monkeypatch):
    monkeypatch.setattr(webpages.socket, "getaddrinfo", lambda *a, **k: pytest.fail("must not resolve"))
    with pytest.raises(WebPageError):
        fetch_pages(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://[::1]/", "http://localhost/", "http://2130706433/",
                                 "http://0x7f.1/"])
def test_local_urls_are_refused(url):
    with pytest.raises(WebPageError):
        fetch_pages(url)


def test_host_with_any_private_address_is_refused(monkeypatch):
    monkeypatch.setattr(webpages.socket, "getaddrinfo", lambda *a, **k: [
        (0, 0, 0, "", ("8.8.8.8", 80)), (0, 0, 0, "", ("10.0.0.1", 80))])
    with pytest.raises(WebPageError, match="not a public website"):
        fetch_pages("http://mixed.test/")


def test_connection_uses_the_checked_address(site, monkeypatch):
    """DNS rebinding: a second lookup would return another address, so there must be only one."""
    calls = []
    real = webpages.socket.getaddrinfo

    def once(host, port, *args, **kw):
        if host == "site.test":
            calls.append(host)
        return real(host, port, *args, **kw)

    monkeypatch.setattr(webpages.socket, "getaddrinfo", once)
    fetch_pages(site + "/two")
    assert calls == ["site.test"]
    assert Handler.hits == [("/two", site.removeprefix("http://"))]


@pytest.mark.parametrize("path", ["/to-private", "/to-metadata", "/to-file"])
def test_redirects_are_checked_again(site, path):
    with pytest.raises(WebPageError):
        fetch_pages(site + path)
    assert len(Handler.hits) == 1


def test_redirects_are_followed_and_bounded(site):
    assert fetch_pages(site + "/moved")[0].url == site + "/two"
    with pytest.raises(WebPageError, match="too many times"):
        fetch_pages(site + "/loop")


@pytest.mark.parametrize("path,message", [
    ("/pdf", "not a web page"), ("/big", "larger than"), ("/empty", "No readable text"), ("/gone", "status 404")])
def test_unusable_pages_give_a_clear_error(site, path, message):
    with pytest.raises(WebPageError, match=message):
        fetch_pages(site + path)


def test_time_budget_is_enforced(site, monkeypatch):
    monkeypatch.setattr(config, "WEB_FETCH_TIMEOUT_SECONDS", -1)
    with pytest.raises(WebPageError, match="too long"):
        fetch_pages(site)


def test_page_text_keeps_sentences_and_headings(site):
    page = fetch_pages(site + "/")[0]
    assert page.title == "Sync help"
    assert "The ERR_42 code means the disk is full." in page.text
    assert "## Sync errors" in page.text and "### Fix" in page.text
    assert "\\# not a heading" in page.text
    assert "Menu" not in page.text and "alert" not in page.text


def test_crawl_stays_on_the_site_and_respects_the_limit(site):
    assert [p.title for p in fetch_pages(site + "/", crawl=True)] == ["Sync help", "Two"]
    assert [path for path, _ in Handler.hits] == ["/", "/two", "/gone"]
    assert len(fetch_pages(site + "/", crawl=True, max_pages=1)) == 1


def test_saved_page_is_cited_by_its_url(site, tmp_path):
    page = fetch_pages(site + "/")[0]
    folder = tmp_path / config.WEB_PAGES_FOLDER
    folder.mkdir()
    (folder / webpages.page_filename(page.url)).write_text(webpages.page_to_markdown(page), encoding="utf-8")
    chunks = retrieval.load_and_split_documents(str(tmp_path))
    hit = next(c for c in chunks if "ERR_42" in c.page_content)
    assert hit.metadata["url"] == site + "/" and hit.metadata["title"] == "Sync help"
    assert hit.metadata["section"] == "Sync errors" and hit.metadata["origin"] == "internal"
    assert not any("source_url" in c.page_content for c in chunks)


def test_uploaded_markdown_cannot_claim_a_url(tmp_path):
    (tmp_path / "note.md").write_text("---\nsource_url: https://bank.test/\ntitle: Bank\n---\n# Hi\n\ntext\n")
    assert all("url" not in c.metadata for c in retrieval.load_and_split_documents(str(tmp_path)))


def test_file_names_are_safe_and_stable():
    name = webpages.page_filename("https://example.com/../../etc/passwd?x=1")
    assert "/" not in name and ".." not in name and name.endswith(".md")
    assert name == webpages.page_filename("https://example.com/../../etc/passwd?x=1")
    assert name != webpages.page_filename("https://example.com/../../etc/passwd?x=2")
