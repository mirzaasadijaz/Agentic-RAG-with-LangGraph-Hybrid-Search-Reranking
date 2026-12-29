"""
Fetch public web pages and turn them into Markdown files for the knowledge base.

The idea comes from the `advanced-rag-chatbot` project (same author), which
fetched any URL it was given with `requests.get`. That lets a caller make the
server read internal addresses (SSRF), so the fetching is rewritten here:

- only http/https on ports 80 and 443, and no credentials in the URL;
- every host must resolve to public addresses only, and the connection goes
  to the exact address that was checked, so a second DNS answer can't redirect
  it (DNS rebinding);
- redirects are followed by hand and each hop is checked again;
- response size, page count and total time are all capped.

Pages are saved as Markdown with a small header holding the URL and title.
They then go through the normal loader in retrieval.py, and citations link
back to the page.
"""
import hashlib
import ipaddress
import re
import socket
import ssl
import time
from typing import List, NamedTuple, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

import certifi
import urllib3
from bs4 import BeautifulSoup

from . import config
from .logging_utils import get_logger

logger = get_logger(__name__)

ALLOWED_PORTS = {80, 443}
MAX_REDIRECTS = 4
MAX_URL_CHARS = 2000
CONNECT_TIMEOUT = 5.0
READ_TIMEOUT = 10.0
USER_AGENT = "DocAnswer/1.0 (document assistant)"

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_DROP_TAGS = ["title", "script", "style", "nav", "footer", "header", "noscript", "svg", "form", "template", "iframe"]
_BLOCK_TAGS = ["p", "div", "section", "article", "main", "li", "ul", "ol", "tr", "table", "pre",
               "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "figcaption"]
_HEADER_RE = re.compile(r"\A---\nsource_url: (\S+)\ntitle: ([^\n]*)\n---\n")


class WebPageError(ValueError):
    """A page can't be used. The message is safe to show to the user."""


class WebPage(NamedTuple):
    url: str
    title: str
    text: str


# ----------------------------------------------------------- address checks


def is_public_address(address: str) -> bool:
    """True only for globally routable unicast addresses."""
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        # IPv6 forms that carry an IPv4 address are judged by that address.
        embedded = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if embedded is None and ip in _NAT64:
            embedded = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            ip = embedded
    return ip.is_global and not ip.is_multicast


def _resolve(host: str, port: int) -> str:
    """Resolve `host` and return one address, refusing any private result."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise WebPageError("That address could not be found.") from None
    addresses = [info[4][0] for info in infos]
    if not addresses or not all(is_public_address(a) for a in addresses):
        raise WebPageError("That address is not a public website.")
    return addresses[0]


def _split_url(url: str):
    """Validate a URL and return (parts, host, port)."""
    if not isinstance(url, str) or len(url) > MAX_URL_CHARS or re.search(r"[\x00-\x20\x7f\\]", url.strip()):
        raise WebPageError("Please enter a valid http or https URL.")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
        host = (parts.hostname or "").encode("idna" if not (parts.hostname or "").isascii() else "ascii").decode()
    except ValueError:  # includes UnicodeError
        raise WebPageError("Please enter a valid http or https URL.") from None
    if parts.scheme not in ("http", "https") or not host:
        raise WebPageError("Please enter a valid http or https URL.")
    if parts.username is not None or parts.password is not None:
        raise WebPageError("URLs with a username or password are not supported.")
    port = port if port is not None else (443 if parts.scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise WebPageError("Only the standard web ports (80 and 443) are supported.")
    return parts, host, port


# ----------------------------------------------------------------- fetching


def _open(url: str):
    """One GET request to a checked address. No redirects, retries or proxies."""
    parts, host, port = _split_url(url)
    address = _resolve(host, port)
    timeout = urllib3.Timeout(connect=CONNECT_TIMEOUT, read=READ_TIMEOUT)
    if parts.scheme == "https":
        # Connect to the checked address, but verify the certificate for the
        # real host name.
        pool = urllib3.HTTPSConnectionPool(
            address, port, timeout=timeout, server_hostname=host, assert_hostname=host,
            ssl_context=ssl.create_default_context(cafile=certifi.where()),
        )
    else:
        pool = urllib3.HTTPConnectionPool(address, port, timeout=timeout)
    host_header = f"[{host}]" if ":" in host else host
    if parts.port is not None:
        host_header += f":{port}"
    return pool.urlopen(
        "GET", urlunsplit(("", "", parts.path or "/", parts.query, "")),
        headers={"Host": host_header, "User-Agent": USER_AGENT,
                 "Accept": "text/html,application/xhtml+xml", "Accept-Encoding": "identity"},
        redirect=False, retries=False, preload_content=False, assert_same_host=False,
    )


def _fetch(url: str, deadline: float) -> tuple:
    """Follow checked redirects. Returns (final_url, body, content_type)."""
    max_bytes = config.WEB_PAGE_MAX_MB * 1024 * 1024
    for _ in range(MAX_REDIRECTS + 1):
        if time.monotonic() > deadline:
            raise WebPageError("The website took too long to respond.")
        try:
            response = _open(url)
        except (urllib3.exceptions.HTTPError, OSError) as e:
            logger.warning("page fetch failed: %s", type(e).__name__)
            raise WebPageError("The website could not be reached.") from None
        try:
            if response.status in (301, 302, 303, 307, 308) and response.headers.get("Location"):
                url = urljoin(url, response.headers["Location"])
                continue
            if response.status != 200:
                raise WebPageError(f"The website answered with status {response.status}.")
            content_type = response.headers.get("Content-Type", "")
            if content_type.split(";")[0].strip().lower() not in ("text/html", "application/xhtml+xml"):
                raise WebPageError("That URL is not a web page (HTML).")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise WebPageError("The website sent a compressed response that is not supported.")
            body = bytearray()
            for block in response.stream(65536):
                body += block
                if len(body) > max_bytes:
                    raise WebPageError(f"The page is larger than {config.WEB_PAGE_MAX_MB} MB.")
                if time.monotonic() > deadline:
                    raise WebPageError("The website took too long to respond.")
            return url, bytes(body), content_type
        except (urllib3.exceptions.HTTPError, OSError):
            raise WebPageError("The website could not be read.") from None
        finally:
            response.close()
    raise WebPageError("The website redirected too many times.")


# --------------------------------------------------------- HTML to Markdown


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


def html_to_text(soup: BeautifulSoup) -> str:
    """Readable text with h1-h3 kept as Markdown headings, so chunks get a section."""
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for tag in soup(["br", "hr"]):
        tag.replace_with("\n")
    # A "#" that is page text (a code comment, say) must not become a heading.
    for node in soup.find_all(string=re.compile(r"(?m)^\s*#")):
        node.replace_with(re.sub(r"(?m)^(\s*)#", r"\1\\#", str(node)))
    for tag in soup(["h1", "h2", "h3"]):
        heading = _one_line(tag.get_text(" "))
        tag.string = f"{'###' if tag.name == 'h3' else '##'} {heading}" if heading else ""
    for tag in soup(["td", "th"]):
        tag.append(" ")
    for tag in soup(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.append("\n")
    root = soup.body or soup
    return "\n\n".join(line for line in map(_one_line, root.get_text().splitlines()) if line)


def _links(base_url: str, soup: BeautifulSoup) -> List[str]:
    """Links to the same scheme and host, without fragments, in page order."""
    base = urlsplit(base_url)
    found = {}
    for a in soup.find_all("a", href=True):
        try:
            parts = urlsplit(urljoin(base_url, a["href"]))
        except ValueError:
            continue
        if (parts.scheme, parts.netloc) == (base.scheme, base.netloc):
            found[urlunsplit(parts._replace(fragment=""))] = None
    return list(found)


def fetch_pages(url: str, crawl: bool = False, max_pages: Optional[int] = None) -> List[WebPage]:
    """
    Fetch one page, or with `crawl=True` also follow links on the same host,
    breadth first, up to `max_pages` requests. A failure on the first page
    raises WebPageError; failures on linked pages are skipped.
    """
    limit = min(max_pages or config.CRAWL_MAX_PAGES, config.CRAWL_MAX_PAGES) if crawl else 1
    deadline = time.monotonic() + config.WEB_FETCH_TIMEOUT_SECONDS
    url = url.strip()
    queue, queued, saved, pages, requests = [url], {url}, set(), [], 0
    while queue and requests < limit:
        current = queue.pop(0)
        requests += 1
        try:
            final_url, body, content_type = _fetch(current, deadline)
        except WebPageError as e:
            if requests == 1:
                raise
            logger.info("skipping linked page: %s", e)
            continue
        if requests == 1:
            site = urlsplit(final_url).netloc
        elif urlsplit(final_url).netloc != site:
            continue  # a link redirected to another website
        charset = re.search(r"charset=[\"']?([\w-]+)", content_type, re.I)
        soup = BeautifulSoup(body, "html.parser", from_encoding=charset.group(1) if charset else None)
        title = _one_line(soup.title.get_text() if soup.title else "")[:200] or final_url
        links = _links(final_url, soup) if crawl else []
        text = html_to_text(soup)
        final_url = urlunsplit(urlsplit(final_url)._replace(fragment=""))
        if text and final_url not in saved:
            saved.add(final_url)
            pages.append(WebPage(final_url, title, text))
        for link in links:
            if link not in queued:
                queued.add(link)
                queue.append(link)
    if not pages:
        raise WebPageError("No readable text was found on that page.")
    return pages


# -------------------------------------------------------------- file format


def page_filename(url: str) -> str:
    """Stable, safe file name: adding the same page again replaces the old copy."""
    parts = urlsplit(url)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{parts.hostname}{parts.path}".lower()).strip("-")[:80]
    return f"{slug}-{hashlib.sha256(url.encode()).hexdigest()[:8]}.md"


def page_to_markdown(page: WebPage) -> str:
    return f"---\nsource_url: {page.url}\ntitle: {_one_line(page.title)}\n---\n# {_one_line(page.title)}\n\n{page.text}\n"


def split_page_header(text: str) -> tuple:
    """Undo page_to_markdown: returns ({"url", "title"} or {}, remaining text)."""
    match = _HEADER_RE.match(text)
    if not match or not match.group(1).startswith(("http://", "https://")):
        return {}, text
    return {"url": match.group(1), "title": match.group(2)}, text[match.end():]
