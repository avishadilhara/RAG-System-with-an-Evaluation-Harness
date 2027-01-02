from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


CORPUS_URLS = (
    "https://www.postgresql.org/docs/19/ddl-constraints.html",
    "https://www.postgresql.org/docs/19/indexes-types.html",
    "https://www.postgresql.org/docs/19/transaction-iso.html",
    "https://www.postgresql.org/docs/19/ddl.html",
    "https://www.postgresql.org/docs/19/warm-standby.html",
    "https://www.postgresql.org/docs/19/sql-expressions.html",
    "https://www.postgresql.org/docs/19/rowtypes.html",
)

REQUEST_TIMEOUT_SECONDS = 20
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
IGNORED_TAGS = {"aside", "footer", "nav", "noscript", "script", "style"}
IGNORED_CLASSES = {"navfooter", "navheader", "toc"}
BLOCK_TAGS = {"blockquote", "dd", "dl", "dt", "p"}
HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
TABLE_CELL_TAGS = {"td", "th"}


@dataclass(frozen=True)
class LoadedDocument:
    source: str
    content: str


class _DocumentationHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.content_stack: list[str] = []
        self.ignored_stack: list[str] = []
        self.parts: list[str] = []
        self.found_content = False
        self.in_pre = False
        self.row_cell_count = 0
        self.trailing_newlines = 0

    @property
    def in_content(self) -> bool:
        return bool(self.content_stack)

    def _append(self, text: str) -> None:
        if not text:
            return
        self.parts.append(text)
        self.trailing_newlines = (
            len(text) - len(text.rstrip("\n")) if text.endswith("\n") else 0
        )

    def _newline(self, count: int = 2) -> None:
        if self.parts and self.parts[-1].endswith(" "):
            self.parts[-1] = self.parts[-1].rstrip(" ")
            self.trailing_newlines = 0
        if self.parts and self.trailing_newlines < count:
            self._append("\n" * (count - self.trailing_newlines))

    @staticmethod
    def _pop_through(stack: list[str], tag: str) -> None:
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] == tag:
                del stack[index:]
                return

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())

        if self.ignored_stack:
            if tag not in VOID_TAGS:
                self.ignored_stack.append(tag)
            return

        if not self.in_content:
            if tag == "div" and attributes.get("id") == "docContent":
                self.content_stack.append(tag)
                self.found_content = True
            return

        if (
            tag in IGNORED_TAGS
            or classes.intersection(IGNORED_CLASSES)
            or "id_link" in classes
        ):
            if tag not in VOID_TAGS:
                self.ignored_stack.append(tag)
            return

        if tag not in VOID_TAGS:
            self.content_stack.append(tag)

        if tag in HEADING_TAGS:
            self._newline()
            self._append("#" * HEADING_TAGS[tag] + " ")
        elif tag in BLOCK_TAGS or tag in {"ul", "ol"}:
            if not (
                tag == "p"
                and self.parts
                and self.parts[-1].endswith("- ")
            ):
                self._newline()
        elif tag == "li":
            self._newline(1)
            self._append("- ")
        elif tag == "pre":
            self._newline()
            self._append("```\n")
            self.in_pre = True
        elif tag == "code" and not self.in_pre:
            self._append("`")
        elif tag == "tr":
            self._newline(1)
            self.row_cell_count = 0
        elif tag in TABLE_CELL_TAGS:
            if self.row_cell_count:
                self._append(" | ")
            self.row_cell_count += 1
        elif tag == "br":
            self._newline(1)
        elif tag == "hr":
            self._newline()
            self._append("---")
            self._newline()

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.ignored_stack:
            self._pop_through(self.ignored_stack, tag)
            return
        if not self.in_content:
            return

        if tag in HEADING_TAGS or tag in BLOCK_TAGS or tag in {"li", "tr"}:
            self._newline()
        elif tag in {"ul", "ol"}:
            self._newline()
        elif tag == "pre":
            self.in_pre = False
            self._newline(1)
            self._append("```")
            self._newline()
        elif tag == "code" and not self.in_pre:
            self._append("`")

        self._pop_through(self.content_stack, tag)

    def handle_data(self, data: str) -> None:
        if not self.in_content or self.ignored_stack:
            return
        if self.in_pre:
            self._append(data)
            return

        normalized = " ".join(data.split())
        if normalized:
            if (
                data[0].isspace()
                and self.parts
                and not self.parts[-1].endswith((" ", "\n"))
            ):
                self._append(" ")
            self._append(normalized)
            if data[-1].isspace():
                self._append(" ")


def clean_html(html: str) -> str:
    parser = _DocumentationHTMLParser()
    parser.feed(html)
    parser.close()

    if not parser.found_content:
        raise ValueError("PostgreSQL documentation page has no #docContent element")

    content = "".join(parser.parts).strip()
    if not content:
        raise ValueError("PostgreSQL documentation page contains no text")
    return content


def load_document(url: str) -> LoadedDocument:
    parsed_url = urlparse(url)
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != "www.postgresql.org"
        or not parsed_url.path.startswith("/docs/19/")
    ):
        raise ValueError("Only PostgreSQL 19 documentation URLs are supported")

    request = Request(url, headers={"User-Agent": "RAG evaluation harness"})
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw_html = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
    except URLError as error:
        raise RuntimeError(f"Unable to load documentation from {url}") from error

    html = raw_html.decode(charset)
    return LoadedDocument(source=url, content=clean_html(html))


def load_corpus() -> list[LoadedDocument]:
    return [load_document(url) for url in CORPUS_URLS]
