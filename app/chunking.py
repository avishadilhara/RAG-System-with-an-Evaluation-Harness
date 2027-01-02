import re
from dataclasses import dataclass
from typing import Literal

from app.doc_loader import LoadedDocument


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_HEADING_PATTERN = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})")
_FENCE_CLOSE_PATTERN = re.compile(r"^\s*(`+|~+)\s*$")
_LIST_ITEM_PATTERN = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    section: str
    content: str


@dataclass(frozen=True)
class _Block:
    kind: Literal["heading", "list", "text", "code"]
    content: str
    level: int = 0


def estimate_token_count(text: str) -> int:
    """Return a tokenizer-independent estimate for initial chunk sizing."""
    return len(_TOKEN_PATTERN.findall(text))


def _tail_tokens(text: str, count: int) -> str:
    if count <= 0:
        return ""
    matches = list(_TOKEN_PATTERN.finditer(text))
    if not matches:
        return ""
    return text[matches[max(0, len(matches) - count)].start() :].strip()


def _overlap_tail(text: str, count: int) -> str:
    if count <= 0:
        return ""
    matches = list(_TOKEN_PATTERN.finditer(text))
    if not matches:
        return ""

    target_start = matches[max(0, len(matches) - count)].start()
    sentence_start = None
    for boundary in re.finditer(r"(?<=[.!?])\s+", text):
        if boundary.end() > target_start:
            break
        sentence_start = boundary.end()

    if sentence_start is not None:
        sentence_tokens = sum(match.start() >= sentence_start for match in matches)
        if sentence_tokens <= count * 2:
            return text[sentence_start:].strip()
    return text[target_start:].strip()


def _parse_markdown(content: str) -> list[_Block]:
    blocks: list[_Block] = []
    paragraph: list[str] = []
    code_lines: list[str] = []
    fence_character = ""
    fence_length = 0

    def flush_paragraph() -> None:
        if paragraph:
            text = " ".join(line.strip() for line in paragraph if line.strip())
            if text:
                blocks.append(_Block("text", text))
            paragraph.clear()

    for line in content.splitlines():
        if fence_character:
            code_lines.append(line)
            closing = _FENCE_CLOSE_PATTERN.match(line)
            if (
                closing
                and closing.group(1)[0] == fence_character
                and len(closing.group(1)) >= fence_length
            ):
                blocks.append(_Block("code", "\n".join(code_lines)))
                code_lines.clear()
                fence_character = ""
                fence_length = 0
            continue

        opening = _FENCE_PATTERN.match(line)
        if opening:
            flush_paragraph()
            fence = opening.group(1)
            fence_character = fence[0]
            fence_length = len(fence)
            code_lines.append(line)
            continue

        heading = _HEADING_PATTERN.match(line)
        if heading:
            flush_paragraph()
            blocks.append(
                _Block("heading", heading.group(2).strip(), len(heading.group(1)))
            )
        elif _LIST_ITEM_PATTERN.match(line) or " | " in line:
            flush_paragraph()
            kind: Literal["list", "text"] = (
                "list" if _LIST_ITEM_PATTERN.match(line) else "text"
            )
            blocks.append(_Block(kind, line.strip()))
        elif line.strip():
            paragraph.append(line)
        else:
            flush_paragraph()

    flush_paragraph()
    if code_lines:
        blocks.append(_Block("code", "\n".join(code_lines)))
    return blocks


def _split_prose(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces: list[str] = []
    for sentence in sentences:
        if estimate_token_count(sentence) <= max_tokens:
            pieces.append(sentence)
            continue

        matches = list(_TOKEN_PATTERN.finditer(sentence))
        piece_size = max(1, max_tokens - overlap_tokens)
        for start in range(0, len(matches), piece_size):
            end = min(start + piece_size, len(matches))
            pieces.append(sentence[matches[start].start() : matches[end - 1].end()])
    return pieces


def chunk_document(
    document: LoadedDocument,
    max_tokens: int = 400,
    overlap_tokens: int = 50,
) -> list[DocumentChunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be between zero and max_tokens")

    chunks: list[DocumentChunk] = []
    headings: list[tuple[int, str]] = []
    body_parts: list[str] = []
    body_token_count = 0
    has_new_content = False
    prose_history = ""

    def section_prefix() -> str:
        return " > ".join(title for _, title in headings) or "Introduction"

    def body_limit() -> int:
        return max(1, max_tokens - estimate_token_count(f"## {section_prefix()}"))

    def reset_body(carry_capacity: int | None) -> None:
        nonlocal body_parts, body_token_count, has_new_content
        if has_new_content:
            content = f"## {section_prefix()}\n\n" + "\n\n".join(body_parts)
            chunks.append(
                DocumentChunk(
                    source=document.source,
                    section=section_prefix(),
                    content=content,
                )
            )

        body_parts = []
        body_token_count = 0
        has_new_content = False

        if carry_capacity is not None and prose_history:
            carry = _overlap_tail(prose_history, min(overlap_tokens, carry_capacity))
            if carry:
                body_parts.append(carry)
                body_token_count = estimate_token_count(carry)

    def add_text(text: str) -> None:
        nonlocal body_token_count, has_new_content, prose_history
        limit = body_limit()
        token_count = estimate_token_count(text)
        if body_parts and body_token_count + token_count > limit:
            reset_body(max(0, limit - token_count))

        body_parts.append(text)
        body_token_count += token_count
        has_new_content = True
        if overlap_tokens:
            prose_history = _tail_tokens(
                f"{prose_history} {text}".strip(), overlap_tokens * 3
            )

    for block in _parse_markdown(document.content):
        if block.kind == "heading":
            reset_body(None)
            while headings and headings[-1][0] >= block.level:
                headings.pop()
            headings.append((block.level, block.content))
            prose_history = ""
            continue

        if block.kind == "text":
            limit = body_limit()
            overlap = min(overlap_tokens, max(0, limit - 1))
            for piece in _split_prose(block.content, limit, overlap):
                add_text(piece)
            continue

        if block.kind == "list":
            token_count = estimate_token_count(block.content)
            limit = body_limit()
            if token_count > limit:
                reset_body(None)
                for piece in _split_prose(block.content, limit, 0):
                    add_text(piece)
                prose_history = ""
                continue

            if body_parts and body_token_count + token_count > limit:
                reset_body(None)
            body_parts.append(block.content)
            body_token_count += token_count
            has_new_content = True
            prose_history = ""
            continue

        code_tokens = estimate_token_count(block.content)
        limit = body_limit()
        if code_tokens > limit:
            reset_body(None)
            body_parts.append(block.content)
            body_token_count = code_tokens
            has_new_content = True
            prose_history = ""
            reset_body(None)
            continue

        if body_parts and body_token_count + code_tokens > limit:
            reset_body(max(0, limit - code_tokens))
        body_parts.append(block.content)
        body_token_count += code_tokens
        has_new_content = True
        prose_history = ""

    reset_body(None)
    return chunks
