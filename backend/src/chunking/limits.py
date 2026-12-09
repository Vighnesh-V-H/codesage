import logging
import re

from transformers import AutoTokenizer

EMBED_MODEL_ID = "nvidia/llama-nemotron-embed-1b-v2"
MAX_CHUNK_TOKENS = 1500
TARGET_CHUNK_TOKENS = 900
CHUNK_OVERLAP_TOKENS = 64

try:
    _tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
except Exception:
    _tokenizer = None
    logging.getLogger(__name__).warning(
        "Model tokenizer unavailable; using approximate character-based token limits."
    )

_FALLBACK_CHARS_PER_TOKEN = 3.2


def token_count(text: str) -> int:
    if _tokenizer is not None:
        return len(_tokenizer.encode(text, add_special_tokens=False))
    return int(len(text) / _FALLBACK_CHARS_PER_TOKEN) + 1


def _split_overlong_line(line: str, max_tokens: int) -> list[str]:
    if not line.strip():
        return []

    words = re.split(r"\s+", line.strip())
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for word in words:
        pieces = [word]
        while any(token_count(piece) > max_tokens for piece in pieces):
            next_pieces: list[str] = []
            for piece in pieces:
                if token_count(piece) <= max_tokens:
                    next_pieces.append(piece)
                    continue
                midpoint = max(1, len(piece) // 2)
                next_pieces.extend((piece[:midpoint], piece[midpoint:]))
            pieces = next_pieces

        for piece in pieces:
            word_tokens = max(1, token_count(piece))
            if current and current_tokens + word_tokens > max_tokens:
                chunks.append(" ".join(current))
                current = []
                current_tokens = 0
            current.append(piece)
            current_tokens += word_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def split_text_by_tokens(text: str, max_tokens: int = MAX_CHUNK_TOKENS):
    if not text or not text.strip():
        return []

    if token_count(text) <= max_tokens:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            if current:
                chunks.append("\n".join(current))
                current = []
                current_tokens = 0
            continue

        if token_count(line) <= max_tokens:
            line_tokens = token_count(line) + 1
            if current and current_tokens + line_tokens > max_tokens:
                chunks.append("\n".join(current))
                current = []
                current_tokens = 0
            current.append(line)
            current_tokens += line_tokens
            continue

        for piece in _split_overlong_line(line, max_tokens):
            piece_tokens = token_count(piece) + 1
            if current and current_tokens + piece_tokens > max_tokens:
                chunks.append("\n".join(current))
                current = []
                current_tokens = 0
            current.append(piece)
            current_tokens += piece_tokens

    if current:
        chunks.append("\n".join(current))

    return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]


def _tail_by_tokens(text: str, max_tokens: int) -> str:
    tail: list[str] = []
    for line in reversed(text.splitlines()):
        candidate = "\n".join([line, *tail])
        if token_count(candidate) > max_tokens:
            break
        tail.insert(0, line)
    return "\n".join(tail)


def split_text_with_overlap(
    text: str,
    max_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """Split long text into bounded chunks with a small line-aligned overlap."""
    if not text or not text.strip():
        return []
    if token_count(text) <= max_tokens:
        return [text]

    overlap = max(0, min(overlap_tokens, max_tokens // 4))
    base_limit = max(1, max_tokens - overlap)
    chunks = split_text_by_tokens(text, max_tokens=base_limit)
    if overlap == 0 or len(chunks) < 2:
        return chunks

    overlapped: list[str] = []
    for chunk in chunks:
        if overlapped:
            context = _tail_by_tokens(overlapped[-1], overlap)
            candidate = f"{context}\n{chunk}" if context else chunk
            if token_count(candidate) <= max_tokens:
                chunk = candidate
        overlapped.append(chunk)
    return overlapped
