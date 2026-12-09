from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

_TOKEN_PATTERN = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*|[\u4e00-\u9fff]|\d+")
_IDENTIFIER_BREAK_PATTERN = re.compile(r"[_\d]+|(?<=[a-z0-9])(?=[A-Z])")

# Function words add noise to per-term candidate generation without improving
# code retrieval. Programming keywords are intentionally not filtered.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_MAX_QUERY_TERMS = 24
_BM25_K1 = 1.5
_BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """Tokenize prose and code identifiers into searchable terms."""
    tokens: list[str] = []
    for raw_token in _TOKEN_PATTERN.findall(text):
        token = raw_token.lower()
        tokens.append(token)
        tokens.extend(
            part.lower()
            for part in _IDENTIFIER_BREAK_PATTERN.split(raw_token)
            if part and part.lower() != token
        )
    return tokens


def _term_priority(term: str) -> int:
    priority = 0
    if "_" in term:
        priority -= 2
    if any(character.isdigit() for character in term):
        priority -= 1
    if len(term) >= 12:
        priority -= 1
    return priority


def query_terms(text: str, max_terms: int = _MAX_QUERY_TERMS) -> list[str]:
    """Return unique query terms, keeping identifier-like terms when capped."""
    terms: list[str] = []
    seen: set[str] = set()
    for token in tokenize(text):
        if token in seen or token in _STOPWORDS:
            continue
        if len(token) < 2 and not token.isdigit():
            continue
        seen.add(token)
        terms.append(token)
    terms.sort(key=_term_priority)
    return terms[:max_terms]


def rank_text_candidates(
    query: str,
    points: Sequence[Any],
    limit: int,
) -> list[Any]:
    """Rank payloads by BM25 word matches instead of dense similarity."""
    terms = query_terms(query)
    if not terms or limit <= 0 or not points:
        return []

    query_term_set = set(terms)
    tokenized_documents = [
        tokenize(str((getattr(point, "payload", None) or {}).get("text", "")))
        for point in points
    ]
    total_documents = len(tokenized_documents)
    if total_documents == 0:
        return []

    document_frequencies: Counter[str] = Counter()
    for document_tokens in tokenized_documents:
        document_frequencies.update(set(document_tokens) & query_term_set)
    if not document_frequencies:
        return []

    idf = {
        term: math.log(
            1.0 + (total_documents - frequency + 0.5) / (frequency + 0.5)
        )
        for term, frequency in document_frequencies.items()
    }
    average_length = (
        sum(len(document_tokens) for document_tokens in tokenized_documents)
        / total_documents
    ) or 1.0

    scored: list[tuple[Any, float]] = []
    for point, document_tokens in zip(points, tokenized_documents):
        if not document_tokens:
            continue
        term_frequencies = Counter(document_tokens)
        document_length = len(document_tokens)
        score = 0.0
        for term in query_term_set:
            frequency = term_frequencies.get(term, 0)
            if frequency == 0:
                continue
            denominator = frequency + _BM25_K1 * (
                1.0
                - _BM25_B
                + _BM25_B * document_length / average_length
            )
            score += (
                idf[term] * (frequency * (_BM25_K1 + 1.0)) / denominator
            )
        if score > 0:
            scored.append((point, score))

    scored.sort(key=lambda item: (-item[1], str(item[0].id)))
    return [point for point, _ in scored[:limit]]
