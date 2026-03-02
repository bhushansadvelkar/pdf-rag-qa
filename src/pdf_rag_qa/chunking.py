import re
from typing import Iterable


SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+")


def split_into_semantic_chunks(
    text: str,
    target_chunk_chars: int = 900,
    overlap_sentences: int = 1,
) -> list[str]:
    """
    Semantic-ish chunking using sentence boundaries.
    Keeps neighboring sentence overlap to preserve local context.
    """
    sentences = [s.strip() for s in SENTENCE_SPLIT_REGEX.split(text) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sent_len = len(sentence)
        if current and current_len + sent_len > target_chunk_chars:
            chunks.append(" ".join(current))
            overlap = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current = overlap + [sentence]
            current_len = sum(len(x) for x in current)
        else:
            current.append(sentence)
            current_len += sent_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_pages(
    pages: Iterable[tuple[int, str]],
    target_chunk_chars: int = 900,
    overlap_sentences: int = 1,
) -> list[tuple[int, str]]:
    results: list[tuple[int, str]] = []
    for page_number, page_text in pages:
        for chunk in split_into_semantic_chunks(
            page_text,
            target_chunk_chars=target_chunk_chars,
            overlap_sentences=overlap_sentences,
        ):
            results.append((page_number, chunk))
    return results
