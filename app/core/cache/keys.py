"""Cache keys (CLAUDE.md §7): sha256(normalize(query)) | scope | index_version | tier.

When the caller passes a full prompt in `messages` (the Q&A service's grounded prompt), a digest of
it is folded into the hash as well: the same question with different retrieved context is a
different request, and must not return an answer generated from the old context.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace: 'What is  CGPA?' == 'what is cgpa'."""
    text = unicodedata.normalize("NFKC", text).lower()
    return _SPACE.sub(" ", _PUNCT.sub(" ", text)).strip()


def query_hash(query: str, messages: list[dict[str, str]] | None = None) -> str:
    h = hashlib.sha256(normalize(query).encode("utf-8"))
    if messages:
        h.update(b"\x00")
        h.update(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def cache_key(
    query: str, scope: str, index_version: str, tier: str,
    messages: list[dict[str, str]] | None = None,
) -> str:
    return f"{query_hash(query, messages)}|{scope}|{index_version}|{tier}"
