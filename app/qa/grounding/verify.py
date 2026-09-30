"""Citation verifier (CLAUDE.md §8). Every sentence of the model's answer must pass all three:
1. it cites at least one existing source [S#];
2. it is supported by what it cites: cosine(sentence, cited chunk) >= support_cosine, or >= overlap_min
   of its content words appear in the cited chunk(s);
3. every number / date / percent in it appears in the cited chunk(s).
Failing sentences are dropped. Nothing left, or NOT_FOUND -> the caller abstains.

Kept sentences are renumbered so [S#] matches the order of `sources[]` in the response.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from app.core.embed import Embedder, EmbedderError
from app.qa.grounding.prompt import NOT_FOUND
from app.qa.retrieval.retriever import Passage
from app.qa.retrieval.text import content_words

_CITE = re.compile(r"\[S(\d+)\]")
_CITE_LIST = re.compile(r"\[S?(\d+(?:\s*,\s*S?\d+)+)\]")          # [S1, S2] / [1,2] -> [S1][S2]
_CITE_GROUP = re.compile(r"((?:\s*\[S\d+\])+)\s*([.!?]?)")
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SNIPPET_CHARS = 200


@dataclass
class SentenceCheck:
    text: str                 # without citation markers
    cites: list[int]          # 1-based source numbers as the model wrote them
    kept: bool = False
    reason: str = ""
    support: float = 0.0      # max(overlap, cosine) against the cited text
    final_cites: list[int] = field(default_factory=list)  # renumbered, as in the final answer


@dataclass
class Verification:
    not_found: bool
    sentences: list[SentenceCheck] = field(default_factory=list)
    answer: str = ""                                   # kept sentences, renumbered citations
    cited: list[Passage] = field(default_factory=list)  # in [S1].. order of the final answer

    @property
    def kept(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.kept]

    @property
    def kept_fraction(self) -> float:
        return len(self.kept) / len(self.sentences) if self.sentences else 0.0

    @property
    def mean_support(self) -> float:
        kept = self.kept
        return sum(s.support for s in kept) / len(kept) if kept else 0.0


def split_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """-> [(sentence text, cited source numbers)]. A citation group belongs to the sentence right
    before it; earlier sentences in the same run get no citation (and will be dropped)."""
    text = _CITE_LIST.sub(lambda m: "".join(f"[S{n.strip().lstrip('S')}]" for n in m.group(1).split(",")),
                          answer.strip())
    out: list[tuple[str, list[int]]] = []
    pos = 0
    for m in _CITE_GROUP.finditer(text):
        run = text[pos:m.start()].strip()
        pos = m.end()
        if not run:
            if out:  # a second citation group straight after the first: same sentence
                out[-1][1].extend(int(n) for n in _CITE.findall(m.group(1)))
            continue
        parts = [p.strip() for p in _SENT_END.split(run) if p.strip()]
        out += [(p, []) for p in parts[:-1]]
        out.append((parts[-1] + m.group(2), [int(n) for n in _CITE.findall(m.group(1))]))
    tail = text[pos:].strip()
    out += [(p.strip(), []) for p in _SENT_END.split(tail) if p.strip()]
    return out


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def overlap(sentence: str, source: str) -> float:
    words = set(content_words(sentence))
    if not words:
        return 0.0
    return len(words & set(content_words(source))) / len(words)


def best_snippet(chunk_text: str, sentences: list[str]) -> str:
    """~200-char window of the chunk that best matches the sentences citing it."""
    target = set(content_words(" ".join(sentences)))
    lines = [ln.strip() for ln in re.split(r"\n+|(?<=[.!?])\s+", chunk_text) if ln.strip()]
    if not lines:
        return chunk_text[:_SNIPPET_CHARS]
    best = max(range(len(lines)), key=lambda i: len(target & set(content_words(lines[i]))))
    snippet = lines[best]
    for extra in lines[best + 1:]:  # extend with following text up to the window size
        if len(snippet) + 1 + len(extra) > _SNIPPET_CHARS:
            break
        snippet += " " + extra
    return snippet if len(snippet) <= _SNIPPET_CHARS else snippet[: _SNIPPET_CHARS - 1] + "…"


async def verify(
    answer: str, passages: list[Passage], embedder: Embedder | None,
    support_cosine: float, overlap_min: float,
) -> Verification:
    if NOT_FOUND in answer.upper().replace(" ", "_"):
        return Verification(not_found=True)
    checks = [SentenceCheck(_CITE.sub("", s).strip(), cites) for s, cites in split_sentences(answer)]
    checks = [c for c in checks if c.text.strip(" .")]

    cosines = await _cosines(checks, passages, embedder)
    for i, c in enumerate(checks):
        valid = sorted({n for n in c.cites if 1 <= n <= len(passages)})
        if not valid:
            c.reason = "no citation" if not c.cites else f"cites missing source {c.cites}"
            continue
        c.cites = valid
        source = "\n".join(passages[n - 1].text for n in valid)
        missing = _numbers(c.text) - _numbers(source)
        if missing:
            c.reason = f"numbers not in cited source: {sorted(missing)}"
            continue
        ov = overlap(c.text, source)
        cos = max((cosines.get((i, n), 0.0) for n in valid), default=0.0)
        c.support = max(ov, cos)
        if ov >= overlap_min or cos >= support_cosine:
            c.kept = True
        else:
            c.reason = f"unsupported (overlap {ov:.2f} < {overlap_min}, cosine {cos:.2f} < {support_cosine})"

    v = Verification(not_found=False, sentences=checks)
    order: dict[int, int] = {}
    parts = []
    for c in v.kept:
        for n in c.cites:
            order.setdefault(n, len(order) + 1)
        c.final_cites = [order[n] for n in c.cites]
        parts.append(c.text.rstrip() + " " + "".join(f"[S{k}]" for k in c.final_cites))
    v.answer = " ".join(parts)
    v.cited = [passages[n - 1] for n in order]
    return v


async def _cosines(checks: list[SentenceCheck], passages: list[Passage],
                   embedder: Embedder | None) -> dict[tuple[int, int], float]:
    """(sentence index, source number) -> cosine, for cited pairs. Empty if no embedder/failure:
    the overlap test alone then decides, which only makes the verifier stricter."""
    pairs = [(i, n) for i, c in enumerate(checks) for n in set(c.cites) if 1 <= n <= len(passages)]
    if embedder is None or not pairs:
        return {}
    try:
        sent_vecs = await embedder.embed_documents([c.text for c in checks])
        used = sorted({n for _, n in pairs})
        src_vecs = await embedder.embed_documents([passages[n - 1].text for n in used])
    except EmbedderError:
        return {}
    src_row = {n: j for j, n in enumerate(used)}
    return {(i, n): float(np.dot(sent_vecs[i], src_vecs[src_row[n]])) for i, n in pairs}
