"""Cache keys + exact LRU/TTL cache: normalisation, scope isolation, index_version, eviction."""
import pytest

from app.core.cache.exact import ExactCache
from app.core.cache.keys import cache_key, normalize


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.parametrize("a, b", [
    ("What is CGPA?", "what is cgpa"),
    ("  what   is\tCGPA  ", "What is CGPA"),
    ("Explain quick-sort!", "explain quick sort"),
])
def test_normalize_equivalences(a, b):
    assert normalize(a) == normalize(b)


def test_key_parts_all_matter():
    base = cache_key("q", "global", "0", "local")
    assert base.endswith("|global|0|local")
    assert cache_key("q", "S2023CS041", "0", "local") != base
    assert cache_key("q", "global", "1", "local") != base
    assert cache_key("q", "global", "0", "remote") != base


def test_messages_change_the_key():
    m1 = [{"role": "user", "content": "context A"}]
    m2 = [{"role": "user", "content": "context B"}]
    assert cache_key("q", "g", "0", "local", m1) != cache_key("q", "g", "0", "local", m2)
    assert cache_key("q", "g", "0", "local", m1) != cache_key("q", "g", "0", "local")


def test_hit_on_normalized_query():
    cache = ExactCache()
    cache.store("What is CGPA?", "global", "local", "answer", quality=3)
    hit = cache.lookup("what is   cgpa", "global")
    assert hit and hit.entry.response == "answer" and hit.level == "exact"


def test_scope_isolation():
    cache = ExactCache()
    cache.store("my attendance", "S2023CS041", "local", "yours: 80%", quality=3)
    assert cache.lookup("my attendance", "S2023CS042") is None
    assert cache.lookup("my attendance", "global") is None
    assert cache.lookup("my attendance", "S2023CS041") is not None


def test_ttl_expiry():
    clock = Clock()
    cache = ExactCache(ttl_s=60, clock=clock)
    cache.store("q", "g", "local", "a", 3)
    clock.now += 59
    assert cache.lookup("q", "g") is not None
    clock.now += 2
    assert cache.lookup("q", "g") is None
    assert len(cache) == 0


def test_lru_eviction_keeps_recently_used():
    cache = ExactCache(max_entries=2)
    cache.store("a", "g", "local", "A", 3)
    cache.store("b", "g", "local", "B", 3)
    cache.lookup("a", "g")            # a is now most recent
    cache.store("c", "g", "local", "C", 3)
    assert cache.lookup("b", "g") is None
    assert cache.lookup("a", "g") is not None and cache.lookup("c", "g") is not None


def test_best_quality_tier_wins():
    cache = ExactCache()
    cache.store("q", "g", "local", "local answer", 1)
    cache.store("q", "g", "remote", "remote answer", 3)
    assert cache.lookup("q", "g").entry.tier == "remote"


def test_bump_index_version_invalidates_everything():
    cache = ExactCache()
    cache.store("q", "g", "local", "a", 3)
    cache.bump_index_version("1")
    assert cache.lookup("q", "g") is None and len(cache) == 0


def test_semantic_cache_paraphrase_hit_and_scope_isolation():
    import asyncio

    from app.core.cache.semantic import ResponseCache, SemanticCache
    from app.core.embed import HashEmbedder

    async def go():
        sem = SemanticCache(HashEmbedder(), threshold=0.65)
        cache = ResponseCache(ExactCache(), sem)
        await cache.store("How much is the tuition fee per semester?", "global", "local", "Rs 65000", 3)
        # Paraphrase misses exact, hits semantic in same scope
        assert cache.exact.lookup("Can you tell me how much is the tuition fee per semester?", "global") is None
        hit = await cache.lookup("Can you tell me how much is the tuition fee per semester?", "global")
        assert hit is not None and hit.level == "semantic" and hit.entry.response == "Rs 65000"
        # Different scope must miss
        assert await cache.lookup("Can you tell me how much is the tuition fee per semester?", "S2023CS041") is None
        # Unrelated query misses
        assert await cache.lookup("Write a multithreaded Java queue", "global") is None

    asyncio.run(go())


def test_semantic_cache_skips_messages_and_degrades_on_embedder_error():
    import asyncio

    from app.core.cache.semantic import ResponseCache, SemanticCache
    from app.core.embed import EmbedderError, HashEmbedder

    class FailingEmbedder(HashEmbedder):
        async def embed_queries(self, texts: list[str]):
            raise EmbedderError("down")

    async def go():
        sem = SemanticCache(HashEmbedder(), threshold=0.65)
        cache = ResponseCache(ExactCache(), sem)
        msgs = [{"role": "user", "content": "context [S1]"}]
        await cache.store("What is CGPA?", "global", "local", "grounded [S1]", 3, messages=msgs)
        assert len(sem) == 0  # messages requests are exact-cached only
        assert await cache.lookup("What is CGPA? Please tell me", "global", messages=msgs) is None

        broken = ResponseCache(ExactCache(), SemanticCache(FailingEmbedder(), threshold=0.65))
        await broken.store("What is CGPA?", "global", "local", "answer", 3)
        assert await broken.lookup("What is CGPA? Please", "global") is None  # graceful miss

    asyncio.run(go())


def test_semantic_cache_ttl_and_index_version_invalidation():
    import asyncio

    from app.core.cache.semantic import SemanticCache
    from app.core.embed import HashEmbedder

    async def go():
        clock = Clock()
        sem = SemanticCache(HashEmbedder(), threshold=0.65, ttl_s=60, clock=clock)
        await sem.store("Define primary key", "global", "local", "unique id", 3)
        clock.now += 59
        assert await sem.lookup("Define primary key please", "global") is not None
        clock.now += 2
        assert await sem.lookup("Define primary key please", "global") is None
        await sem.store("Define primary key", "global", "local", "unique id", 3)
        sem.bump_index_version("1")
        assert len(sem) == 0

    asyncio.run(go())
