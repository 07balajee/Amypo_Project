"""HTTP clients for the llama.cpp containers, tested against fake servers (httpx.MockTransport):
no weights, no network."""
import json

import httpx
import numpy as np
import pytest

from app.core.embed import HashEmbedder, HttpEmbedder, format_query
from app.core.inference.client import GatewayError, HttpGatewayClient, TpsTracker, parse_queue_depth
from app.core.inference.mock import MockGateway
from app.qa.retrieval.rerank import HttpReranker, OverlapReranker, rerank

MSG = [{"role": "user", "content": "hi"}]


def _chat_response(text="hello", tokens_out=12, tps=None, finish="stop"):
    body = {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 5, "completion_tokens": tokens_out}}
    if tps is not None:
        body["timings"] = {"predicted_per_second": tps}
    return httpx.Response(200, json=body)


def _gateway(handler, **kw) -> HttpGatewayClient:
    return HttpGatewayClient("http://local", "http://remote", transport=httpx.MockTransport(handler), **kw)


# ---------------------------------------------------------------- generation gateway

@pytest.mark.asyncio
async def test_generate_parses_usage_and_server_tps():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return _chat_response(tps=21.5)

    gw = _gateway(handler, tps_prior={"local": 10.0, "remote": 5.0})
    assert gw.tokens_per_second("local") == 10.0  # prior before any request
    r = await gw.generate("local", MSG, 64)
    assert (r.text, r.tokens_in, r.tokens_out, r.truncated) == ("hello", 5, 12, False)
    assert seen["url"] == "http://local/v1/chat/completions"
    assert seen["body"] == {"messages": MSG, "max_tokens": 64, "stream": False, "temperature": 0.0}
    assert gw.tokens_per_second("local") == 21.5  # first sample replaces the prior
    assert gw.tokens_per_second("remote") == 5.0


@pytest.mark.asyncio
async def test_truncated_when_finish_reason_is_length():
    gw = _gateway(lambda r: _chat_response(finish="length"))
    assert (await gw.generate("remote", MSG, 12)).truncated is True


def test_tps_ewma():
    t = TpsTracker({"local": 10.0}, alpha=0.2)
    t.update("local", 20.0)  # replaces prior
    t.update("local", 30.0)  # 0.2*30 + 0.8*20
    assert t.get("local") == pytest.approx(22.0)
    t.update("local", 0.0)   # ignored
    assert t.get("local") == pytest.approx(22.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_or_response", "kind"),
    [
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "unavailable"),
        (httpx.Response(503, text="loading model"), "unavailable"),
        (httpx.Response(200, json={"unexpected": True}), "bad_response"),
    ],
)
async def test_failures_become_typed_gateway_errors(exc_or_response, kind):
    def handler(request):
        if isinstance(exc_or_response, Exception):
            raise exc_or_response
        return exc_or_response

    gw = _gateway(handler)
    with pytest.raises(GatewayError) as err:
        await gw.generate("remote", MSG, 16)
    assert (err.value.tier, err.value.kind) == ("remote", kind)


def test_parse_queue_depth_from_prometheus_text():
    text = (
        "# HELP llamacpp:requests_processing Number of requests processing.\n"
        "llamacpp:requests_processing 2\n"
        "llamacpp:requests_deferred 3\n"
        "llamacpp:tokens_predicted_total 999\n"
    )
    assert parse_queue_depth(text) == 5


@pytest.mark.asyncio
async def test_queue_depth_is_zero_when_metrics_unreachable():
    def handler(request):
        raise httpx.ConnectError("down")

    assert await _gateway(handler).queue_depth("local") == 0


@pytest.mark.asyncio
async def test_mock_gateway_timeout_and_unavailable():
    with pytest.raises(GatewayError) as err:
        await MockGateway(latency_s=0.05).generate("local", MSG, 8, timeout_s=0.01)
    assert err.value.kind == "timeout"
    with pytest.raises(GatewayError) as err:
        await MockGateway(fail_tiers={"remote"}).generate("remote", MSG, 8)
    assert err.value.kind == "unavailable"


# ---------------------------------------------------------------- embeddings

@pytest.mark.asyncio
async def test_http_embedder_prefixes_queries_batches_and_normalises():
    calls = []

    def handler(request):
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        # return in reverse order to prove we sort by index
        data = [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(inputs))][::-1]
        return httpx.Response(200, json={"data": data})

    emb = HttpEmbedder("http://embed", instruction="Find it", batch_size=2,
                       transport=httpx.MockTransport(handler))
    q = await emb.embed_queries(["a", "b", "c"])
    assert calls[0] == [format_query("a", "Find it"), format_query("b", "Find it")]
    assert calls[1] == [format_query("c", "Find it")]
    assert q.shape == (3, 2) and np.allclose(np.linalg.norm(q, axis=1), 1.0)
    await emb.embed_documents(["doc"])
    assert calls[-1] == ["doc"]  # documents are not prefixed
    assert emb.dim == 2


@pytest.mark.asyncio
async def test_hash_embedder_similarity_tracks_word_overlap():
    e = HashEmbedder()
    v = await e.embed_documents([
        "how much is the hostel fee", "what is the hostel fee", "who won the ipl final"])
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])  # paraphrase closer than unrelated
    assert np.allclose(v, await e.embed_documents(
        ["how much is the hostel fee", "what is the hostel fee", "who won the ipl final"]))


# ---------------------------------------------------------------- reranker

@pytest.mark.asyncio
async def test_http_reranker_returns_scores_in_input_order():
    def handler(request):
        body = json.loads(request.content)
        assert body["query"] == "q" and body["top_n"] == 3
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1},
            {"index": 1, "relevance_score": 0.5}]})

    r = HttpReranker("http://rr", transport=httpx.MockTransport(handler))
    assert await r.scores("q", ["a", "b", "c"]) == [0.1, 0.5, 0.9]
    assert await rerank(r, "q", ["a", "b", "c"], top_k=2) == [2, 1]


@pytest.mark.asyncio
async def test_overlap_reranker():
    order = await rerank(OverlapReranker(), "hostel fee per year",
                         ["library timings", "the hostel fee is Rs. 85,000 per year"], top_k=2)
    assert order == [1, 0]
