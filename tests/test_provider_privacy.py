"""Keep provider errors safe to record in episode telemetry."""

import asyncio

import httpx
import pytest

from streamrua.providers.responses import ResponsesStreamProvider


def test_responses_http_errors_omit_server_body(monkeypatch):
    def reject(request):
        return httpx.Response(401, text="Echoed " + request.headers["Authorization"])

    client = httpx.AsyncClient(transport=httpx.MockTransport(reject))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    provider = ResponsesStreamProvider(base_url="https://example.invalid", api_key="test")

    async def run():
        async for _ in provider.stream([]):
            pytest.fail("A rejected request should produce no content")

    with pytest.raises(RuntimeError, match=r"^Responses API HTTP 401$"):
        asyncio.run(run())
