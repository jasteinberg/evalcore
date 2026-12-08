"""HTTPBackend against a scripted server: httpx.MockTransport serves every
call, so nothing touches the network.  Import after
`pytest.importorskip("httpx")`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from evalcore import HTTPBackend, VLLMBackend

# A minimal successful reply in each provider's own shape, text "hi".
OK_REPLY = {
    "anthropic": {"content": [{"type": "text", "text": "hi"}],
                  "stop_reason": "end_turn", "usage": {}},
    "openai": {"choices": [{"finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hi"}}]},
    "gemini": {"candidates": [{"content": {"role": "model",
                                           "parts": [{"text": "hi"}]},
                               "finishReason": "STOP"}]},
}


def mock_http(flavour: str,
              handler: Callable[[httpx.Request], httpx.Response],
              default_params: dict | None = None, api_key: str = "k",
              answer_top_k: int | None = None,
              ) -> tuple[HTTPBackend, list[httpx.Request]]:
    """An HTTPBackend whose client sends every request to `handler`, and the
    list of requests it sent (in order).  `default_params` defaults to model
    "m" with an 8-token budget."""
    seen: list[httpx.Request] = []

    def record(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    be = HTTPBackend(flavour, api_key=api_key, default_params=(
        {"model": "m", "max_tokens": 8} if default_params is None
        else default_params), answer_top_k=answer_top_k)
    real = be.client
    be.client = httpx.Client(base_url=real.base_url, headers=real.headers,
                             transport=httpx.MockTransport(record))
    real.close()
    # a client reopened after close() must reach the same scripted server
    be._client_args = {**be._client_args,
                       "transport": httpx.MockTransport(record)}
    return be, seen


# --- a scripted vLLM server -------------------------------------------------
# Its answers follow vLLM's OpenAI-compatible API: `GET /v1/models` lists
# each served model with the weights it loaded (`root`), the base of an
# adapter (`parent`) and `max_model_len`; `POST /v1/chat/completions`
# takes OpenAI's body plus vLLM's own sampling params.

REPLY = {"choices": [{"finish_reason": "stop",
                      "message": {"role": "assistant", "content": "hi"}}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


def served(root: str = "/models/qwen-7b", name: str = "qwen") -> dict:
    return {"object": "list", "data": [
        {"id": name, "object": "model", "root": root, "parent": None,
         "max_model_len": 4096}]}


def vllm_server(url: str = "http://10.0.0.7:8000", models: dict | None = None,
                revision: str | None = "abc123", api_key: str | None = None,
                reply: dict | None = None, answer_top_k: int | None = None,
                handler: Callable[[Any], Any] | None = None,
                prompt_answers: bool = False, open_prefix_check: str = "all",
                ) -> tuple[VLLMBackend, list[Any]]:
    """A VLLMBackend whose client reaches a scripted server, and the list
    of requests it received.  `handler` answers every path but
    /v1/models; without it each gets `reply` (default REPLY)."""
    seen: list[Any] = []
    models = served() if models is None else models

    def handle(req: Any) -> Any:
        seen.append(req)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json=models)
        if handler is not None:
            return handler(req)
        return httpx.Response(200, json=REPLY if reply is None else reply)

    be = VLLMBackend(url, revision=revision, api_key=api_key,
                     default_params={"model": "qwen", "max_tokens": 8},
                     answer_top_k=answer_top_k, prompt_answers=prompt_answers,
                     open_prefix_check=open_prefix_check)
    be._client_args = {**be._client_args,
                       "transport": httpx.MockTransport(handle)}
    be.client.close()
    be.client = httpx.Client(**be._client_args)
    return be, seen
