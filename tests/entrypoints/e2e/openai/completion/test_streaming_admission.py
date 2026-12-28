# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queue-limit rejections of streaming requests must carry an HTTP status."""

import asyncio

import httpx
import pytest

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"
MAX_QUEUED_REQS = 4
PROMPT = "Hi there friend " * 200
SAMPLING = {"max_tokens": 50, "ignore_eos": True}


@pytest.fixture(scope="module")
def server():
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--kernel-config.enable_jit_warmup=false",
        "--enable-scale-out",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "8",
        "--max-num-queued-reqs",
        str(MAX_QUEUED_REQS),
        "--chat-template",
        "{{ messages[0]['content'] }}",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,body",
    [
        ("v1/completions", {"prompt": PROMPT, **SAMPLING}),
        ("v1/completions", {"prompt": [PROMPT, PROMPT], **SAMPLING}),
        (
            "v1/chat/completions",
            {"messages": [{"role": "user", "content": PROMPT}], **SAMPLING},
        ),
        ("v1/responses", {"input": PROMPT, "max_output_tokens": 50}),
        (
            "inference/v1/generate",
            {"token_ids": [1] * 800, "sampling_params": SAMPLING},
        ),
    ],
    ids=["completion", "completion-batch", "chat", "responses", "generate"],
)
async def test_burst_rejections_are_503(server, path, body):
    """A burst passes the first queue check together, so the surplus is rejected
    while it is being submitted. That must not surface as an error in a 200."""
    body = {"model": MODEL_NAME, "stream": True, **body}
    async with httpx.AsyncClient(
        timeout=60, limits=httpx.Limits(max_connections=32)
    ) as client:
        responses = await asyncio.gather(
            *(client.post(server.url_for(path), json=body) for _ in range(32))
        )
        accepted = [r for r in responses if r.status_code == 200]
        rejected = [r for r in responses if r.status_code != 200]

        assert not [r.text for r in accepted if "cannot accept new requests" in r.text]
        assert {r.status_code for r in rejected} == {503}
        assert accepted

        # Rejected requests hold no slots: the server accepts a full load again.
        prompts = len(body["prompt"]) if isinstance(body.get("prompt"), list) else 1
        for _ in range(MAX_QUEUED_REQS // prompts):
            response = await client.post(server.url_for(path), json=body)
            assert response.status_code == 200
