# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from core.inference import gpu_scheduler, grounded_sam, image_tagging, schedule, service_tier
from core.inference.gpu_scheduler import Scheduler
from core.inference.service_tier import AUTO, HEADER, Admission, TierGate
from routes import grounded_sam as sam_route
from routes import image_tagging as vision_route
from routes import inference
from utils.account_context import OWNER
from .test_image_tagging import client, image_url, provision  # noqa: F401
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .test_inference_schedule import (  # noqa: F401
    ALICE,
    PATH,
    client_for,
    drain_schedule_history,
    inventory,
)
from .test_openai_embeddings_studio_fallback import (  # noqa: F401
    MODEL,
    _Request,
    _vectors,
    gpu_embedder,
    rag_embeddings,
    studio_embedder,
)

FLEX, DEFAULT, PRIORITY = (Admission(tier, tier) for tier in ("flex", "default", "priority"))
TAGS, SEGMENTS, EMBEDDINGS = "/v1/images/tags", "/v1/images/segments", "/v1/embeddings"


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def until(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), 5)


async def connected():
    pass


class Contention:
    """Hold the resource, queue named work, then record the order in which it runs."""

    def __init__(self, queue, **options):
        self.queue, self.options = queue, options
        self.order, self.tasks, self.release = [], [], threading.Event()

    async def __aenter__(self):
        await self.submit("holder", AUTO, work = lambda: self.release.wait(10))
        await until(lambda: self.queue._jobs[0].started)
        return self

    async def submit(
        self,
        name,
        admission,
        *,
        work = None,
        **options,
    ):
        count = len(self.queue._jobs)
        self.tasks.append(
            asyncio.create_task(
                self.queue.run(
                    "image-tagging",
                    work or (lambda: self.order.append(name)),
                    admission = admission,
                    **{"account": name, **self.options, **options},
                )
            )
        )
        await until(lambda: len(self.queue._jobs) > count)

    async def finish(self):
        self.release.set()
        await asyncio.wait_for(asyncio.gather(*self.tasks), 10)
        return self.order

    async def __aexit__(self, *exc):
        self.release.set()
        await asyncio.gather(*self.tasks, return_exceptions = True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "resource",
    [{"cpu": True}, {"npu": True}, {"devices": [0], "beside_chat": True}, {"devices": [0]}, {}],
)
async def test_tiers_order_contention_and_keep_fifo_within_each(resource):
    async with Contention(Scheduler(), **resource) as work:
        for name, tier in [
            ("flex 1", FLEX),
            ("auto", AUTO),
            ("flex 2", FLEX),
            ("default", DEFAULT),
            ("priority 1", PRIORITY),
            ("priority 2", PRIORITY),
        ]:
            await work.submit(name, tier)
        assert await work.finish() == [
            "priority 1",
            "priority 2",
            "auto",
            "default",
            "flex 1",
            "flex 2",
        ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "age, expected",
    [
        (9, ["priority", "default", "flex"]),
        (11, ["flex", "priority", "default"]),
    ],
)
async def test_flex_is_promoted_after_waiting(age, expected):
    now = [0.0]
    async with Contention(Scheduler(clock = lambda: now[0]), cpu = True) as work:
        await work.submit("flex", FLEX)
        now[0] = age
        await work.submit("default", AUTO)
        await work.submit("priority", PRIORITY)
        assert await work.finish() == expected


@pytest.mark.anyio
async def test_priority_overtakes_an_older_waiter_a_bounded_number_of_times():
    async with Contention(Scheduler(), devices = [0]) as work:
        await work.submit("default", AUTO)
        for i in range(5):
            await work.submit(str(i), PRIORITY)
        assert await work.finish() == ["0", "1", "2", "default", "3", "4"]


def test_untiered_order_matches_the_previous_rule():
    """Every mix of foreground and background ages, without tiers in play."""
    import itertools
    for ages in itertools.product([0, 9, 11, 29, 31, 45], repeat = 3):
        ages = sorted(ages, reverse = True)
        for background in itertools.product([False, True], repeat = 3):
            jobs = [
                gpu_scheduler._Job("x", "a", None, b, 100 - age) for b, age in zip(background, ages)
            ]
            before = min(jobs, key = lambda j: j.background and 100 - j.submitted < 30)
            assert service_tier.next_in_line(jobs, 100) is before


@pytest.mark.anyio
async def test_tiers_never_preempt_or_cross_independent_resources():
    queue = Scheduler()
    async with Contention(queue, devices = [0]) as work:
        await work.submit("urgent", PRIORITY)
        await asyncio.sleep(0.15)
        assert [row["state"] for row in queue.schedule(None)] == ["running", "waiting"]
        assert await queue.run("video", lambda: "gpu 1", devices = [1], admission = FLEX) == "gpu 1"
        assert await queue.run("image-tagging", lambda: "cpu", cpu = True, admission = FLEX) == "cpu"


@pytest.mark.anyio
async def test_compatible_embeddings_still_share_a_lease():
    queue, release = Scheduler(), threading.Event()
    tasks = [
        asyncio.create_task(
            queue.run(
                "embedding",
                lambda: release.wait(10),
                embedding_limit = 3,
                admission = tier,
            )
        )
        for tier in (PRIORITY, FLEX, DEFAULT)
    ]
    try:
        await until(lambda: sum(job.running for job in queue._jobs) == 3)
    finally:
        release.set()
        await asyncio.gather(*tasks)


@pytest.mark.anyio
async def test_steady_priority_embeddings_cannot_starve_an_exclusive_writer():
    queue, stop, order = Scheduler(), threading.Event(), []

    async def stream():
        while not stop.is_set():
            await queue.run(
                "embedding", lambda: stop.wait(0.06), embedding_limit = 4, admission = PRIORITY
            )

    streams = [asyncio.create_task(stream()) for _ in range(3)]
    try:
        await until(lambda: any(job.running for job in queue._jobs))
        await asyncio.wait_for(queue.run("video", lambda: order.append("video")), 5)
    finally:
        stop.set()
        await asyncio.gather(*streams)
    assert order == ["video"]


@pytest.mark.anyio
async def test_max_queue_shortens_only_the_wait():
    queue = Scheduler()
    limited = Admission("priority", "priority", 100)
    async with Contention(queue, cpu = True) as work:
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(
                queue.run("image-tagging", lambda: pytest.fail("ran"), cpu = True, admission = limited),
                2,
            )
        assert error.value.status_code == 503 and error.value.headers["Retry-After"]
        assert len(queue._jobs) == 1
        await work.finish()
    ran = threading.Event()
    assert await queue.run("image-tagging", lambda: not ran.wait(0.4), cpu = True, admission = limited)

    assert limited.queue_limit(30) == 0.1
    assert Admission(max_queue_ms = 10**400).queue_limit(30) == 30
    assert AUTO.queue_limit(1800) == 1800


@pytest.mark.anyio
async def test_cancelled_priority_leaves_the_queue_and_caps_still_apply():
    queue = Scheduler()
    async with Contention(queue, cpu = True) as work:
        task = asyncio.create_task(
            queue.run(
                "image-tagging",
                lambda: pytest.fail("ran"),
                cpu = True,
                account = "a",
                admission = PRIORITY,
            )
        )
        await until(lambda: len(queue._jobs) == 2)
        task.cancel()
        await asyncio.gather(task, return_exceptions = True)
        assert len(queue._jobs) == 1
        await work.submit("first", PRIORITY, account = "a")
        await work.submit("second", PRIORITY, account = "a")
        with pytest.raises(HTTPException) as error:
            await queue.run(
                "image-tagging", lambda: None, cpu = True, account = "a", admission = PRIORITY
            )
        assert error.value.status_code == 429
        assert await work.finish() == ["first", "second"]


def test_policy_downgrades_excess_priority_per_account(monkeypatch):
    from utils.account_context import run_as

    def tier(requested = PRIORITY):
        with service_tier.admit(requested) as admission:
            return admission.tier

    with service_tier.admit(PRIORITY) as first, service_tier.admit(PRIORITY) as second:
        assert (first.tier, second.tier, tier()) == ("priority", "priority", "default")
        assert run_as(ALICE, tier) == "priority"
        assert tier(FLEX) == "flex"
    assert tier() == "priority" and not service_tier._priority
    for value, expected in [
        ("0", "default"),
        ("-1", "default"),
        ("1", "priority"),
        ("junk", "priority"),
    ]:
        monkeypatch.setenv(service_tier.PRIORITY_LIMIT_ENV, value)
        assert tier() == expected
    with pytest.raises(HTTPException) as error, service_tier.admit(FLEX):
        raise HTTPException(503, "busy", headers = {"Retry-After": "5"})
    assert error.value.headers == {"Retry-After": "5", HEADER: "flex"}


INVALID = [
    {"service_tier": value} for value in ("Priority", "scale", "", 1, True, ["flex"], {})
] + [{"max_queue_ms": value} for value in (0, -1, 1.5, 5.0, True, "100", [])]


@pytest.mark.parametrize("change", INVALID, ids = repr)
def test_invalid_fields_are_refused_everywhere(client, provision, change):
    client.app.include_router(sam_route.router, prefix = "/v1")
    vision = {"model": image_tagging.WD_V3, "image": image_url(), **change}
    assert client.post(TAGS, json = vision).status_code == 422
    assert client.post(SEGMENTS, json = {**vision, "labels": ["cat"]}).status_code == 422
    with pytest.raises(HTTPException) as error:
        asyncio.run(inference.openai_embeddings(_Request({"input": "x", **change}), "t"))
    assert error.value.status_code == 400 and next(iter(change)) in error.value.detail


REPORTED = [
    ({}, None),
    ({"service_tier": None, "max_queue_ms": None}, None),
    ({"max_queue_ms": 5000}, None),
    ({"service_tier": "auto"}, "default"),
    ({"service_tier": "default"}, "default"),
    ({"service_tier": "flex", "max_queue_ms": 5000}, "flex"),
    ({"service_tier": "priority"}, "priority"),
]


@pytest.mark.parametrize("fields, tier", REPORTED)
def test_tags_report_the_effective_tier(client, provision, monkeypatch, fields, tier):
    body = {"model": image_tagging.WD_V3, "image": image_url()}
    plain = client.post(TAGS, json = body)
    response = client.post(TAGS, json = {**body, **fields})
    assert response.status_code == 200 and response.json() == plain.json()
    assert response.headers.get(HEADER) == tier and HEADER not in plain.headers
    failed = client.post(TAGS, json = {**body, **fields, "model": "missing"})
    assert failed.status_code == 404 and failed.headers.get(HEADER) == tier
    monkeypatch.setenv(service_tier.PRIORITY_LIMIT_ENV, "0")
    if tier == "priority":
        assert client.post(TAGS, json = {**body, **fields}).headers[HEADER] == "default"


def test_tiers_do_not_open_vision_to_keyless_callers(client):
    client.headers.clear()
    assert client.post(TAGS, json = {"service_tier": "priority"}).status_code in (401, 403)


def test_vision_endpoints_contend_in_tier_order_and_show_it_in_monitor(inventory, monkeypatch):
    """Two endpoints and two accounts over HTTP, against one real CPU queue."""
    from concurrent.futures import ThreadPoolExecutor
    import time

    queue = Scheduler()
    monkeypatch.setattr(gpu_scheduler, "scheduler", queue)
    monkeypatch.setattr(vision_route, "scheduler", queue)
    monkeypatch.setattr(grounded_sam, "resolve", lambda model: None)
    started, release, order = threading.Event(), threading.Event(), []

    def tag(body, cancellation):
        order.append(body.service_tier or "auto")
        started.set()
        assert release.wait(10)
        return {"model": "m", "device": "cpu", "vocabulary_version": "v", "tags": [], "ratings": []}

    def segment(body, cancellation):
        order.append("segment " + body.service_tier)
        return {"model": "m", "width": 1, "height": 1, "segments": [], "truncated": False}

    monkeypatch.setattr(image_tagging, "predict", tag)
    monkeypatch.setattr(grounded_sam, "predict", segment)

    def wait(count):
        for _ in range(500):
            if len(queue._jobs) == count:
                return
            time.sleep(0.01)
        pytest.fail("not queued")

    with client_for(ALICE) as alice, client_for(OWNER) as owner, ThreadPoolExecutor(4) as pool:
        for http in (alice, owner):
            http.app.include_router(vision_route.router, prefix = "/v1")
            http.app.include_router(sam_route.router, prefix = "/v1")
        body = {"model": "m", "image": "x"}
        try:
            replies = [pool.submit(alice.post, TAGS, json = body)]
            assert started.wait(5)
            for count, (http, path, extra) in enumerate(
                [
                    (alice, TAGS, {"service_tier": "flex"}),
                    (owner, TAGS, {"service_tier": "default"}),
                    (owner, SEGMENTS, {"service_tier": "priority", "labels": ["cat"]}),
                ],
                2,
            ):
                replies.append(pool.submit(http.post, path, json = {**body, **extra}))
                wait(count)
            rows = owner.get(PATH).json()["jobs"]
            assert [row.get("service_tier") for row in rows] == [
                None,
                "flex",
                "default",
                "priority",
            ]
            assert [row.get("service_tier") for row in alice.get(PATH).json()["jobs"]] == [
                None,
                "flex",
            ]
            late = owner.post(TAGS, json = {**body, "service_tier": "priority"})
            assert late.status_code == 429 and late.headers[HEADER] == "priority"
        finally:
            release.set()
        assert [reply.result(10).status_code for reply in replies] == [200] * 4
        assert replies[3].result().headers[HEADER] == "priority"
    assert order == ["auto", "segment priority", "default", "flex"]


@pytest.fixture(params = ["gpu", "cpu"])
def embedder(request, gpu_embedder, monkeypatch):
    if request.param == "cpu":
        monkeypatch.setattr(rag_embeddings, "uses_gpu_for_request", lambda name: False)
    monkeypatch.setattr(inference, "_STUDIO_EMBED_CONCURRENCY", 1)
    state = SimpleNamespace(
        order = [],
        started = threading.Event(),
        release = threading.Event(),
        queue = gpu_embedder,
    )

    def encode(texts, **kwargs):
        state.order.append(texts[0])
        state.started.set()
        assert state.release.wait(10)
        return _vectors(texts)

    monkeypatch.setattr(rag_embeddings, "encode", encode)

    def waiting():
        if request.param == "gpu":
            return [job for job in gpu_embedder._jobs if not job.running]
        return service_tier.gate(service_tier.EMBEDDER)._waiting

    state.waiting = waiting
    return state


def embed(
    name,
    tier = None,
    **fields,
):
    body = {"input": name, "model": MODEL, **fields}
    return inference.openai_embeddings(
        _Request(body if tier is None else {**body, "service_tier": tier}), "t"
    )


@pytest.mark.anyio
async def test_studio_embeddings_contend_in_tier_order(embedder):
    tasks = [asyncio.create_task(embed("holder", "default"))]
    try:
        await until(embedder.started.is_set)
        for count, tier in enumerate(["flex", None, "priority"], 1):
            tasks.append(asyncio.create_task(embed(str(tier), tier)))
            await until(lambda: len(embedder.waiting()) == count)
        rows = embedder.queue.schedule(None) + service_tier.schedule(None)
        assert {row["service_tier"]: row["state"] for row in rows if "service_tier" in row} == {
            "default": "running",
            "flex": "waiting",
            "priority": "waiting",
        }
        assert not service_tier.schedule("someone else")
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(embed("late", "flex", max_queue_ms = 80), 3)
        assert error.value.status_code == 503 and error.value.headers[HEADER] == "flex"
        cancelled = asyncio.create_task(embed("cancelled", "priority"))
        await until(lambda: len(embedder.waiting()) == 4)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
    finally:
        embedder.release.set()
    replies = await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert embedder.order == ["holder", "priority", "None", "flex"]
    assert [reply.headers.get(HEADER) for reply in replies] == ["default", "flex", None, "priority"]
    assert not service_tier._priority and not embedder.waiting()


@pytest.mark.anyio
async def test_max_queue_does_not_stop_a_running_embedding(embedder):
    task = asyncio.create_task(embed("slow", max_queue_ms = 1000))
    try:
        await until(embedder.started.is_set)
        await asyncio.sleep(1.2)
        assert not task.done()
    finally:
        embedder.release.set()
    assert (await task).status_code == 200


@pytest.fixture
def resident(monkeypatch):
    """A one-slot embedding llama-server behind a mock transport."""

    async def no_switch(request, current_subject, **kwargs):
        return await request.json()

    state = SimpleNamespace(
        sent = [],
        release = asyncio.Event(),
        backend = SimpleNamespace(
            is_loaded = True,
            is_embedding_gguf = True,
            effective_parallel_slots = 1,
            context_length = 512,
            base_url = "http://127.0.0.1:9",
            model_identifier = "org/M-GGUF",
            gguf_path = None,
            hf_repo = None,
            _api_key = None,
            _auth_headers = {},
        ),
    )

    async def upstream(request):
        state.sent.append(json.loads(request.content))
        await state.release.wait()
        return httpx.Response(200, json = {"data": [{"embedding": [1.0]}]})

    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: state.backend)
    monkeypatch.setattr(inference, "_auto_switch_from_request_body", no_switch)
    monkeypatch.setattr(inference, "_should_validate_before_switch", lambda: False)
    monkeypatch.setattr(inference, "_names_studio_embedder", lambda name: None)
    monkeypatch.setattr(
        inference,
        "_cancelable_nonstreaming_client",
        lambda: httpx.AsyncClient(transport = httpx.MockTransport(upstream)),
    )
    state.gate = lambda: service_tier.gate(service_tier.RESIDENT, state.backend.base_url)
    state.names = lambda: [body["input"] for body in state.sent]
    return state


@pytest.mark.anyio
async def test_resident_embeddings_rank_and_never_forward_the_tier(inventory, resident):
    tasks = [asyncio.create_task(embed("holder", "default", user = "kept"))]
    try:
        await until(lambda: resident.sent)
        for count, tier in enumerate(["flex", "default", "priority"], 1):
            tasks.append(asyncio.create_task(embed(tier, tier, max_queue_ms = 20000)))
            await until(lambda: len(resident.gate()._waiting) == count)
        assert resident.names() == ["holder"]
        rows = schedule.snapshot(None, [])["jobs"]
        assert sorted((row["state"], row["service_tier"]) for row in rows) == [
            ("running", "default"),
            ("waiting", "default"),
            ("waiting", "flex"),
            ("waiting", "priority"),
        ]
    finally:
        resident.release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert resident.names() == ["holder", "priority", "default", "flex"]
    assert resident.sent[0] == {"input": "holder", "model": MODEL, "user": "kept"}
    assert all(set(body) == {"input", "model"} for body in resident.sent[1:])


@pytest.mark.anyio
async def test_untiered_resident_requests_are_not_gated(resident):
    """llama-server keeps its own queue. Only an older or higher tier may hold these back."""
    tasks = [
        asyncio.create_task(embed(str(i), tier)) for i, tier in enumerate([None, None, "auto"])
    ]
    try:
        await until(lambda: len(resident.sent) == 3)
        tasks.append(asyncio.create_task(embed("flex", "flex")))
        await until(lambda: resident.gate()._waiting)
        tasks.append(asyncio.create_task(embed("passes flex")))
        await until(lambda: len(resident.sent) == 4)
        tasks.append(asyncio.create_task(embed("urgent", "priority")))
        await until(lambda: len(resident.gate()._waiting) == 2)
        tasks.append(asyncio.create_task(embed("behind")))
        await until(lambda: len(resident.gate()._waiting) == 3)
    finally:
        resident.release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert resident.names()[-4:] == ["passes flex", "urgent", "behind", "flex"]


@pytest.mark.anyio
async def test_resident_request_refuses_a_model_that_changed_while_queued(resident):
    holder = asyncio.create_task(embed("holder"))
    await until(lambda: resident.sent)
    waiter = asyncio.create_task(embed("waiter", "flex"))
    await until(lambda: resident.gate()._waiting)
    resident.backend.model_identifier = "org/Other-GGUF"
    resident.release.set()
    await holder
    with pytest.raises(HTTPException) as error:
        await waiter
    assert error.value.status_code == 503 and resident.names() == ["holder"]
    assert resident.gate().idle


@pytest.mark.anyio
async def test_gate_ages_waiters_caps_accounts_and_survives_disconnects():
    now = [0.0]
    gate = TierGate(per_account = 2, clock = lambda: now[0])
    holder = await gate.acquire(DEFAULT, 1, check = connected)
    flex = asyncio.create_task(gate.acquire(FLEX, 1, check = connected))
    await until(lambda: len(gate._waiting) == 1)

    async def gone():
        raise HTTPException(499, "gone")

    with pytest.raises(HTTPException) as error:
        await gate.acquire(PRIORITY, 1, check = gone)
    assert error.value.status_code == 499 and len(gate._waiting) == 1
    now[0] = 11
    default = asyncio.create_task(gate.acquire(DEFAULT, 1, check = connected))
    await until(lambda: len(gate._waiting) == 2)
    with pytest.raises(HTTPException) as error:
        await gate.acquire(PRIORITY, 1, check = connected)
    assert error.value.status_code == 429
    gate.release(holder)
    lease = await asyncio.wait_for(flex, 1)
    assert not default.done()
    gate.release(lease)
    gate.release(await asyncio.wait_for(default, 1))
    assert gate.idle


def test_embedding_errors_and_headers_through_studio(owner_auth, studio_embedder):
    """The full app: middleware, authentication, error rendering and CORS."""
    from fastapi.testclient import TestClient
    from auth import storage
    import main

    studio_embedder.setattr(rag_embeddings, "uses_gpu_for_request", lambda name: False)
    studio_embedder.setattr(
        inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    key, _ = storage.create_api_key(username = "unsloth", name = "tier", access = "inference")
    http = TestClient(main.app)
    body = {"input": "x", "model": MODEL, "service_tier": "flex"}
    assert http.post(EMBEDDINGS, json = body).status_code == 401
    http.headers["Authorization"] = f"Bearer {key}"
    served = http.post(EMBEDDINGS, json = body)
    assert served.status_code == 200 and served.headers[HEADER] == "flex"
    assert HEADER not in http.post(EMBEDDINGS, json = {"input": "x", "model": MODEL}).headers
    assert http.post(EMBEDDINGS, json = {**body, "service_tier": "turbo"}).status_code == 400
    refused = http.post(EMBEDDINGS, json = {**body, "input": 5})
    assert refused.status_code == 400 and refused.headers[HEADER] == "flex"


@pytest.mark.anyio
async def test_expired_embedding_cannot_claim_a_late_release():
    now = [0.0]
    gate = TierGate(clock = lambda: now[0])
    holder = await gate.acquire(DEFAULT, 1, check = connected)
    waiter = asyncio.create_task(gate.acquire(PRIORITY, 1, check = connected, timeout = 1))
    await until(lambda: gate._waiting)
    now[0] = 2
    gate.release(holder)
    with pytest.raises(HTTPException) as expired:
        await waiter
    assert expired.value.status_code == 503 and gate.idle
