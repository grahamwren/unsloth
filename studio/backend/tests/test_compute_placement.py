# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from dataclasses import replace

from core.inference.compute_placement import (
    Device,
    MemoryPool,
    Requirements,
    Resource,
    Status,
    Workload,
    place,
)


apple = Device("mac", "0")
old = Device("tower", "0")
new = Device("tower", "1")
mesh = [
    Resource(apple, "mlx", "metal", "ram", frozenset({"apple-silicon"})),
    Resource(apple, "llama.cpp", "metal", "ram"),
    Resource(old, "torch", "cuda", "0", frozenset({"nvidia", "quant-kernel"})),
    Resource(new, "torch", "cuda", "1", frozenset({"nvidia", "blackwell"})),
]
pools = {
    ("mac", "ram"): MemoryPool(8192, 4096),
    ("tower", "0"): MemoryPool(8192, 8192),
    ("tower", "1"): MemoryPool(16384, 8192),
}


def match(**kwargs):
    return place(Workload("embedding", Requirements(**kwargs)), mesh, pools)


def test_capabilities_belong_to_one_runtime_on_one_device():
    assert match(runtime = "mlx", backend = "metal").resource == mesh[0]
    assert match(runtime = "mlx", device = old).status is Status.UNSUPPORTED
    assert match(runtime = "llama.cpp", features = {"apple-silicon"}).status is Status.UNSUPPORTED
    assert match(backend = "cuda", features = {"quant-kernel"}).resource.device == old
    assert match(features = {"blackwell"}).resource.device == new
    assert match(features = {"blackwell", "quant-kernel"}).status is Status.UNSUPPORTED
    impostor = Resource(Device("tower", "B200 Blackwell"), "torch", "cuda", "0")
    job = Workload("train", Requirements(features = {"blackwell"}))
    assert place(job, [impostor], pools).status is Status.UNSUPPORTED


def test_preferences_only_rank_available_choices_and_never_override_pins():
    job = Workload("train", Requirements(runtime = "torch"), prefer = (new,))
    assert place(job, mesh, pools).resource.device == new
    assert place(job, mesh, pools, busy = {new}).resource.device == old
    pinned = replace(job, requires = Requirements(device = new))
    assert place(pinned, mesh, pools, busy = {new}).status is Status.BUSY
    assert match(device = new, memory_mib = 9000).status is Status.BUSY
    assert match(device = new, memory_mib = 17000).status is Status.UNSUPPORTED


def test_shared_pool_charged_once_across_devices_and_scoped_to_node():
    cpu = Resource(Device("mac", "cpu"), "torch", "cpu", "ram")
    remote = replace(cpu, device = Device("other", "cpu"))
    snapshot = {**pools, ("other", "ram"): MemoryPool(8192, 4096)}
    snapshot["mac", "ram"] = MemoryPool(8192, 4096, pending_mib = 1024)
    job = Workload("index", Requirements(memory_mib = 3073))
    assert place(job, mesh[:2] + [cpu], snapshot).status is Status.BUSY
    assert place(job, [cpu, remote], snapshot).resource == remote
    exact = replace(job, requires = Requirements(memory_mib = 3072))
    assert place(exact, [cpu], snapshot).status is Status.READY
    assert place(job, [cpu], {}).status is Status.UNSUPPORTED
