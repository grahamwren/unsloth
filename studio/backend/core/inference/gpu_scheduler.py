# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Process-wide admission for GPU transitions. Local queues still form and dispatch batches."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field

from fastapi import HTTPException

import studio_telemetry as telemetry
from core.inference import job_history, service_tier
from utils.account_context import current_account_id


_swap = ContextVar("gpu_chat_swap", default = None)


class EmbeddingBusy(HTTPException):
    """A synchronous embedder could not acquire a lease before GPU work started."""

    def __init__(self, status = 503):
        super().__init__(status, "Embedding GPU busy. Retry later.", headers = {"Retry-After": "1"})


# Telemetry's short names for what _conflict answers.
_REASONS = {
    "Waiting for the chat model handoff.": "handoff",
    "Waiting for chat activity to finish before retrying.": "chat_active",
    "Waiting to retry a busy resource.": "retry",
    "All embedding slots are busy.": "slots_busy",
    "The NPU inference worker is busy.": "running",
    "The CPU worker is busy.": "running",
    "Another job holds a conflicting resource lease.": "running",
    "Another queued job has priority.": "queued_ahead",
}


def _writer_window(age):
    return age >= 30 or 0.5 <= age % 3 < 2


class Busy(RuntimeError):
    """A transient conflict before work started. Only this signal permits a retry."""

    def __init__(
        self,
        message = "GPU busy",
        *,
        chat = False,
    ):
        self.chat = chat
        super().__init__(message)


@dataclass(eq = False)
class _Job:
    kind: str
    account: str
    devices: frozenset[int] | None
    background: bool
    submitted: float
    swap: object = None
    running: bool = False
    started: bool = False
    abandoned: bool = False
    retry_at: float = 0
    waiting_for_chat: bool = False

    schedule_id: str = field(default_factory = lambda: uuid.uuid4().hex)
    claimed_at: float | None = None
    embedding_limit: int | None = None

    # Placement is chosen by the backend, independently of the workload.
    cpu: bool = False
    npu: bool = False
    model: str | None = None
    # A small GPU guest that runs during chat and RAG, but never during a transition.
    beside_chat: bool = False

    @property
    def gpu_embedding(self):
        return self.kind == "embedding" and not (self.npu or self.cpu)

    admission: service_tier.Admission = service_tier.AUTO
    bypassed: int = 0
    trace: object = telemetry.OFF

    @property
    def tier(self):
        return self.admission.tier

    @property
    def independent_of_chat(self):
        return self.cpu or self.npu or self.kind == "export"

    def overlaps(self, other):
        if self.npu or other.npu:
            return self.npu and other.npu
        if self.cpu or other.cpu:
            return self.cpu and other.cpu
        if (self.beside_chat or other.beside_chat) and "embedding" in (self.kind, other.kind):
            return False
        # Export uses an independent worker. Only training tears it down,
        # so conversions and uploads never block an inference transition.
        if "export" in (self.kind, other.kind):
            return {self.kind, other.kind} <= {"export", "training", "image-training"}
        return (
            self.devices is None
            or other.devices is None
            or not self.devices.isdisjoint(other.devices)
        )


class Scheduler:
    """Async waiters across event loops. Never call a backend or await under the queue lock."""

    def __init__(
        self,
        limit = 64,
        per_account = 16,
        clock = time.monotonic,
    ):
        self._limit = limit
        self._per_account = per_account
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: list[_Job] = []
        self._swap = None

    def _has_capacity(
        self,
        account,
        *,
        api_embedding = False,
        cpu = False,
        npu = False,
        beside_chat = False,
    ):
        # CPU and guest submissions cannot exhaust the GPU transition queue, or vice versa.
        jobs = [j for j in self._jobs if (j.cpu, j.npu, j.beside_chat) == (cpu, npu, beside_chat)]
        if cpu or npu or beside_chat:
            return len(jobs) < min(8, self._limit) and sum(
                j.account == account for j in jobs
            ) < min(2, self._per_account)

        # Leave a quarter of both budgets for transitions and interactive RAG.
        def budget(limit):
            return max(1, limit * 3 // 4) if api_embedding and limit else limit

        return len(jobs) < budget(self._limit) and sum(j.account == account for j in jobs) < budget(
            self._per_account
        )

    @contextmanager
    def embedding(self):
        """Try once under the embedder's synchronous locks. Never queue a worker
        that a handoff may need to drain. Neither backend guarantees a physical
        ordinal, so fence all local GPU transitions, leaving export independent.
        """
        job = _Job("embedding", current_account_id(), None, False, self._clock(), running = True)
        job.claimed_at = job.submitted
        # Metrics only: indexing takes this lease for every batch.
        trace = telemetry.queued("gpu", kind = job.kind, device = "gpu", trace = False)
        try:
            self._enter_embedding(job)
        except EmbeddingBusy as exc:
            trace.finish(exc)
            raise
        trace.granted()
        try:
            with job_history.track(job.kind):
                yield
        except BaseException as exc:
            trace.finish(exc)
            raise
        finally:
            with self._lock:
                self._jobs.remove(job)
            trace.finish()

    def _enter_embedding(self, job):
        with self._lock:
            writers = [j for j in self._jobs if j.kind != "embedding" and job.overlaps(j)]
            if self._swap or any(j.running for j in writers):
                raise EmbeddingBusy()
            # A writer may itself be waiting for this chat's RAG query to finish.
            if writers:
                age = self._clock() - writers[0].submitted
                # Promotion stops new chat generations. Already running chats
                # still need brief RAG gaps to finish and release their lease.
                if _writer_window(age):
                    if age % 3 < 2.5 or any(j.gpu_embedding and j.running for j in self._jobs):
                        raise EmbeddingBusy()
            if not self._has_capacity(job.account):
                raise EmbeddingBusy(429)
            self._jobs.append(job)

    def retain_embedding_until_done(self, future):
        """Fence already admitted GPU work before its timed-out caller exits."""
        # The caller still holds either a synchronous or an API lease. This
        # continuation must never wait for capacity or yield to queued writers.
        job = _Job("embedding", current_account_id(), None, False, self._clock(), running = True)
        job.claimed_at = job.submitted

        def release(_):
            with self._lock:
                self._jobs.remove(job)

        with self._lock:
            self._jobs.append(job)
        # A completed future invokes the callback immediately, outside the lock.
        future.add_done_callback(release)

    @contextmanager
    def chat_swap(self):
        """A live chat's tool continuation owns the handoff through restore.
        Never wait here under the chat lifecycle gates."""
        claim = object()
        trace = telemetry.queued("gpu", kind = "handoff", device = "gpu")
        with self._lock:
            busy = self._swap or any(j.running and not j.independent_of_chat for j in self._jobs)
            if not busy:
                self._swap = claim
        if busy:
            trace.blocked("running")
            trace.finish(outcome = "rejected", error_type = "conflict")
            raise Busy("GPU handoff in progress.")
        trace.granted()
        token = _swap.set(claim)
        try:
            yield
        except BaseException as exc:
            trace.finish(exc)
            raise
        finally:
            _swap.reset(token)
            with self._lock:
                self._swap = None
            trace.finish()

    def chat_should_yield(self):
        """Give a conflicting writer a gap after a short batching grace period."""
        with self._lock:
            if self._swap:
                return False
            now = self._clock()
            # One window for all writers. Staggered submissions must not
            # keep the batch closed for the length of a long reply.
            oldest = next((j for j in self._jobs if j.waiting_for_chat), None)
            if oldest is None:
                return False
            age = now - oldest.submitted
            # Once promoted, the writer must see a full drain even when
            # every reply outlasts the initial batching windows.
            return _writer_window(age)

    def snapshot(self, account):
        with self._lock:
            return [
                {"kind": job.kind, "state": "running" if job.running else "waiting"}
                for job in self._jobs
                if job.account == account and not job.cpu and not job.npu
            ]

    def schedule(self, account):
        from core.inference.schedule import job
        with self._lock:
            now = self._clock()
            rows = {
                j: job(
                    "lease",
                    j.schedule_id,
                    j.kind,
                    now,
                    j.submitted,
                    j.claimed_at if j.running else None,
                    (f"gpu:{i}" for i in sorted(j.devices or ())),
                )
                for j in self._jobs
                if account is None or j.account == account
            }
            for item, row in rows.items():
                # None overlaps every card, but does not identify an execution device.
                if item.cpu or item.npu:
                    row["resource_ids"] = ["npu" if item.npu else "cpu"]
                elif item.devices is None and item.kind != "export":
                    row["gpu_scope"] = "any"
                if item.model and account is None:
                    row["model_label"] = item.model
                if item.admission.reported:
                    row["service_tier"] = item.admission.reported
                if account is None:
                    if item.running:
                        row["reason"] = (
                            "Running on the NPU."
                            if item.npu
                            else "Running on the CPU independently of GPU work."
                            if item.cpu
                            else "Resource lease granted."
                        )
                        continue
                    reason, blockers = self._conflict(item, item.embedding_limit, now)
                    if reason:
                        row["reason"] = reason
                    if blockers:
                        row["blocked_by"] = [rows[other]["id"] for other in blockers]
            return list(rows.values())

    def _conflict(self, job, embedding_limit, now):
        """Shared by admission and read-only inspection under the queue lock."""
        # Stable minimum gives FIFO within a class. Promote after 30s, even under steady chat traffic.
        # A blocked transition yields until its next probe. Work that
        # finishes a suspended chat or frees a resident can run meanwhile.
        contenders = [
            other
            for other in self._jobs
            if job.overlaps(other)
            and (
                other.running
                or other.retry_at <= now
                # Keep promoted writers ahead of fresh API traffic between
                # probes. A live chat's synchronous RAG uses embedding().
                or (job.gpu_embedding and now - other.submitted >= 30)
            )
            and (not self._swap or other.swap is self._swap or other.independent_of_chat)
        ]
        if job not in contenders:
            if self._swap and job.swap is not self._swap and not job.independent_of_chat:
                return "Waiting for the chat model handoff.", []
            if job.waiting_for_chat:
                return "Waiting for chat activity to finish before retrying.", []
            return "Waiting to retry a busy resource.", []
        if job.gpu_embedding:
            # The backend serializes incompatible operations. Let other embeddings
            # share the lease, but keep waiting writers in the FIFO competition.
            active = [j for j in contenders if j.gpu_embedding and j.running]
            if embedding_limit is not None and len(active) >= embedding_limit:
                return "All embedding slots are busy.", active
            contenders = [j for j in contenders if j not in active]
        running = [other for other in contenders if other.running]
        if running:
            if job.npu:
                return "The NPU inference worker is busy.", running
            if job.cpu:
                return "The CPU worker is busy.", running
            return "Another job holds a conflicting resource lease.", running
        first = service_tier.next_in_line(contenders, now)
        if first is not job:
            return "Another queued job has priority.", [first]
        return None, []

    def _claim(
        self,
        job,
        embedding_limit = None,
    ):
        reason = self._try_claim(job, embedding_limit)
        if reason:
            job.trace.blocked(_REASONS.get(reason, "other"))
            return False
        # The work may still find its resource busy. Only the last turn ends the wait.
        job.trace.granted(final = False)
        return True

    def _try_claim(self, job, embedding_limit):
        with self._lock:
            now = self._clock()
            reason, _ = self._conflict(job, embedding_limit, now)
            if reason:
                return reason
            if job.claimed_at is None:  # A retry after Busy is not another turn.
                service_tier.record_grant(
                    job, [j for j in self._jobs if j is job or (not j.running and job.overlaps(j))]
                )
            job.claimed_at = now
            job.running = True
            job.started = False
            return None

    @job_history.scheduled
    async def run(
        self,
        kind,
        work,
        *,
        devices = None,
        cpu = False,
        npu = False,
        model = None,
        beside_chat = False,
        account = None,
        background = False,
        timeout = 1800,
        embedding_limit = None,
        admission = service_tier.AUTO,
        check = None,
        cleanup = None,
    ):
        """Run synchronous work off-loop. A cancelled caller cannot release a live worker's claim."""
        account = account or current_account_id()
        devices = None if devices is None else frozenset(devices)
        if npu and (cpu or beside_chat or devices is not None):
            raise ValueError("NPU placement is exclusive.")
        if cpu and devices is not None:
            raise ValueError("A CPU job cannot reserve GPU devices.")
        timeout = admission.queue_limit(timeout)
        job = _Job(
            kind,
            account,
            devices,
            background,
            self._clock(),
            admission = admission,
            cpu = cpu,
            npu = npu,
            model = model,
            beside_chat = beside_chat,
        )

        job.trace = telemetry.queued(
            "npu" if npu else "cpu" if cpu else "gpu",
            kind = kind,
            # An export has a worker of its own and may not use a GPU at all.
            device = "npu" if npu else "cpu" if cpu else None if kind == "export" else "gpu",
            tier = "background" if background else admission.tier,
        )
        job.embedding_limit = embedding_limit
        job.swap = None if cpu or npu or kind == "embedding" else _swap.get()
        from core.inference.llama_keepwarm import current_load_gate

        gate = None if job.cpu or job.npu else current_load_gate()
        resource = "NPU" if npu else "CPU" if job.cpu else "GPU"

        def expired():
            job.trace.expect("timeout")
            return HTTPException(
                503, f"{resource} busy. Retry later.", headers = {"Retry-After": "5"}
            )

        def attempt():
            # Release from the thread itself. During loop shutdown even a
            # shielded asyncio Task can finish before its executor thread.
            with self._lock:
                if job.abandoned:
                    return
                job.started = True
            try:
                if self._clock() >= job.submitted + timeout:
                    raise expired()
                if gate is not None:
                    with self._lock:
                        if job.abandoned:
                            return
                        if not gate.start_attempt():
                            raise Busy("Inference activity in progress.", chat = job.waiting_for_chat)
                try:
                    with job.trace.attached():
                        return work()
                finally:
                    if gate is not None:
                        gate.finish_attempt()
            finally:
                with self._lock:
                    job.running = False
                    abandoned = job.abandoned
                    if abandoned:
                        self._jobs.remove(job)
                if abandoned:
                    # The caller left earlier. The resource was in use until now.
                    job.trace.finish(outcome = "cancelled")
                    if cleanup:
                        cleanup()

        loop = asyncio.get_running_loop()
        admitted = False
        error = None
        try:
            with self._lock:
                admitted = self._has_capacity(
                    account,
                    api_embedding = kind == "embedding",
                    cpu = job.cpu,
                    npu = job.npu,
                    beside_chat = job.beside_chat,
                )
                if admitted:
                    self._jobs.append(job)
            if not admitted:
                raise HTTPException(
                    429, f"{resource} queue full. Retry later.", headers = {"Retry-After": "5"}
                )
            while True:
                if check is not None:
                    result = check()
                    if inspect.isawaitable(result):
                        await result
                remaining = job.submitted + timeout - self._clock()
                if remaining <= 0:
                    raise expired()
                if gate is not None and job.swap is None:
                    gate.release()
                if self._claim(job, embedding_limit):
                    try:
                        future = loop.run_in_executor(None, copy_context().run, attempt)
                    except BaseException:
                        with self._lock:
                            job.running = False
                        raise
                    future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
                    try:
                        # Executor backlog counts against admission, never
                        # against an operation that already started.
                        done, _ = await asyncio.wait([future], timeout = remaining)
                        if not done:
                            with self._lock:
                                if not job.started:
                                    raise expired()
                        result = await asyncio.shield(future)
                        if result is False and kind == "training":
                            job.trace.expect("error")  # A refused launch answers False.
                        return result
                    except Busy as exc:
                        job.trace.returned("chat_active" if exc.chat else "running")
                        with self._lock:
                            job.waiting_for_chat = exc.chat
                            job.retry_at = self._clock() + 0.05
                if gate is not None:
                    # A tool swap already suspended its chat and cannot
                    # reopen the gate until restore. Never queue under it.
                    if job.swap is not None:
                        raise HTTPException(
                            409, "GPU busy during chat swap.", headers = {"Retry-After": "2"}
                        )
                    gate.release()
                await asyncio.sleep(min(0.05, remaining))
        except BaseException as exc:
            error = exc
            raise
        finally:
            with self._lock:
                job.abandoned = True
                deferred = job.running and job.started
                if admitted and not deferred:
                    self._jobs.remove(job)
            if not deferred:
                job.trace.finish(error)
            error = None  # Its traceback holds this frame, and with it the work's tensors.
            if not deferred and cleanup:
                await asyncio.shield(loop.run_in_executor(None, copy_context().run, cleanup))


scheduler = Scheduler()
