# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What ``plan_load`` can and cannot conclude about sharing the computer: contention, coexistence, weight reuse and evictions. Pure functions over JSON the plan already read as the caller. Every answer is likely, unlikely or unknown; a read that failed, or a fact Unsloth Studio does not report to this caller, gives unknown and never a guess."""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any, Optional

from core.inference import model_identity
from studio_mcp.outputs import (
    PlanCoexistence,
    PlanContention,
    PlanEviction,
    PlanWeightReuse,
    PlanWork,
    SlotModel,
)
from studio_mcp.tools import as_dict, integer, number, opt_text, strings

MIB = 1024**2
GIB = 1024**3
# One idle desktop frame reads a few percent; sustained work reads far more.
BUSY_GPU_PCT = 20.0
# Backends whose hardware rows count memory of the card itself.
CARD_BACKENDS = ("cuda", "rocm")
MEDIA = ("image", "video")
# Each of these says the estimate left something out, so a fit is unproven.
UNSIZED_FLAGS = ("drafter_kv_unsized", "adapters_unsized", "moe_offload_unmodelled")


@dataclasses.dataclass(frozen = True)
class Evidence:
    """One planned load and everything read for it. None for a read that failed."""

    slot_kind: str
    model: str
    status: Any
    image: Any
    video: Any
    stt: Any
    schedule: Any
    hardware: Any
    estimate: dict
    slots: list[SlotModel]
    would_evict: list[SlotModel]
    exact: bool
    refuse: bool
    mode: Optional[str]
    # Whether the load touches a GPU; None when that is not known.
    on_gpu: Optional[bool]
    alongside: bool
    listed: bool
    quant: Optional[str] = None
    # False when quant is only the repo's default pick, not what the caller named.
    quant_asked: bool = False
    filename: Optional[str] = None
    h3_task: Optional[str] = None
    manual_layers: bool = False
    own_settings: bool = False

    @property
    def same_repo(self) -> list[SlotModel]:
        return [
            slot
            for slot in self.slots
            if slot.kind == self.slot_kind
            and model_identity.same_repo(slot.model, self.model, probe = True)
        ]

    @property
    def others(self) -> list[SlotModel]:
        same = self.same_repo
        return [slot for slot in self.slots if slot not in same]

    @property
    def primary(self) -> Optional[SlotModel]:
        serving = strings(as_dict(self.status).get("serving"))
        return SlotModel(kind = "llm", model = serving[0]) if serving else None

    @property
    def replaced(self) -> Optional[SlotModel]:
        """The chat model whose place a chat load takes: only alongside=true keeps it."""
        return self.primary if self.slot_kind == "llm" and not self.alongside else None

    @property
    def chat_loading(self) -> bool:
        status = as_dict(self.status)
        return status.get("load_in_flight") is True or bool(strings(status.get("loading")))

    @property
    def blind_spot(self) -> Optional[str]:
        """Why the loaded models may not all be listed."""
        reads = (self.status, self.image, self.video, self.stt)
        # {} is no answer either: every status route names what is loaded.
        if not all(isinstance(read, dict) and read for read in reads):
            return "status_unavailable"
        # A managed account is told only that a model it may not see holds the slot.
        if any(read.get("yours") is False for read in reads):
            return "another_accounts_model"
        return "load_in_progress" if self.chat_loading else None


def _devices(hardware: Any) -> list[dict]:
    rows = as_dict(hardware).get("devices")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _rows(schedule: Any, key: str) -> Optional[list[dict]]:
    rows = as_dict(schedule).get(key)
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else None


def _gpu_ids(schedule: Any) -> list[str]:
    return [
        row["id"]
        for row in _rows(schedule, "resources") or []
        if row.get("kind") == "gpu" and opt_text(row.get("id"))
    ]


def contention(evidence: Evidence) -> PlanContention:
    """Whether the load, or the model once loaded, competes with work running now. The schedule lists only the caller's own work, so GPU use is what speaks for everybody else's."""
    jobs = _rows(evidence.schedule, "jobs")
    gpus = set(_gpu_ids(evidence.schedule))
    wanted = (set() if evidence.on_gpu is True else {"cpu"}) | (
        set() if evidence.on_gpu is False else gpus
    )

    def shares(job: dict) -> Optional[bool]:
        used = set(strings(job.get("resource_ids")))
        if not used:
            return None
        if not used & wanted:
            return False
        # With several GPUs nothing says which one the load would take.
        certain = evidence.on_gpu is not None and (len(wanted) == 1 or wanted <= used)
        return True if certain else None

    verdicts = [(job, shares(job)) for job in jobs or []]
    relevant = [(job, verdict) for job, verdict in verdicts if verdict is not False]
    counts = Counter(
        (kind, state)
        for job, _ in relevant
        if (kind := opt_text(job.get("kind"))) and (state := opt_text(job.get("state")))
    )
    use = [number(row.get("gpu_utilization_pct")) for row in _devices(evidence.hardware)]
    known_use = [pct for pct in use if pct is not None]
    busy = [pct >= BUSY_GPU_PCT for pct in known_use]
    all_read = bool(use) and len(known_use) == len(use)

    if evidence.chat_loading:
        likelihood, reason = "likely", "load_in_progress"
    elif any(verdict is True for _, verdict in relevant):
        likelihood, reason = "likely", "work_on_same_device"
    elif evidence.on_gpu is True and all_read and all(busy):
        likelihood, reason = "likely", "gpu_in_use"
    elif relevant:
        likelihood, reason = "unknown", "work_on_unknown_device"
    elif jobs is None or not isinstance(evidence.status, dict):
        likelihood, reason = "unknown", "status_unavailable"
    elif evidence.on_gpu is not True:
        likelihood, reason = "unknown", "only_own_work_visible"
    elif any(busy):
        likelihood, reason = "unknown", "work_on_unknown_device"
    elif all_read:
        likelihood, reason = "unlikely", "gpu_idle"
    else:
        likelihood, reason = "unknown", "only_own_work_visible"
    return PlanContention(
        likelihood = likelihood,
        reason = reason,
        work = [
            PlanWork(kind = kind, state = state, count = count)
            for (kind, state), count in sorted(counts.items())
        ],
        gpu_utilization_pct = max(known_use, default = None),
    )


@dataclasses.dataclass(frozen = True)
class _Memory:
    likelihood: str
    reason: str
    need: Optional[int] = None
    free: Optional[int] = None


def _memory(evidence: Evidence) -> _Memory:
    """Whether the load fits in the GPU memory free now, by the rule Unsloth Studio applies: the estimate plus its margin."""
    from core.inference.gpu_residency import FIT_MARGIN_MIB

    estimate = evidence.estimate
    need = integer(estimate.get("gpu_bytes")) if estimate.get("available") is True else None
    free = []
    for row in _devices(evidence.hardware):
        total, used = number(row.get("vram_total_gb")), number(row.get("vram_used_gb"))
        if total is not None and used is not None:
            free.append(int(max(total - used, 0.0) * GIB))
    largest = max(free, default = None)

    def answer(likelihood: str, reason: str) -> _Memory:
        return _Memory(likelihood, reason, need, largest)

    if not need:
        return answer("unknown", "no_memory_estimate")
    gpus = [r for r in _rows(evidence.schedule, "resources") or [] if r.get("kind") == "gpu"]
    if as_dict(evidence.hardware).get("backend") not in CARD_BACKENDS or not gpus:
        return answer("unknown", "gpu_memory_unknown")
    # Unsloth Studio never trusts a free figure for memory shared with the system.
    if any((opt_text(row.get("detail")) or "").endswith(" shared") for row in gpus):
        return answer("unknown", "shared_memory")
    if not free or len(free) != len(_devices(evidence.hardware)):
        return answer("unknown", "gpu_memory_unknown")
    margin = FIT_MARGIN_MIB * MIB
    floor = need
    if estimate.get("context_is_pinned") is False:
        floor = integer(estimate.get("gpu_floor_bytes")) or 0
    if floor and floor + margin > sum(free):
        if evidence.manual_layers:
            return answer("unknown", "manual_layers")
        return answer("unlikely", "short_of_memory")
    if need + margin > largest:
        reason = "needs_shorter_context" if floor != need else "needs_several_gpus"
        return answer("unknown", reason)
    if estimate.get("kv_estimable") is False or any(
        estimate.get(flag) is True for flag in UNSIZED_FLAGS
    ):
        return answer("unknown", "estimate_incomplete")
    if evidence.chat_loading or any(slot.kind in MEDIA for slot in evidence.others):
        # Memory a render or a running load has still to take reads as free.
        return answer("unknown", "memory_still_to_be_taken")
    return answer("likely", "fits_free_memory")


def _surely_unloaded(evidence: Evidence, slot: SlotModel) -> bool:
    """Whether Off unloads this model for the load, rather than only if the load reaches the GPU."""
    status = as_dict(evidence.status)
    if slot.kind == "llm" and slot.model not in strings(status.get("serving")):
        return False
    if slot.kind == evidence.slot_kind:
        return True
    if slot.kind == "llm" and status.get("is_audio") is True:
        return False
    return evidence.on_gpu is True and bool(_devices(evidence.hardware))


def coexistence(evidence: Evidence, reuse: PlanWeightReuse) -> PlanCoexistence:
    """Whether every other loaded model would still be loaded afterwards."""
    memory = _memory(evidence)
    leaving = [slot for slot in evidence.would_evict if slot in evidence.others]
    if evidence.blind_spot:
        likelihood, reason = "unknown", evidence.blind_spot
    elif not evidence.others:
        likelihood, reason = "likely", "nothing_else_loaded"
    elif evidence.slot_kind == "stt" and leaving:
        likelihood, reason = "unknown", "depends_on_engine"
    elif reuse.likelihood == "likely":
        # The chat claims the GPU again, which can still unload an image or video model.
        claims = any(slot.kind in MEDIA for slot in leaving)
        likelihood, reason = "unknown" if claims else "likely", "same_model_loaded"
    elif evidence.slot_kind != "stt" and evidence.mode is None:
        likelihood, reason = "unknown", "mode_unknown"
    elif evidence.refuse:
        likelihood, reason = "unlikely", "may_be_refused"
    elif not leaving:
        likelihood, reason = "likely", "unloads_nothing"
    elif evidence.replaced in leaving:
        likelihood, reason = "unlikely", "replaces_chat_model"
    elif evidence.mode == "off":
        sure = any(_surely_unloaded(evidence, slot) for slot in leaving)
        likelihood, reason = (
            ("unlikely", "keeps_one_model") if sure else ("unknown", "depends_on_device")
        )
    else:
        likelihood, reason = memory.likelihood, memory.reason
    return PlanCoexistence(
        likelihood = likelihood, reason = reason, need_bytes = memory.need, free_bytes = memory.free
    )


def _quant_of(evidence: Evidence, slot: SlotModel) -> Optional[str]:
    status = as_dict(evidence.status)
    serving, quants = status.get("serving"), status.get("serving_quants")
    # Two quants of one repo share a name, so the name alone picks neither.
    if isinstance(serving, list) and isinstance(quants, list) and len(serving) == len(quants):
        if serving.count(slot.model) == 1 and (
            quant := opt_text(quants[serving.index(slot.model)])
        ):
            return quant
    return model_identity.split_variant(slot.model, probe = True)[1]


def weight_reuse(evidence: Evidence) -> PlanWeightReuse:
    """Whether the load would be answered by weights already in memory."""
    if evidence.slot_kind == "stt":
        same = [
            slot
            for slot in evidence.slots
            if slot.kind == "stt"
            and model_identity.same_model(slot.model, evidence.model, probe = True)
        ]
        if same:
            return PlanWeightReuse(
                likelihood = "likely", reason = "same_model_loaded", resident = same[0]
            )
    same = evidence.same_repo
    if not same:
        if evidence.blind_spot:
            return PlanWeightReuse(reason = evidence.blind_spot)
        return PlanWeightReuse(likelihood = "unlikely", reason = "not_loaded")
    if evidence.slot_kind in MEDIA:
        status = as_dict(evidence.image if evidence.slot_kind == "image" else evidence.video)
        held = (opt_text(status.get("gguf_filename")), opt_text(status.get("h3_task")))
        for loaded, asked in zip(held, (evidence.filename, evidence.h3_task)):
            if loaded and asked and loaded.lower() != asked.lower():
                return PlanWeightReuse(
                    likelihood = "unlikely", reason = "other_variant_loaded", resident = same[0]
                )
        return PlanWeightReuse(reason = "may_load_again", resident = same[0])
    if not evidence.listed:
        return PlanWeightReuse(reason = "variant_unknown", resident = same[0])
    if evidence.quant is None:
        matching, unnamed = same, []
    else:
        quants = [(slot, _quant_of(evidence, slot)) for slot in same]
        matching = [s for s, q in quants if q and model_identity.same_variant(q, evidence.quant)]
        unnamed = [slot for slot, quant in quants if quant is None]
    if not matching:
        if unnamed or not evidence.quant_asked:
            return PlanWeightReuse(reason = "variant_unknown", resident = (unnamed or same)[0])
        return PlanWeightReuse(
            likelihood = "unlikely", reason = "other_variant_loaded", resident = same[0]
        )
    resident = matching[0]
    if evidence.own_settings:
        return PlanWeightReuse(reason = "settings_may_differ", resident = resident)
    if resident.model not in strings(as_dict(evidence.status).get("serving")):
        return PlanWeightReuse(reason = "may_load_again", resident = resident)
    return PlanWeightReuse(likelihood = "likely", reason = "same_model_loaded", resident = resident)


def _held_bytes(evidence: Evidence, slot: SlotModel) -> Optional[int]:
    payload = {"image": evidence.image, "video": evidence.video}.get(slot.kind)
    if slot == evidence.primary:
        payload = evidence.status
    held = integer(as_dict(payload).get("resident_mib"))
    return held * MIB if held else None


def evictions(evidence: Evidence, reuse: PlanWeightReuse) -> list[PlanEviction]:
    """How likely each model in ``would_evict`` is to go, which that list alone does not say."""
    memory = _memory(evidence)
    replaced = evidence.replaced
    pool = [slot for slot in evidence.would_evict if slot != replaced]

    def judge(slot: SlotModel) -> tuple[str, str]:
        if evidence.slot_kind == "stt":
            return "unknown", "depends_on_engine"
        if reuse.likelihood == "likely":
            return "unknown" if slot.kind in MEDIA else "unlikely", "same_model_loaded"
        if slot == reuse.resident and reuse.likelihood == "unknown":
            return "unknown", reuse.reason
        if evidence.mode is None:
            return "unknown", "mode_unknown"
        if slot == replaced:
            return "likely", "replaces_chat_model"
        if evidence.mode == "off":
            if evidence.exact or _surely_unloaded(evidence, slot):
                return "likely", "keeps_one_model"
            return "unknown", "depends_on_device"
        if evidence.blind_spot:
            return "unknown", evidence.blind_spot
        if memory.likelihood == "likely":
            return "unlikely", memory.reason
        if memory.likelihood == "unlikely":
            # The model being replaced may free enough, and with several left any may be chosen.
            if replaced in evidence.would_evict or len(pool) > 1:
                return "unknown", memory.reason
            return "likely", memory.reason
        return "unknown", memory.reason

    rows = []
    for slot in evidence.would_evict:
        likelihood, reason = judge(slot)
        rows.append(
            PlanEviction(
                kind = slot.kind,
                model = slot.model,
                likelihood = likelihood,
                reason = reason,
                held_bytes = _held_bytes(evidence, slot),
            )
        )
    return rows
