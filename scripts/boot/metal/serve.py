#!/usr/bin/env python3
"""OpenAI-compatible adapter for bare-metal Aiah model generation."""

import argparse
from enum import Enum
import ipaddress
import json
import math
import os
from pathlib import Path
import signal
import select
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import uuid
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONTEXT = 32768
DEFAULT_CONTEXT = 4096
VOCAB = 248320
SAMPLER_BYTES = 64 * 1024 * 1024
SAMPLER_SYNC_BYTES = 57 * 1024 * 1024
PERSISTENT_REQ_BYTES = SAMPLER_SYNC_BYTES + 64
SAMPLER_HINT_COUNT_BYTES = SAMPLER_SYNC_BYTES + 508
SAMPLER_HINT_TOKENS_BYTES = SAMPLER_SYNC_BYTES + 512
SAMPLER_HINT_MAX_TOKENS = 512
TOKEN_BASE_BYTES = 62 * 1024 * 1024
MODEL_BASE_BYTES = 0x100000000
DRAFT_MODEL_BASE_BYTES = 0x200000000
DRAFT_CACHE_BASE_BYTES = 0x240000000
DRAFT_CACHE_BYTES = 0x40000000
LOW_RAM_BYTES = 64 * 1024 * 1024
LOW_RAM_BELOW_4G = 2048 * 1024 * 1024
GUEST_RAM_BYTES = 5416 * 1024 * 1024
MODEL_MAPPING_ALIGNMENT = 8 * 1024 * 1024
PAGE_BYTES = 4096
CACHE_ALIAS_BYTES = LOW_RAM_BELOW_4G - LOW_RAM_BYTES
LOCAL_CHECKPOINT_BYTES = (24 * 32 * 128 * 128 + 24 * 3 * 8192) * 4
QWEN_FULL_LAYERS = 8
QWEN_LIN_LAYERS = 24
QWEN_HEADS = 16
QWEN_KV_HEADS = 4
QWEN_HEAD_DIM = 256
QWEN_KV_DIM = QWEN_KV_HEADS * QWEN_HEAD_DIM
QWEN_SSM_CONV_DIM = 8192
QWEN_SPEC_ROLLBACK_SLOTS = 12
QWEN_SPEC_QKV_BYTES = QWEN_LIN_LAYERS * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM * 4
QWEN_RAM_CACHE_SLOTS = 8
QWEN_RAM_CACHE_MAX_TOKENS = 1024
QWEN_RAM_SLOT_KV_STRIDE = QWEN_RAM_CACHE_MAX_TOKENS * QWEN_KV_DIM * 2
QWEN_RAM_SLOT_KV_BYTES = QWEN_FULL_LAYERS * 2 * QWEN_RAM_SLOT_KV_STRIDE
QWEN_RAM_SLOT_BYTES = QWEN_RAM_SLOT_KV_BYTES + LOCAL_CHECKPOINT_BYTES
PERSISTENT_RAM_SLOT_LIMIT = 1
PREFIX_CACHE_ABI = "qwen35-4b-q6_k-prefix-v4"
PREFIX_CHECKPOINT_TOKENS = 16
RAM_PREFIX_SLOT_IDS = tuple(range(1, QWEN_RAM_CACHE_SLOTS + 1))
ENDOFTEXT_TOKEN_ID = 248044
MODEL_ID = "llama-server"

MTP_PERSIST_MAGIC = 0x5050544D  # "MTPP"
MTP_PERSIST_VERSION = 1
MTP_PERSIST_HEADER_BYTES = 128
MTP_HIDDEN = 2560
MTP_HEADS = QWEN_HEADS
MTP_KV_HEADS = QWEN_KV_HEADS
MTP_HEAD_DIM = QWEN_HEAD_DIM
MTP_KV_DIM = QWEN_KV_DIM
MTP_DYN_SLOTS = 1040
MTP_EMBD_ROW_BYTES = (MTP_HIDDEN // 256) * 210
MTP_BITMAP_BYTES = (VOCAB + 7) // 8
MTP_RAM_CACHE_SLOTS = QWEN_RAM_CACHE_SLOTS
MTP_RAM_CACHE_MAX_TOKENS = QWEN_RAM_CACHE_MAX_TOKENS
MTP_RAM_SLOT_KV_STRIDE = MTP_RAM_CACHE_MAX_TOKENS * MTP_KV_DIM * 2
MTP_RAM_SLOT_KV_BYTES = 2 * MTP_RAM_SLOT_KV_STRIDE
MTP_RAM_SLOT_LAST_H_BYTES = MTP_HIDDEN * 2
MTP_DRAFT_CACHE_BYTES = 1024 * 1024 * 1024


def _align64(value):
    return (value + 63) & ~63


def mtp_cache_layout(context):
    """Exact DRAFT_CACHE_BASE buffer offsets matching scripts/boot/metal/kernel/qwen35_mtp.c."""
    if type(context) is not int or context < 1:
        return None
    target_h_bytes = context * MTP_HIDDEN * 2
    kv_bytes = MTP_KV_HEADS * context * MTP_HEAD_DIM * 2
    scores_bytes = MTP_HEADS * context * 4
    ptr = 0
    meta_off = ptr
    ptr = _align64(ptr + MTP_PERSIST_HEADER_BYTES)
    target_h_off = ptr
    ptr = _align64(ptr + target_h_bytes)
    kv_k_off = ptr
    ptr = _align64(ptr + kv_bytes)
    kv_v_off = ptr
    ptr = _align64(ptr + kv_bytes)
    attn_scores_off = ptr
    ptr = _align64(ptr + scores_bytes)
    dyn_rows_off = ptr
    ptr = _align64(ptr + MTP_DYN_SLOTS * MTP_EMBD_ROW_BYTES)
    dyn_ids_off = ptr
    ptr = _align64(ptr + MTP_DYN_SLOTS * 4)
    dyn_bitmap_off = ptr
    ptr = _align64(ptr + MTP_BITMAP_BYTES)
    if ptr > MTP_DRAFT_CACHE_BYTES:
        return None
    slot_stride = _align64(MTP_RAM_SLOT_KV_BYTES) + _align64(MTP_RAM_SLOT_LAST_H_BYTES)
    ram_slots = []
    if ptr + MTP_RAM_CACHE_SLOTS * slot_stride <= MTP_DRAFT_CACHE_BYTES:
        for _ in range(MTP_RAM_CACHE_SLOTS):
            kv_off = ptr
            ptr = _align64(ptr + MTP_RAM_SLOT_KV_BYTES)
            last_h_off = ptr
            ptr = _align64(ptr + MTP_RAM_SLOT_LAST_H_BYTES)
            ram_slots.append((kv_off, last_h_off))
    return {
        "meta": meta_off,
        "target_h": target_h_off,
        "kv_k": kv_k_off,
        "kv_v": kv_v_off,
        "attn_scores": attn_scores_off,
        "dyn_rows": dyn_rows_off,
        "dyn_ids": dyn_ids_off,
        "dyn_bitmap": dyn_bitmap_off,
        "ram_slots": ram_slots,
        "end": ptr,
    }


def mtp_slot0_slices(context, checkpoint):
    """Return DRAFT_CACHE_BASE (offset, length) slices for Slot 0 at `checkpoint` tokens."""
    if type(checkpoint) is not int or checkpoint < 1 or checkpoint > context:
        return None
    layout = mtp_cache_layout(context)
    if layout is None:
        return None
    # Bytes [0..15]: magic, version, slot0.tokens, slot0.kv_start (never clobbers ram_slots[0..7]).
    slices = [(0, 16)]
    if checkpoint > 1:
        kv_len = (checkpoint - 1) * MTP_HEAD_DIM * 2
        live_head_stride = context * MTP_HEAD_DIM * 2
        for kvh in range(MTP_KV_HEADS):
            slices.append((layout["kv_k"] + kvh * live_head_stride, kv_len))
        for kvh in range(MTP_KV_HEADS):
            slices.append((layout["kv_v"] + kvh * live_head_stride, kv_len))
    slices.append((
        layout["target_h"] + (checkpoint - 1) * MTP_RAM_SLOT_LAST_H_BYTES,
        MTP_RAM_SLOT_LAST_H_BYTES,
    ))
    return slices


def mtp_ram_slot_slices(context, slot_id, checkpoint):
    """Return DRAFT_CACHE_BASE (offset, length) slices for RAM slot `slot_id` (1..8)."""
    if (
        type(slot_id) is not int
        or not (1 <= slot_id <= MTP_RAM_CACHE_SLOTS)
        or type(checkpoint) is not int
        or checkpoint < 1
        or checkpoint > context
        or checkpoint > MTP_RAM_CACHE_MAX_TOKENS
    ):
        return None
    layout = mtp_cache_layout(context)
    if layout is None or len(layout["ram_slots"]) < slot_id:
        return None
    # Bytes [0..7]: magic, version; [16 + (slot_id-1)*8 .. +8]: this slot's meta ONLY.
    slices = [(0, 8), (16 + (slot_id - 1) * 8, 8)]
    kv_off, last_h_off = layout["ram_slots"][slot_id - 1]
    if checkpoint > 1:
        kv_len = (checkpoint - 1) * MTP_HEAD_DIM * 2
        ram_head_stride = MTP_RAM_CACHE_MAX_TOKENS * MTP_HEAD_DIM * 2
        for kvh in range(MTP_KV_HEADS):
            slices.append((kv_off + kvh * ram_head_stride, kv_len))
        for kvh in range(MTP_KV_HEADS):
            slices.append((kv_off + MTP_RAM_SLOT_KV_STRIDE + kvh * ram_head_stride, kv_len))
    slices.append((last_h_off, MTP_RAM_SLOT_LAST_H_BYTES))
    return slices


def _format_draft_slices_cmd(op, path, slices):
    parts = [op, str(path), str(len(slices))]
    for off, length in slices:
        parts.append(str(off))
        parts.append(str(length))
    return " ".join(parts) + "\n"


def _validate_mtp_bin_file(path, expected_bytes, expected_tokens):
    try:
        with open(path, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size != expected_bytes:
                return False
            hdr = handle.read(16)
            if len(hdr) != 16:
                return False
            magic, version, tokens, kv_start = struct.unpack("<4I", hdr)
            return (
                magic == MTP_PERSIST_MAGIC
                and version == MTP_PERSIST_VERSION
                and tokens == expected_tokens
                and kv_start == 0
            )
    except OSError:
        return False


def qwen_total_cache_bytes(context):
    kv_bytes = QWEN_FULL_LAYERS * 2 * context * QWEN_KV_DIM * 2
    return (
        kv_bytes
        + LOCAL_CHECKPOINT_BYTES * 3
        + QWEN_HEADS * context * 4
        + QWEN_SPEC_QKV_BYTES * 2
    )


def qwen_ram_slot_storage_offset(context, slot_id):
    if type(slot_id) is not int or not (1 <= slot_id <= QWEN_RAM_CACHE_SLOTS):
        return None
    base = qwen_total_cache_bytes(context)
    if base + QWEN_RAM_CACHE_SLOTS * QWEN_RAM_SLOT_BYTES > CACHE_ALIAS_BYTES - PAGE_BYTES:
        return None
    return base + (slot_id - 1) * QWEN_RAM_SLOT_BYTES


def checkpoint_marker_offset(model_size):
    del model_size
    return 0


def cache_capacity(model_size):
    del model_size
    return max(0, CACHE_ALIAS_BYTES - PAGE_BYTES)


def _pread_exact(fd, length, offset):
    chunks = []
    remaining = length
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            raise EOFError("Unexpected EOF reading high RAM backing file")
        chunks.append(chunk)
        remaining -= len(chunk)
        pos += len(chunk)
    return b"".join(chunks)


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.pwrite(fd, view[written:], offset + written)
        if count <= 0:
            raise OSError("Short write to high RAM backing file")
        written += count


def _token_lcp(a, b):
    """Return the longest common prefix length of two token sequences."""
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit


class AdapterError(Exception):
    def __init__(self, message, status=400, code="invalid_request_error"):
        super().__init__(message)
        self.status, self.code = status, code


class StateTransitionError(RuntimeError):
    """Raised when an internal state machine transition is invalid."""


class StateMachine:
    """Validated finite state machine with optional thread-safety and sticky terminal states."""

    def __init__(self, initial, transitions, *, name="state", sticky_terminal=False, thread_safe=False):
        self._state = initial
        self._transitions = transitions
        self._name = name
        self._sticky_terminal = sticky_terminal
        self._lock = threading.Lock() if thread_safe else None

    @property
    def state(self):
        if self._lock is not None:
            with self._lock:
                return self._state
        return self._state

    @property
    def is_terminal(self):
        return not self._transitions[self.state]

    def transition(self, target):
        def _step():
            allowed = self._transitions[self._state]
            if self._sticky_terminal and not allowed:
                return False
            if target not in allowed:
                raise StateTransitionError(
                    f"Invalid {self._name} transition: {self._state.value} -> {target.value}"
                )
            self._state = target
            return True

        if self._lock is not None:
            with self._lock:
                return _step()
        return _step()


class PrefixCacheState(Enum):
    EMPTY = "empty"
    READY = "ready"
    IN_FLIGHT = "in_flight"
    CANCELLED_CONFIRMED = "cancelled_confirmed"


_PREFIX_TRANSITIONS = {
    PrefixCacheState.EMPTY: {PrefixCacheState.EMPTY, PrefixCacheState.IN_FLIGHT},
    PrefixCacheState.READY: {PrefixCacheState.EMPTY, PrefixCacheState.IN_FLIGHT},
    PrefixCacheState.IN_FLIGHT: {
        PrefixCacheState.EMPTY,
        PrefixCacheState.READY,
        PrefixCacheState.CANCELLED_CONFIRMED,
    },
    PrefixCacheState.CANCELLED_CONFIRMED: {PrefixCacheState.EMPTY, PrefixCacheState.READY},
}


class PrefixCacheMachine(StateMachine):
    """Explicit state machine managing prefix checkpoint lifecycle."""

    def __init__(self):
        super().__init__(PrefixCacheState.EMPTY, _PREFIX_TRANSITIONS, name="prefix cache")
        self.cache = None
        self.pending = None

    def invalidate(self):
        self.transition(PrefixCacheState.EMPTY)
        self.cache = None
        self.pending = None

    def set_cache(self, value):
        if value is None:
            self.invalidate()
            return
        self.cache = value
        self.pending = None
        self._state = PrefixCacheState.READY

    def plan(self, tokens, save, reuse):
        self.transition(PrefixCacheState.IN_FLIGHT)
        if reuse == 0:
            self.cache = None
        self.pending = {
            "tokens": tokens[:save],
            "checkpoint": save,
            "reuse": reuse,
            "started": False,
            "saved": False,
        }

    def mark_started(self):
        if self.state is PrefixCacheState.IN_FLIGHT and self.pending is not None:
            self.pending["started"] = True

    def mark_saved(self):
        if self.state is PrefixCacheState.IN_FLIGHT and self.pending is not None:
            self.pending["saved"] = True

    def confirm_cancelled(self, acknowledged):
        self.transition(PrefixCacheState.CANCELLED_CONFIRMED)
        self.pending["tokens"] = self.pending["tokens"][:acknowledged]
        self.pending["checkpoint"] = acknowledged
        self.pending["confirmed_on_cancel"] = True

    def commit(self, context, model_identity, abi, keep_existing=False):
        if self.state not in (PrefixCacheState.IN_FLIGHT, PrefixCacheState.CANCELLED_CONFIRMED):
            raise StateTransitionError(
                f"Cannot commit prefix cache from state {self.state.value}"
            )
        if keep_existing:
            if self.cache is not None:
                self.transition(PrefixCacheState.READY)
            else:
                self.transition(PrefixCacheState.EMPTY)
            self.pending = None
            return
        pending = self.pending
        if pending and pending["checkpoint"] > 0:
            self.transition(PrefixCacheState.READY)
            self.cache = {
                "tokens": pending["tokens"],
                "checkpoint": pending["checkpoint"],
                "context": context,
                "model": model_identity,
                "abi": abi,
            }
        else:
            self.transition(PrefixCacheState.EMPTY)
            self.cache = None
        self.pending = None


class GuestRunState(Enum):
    LAUNCHING = "launching"
    RUNNING = "running"
    SAMPLING = "sampling"
    COMPLETED = "completed"
    STOPPED_BY_CALLBACK = "stopped_by_callback"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    FAILED = "failed"


_GUEST_RUN_TRANSITIONS = {
    GuestRunState.LAUNCHING: {
        GuestRunState.RUNNING,
        GuestRunState.CANCELLED,
        GuestRunState.TIMED_OUT,
        GuestRunState.FAILED,
    },
    GuestRunState.RUNNING: {
        GuestRunState.SAMPLING,
        GuestRunState.COMPLETED,
        GuestRunState.STOPPED_BY_CALLBACK,
        GuestRunState.CANCELLED,
        GuestRunState.TIMED_OUT,
        GuestRunState.FAILED,
    },
    GuestRunState.SAMPLING: {
        GuestRunState.RUNNING,
        GuestRunState.CANCELLED,
        GuestRunState.TIMED_OUT,
        GuestRunState.FAILED,
    },
    GuestRunState.COMPLETED: set(),
    GuestRunState.STOPPED_BY_CALLBACK: set(),
    GuestRunState.CANCELLED: set(),
    GuestRunState.TIMED_OUT: set(),
    GuestRunState.FAILED: set(),
}


class GuestRunMachine(StateMachine):
    """Thread-safe state machine for a single guest subprocess execution."""

    def __init__(self):
        super().__init__(
            GuestRunState.LAUNCHING,
            _GUEST_RUN_TRANSITIONS,
            name="guest run",
            sticky_terminal=True,
            thread_safe=True,
        )


class StreamState(Enum):
    IDLE = "idle"
    TEXT_STREAMING = "text_streaming"
    TOOL_EMITTED = "tool_emitted"
    FINISHED = "finished"


_STREAM_TRANSITIONS = {
    StreamState.IDLE: {StreamState.TEXT_STREAMING, StreamState.TOOL_EMITTED, StreamState.FINISHED},
    StreamState.TEXT_STREAMING: {StreamState.TEXT_STREAMING, StreamState.TOOL_EMITTED, StreamState.FINISHED},
    StreamState.TOOL_EMITTED: {StreamState.TOOL_EMITTED, StreamState.FINISHED},
    StreamState.FINISHED: set(),
}


class StreamStateMachine(StateMachine):
    """Explicit state machine governing SSE response streaming lifecycle."""

    def __init__(self):
        super().__init__(StreamState.IDLE, _STREAM_TRANSITIONS, name="stream")

    @property
    def started(self):
        return self.state is not StreamState.IDLE


class TokenizerProcess:
    """Persistent line-JSON bridge to the model-pinned native tokenizer."""
    def __init__(self, executable, model):
        self.lock = threading.Lock()
        try:
            self.child = subprocess.Popen([executable, "--model", model], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1)
            ready = self.request({"op": "ready"})
            if ready != {"ready": True}:
                raise RuntimeError("tokenizer did not report ready")
        except Exception as error:
            self.close()
            raise RuntimeError("Could not start the pinned model tokenizer") from error

    def request(self, payload):
        with self.lock:
            if self.child.poll() is not None:
                raise AdapterError("Tokenizer process exited", 502, "tokenizer_error")
            try:
                self.child.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self.child.stdin.flush()
                line = self.child.stdout.readline()
                if not line or len(line) > 2 * 1024 * 1024:
                    raise ValueError("missing or oversized response")
                value = json.loads(line)
                if isinstance(value, dict) and "error" in value:
                    raise ValueError("operation failed")
                return value
            except (OSError, ValueError, json.JSONDecodeError) as error:
                raise AdapterError("Tokenizer process returned an invalid response", 502, "tokenizer_error") from error

    def sample_fast(self):
        with self.lock:
            if self.child.poll() is not None:
                raise AdapterError("Tokenizer process exited", 502, "tokenizer_error")
            try:
                self.child.stdin.write("S\n")
                self.child.stdin.flush()
                line = self.child.stdout.readline().strip()
                if not line.isdecimal():
                    raise ValueError("invalid fast sample response")
                return int(line)
            except (OSError, ValueError) as error:
                raise AdapterError("Tokenizer process returned an invalid response", 502, "tokenizer_error") from error

    def sample_spec_fast(self):
        with self.lock:
            if self.child.poll() is not None:
                raise AdapterError("Tokenizer process exited", 502, "tokenizer_error")
            try:
                self.child.stdin.write("P\n")
                self.child.stdin.flush()
                line = self.child.stdout.readline().strip()
                if not line:
                    raise ValueError("empty fast sample-spec response")
                parts = line.split(",")
                if any(not p.isdecimal() for p in parts):
                    raise ValueError("invalid fast sample-spec response")
                return [int(p) for p in parts]
            except (OSError, ValueError) as error:
                raise AdapterError("Tokenizer process returned an invalid response", 502, "tokenizer_error") from error

    def close(self):
        child = getattr(self, "child", None)
        if child:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            for pipe in (child.stdin, child.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass


class MetalAdapter:
    @staticmethod
    def _resolve_draft_model_path(guest, draft_model=None):
        draft_disabled = os.environ.get("AIAH_METAL_DISABLE_DRAFT", "").lower() == "true"
        if draft_disabled:
            return None
        if draft_model is not None:
            return draft_model if os.path.isfile(draft_model) else None
        if isinstance(guest, (str, os.PathLike)):
            mtp_candidate = os.path.join(guest, "mtp.bin")
            draft_candidate = os.path.join(guest, "draft.gguf")
            if os.path.isfile(mtp_candidate):
                return mtp_candidate
            if os.path.isfile(draft_candidate):
                return draft_candidate
        return None

    def _mtp_active(self):
        if not self.draft_model_path:
            return False
        if os.environ.get("AIAH_METAL_DISABLE_DRAFT", "").lower() == "true":
            return False
        return (
            os.path.basename(self.draft_model_path).endswith("mtp.bin")
            and os.path.isfile(self.draft_model_path)
        )

    def __init__(
        self,
        guest,
        tokenizer,
        context=DEFAULT_CONTEXT,
        model=None,
        prefix_cache_dir=None,
        draft_model=None,
        start_warm_guest=False,
        wait_for_stage_file=None,
        stage_wait_timeout=120.0,
    ):
        self.guest, self.context = guest, context
        self.lock = threading.Lock()
        self.transaction_lock = threading.Lock()
        self.child = None
        self.model_path = model
        self._explicit_draft_model = draft_model
        self.draft_model_path = self._resolve_draft_model_path(guest, draft_model)
        self.tokenizer = tokenizer
        self.high_ram_fd = None
        self.high_ram_path = None
        self.high_ram_bytes = 0
        self.checkpoint_marker_offset = None
        if prefix_cache_dir is None:
            prefix_cache_dir = os.environ.get("AIAH_METAL_PREFIX_CACHE_DIR") or None
        self.prefix_cache_dir = Path(prefix_cache_dir) if prefix_cache_dir else None
        self.prefix_machine = PrefixCacheMachine()
        self.prefix_model_identity = None
        self.prefix_cache_enabled = False
        self.last_cached_tokens = 0
        self.last_prefix_mismatch_at = None
        self._persist_next_commit = True
        self.persistent_checkpoint = 0
        self.persistent_slot0_tokens = None
        self.persistent_last_tokens = None
        self._pending_full_tokens = None
        self._last_full_tokens = None
        self._allow_persistent_promotion = False
        self.lock_timeout = 2.0
        self._warm_proc = None
        self._warm_sampler_fd = None
        self._warm_sampler_path = None
        self._warm_vcpus = None
        self._warm_isa = None
        self._warm_boot_lock = threading.Lock()
        self._warm_boot_thread = None
        self._persist_lock = threading.Lock()
        self._persist_thread = None
        self._async_persist = False
        self._deferred_prefix_bin = None
        self._deferred_ram_slot_bins = []
        self._deferred_mtp_bin = None
        self._deferred_mtp_slot_bins = []
        self._persisted_ram_slots = {}
        self._persisted_ram_slot_seq = 0
        self._ram_prefix_slots = {}
        self._ram_prefix_clock = 0
        self._ram_prefix_max_tokens = QWEN_RAM_CACHE_MAX_TOKENS
        self._pending_reuse_slot = 0
        self._pending_save_ram_slot = 0
        self._pending_save_checkpoint_2 = 0
        self._pending_save_ram_slot_2 = 0
        self._pending_static_ram_slot = 0
        self._pending_skip_slot0_save = False
        self._pending_hint_tokens = []
        self._pending_hint_key = None
        self._seeded_hint_keys = set()
        self._active_draft_hints = []
        self._hint_sequences_cache = {}
        self._last_template_key = None
        self._last_template_tokens = None
        self._last_template_opens_think = False
        self._static_probe_cache = {}
        self._last_static_probe_used_ipc = False
        if model is not None:
            self.prefix_model_identity = self._model_identity(model)
            model_size = self.prefix_model_identity[2]
            self.high_ram_bytes = CACHE_ALIAS_BYTES
            self.checkpoint_marker_offset = checkpoint_marker_offset(model_size)
            global_cache_bytes = self.context * 1024 * 2 * 8 * 2
            self.prefix_cache_enabled = (
                global_cache_bytes + LOCAL_CHECKPOINT_BYTES * 2
                <= cache_capacity(model_size)
            )
            self.high_ram_fd, self.high_ram_path = tempfile.mkstemp(
                prefix="aiah-metal-high-", dir=self._sampler_temp_dir()
            )
            os.fchmod(self.high_ram_fd, 0o600)
            os.ftruncate(self.high_ram_fd, self.high_ram_bytes)
            if wait_for_stage_file:
                try:
                    # Start TokenizerProcess FIRST so GGUF metadata & chat templates warm
                    # up in parallel while guest ELF / MTP staging finishes.
                    self.tokenizer = TokenizerProcess(tokenizer, model)
                    deadline = time.monotonic() + float(stage_wait_timeout)
                    while not os.path.exists(wait_for_stage_file):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for stage file: {wait_for_stage_file}"
                            )
                        time.sleep(0.01)
                    # Refresh model stat identity AFTER staging/download finishes, since
                    # download-model.py updates model.gguf mtime while writing ranges 1..N.
                    self.prefix_model_identity = self._model_identity(model)
                    model_size = self.prefix_model_identity[2]
                    self.checkpoint_marker_offset = checkpoint_marker_offset(model_size)
                    self.prefix_cache_enabled = (
                        global_cache_bytes + LOCAL_CHECKPOINT_BYTES * 2
                        <= cache_capacity(model_size)
                    )
                    self.draft_model_path = self._resolve_draft_model_path(
                        guest, self._explicit_draft_model
                    )
                    if self.prefix_cache_enabled and self.prefix_cache_dir is not None:
                        self._load_persistent_prefix_cache()
                    if start_warm_guest:
                        self.start_warm_guest_background()
                except Exception:
                    boot_thread = self._warm_boot_thread
                    if boot_thread is not None and boot_thread.is_alive():
                        boot_thread.join(timeout=2.0)
                    self._close_warm_guest()
                    if hasattr(self.tokenizer, "close"):
                        try:
                            self.tokenizer.close()
                        except Exception:
                            pass
                        self.tokenizer = None
                    if self.high_ram_fd is not None:
                        os.close(self.high_ram_fd)
                        self.high_ram_fd = None
                    if self.high_ram_path is not None:
                        try:
                            os.unlink(self.high_ram_path)
                        except FileNotFoundError:
                            pass
                        self.high_ram_path = None
                    raise
            else:
                if self.prefix_cache_enabled and self.prefix_cache_dir is not None:
                    self._load_persistent_prefix_cache()
                if start_warm_guest:
                    self.start_warm_guest_background()
                try:
                    self.tokenizer = TokenizerProcess(tokenizer, model)
                except Exception:
                    boot_thread = self._warm_boot_thread
                    if boot_thread is not None and boot_thread.is_alive():
                        boot_thread.join(timeout=2.0)
                    self._close_warm_guest()
                    os.close(self.high_ram_fd)
                    self.high_ram_fd = None
                    os.unlink(self.high_ram_path)
                    self.high_ram_path = None
                    raise

    @property
    def prefix_cache(self):
        return self.prefix_machine.cache

    @prefix_cache.setter
    def prefix_cache(self, value):
        self.prefix_machine.set_cache(value)

    @property
    def prefix_pending(self):
        return self.prefix_machine.pending

    @prefix_pending.setter
    def prefix_pending(self, value):
        if value is None:
            if self.prefix_machine.state in (
                PrefixCacheState.IN_FLIGHT,
                PrefixCacheState.CANCELLED_CONFIRMED,
            ):
                self.prefix_machine.invalidate()
        else:
            self.prefix_machine.pending = value

    @staticmethod
    def _model_identity(path):
        stat = os.stat(path)
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def invalidate_prefix_cache(self):
        self.prefix_machine.invalidate()
        self.last_prefix_mismatch_at = None
        self._persist_next_commit = True
        self._pending_full_tokens = None
        self._deferred_prefix_bin = None
        self._deferred_ram_slot_bins = []
        self._deferred_mtp_bin = None
        self._deferred_mtp_slot_bins = []
        self._ram_prefix_slots.clear()
        self._pending_reuse_slot = 0
        self._pending_save_ram_slot = 0
        self._pending_save_checkpoint_2 = 0
        self._pending_save_ram_slot_2 = 0
        self._pending_static_ram_slot = 0
        self._pending_skip_slot0_save = False

    def _best_ram_slot_hit(self, tokens):
        if not self._ram_prefix_slots or not self.prefix_cache_enabled or self.high_ram_path is None:
            return 0, 0
        try:
            if self._model_identity(self.model_path) != self.prefix_model_identity:
                return 0, 0
        except (AttributeError, OSError):
            return 0, 0
        best_slot = 0
        best_cp = 0
        for slot_id, entry in self._ram_prefix_slots.items():
            cp = entry.get("checkpoint", 0)
            if (
                type(cp) is int
                and cp > best_cp
                and len(tokens) > cp
                and tokens[:cp] == entry.get("tokens")
            ):
                best_slot = slot_id
                best_cp = cp
        return best_slot, best_cp

    def _choose_ram_save_slot(self, tokens, save, reuse_slot, exclude_slot=0):
        if not (0 < save <= self._ram_prefix_max_tokens and self._can_use_warm_guest()):
            return 0
        prefix = tokens[:save]
        for slot_id, entry in self._ram_prefix_slots.items():
            if entry.get("checkpoint") == save and entry.get("tokens") == prefix:
                self._ram_prefix_clock += 1
                entry["last_used"] = self._ram_prefix_clock
                return 0
        for slot_id in RAM_PREFIX_SLOT_IDS:
            if slot_id != exclude_slot and slot_id not in self._ram_prefix_slots:
                return slot_id
        candidates = [
            s for s in RAM_PREFIX_SLOT_IDS if s != reuse_slot and s != exclude_slot
        ]
        if not candidates:
            candidates = [s for s in RAM_PREFIX_SLOT_IDS if s != exclude_slot] or list(RAM_PREFIX_SLOT_IDS)
        return min(candidates, key=lambda s: self._ram_prefix_slots[s].get("last_used", 0))

    def _prefix_cache_hits(self, tokens):
        cache = self.prefix_machine.cache
        if cache is None or not self.prefix_cache_enabled or self.high_ram_path is None:
            return False
        try:
            identity_matches = self._model_identity(self.model_path) == self.prefix_model_identity
        except (AttributeError, OSError):
            identity_matches = False
        return (
            identity_matches
            and cache.get("context") == self.context
            and cache.get("model") == self.prefix_model_identity
            and cache.get("abi") == PREFIX_CACHE_ABI
            and type(cache.get("checkpoint")) is int
            and cache["checkpoint"] > 0
            and len(tokens) > cache["checkpoint"]
            and tokens[:cache["checkpoint"]] == cache["tokens"]
        )

    def static_prefix_checkpoint(
        self,
        messages,
        response_format=None,
        tools=None,
        tool_choice=None,
        parallel_tool_calls=True,
        full_tokens=None,
    ):
        """Return the aligned checkpoint of the leading static system/developer + tools prefix."""
        self._last_static_probe_used_ipc = False
        if not isinstance(messages, list) or not messages:
            return 0
        leading_messages = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("system", "developer"):
                break
            leading_messages.append(message)
        if not leading_messages and not tools and response_format is None:
            return 0
        # Chat templates such as Qwen3.5 require at least one user turn, so
        # always append an empty user message when probing the leading static prefix.
        probe_messages = [*leading_messages, {"role": "user", "content": ""}]
        probe_key = None
        static_tokens = None
        if isinstance(self.tokenizer, TokenizerProcess):
            try:
                probe_key = json.dumps(
                    {
                        "messages": probe_messages,
                        "response_format": response_format,
                        "tools": tools,
                        "tool_choice": tool_choice,
                        "parallel_tool_calls": parallel_tool_calls,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
                static_tokens = self._static_probe_cache.get(probe_key)
            except (TypeError, ValueError):
                probe_key = None
        if static_tokens is None:
            self._last_static_probe_used_ipc = True
            try:
                static_tokens = self.prompt_tokens(
                    probe_messages,
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                )
            except AdapterError:
                return 0
            if probe_key is not None:
                if len(self._static_probe_cache) >= 64:
                    self._static_probe_cache.clear()
                self._static_probe_cache[probe_key] = list(static_tokens)
        if full_tokens is None:
            full_tokens = self.prompt_tokens(
                messages,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )
        if not full_tokens:
            return 0
        lcp = _token_lcp(static_tokens, full_tokens)
        max_cp = max(0, ((len(full_tokens) - 1) // PREFIX_CHECKPOINT_TOKENS) * PREFIX_CHECKPOINT_TOKENS)
        static_cp = min((lcp // PREFIX_CHECKPOINT_TOKENS) * PREFIX_CHECKPOINT_TOKENS, max_cp)
        return static_cp if static_cp >= PREFIX_CHECKPOINT_TOKENS else 0

    def _prefix_plan(self, tokens, static_checkpoint=0):
        if self.high_ram_path is None or not self.prefix_cache_enabled:
            self.invalidate_prefix_cache()
            return 0, 0
        if self.prefix_machine.state in (
            PrefixCacheState.IN_FLIGHT,
            PrefixCacheState.CANCELLED_CONFIRMED,
        ):
            self.invalidate_prefix_cache()
        self._pending_full_tokens = list(tokens)
        full_save = max(0, ((len(tokens) - 1) // PREFIX_CHECKPOINT_TOKENS) * PREFIX_CHECKPOINT_TOKENS)
        cache = self.prefix_machine.cache
        slot0_cp = cache["checkpoint"] if self._prefix_cache_hits(tokens) else 0
        ram_slot, ram_cp = self._best_ram_slot_hit(tokens)
        if ram_cp > slot0_cp:
            reuse = ram_cp
            reuse_slot = ram_slot
            self.last_prefix_mismatch_at = None
        elif slot0_cp > 0:
            reuse = slot0_cp
            reuse_slot = 0
            self.last_prefix_mismatch_at = None
        else:
            reuse = 0
            reuse_slot = 0
            if cache is not None and type(cache.get("checkpoint")) is int and cache["checkpoint"] > 0:
                cached_tokens = cache.get("tokens") or []
                self.last_prefix_mismatch_at = _token_lcp(tokens, cached_tokens)
            else:
                self.last_prefix_mismatch_at = None

        aligned_static = (
            (static_checkpoint // PREFIX_CHECKPOINT_TOKENS) * PREFIX_CHECKPOINT_TOKENS
            if type(static_checkpoint) is int and static_checkpoint > 0
            else 0
        )
        if reuse > 0:
            if (
                reuse_slot == 0
                and self.prefix_cache_dir is not None
                and self._allow_persistent_promotion
                and self.persistent_last_tokens is not None
                and self.persistent_checkpoint == reuse
            ):
                emp_lcp = _token_lcp(tokens, self.persistent_last_tokens)
                emp_cp = min((emp_lcp // PREFIX_CHECKPOINT_TOKENS) * PREFIX_CHECKPOINT_TOKENS, full_save)
                if emp_cp > reuse:
                    save = emp_cp
                    self._persist_next_commit = True
                else:
                    save = full_save
                    self._persist_next_commit = False
            else:
                save = full_save
                self._persist_next_commit = False
        elif self.prefix_cache_dir is not None:
            mismatch_cp = (
                (self.last_prefix_mismatch_at // PREFIX_CHECKPOINT_TOKENS) * PREFIX_CHECKPOINT_TOKENS
                if self.last_prefix_mismatch_at is not None
                else 0
            )
            target_cp = min(max(aligned_static, mismatch_cp), full_save)
            if self._can_use_warm_guest():
                save = full_save
            elif target_cp >= PREFIX_CHECKPOINT_TOKENS:
                save = target_cp
            else:
                save = full_save
            self._persist_next_commit = (
                save > getattr(self, "persistent_checkpoint", 0)
                or (getattr(self, "persistent_checkpoint", 0) == 0 and save >= 64)
            )
        else:
            save = full_save
            self._persist_next_commit = False

        self._pending_reuse_slot = reuse_slot
        self._pending_save_ram_slot = self._choose_ram_save_slot(tokens, save, reuse_slot)
        self._pending_save_checkpoint_2 = 0
        self._pending_save_ram_slot_2 = 0
        self._pending_static_ram_slot = 0
        if (
            self._can_use_warm_guest()
            and reuse < aligned_static < save
            and aligned_static <= self._ram_prefix_max_tokens
        ):
            slot2 = self._choose_ram_save_slot(
                tokens,
                aligned_static,
                reuse_slot,
                exclude_slot=self._pending_save_ram_slot,
            )
            if slot2 > 0:
                self._pending_save_checkpoint_2 = aligned_static
                self._pending_save_ram_slot_2 = slot2
                self._pending_static_ram_slot = slot2
        elif (
            self._can_use_warm_guest()
            and aligned_static > 0
            and aligned_static == save
            and aligned_static <= self._ram_prefix_max_tokens
            and self._pending_save_ram_slot > 0
        ):
            self._pending_static_ram_slot = self._pending_save_ram_slot
        self._pending_skip_slot0_save = bool(
            reuse_slot > 0
            and not self._persist_next_commit
            and full_save == reuse
            and save == reuse
            and self._pending_save_ram_slot == 0
            and self._pending_save_ram_slot_2 == 0
        )
        self.prefix_machine.plan(tokens, save, reuse)
        return reuse, save

    def _confirm_cancelled_prefix(self, acknowledged, target):
        pending = self.prefix_machine.pending
        if not (self.prefix_machine.state is PrefixCacheState.IN_FLIGHT
                and pending
                and self.high_ram_fd is not None
                and self.checkpoint_marker_offset is not None
                and 0 < acknowledged <= target == pending["checkpoint"]
                and acknowledged % PREFIX_CHECKPOINT_TOKENS == 0):
            return
        # The VM has exited. An interrupted copy leaves zero in this shared
        # word, even if an earlier snapshot was acknowledged on the serial port.
        marker = os.pread(self.high_ram_fd, 4, self.checkpoint_marker_offset)
        if len(marker) == 4 and int.from_bytes(marker, "little") == acknowledged:
            self.prefix_machine.confirm_cancelled(acknowledged)

    def _cache_storage_segments(self, storage_offset, size):
        """Map guest CACHE_STORAGE_BASE bytes [storage_offset, storage_offset + size) to high_ram_fd offsets."""
        if (
            self.high_ram_fd is None
            or self.checkpoint_marker_offset is None
            or self.prefix_model_identity is None
            or storage_offset < 0
            or size < 0
        ):
            return None
        cache_offset = PAGE_BYTES + storage_offset
        if cache_offset + size > self.high_ram_bytes:
            return None
        return [(self.checkpoint_marker_offset + cache_offset, size)]

    def _prefix_cache_slices(self, checkpoint):
        if (
            not self.prefix_cache_enabled
            or self.prefix_model_identity is None
            or checkpoint <= 0
            or checkpoint > self.context
            or checkpoint % PREFIX_CHECKPOINT_TOKENS != 0
        ):
            return None
        # Head-major FP16 KV layout: 8 full-attn layers x 2 (K, V) x 4 KV heads
        # = 64 contiguous head sub-arrays of stride (context * 256 * 2).
        head_row_bytes = 256 * 2
        head_stride = self.context * head_row_bytes
        global_cache_bytes = head_stride * 4 * 8 * 2
        slice_bytes = checkpoint * head_row_bytes
        specs = [(index * head_stride, slice_bytes) for index in range(64)]
        specs.append((global_cache_bytes, LOCAL_CHECKPOINT_BYTES))
        segments_per_slice = []
        for storage_offset, size in specs:
            segments = self._cache_storage_segments(storage_offset, size)
            if segments is None:
                return None
            segments_per_slice.append((size, segments))
        return segments_per_slice

    def _ram_slot_cache_slices(self, slot_id, checkpoint):
        if (
            not self.prefix_cache_enabled
            or self.prefix_model_identity is None
            or type(slot_id) is not int
            or not (1 <= slot_id <= QWEN_RAM_CACHE_SLOTS)
            or type(checkpoint) is not int
            or checkpoint <= 0
            or checkpoint > self._ram_prefix_max_tokens
            or checkpoint > self.context
            or checkpoint % PREFIX_CHECKPOINT_TOKENS != 0
        ):
            return None
        slot_base = qwen_ram_slot_storage_offset(self.context, slot_id)
        if slot_base is None:
            return None
        # Head-major FP16 KV layout inside ram_slot_kv[slot_id - 1]:
        # 64 contiguous head sub-arrays of stride (1024 * 256 * 2),
        # followed immediately by LOCAL_CHECKPOINT_BYTES at slot_base + QWEN_RAM_SLOT_KV_BYTES.
        head_row_bytes = QWEN_HEAD_DIM * 2
        head_ram_stride = QWEN_RAM_CACHE_MAX_TOKENS * head_row_bytes
        slice_bytes = checkpoint * head_row_bytes
        specs = [(slot_base + index * head_ram_stride, slice_bytes) for index in range(64)]
        specs.append((slot_base + QWEN_RAM_SLOT_KV_BYTES, LOCAL_CHECKPOINT_BYTES))
        segments_per_slice = []
        for storage_offset, size in specs:
            segments = self._cache_storage_segments(storage_offset, size)
            if segments is None:
                return None
            segments_per_slice.append((size, segments))
        return segments_per_slice

    def _materialize_deferred_prefix_bin(self):
        deferred = self._deferred_prefix_bin
        if deferred is None or self.high_ram_fd is None or self.checkpoint_marker_offset is None:
            return
        bin_path, checkpoint = deferred
        slices = self._prefix_cache_slices(checkpoint)
        if slices is None:
            self._deferred_prefix_bin = None
            return
        with open(bin_path, "rb") as bin_file:
            for _size, segments in slices:
                for fd_offset, chunk_len in segments:
                    remaining = chunk_len
                    pos = fd_offset
                    while remaining > 0:
                        step = min(remaining, 4 * 1024 * 1024)
                        chunk = bin_file.read(step)
                        if len(chunk) != step:
                            raise EOFError("Truncated prefix cache binary")
                        _pwrite_all(self.high_ram_fd, chunk, pos)
                        remaining -= step
                        pos += step
        _pwrite_all(
            self.high_ram_fd,
            checkpoint.to_bytes(4, "little"),
            self.checkpoint_marker_offset,
        )
        self._deferred_prefix_bin = None

    def _load_persistent_prefix_cache(self):
        self.persistent_checkpoint = 0
        self.persistent_slot0_tokens = None
        self.persistent_last_tokens = None
        self._allow_persistent_promotion = False
        self._deferred_prefix_bin = None
        self._deferred_mtp_bin = None
        if (
            self.prefix_cache_dir is None
            or not self.prefix_cache_enabled
            or self.high_ram_fd is None
            or self.checkpoint_marker_offset is None
            or self.prefix_model_identity is None
        ):
            return
        json_path = self.prefix_cache_dir / "prefix-cache.json"
        bin_path = self.prefix_cache_dir / "prefix-cache.bin"
        try:
            with open(json_path, "r", encoding="utf-8") as json_file:
                if not stat.S_ISREG(os.fstat(json_file.fileno()).st_mode):
                    return
                meta = json.load(json_file)
            if not isinstance(meta, dict):
                return
            checkpoint = meta.get("checkpoint")
            tokens = meta.get("tokens")
            if (
                meta.get("abi") != PREFIX_CACHE_ABI
                or type(meta.get("context")) is not int
                or meta.get("context") != self.context
                or type(meta.get("model_size")) is not int
                or meta.get("model_size") != self.prefix_model_identity[2]
                or type(checkpoint) is not int
                or not isinstance(tokens, list)
                or len(tokens) != checkpoint
                or any(type(t) is not int or not 0 <= t < VOCAB for t in tokens)
            ):
                return
            raw_last_tokens = meta.get("last_tokens")
            if (
                isinstance(raw_last_tokens, list)
                and len(raw_last_tokens) >= checkpoint
                and not any(type(t) is not int or not 0 <= t < VOCAB for t in raw_last_tokens)
            ):
                persistent_last_tokens = list(raw_last_tokens)
            else:
                persistent_last_tokens = None
            slices = self._prefix_cache_slices(checkpoint)
            if slices is None:
                return
            expected_bin_bytes = sum(size for size, _ in slices)
            with open(bin_path, "rb") as bin_file:
                bin_stat = os.fstat(bin_file.fileno())
                if not stat.S_ISREG(bin_stat.st_mode) or bin_stat.st_size != expected_bin_bytes:
                    return
                if self._can_use_warm_guest():
                    # Warm guest will load prefix-cache.bin directly via sync-file-in
                    # during background pre-boot, avoiding a 50+ MiB copy through high_ram_fd.
                    self._deferred_prefix_bin = (str(bin_path), checkpoint)
                else:
                    for _size, segments in slices:
                        for fd_offset, chunk_len in segments:
                            remaining = chunk_len
                            pos = fd_offset
                            while remaining > 0:
                                step = min(remaining, 4 * 1024 * 1024)
                                chunk = bin_file.read(step)
                                if len(chunk) != step:
                                    raise EOFError("Truncated prefix cache binary")
                                _pwrite_all(self.high_ram_fd, chunk, pos)
                                remaining -= step
                                pos += step
            if self._deferred_prefix_bin is None:
                _pwrite_all(
                    self.high_ram_fd,
                    checkpoint.to_bytes(4, "little"),
                    self.checkpoint_marker_offset,
                )
            elif (
                self._mtp_active()
                and meta.get("mtp_file") == "mtp-cache.bin"
                and meta.get("mtp_tokens") == checkpoint
            ):
                mtp_slices = mtp_slot0_slices(self.context, checkpoint)
                if mtp_slices is not None:
                    expected_mtp_bytes = sum(length for _, length in mtp_slices)
                    mtp_path = self.prefix_cache_dir / "mtp-cache.bin"
                    if (
                        meta.get("mtp_bytes") == expected_mtp_bytes
                        and _validate_mtp_bin_file(mtp_path, expected_mtp_bytes, checkpoint)
                    ):
                        self._deferred_mtp_bin = (str(mtp_path), checkpoint)
            self.prefix_machine.set_cache({
                "abi": PREFIX_CACHE_ABI,
                "context": self.context,
                "model": self.prefix_model_identity,
                "checkpoint": checkpoint,
                "tokens": list(tokens),
            })
            self.persistent_checkpoint = checkpoint
            self.persistent_slot0_tokens = list(tokens)
            self.persistent_last_tokens = persistent_last_tokens
            self._allow_persistent_promotion = persistent_last_tokens is not None
        except (OSError, ValueError, TypeError, EOFError):
            self.prefix_machine.invalidate()
            self.persistent_checkpoint = 0
            self.persistent_slot0_tokens = None
            self.persistent_last_tokens = None
            self._allow_persistent_promotion = False
            self._deferred_prefix_bin = None
            self._deferred_mtp_bin = None
        self._load_persistent_ram_slots()

    def _is_prefix_of_persisted_slot0(self, tokens):
        if not isinstance(tokens, list) or not tokens:
            return False
        persisted_slot0 = getattr(self, "persistent_slot0_tokens", None)
        if persisted_slot0 is None:
            slot0 = self.prefix_machine.cache
            if (
                slot0 is not None
                and self.persistent_checkpoint > 0
                and slot0.get("checkpoint") == self.persistent_checkpoint
                and isinstance(slot0.get("tokens"), list)
            ):
                persisted_slot0 = slot0["tokens"]
        return (
            persisted_slot0 is not None
            and len(persisted_slot0) >= len(tokens)
            and persisted_slot0[:len(tokens)] == tokens
        )

    def _load_persistent_ram_slots(self):
        self._deferred_ram_slot_bins = []
        self._deferred_mtp_slot_bins = []
        self._persisted_ram_slots = {}
        self._persisted_ram_slot_seq = 0
        if (
            self.prefix_cache_dir is None
            or not self.prefix_cache_enabled
            or self.high_ram_fd is None
            or self.checkpoint_marker_offset is None
            or self.prefix_model_identity is None
        ):
            return
        slots_json_path = self.prefix_cache_dir / "prefix-cache-slots.json"
        try:
            with open(slots_json_path, "r", encoding="utf-8") as json_file:
                if not stat.S_ISREG(os.fstat(json_file.fileno()).st_mode):
                    return
                meta = json.load(json_file)
            if not isinstance(meta, dict):
                return
            raw_slots = meta.get("slots")
            if (
                meta.get("abi") != PREFIX_CACHE_ABI
                or type(meta.get("context")) is not int
                or meta.get("context") != self.context
                or type(meta.get("model_size")) is not int
                or meta.get("model_size") != self.prefix_model_identity[2]
                or not isinstance(raw_slots, list)
            ):
                return
            seen_slots = set()
            loaded = 0
            pruned_stale = False
            for item in raw_slots:
                if loaded >= PERSISTENT_RAM_SLOT_LIMIT:
                    pruned_stale = True
                    break
                if not isinstance(item, dict):
                    pruned_stale = True
                    continue
                slot_id = item.get("slot")
                checkpoint = item.get("checkpoint")
                tokens = item.get("tokens")
                if (
                    type(slot_id) is not int
                    or not (1 <= slot_id <= QWEN_RAM_CACHE_SLOTS)
                    or slot_id in seen_slots
                    or type(checkpoint) is not int
                    or not isinstance(tokens, list)
                    or len(tokens) != checkpoint
                    or any(type(t) is not int or not 0 <= t < VOCAB for t in tokens)
                ):
                    pruned_stale = True
                    continue
                if self._is_prefix_of_persisted_slot0(tokens):
                    pruned_stale = True
                    continue
                slices = self._ram_slot_cache_slices(slot_id, checkpoint)
                if slices is None:
                    pruned_stale = True
                    continue
                expected_bin_bytes = sum(size for size, _ in slices)
                bin_path = self.prefix_cache_dir / f"prefix-slot-{slot_id}.bin"
                try:
                    with open(bin_path, "rb") as bin_file:
                        bin_stat = os.fstat(bin_file.fileno())
                        if not stat.S_ISREG(bin_stat.st_mode) or bin_stat.st_size != expected_bin_bytes:
                            pruned_stale = True
                            continue
                        if self._can_use_warm_guest():
                            self._deferred_ram_slot_bins.append((slot_id, str(bin_path), checkpoint))
                        else:
                            for _size, segments in slices:
                                for fd_offset, chunk_len in segments:
                                    remaining = chunk_len
                                    pos = fd_offset
                                    while remaining > 0:
                                        step = min(remaining, 4 * 1024 * 1024)
                                        chunk = bin_file.read(step)
                                        if len(chunk) != step:
                                            raise EOFError("Truncated RAM slot prefix cache binary")
                                        _pwrite_all(self.high_ram_fd, chunk, pos)
                                        remaining -= step
                                        pos += step
                except (OSError, EOFError):
                    pruned_stale = True
                    continue
                mtp_meta = None
                mtp_name = f"mtp-slot-{slot_id}.bin"
                if (
                    self._can_use_warm_guest()
                    and self._mtp_active()
                    and item.get("mtp_file") == mtp_name
                    and item.get("mtp_tokens") == checkpoint
                ):
                    mtp_slices = mtp_ram_slot_slices(self.context, slot_id, checkpoint)
                    if mtp_slices is not None:
                        expected_mtp_bytes = sum(length for _, length in mtp_slices)
                        mtp_path = self.prefix_cache_dir / mtp_name
                        if (
                            item.get("mtp_bytes") == expected_mtp_bytes
                            and _validate_mtp_bin_file(mtp_path, expected_mtp_bytes, checkpoint)
                        ):
                            self._deferred_mtp_slot_bins.append((slot_id, str(mtp_path), checkpoint))
                            mtp_meta = {
                                "mtp_file": mtp_name,
                                "mtp_bytes": expected_mtp_bytes,
                                "mtp_tokens": checkpoint,
                            }
                seen_slots.add(slot_id)
                self._ram_prefix_clock += 1
                self._ram_prefix_slots[slot_id] = {
                    "checkpoint": checkpoint,
                    "tokens": list(tokens),
                    "last_used": self._ram_prefix_clock,
                    "static": True,
                }
                self._persisted_ram_slot_seq += 1
                slot_record = {
                    "checkpoint": checkpoint,
                    "tokens": list(tokens),
                    "order": self._persisted_ram_slot_seq,
                }
                if mtp_meta is not None:
                    slot_record.update(mtp_meta)
                self._persisted_ram_slots[slot_id] = slot_record
                loaded += 1
            if pruned_stale:
                self._prune_persistent_ram_slot_files(seen_slots)
        except (OSError, ValueError, TypeError):
            self._deferred_ram_slot_bins = []
            self._deferred_mtp_slot_bins = []
            self._persisted_ram_slots = {}

    def _join_persist_thread(self):
        thread = self._persist_thread
        if thread is not None:
            thread.join()
            if self._persist_thread is thread:
                self._persist_thread = None

    @staticmethod
    def _write_persistent_files(
        prefix_cache_dir, high_ram_fd, slices, payload, staged_mtp_tmp=None,
    ):
        tmp_bin_path = None
        tmp_json_path = None
        try:
            os.makedirs(prefix_cache_dir, mode=0o700, exist_ok=True)
            bin_path = prefix_cache_dir / "prefix-cache.bin"
            json_path = prefix_cache_dir / "prefix-cache.json"
            mtp_path = prefix_cache_dir / "mtp-cache.bin"
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=prefix_cache_dir,
                prefix=".prefix-cache.bin.",
                delete=False,
            ) as tmp_bin:
                tmp_bin_path = tmp_bin.name
                os.fchmod(tmp_bin.fileno(), 0o600)
                for _size, segments in slices:
                    for fd_offset, chunk_len in segments:
                        remaining = chunk_len
                        pos = fd_offset
                        while remaining > 0:
                            step = min(remaining, 4 * 1024 * 1024)
                            tmp_bin.write(_pread_exact(high_ram_fd, step, pos))
                            remaining -= step
                            pos += step
                tmp_bin.flush()
            os.replace(tmp_bin_path, bin_path)
            tmp_bin_path = None

            if staged_mtp_tmp is not None:
                os.replace(staged_mtp_tmp, mtp_path)
                staged_mtp_tmp = None
            else:
                try:
                    os.unlink(mtp_path)
                except FileNotFoundError:
                    pass

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=prefix_cache_dir,
                prefix=".prefix-cache.json.",
                delete=False,
            ) as tmp_json:
                tmp_json_path = tmp_json.name
                os.fchmod(tmp_json.fileno(), 0o600)
                json.dump(payload, tmp_json, separators=(",", ":"))
                tmp_json.flush()
            os.replace(tmp_json_path, json_path)
            tmp_json_path = None
            return True
        except (OSError, ValueError, TypeError, EOFError) as error:
            print(f"metal-prefix-cache-save-failed error={error}", file=sys.stderr, flush=True)
            return False
        finally:
            for leftover in (tmp_bin_path, tmp_json_path, staged_mtp_tmp):
                if leftover is not None:
                    try:
                        os.unlink(leftover)
                    except OSError:
                        pass

    def _stage_mtp_slices_out(self, prefix_name, mtp_slices, expected_tokens):
        if (
            self.prefix_cache_dir is None
            or not self._mtp_active()
            or self._warm_proc is None
            or self._warm_proc.poll() is not None
            or not mtp_slices
        ):
            return None, 0
        expected_bytes = sum(length for _, length in mtp_slices)
        tmp_path = None
        try:
            os.makedirs(self.prefix_cache_dir, mode=0o700, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                prefix=f".{prefix_name}.",
                dir=self.prefix_cache_dir,
            )
            os.fchmod(fd, 0o600)
            os.close(fd)
            cmd = _format_draft_slices_cmd("sync-draft-out-slices", tmp_path, mtp_slices)
            self._warm_proc.stdin.write(cmd)
            self._warm_proc.stdin.flush()
            reply = self._warm_proc.stdout.readline().strip()
            if reply == "synced" and _validate_mtp_bin_file(tmp_path, expected_bytes, expected_tokens):
                return tmp_path, expected_bytes
        except OSError:
            pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return None, 0

    def _save_persistent_prefix_cache(self, last_tokens=None):
        cache = self.prefix_machine.cache
        if (
            self.prefix_cache_dir is None
            or not self.prefix_cache_enabled
            or self.high_ram_fd is None
            or self.checkpoint_marker_offset is None
            or self.prefix_model_identity is None
            or cache is None
        ):
            return False
        checkpoint = cache.get("checkpoint")
        tokens = cache.get("tokens")
        if (
            cache.get("abi") != PREFIX_CACHE_ABI
            or cache.get("context") != self.context
            or cache.get("model") != self.prefix_model_identity
            or type(checkpoint) is not int
            or not isinstance(tokens, list)
            or len(tokens) != checkpoint
        ):
            return False
        slices = self._prefix_cache_slices(checkpoint)
        if slices is None:
            return False
        self._join_persist_thread()
        staged_mtp_tmp = None
        staged_mtp_bytes = 0
        if self._warm_proc is not None and self._warm_proc.poll() is None:
            ranges = [(0, 4)] + [seg for _size, segments in slices for seg in segments]
            batch = ["sync-out-batch\n"]
            batch.extend(f"{fd_offset} {chunk_len}\n" for fd_offset, chunk_len in ranges)
            batch.append("end\n")
            self._warm_proc.stdin.write("".join(batch))
            self._warm_proc.stdin.flush()
            if self._warm_proc.stdout.readline().strip() != "synced":
                return False
            if self._mtp_active():
                mtp_slices = mtp_slot0_slices(self.context, checkpoint)
                staged_mtp_tmp, staged_mtp_bytes = self._stage_mtp_slices_out(
                    "mtp-cache.bin", mtp_slices, checkpoint,
                )
        if last_tokens is None:
            last_tokens = getattr(self, "_last_full_tokens", None)
        model_size = self.prefix_model_identity[2]
        payload = {
            "abi": PREFIX_CACHE_ABI,
            "context": self.context,
            "model_size": model_size,
            "checkpoint": checkpoint,
            "tokens": list(tokens),
        }
        if staged_mtp_tmp is not None and staged_mtp_bytes > 0:
            payload["mtp_file"] = "mtp-cache.bin"
            payload["mtp_bytes"] = staged_mtp_bytes
            payload["mtp_tokens"] = checkpoint
        if (
            isinstance(last_tokens, list)
            and len(last_tokens) >= checkpoint
            and not any(type(t) is not int or not 0 <= t < VOCAB for t in last_tokens)
        ):
            payload["last_tokens"] = list(last_tokens)
        if self._async_persist:
            prefix_dir = self.prefix_cache_dir
            high_fd = self.high_ram_fd
            mtp_tmp = staged_mtp_tmp

            def _flush_worker():
                with self._persist_lock:
                    self._write_persistent_files(
                        prefix_dir, high_fd, slices, payload, staged_mtp_tmp=mtp_tmp,
                    )

            thread = threading.Thread(target=_flush_worker, name="metal-prefix-flush", daemon=True)
            self._persist_thread = thread
            thread.start()
            return True
        return self._write_persistent_files(
            self.prefix_cache_dir,
            self.high_ram_fd,
            slices,
            payload,
            staged_mtp_tmp=staged_mtp_tmp,
        )

    @staticmethod
    def _write_persistent_ram_slot_files(
        prefix_cache_dir,
        high_ram_fd,
        slot_id,
        slices,
        slots_payload,
        evicted_slots=(),
        staged_mtp_tmp=None,
    ):
        tmp_bin_path = None
        tmp_json_path = None
        try:
            os.makedirs(prefix_cache_dir, mode=0o700, exist_ok=True)
            bin_path = prefix_cache_dir / f"prefix-slot-{slot_id}.bin"
            mtp_path = prefix_cache_dir / f"mtp-slot-{slot_id}.bin"
            json_path = prefix_cache_dir / "prefix-cache-slots.json"
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=prefix_cache_dir,
                prefix=f".prefix-slot-{slot_id}.bin.",
                delete=False,
            ) as tmp_bin:
                tmp_bin_path = tmp_bin.name
                os.fchmod(tmp_bin.fileno(), 0o600)
                for _size, segments in slices:
                    for fd_offset, chunk_len in segments:
                        remaining = chunk_len
                        pos = fd_offset
                        while remaining > 0:
                            step = min(remaining, 4 * 1024 * 1024)
                            tmp_bin.write(_pread_exact(high_ram_fd, step, pos))
                            remaining -= step
                            pos += step
                tmp_bin.flush()
            os.replace(tmp_bin_path, bin_path)
            tmp_bin_path = None

            if staged_mtp_tmp is not None:
                os.replace(staged_mtp_tmp, mtp_path)
                staged_mtp_tmp = None
            else:
                try:
                    os.unlink(mtp_path)
                except FileNotFoundError:
                    pass

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=prefix_cache_dir,
                prefix=".prefix-cache-slots.json.",
                delete=False,
            ) as tmp_json:
                tmp_json_path = tmp_json.name
                os.fchmod(tmp_json.fileno(), 0o600)
                json.dump(slots_payload, tmp_json, separators=(",", ":"))
                tmp_json.flush()
            os.replace(tmp_json_path, json_path)
            tmp_json_path = None

            active_slot_files = {
                f"prefix-slot-{s['slot']}.bin" for s in slots_payload.get("slots", ())
            }
            active_mtp_files = {
                s["mtp_file"]
                for s in slots_payload.get("slots", ())
                if isinstance(s.get("mtp_file"), str)
            }
            for old_slot in evicted_slots:
                for old_name in (f"prefix-slot-{old_slot}.bin", f"mtp-slot-{old_slot}.bin"):
                    try:
                        os.unlink(prefix_cache_dir / old_name)
                    except FileNotFoundError:
                        pass
            try:
                for entry in os.scandir(prefix_cache_dir):
                    if not entry.is_file() or not entry.name.endswith(".bin"):
                        continue
                    if entry.name.startswith("prefix-slot-") and entry.name not in active_slot_files:
                        try:
                            os.unlink(entry.path)
                        except FileNotFoundError:
                            pass
                    elif entry.name.startswith("mtp-slot-") and entry.name not in active_mtp_files:
                        try:
                            os.unlink(entry.path)
                        except FileNotFoundError:
                            pass
            except OSError:
                pass
            return True
        except (OSError, ValueError, TypeError, EOFError) as error:
            print(f"metal-prefix-slot-save-failed slot={slot_id} error={error}", file=sys.stderr, flush=True)
            return False
        finally:
            for leftover in (tmp_bin_path, tmp_json_path, staged_mtp_tmp):
                if leftover is not None:
                    try:
                        os.unlink(leftover)
                    except OSError:
                        pass

    def _prune_persistent_ram_slot_files(self, active_slots):
        if self.prefix_cache_dir is None or self.prefix_model_identity is None:
            return
        active_files = {f"prefix-slot-{s_id}.bin" for s_id in active_slots}
        ordered_slots = sorted(
            (
                (s_id, s_meta)
                for s_id, s_meta in self._persisted_ram_slots.items()
                if s_id in active_slots
            ),
            key=lambda kv: kv[1]["order"],
        )
        active_mtp_files = {
            s_meta["mtp_file"]
            for _, s_meta in ordered_slots
            if isinstance(s_meta.get("mtp_file"), str)
        }
        slot_entries = []
        for s_id, s_meta in ordered_slots:
            rec = {
                "slot": s_id,
                "checkpoint": s_meta["checkpoint"],
                "tokens": list(s_meta["tokens"]),
            }
            if isinstance(s_meta.get("mtp_file"), str):
                rec["mtp_file"] = s_meta["mtp_file"]
                rec["mtp_bytes"] = s_meta["mtp_bytes"]
                rec["mtp_tokens"] = s_meta["mtp_tokens"]
            slot_entries.append(rec)
        slots_payload = {
            "abi": PREFIX_CACHE_ABI,
            "context": self.context,
            "model_size": self.prefix_model_identity[2],
            "slots": slot_entries,
        }
        tmp_json_path = None
        try:
            json_path = self.prefix_cache_dir / "prefix-cache-slots.json"
            if ordered_slots:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.prefix_cache_dir,
                    prefix=".prefix-cache-slots.json.",
                    delete=False,
                ) as tmp_json:
                    tmp_json_path = tmp_json.name
                    os.fchmod(tmp_json.fileno(), 0o600)
                    json.dump(slots_payload, tmp_json, separators=(",", ":"))
                    tmp_json.flush()
                os.replace(tmp_json_path, json_path)
                tmp_json_path = None
            else:
                try:
                    os.unlink(json_path)
                except FileNotFoundError:
                    pass
            for entry in os.scandir(self.prefix_cache_dir):
                if not entry.is_file() or not entry.name.endswith(".bin"):
                    continue
                if entry.name.startswith("prefix-slot-") and entry.name not in active_files:
                    try:
                        os.unlink(entry.path)
                    except FileNotFoundError:
                        pass
                elif entry.name.startswith("mtp-slot-") and entry.name not in active_mtp_files:
                    try:
                        os.unlink(entry.path)
                    except FileNotFoundError:
                        pass
        except OSError:
            pass
        finally:
            if tmp_json_path is not None:
                try:
                    os.unlink(tmp_json_path)
                except OSError:
                    pass

    def _save_persistent_ram_slot(self, slot_id):
        if (
            self.prefix_cache_dir is None
            or not self.prefix_cache_enabled
            or self.high_ram_fd is None
            or self.checkpoint_marker_offset is None
            or self.prefix_model_identity is None
        ):
            return False
        entry = self._ram_prefix_slots.get(slot_id)
        if not isinstance(entry, dict):
            return False
        checkpoint = entry.get("checkpoint")
        tokens = entry.get("tokens")
        if (
            type(checkpoint) is not int
            or not isinstance(tokens, list)
            or len(tokens) != checkpoint
        ):
            return False
        # Never persist a RAM slot whose tokens are a prefix of Slot 0's persisted tokens,
        # or if another persisted RAM slot already covers the exact same prefix.
        if self._is_prefix_of_persisted_slot0(tokens):
            return False
        for existing_slot, existing in self._persisted_ram_slots.items():
            if existing.get("checkpoint") == checkpoint and existing.get("tokens") == tokens:
                return False
        slices = self._ram_slot_cache_slices(slot_id, checkpoint)
        if slices is None:
            return False
        self._join_persist_thread()
        staged_mtp_tmp = None
        staged_mtp_bytes = 0
        if self._warm_proc is not None and self._warm_proc.poll() is None:
            ranges = [seg for _size, segments in slices for seg in segments]
            batch = ["sync-out-batch\n"]
            batch.extend(f"{fd_offset} {chunk_len}\n" for fd_offset, chunk_len in ranges)
            batch.append("end\n")
            self._warm_proc.stdin.write("".join(batch))
            self._warm_proc.stdin.flush()
            if self._warm_proc.stdout.readline().strip() != "synced":
                return False
            if self._mtp_active():
                mtp_slices = mtp_ram_slot_slices(self.context, slot_id, checkpoint)
                staged_mtp_tmp, staged_mtp_bytes = self._stage_mtp_slices_out(
                    f"mtp-slot-{slot_id}.bin", mtp_slices, checkpoint,
                )
        self._persisted_ram_slot_seq += 1
        slot_record = {
            "checkpoint": checkpoint,
            "tokens": list(tokens),
            "order": self._persisted_ram_slot_seq,
        }
        if staged_mtp_tmp is not None and staged_mtp_bytes > 0:
            slot_record["mtp_file"] = f"mtp-slot-{slot_id}.bin"
            slot_record["mtp_bytes"] = staged_mtp_bytes
            slot_record["mtp_tokens"] = checkpoint
        self._persisted_ram_slots[slot_id] = slot_record
        evicted_slots = []
        while len(self._persisted_ram_slots) > PERSISTENT_RAM_SLOT_LIMIT:
            oldest_slot = min(
                self._persisted_ram_slots,
                key=lambda s: self._persisted_ram_slots[s]["order"],
            )
            del self._persisted_ram_slots[oldest_slot]
            if oldest_slot != slot_id:
                evicted_slots.append(oldest_slot)
        model_size = self.prefix_model_identity[2]
        ordered_slots = sorted(
            self._persisted_ram_slots.items(),
            key=lambda kv: kv[1]["order"],
        )
        slot_entries = []
        for s_id, s_meta in ordered_slots:
            rec = {
                "slot": s_id,
                "checkpoint": s_meta["checkpoint"],
                "tokens": list(s_meta["tokens"]),
            }
            if isinstance(s_meta.get("mtp_file"), str):
                rec["mtp_file"] = s_meta["mtp_file"]
                rec["mtp_bytes"] = s_meta["mtp_bytes"]
                rec["mtp_tokens"] = s_meta["mtp_tokens"]
            slot_entries.append(rec)
        slots_payload = {
            "abi": PREFIX_CACHE_ABI,
            "context": self.context,
            "model_size": model_size,
            "slots": slot_entries,
        }
        if self._async_persist:
            prefix_dir = self.prefix_cache_dir
            high_fd = self.high_ram_fd
            evicted = tuple(evicted_slots)
            mtp_tmp = staged_mtp_tmp

            def _flush_slot_worker():
                with self._persist_lock:
                    self._write_persistent_ram_slot_files(
                        prefix_dir,
                        high_fd,
                        slot_id,
                        slices,
                        slots_payload,
                        evicted,
                        staged_mtp_tmp=mtp_tmp,
                    )

            thread = threading.Thread(target=_flush_slot_worker, name="metal-prefix-slot-flush", daemon=True)
            self._persist_thread = thread
            thread.start()
            return True
        return self._write_persistent_ram_slot_files(
            self.prefix_cache_dir,
            self.high_ram_fd,
            slot_id,
            slices,
            slots_payload,
            evicted_slots,
            staged_mtp_tmp=staged_mtp_tmp,
        )

    def _commit_prefix_cache(self):
        skip_slot0 = getattr(self, "_pending_skip_slot0_save", False)
        self._pending_skip_slot0_save = False
        static_ram_slot = getattr(self, "_pending_static_ram_slot", 0)
        self._pending_static_ram_slot = 0
        self.prefix_machine.commit(
            self.context,
            self.prefix_model_identity,
            PREFIX_CACHE_ABI,
            keep_existing=skip_slot0,
        )
        cache = self.prefix_machine.cache
        if self._pending_reuse_slot in self._ram_prefix_slots:
            self._ram_prefix_clock += 1
            self._ram_prefix_slots[self._pending_reuse_slot]["last_used"] = self._ram_prefix_clock
        if (
            self._pending_save_ram_slot > 0
            and cache is not None
            and 0 < cache["checkpoint"] <= self._ram_prefix_max_tokens
        ):
            self._ram_prefix_clock += 1
            self._ram_prefix_slots[self._pending_save_ram_slot] = {
                "checkpoint": cache["checkpoint"],
                "tokens": list(cache["tokens"]),
                "last_used": self._ram_prefix_clock,
            }
        full_tokens = getattr(self, "_pending_full_tokens", None)
        if (
            self._pending_save_ram_slot_2 > 0
            and 0 < self._pending_save_checkpoint_2 <= self._ram_prefix_max_tokens
            and isinstance(full_tokens, list)
            and len(full_tokens) > self._pending_save_checkpoint_2
        ):
            self._ram_prefix_clock += 1
            self._ram_prefix_slots[self._pending_save_ram_slot_2] = {
                "checkpoint": self._pending_save_checkpoint_2,
                "tokens": list(full_tokens[:self._pending_save_checkpoint_2]),
                "last_used": self._ram_prefix_clock,
                "static": True,
            }
        self._pending_reuse_slot = 0
        self._pending_save_ram_slot = 0
        self._pending_save_checkpoint_2 = 0
        self._pending_save_ram_slot_2 = 0
        if (
            not skip_slot0
            and self.prefix_cache_dir is not None
            and cache is not None
            and getattr(self, "_persist_next_commit", True)
        ):
            last_tokens = getattr(self, "_pending_full_tokens", None)
            self._last_full_tokens = list(last_tokens) if last_tokens is not None else None
            if self._save_persistent_prefix_cache(last_tokens=last_tokens):
                self._allow_persistent_promotion = False
                self.persistent_checkpoint = cache["checkpoint"]
                self.persistent_slot0_tokens = list(cache["tokens"])
                self.persistent_last_tokens = list(last_tokens) if last_tokens is not None else None
                self._persist_next_commit = False
                redundant_slots = [
                    s_id
                    for s_id, s_meta in self._persisted_ram_slots.items()
                    if self._is_prefix_of_persisted_slot0(s_meta.get("tokens"))
                ]
                if redundant_slots:
                    for s_id in redundant_slots:
                        del self._persisted_ram_slots[s_id]
                    self._prune_persistent_ram_slot_files(set(self._persisted_ram_slots))
        if (
            static_ram_slot > 0
            and static_ram_slot in self._ram_prefix_slots
            and self.prefix_cache_dir is not None
        ):
            self._ram_prefix_slots[static_ram_slot]["static"] = True
            self._save_persistent_ram_slot(static_ram_slot)
        self._pending_full_tokens = None

    def _can_use_warm_guest(self):
        if os.environ.get("AIAH_METAL_WARM_GUEST", "1") == "0":
            return False
        if os.environ.get("AIAH_METAL_VMM", "") == "qemu":
            return False
        if self.model_path is None or self.high_ram_path is None:
            return False
        kvm_bin = os.environ.get("AIAH_METAL_KVM_BIN")
        if not kvm_bin or not os.access(kvm_bin, os.X_OK) or not os.path.exists("/dev/kvm"):
            return False
        return os.path.isfile(os.path.join(self.guest, "aiah-metal.elf"))

    @staticmethod
    def _sampler_temp_dir():
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
            try:
                st = os.statvfs("/dev/shm")
                if st.f_bavail * st.f_frsize >= 128 * 1024 * 1024:
                    return "/dev/shm"
            except OSError:
                pass
        return None

    def _close_warm_guest_locked(self):
        proc = self._warm_proc
        self._warm_proc = None
        self._warm_vcpus = None
        self._warm_isa = None
        self._ram_prefix_slots.clear()
        self._deferred_ram_slot_bins = []
        self._deferred_mtp_bin = None
        self._deferred_mtp_slot_bins = []
        self._pending_reuse_slot = 0
        self._pending_save_ram_slot = 0
        self._pending_save_checkpoint_2 = 0
        self._pending_save_ram_slot_2 = 0
        self._pending_static_ram_slot = 0
        self._pending_skip_slot0_save = False
        self._pending_hint_tokens = []
        self._pending_hint_key = None
        self._seeded_hint_keys.clear()
        self._active_draft_hints = []
        if proc is not None and self.prefix_cache_dir is None:
            self.prefix_machine.invalidate()
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write("quit\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        if self._warm_sampler_fd is not None:
            try:
                os.close(self._warm_sampler_fd)
            except OSError:
                pass
            self._warm_sampler_fd = None
        if self._warm_sampler_path is not None:
            try:
                os.unlink(self._warm_sampler_path)
            except FileNotFoundError:
                pass
            self._warm_sampler_path = None

    def _close_warm_guest(self):
        with self._warm_boot_lock:
            self._close_warm_guest_locked()

    def _ensure_warm_guest_locked(self):
        if self._warm_proc is not None and self._warm_proc.poll() is None:
            return self._warm_proc
        if (
            self._warm_proc is not None
            or self._warm_sampler_fd is not None
            or self._warm_sampler_path is not None
        ):
            self._close_warm_guest_locked()
        kvm_bin = os.environ["AIAH_METAL_KVM_BIN"]
        model_fd = os.open(self.model_path, os.O_RDONLY)
        draft_fd = None
        try:
            model_size = os.fstat(model_fd).st_size
            mapped_bytes = (model_size // MODEL_MAPPING_ALIGNMENT) * MODEL_MAPPING_ALIGNMENT
            tail_ram_bytes = 0 if model_size == mapped_bytes else MODEL_MAPPING_ALIGNMENT
            ram_size = LOW_RAM_BELOW_4G + mapped_bytes + tail_ram_bytes
            draft_bytes = 0
            if (
                self.draft_model_path
                and os.environ.get("AIAH_METAL_DISABLE_DRAFT", "").lower() != "true"
                and os.path.isfile(self.draft_model_path)
            ):
                draft_fd = os.open(self.draft_model_path, os.O_RDONLY)
                draft_bytes = os.fstat(draft_fd).st_size
                if draft_bytes <= 0:
                    os.close(draft_fd)
                    draft_fd = None
                    draft_bytes = 0
            sampler_fd, sampler_path = tempfile.mkstemp(
                prefix="aiah-metal-warm-", dir=self._sampler_temp_dir()
            )
            os.fchmod(sampler_fd, 0o600)
            os.ftruncate(sampler_fd, SAMPLER_BYTES)
            self._warm_sampler_fd = sampler_fd
            self._warm_sampler_path = sampler_path
            raw_vcpus = os.environ.get("AIAH_METAL_VCPUS")
            vcpus = int(raw_vcpus) if (raw_vcpus and raw_vcpus.isdecimal()) else min(4, os.cpu_count() or 1)
            vcpus = max(1, min(4, vcpus))
            cmdline = (
                f"tokens= count=1 ignore_eos=0 context={self.context} "
                f"sampler=0 vcpus={vcpus} reuse=0 save=0 persistent=1"
            )
            if draft_fd is not None and draft_bytes > 0:
                cmdline += f" draft_bytes={draft_bytes}"
            args = [
                kvm_bin,
                "--persistent",
                "--kernel", os.path.join(self.guest, "aiah-metal.elf"),
                "--token-base", str(TOKEN_BASE_BYTES),
                "--model-fd", str(model_fd),
                "--model-base", str(MODEL_BASE_BYTES),
                "--mapped-bytes", str(mapped_bytes),
            ]
            if tail_ram_bytes > 0:
                args.extend(["--tail", os.path.join(self.guest, "tail.bin")])
            if draft_fd is not None and draft_bytes > 0:
                args.extend([
                    "--draft-fd", str(draft_fd),
                    "--draft-bytes", str(draft_bytes),
                ])
            args.extend([
                "--ram-size", str(ram_size),
                "--sampler-file", sampler_path,
            ])
            # Only file-back high RAM when disk prefix persistence is enabled;
            # otherwise let aiah-kvm map 1.98 GiB anonymous 2 MiB THP (zero ext4
            # writeback and zero 4 KiB EPT misses across DeltaNet & KV caches).
            if self.prefix_cache_dir is not None and self.high_ram_path is not None:
                args.extend(["--high-ram-file", self.high_ram_path])
            args.extend([
                "--vcpus", str(vcpus),
                "--cmdline", cmdline,
            ])
            pass_fds = (model_fd, draft_fd) if draft_fd is not None else (model_fd,)
            proc = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                pass_fds=pass_fds,
                start_new_session=True,
            )
        finally:
            os.close(model_fd)
            if draft_fd is not None:
                os.close(draft_fd)
        self._warm_proc = proc
        for line in proc.stdout:
            if line.startswith("SMP workers ready: "):
                val = line.removeprefix("SMP workers ready: ").strip()
                if val.isdecimal():
                    self._warm_vcpus = int(val)
            elif line.startswith("SMP unavailable"):
                self._warm_vcpus = 1
            elif line.startswith("ISA: "):
                self._warm_isa = line.removeprefix("ISA: ").strip()
            elif line.strip() == "guest-ready":
                cache = self.prefix_machine.cache
                if (
                    self.prefix_cache_dir is not None
                    and self.high_ram_fd is not None
                    and cache is not None
                    and type(cache.get("checkpoint")) is int
                    and cache["checkpoint"] > 0
                ):
                    slices = self._prefix_cache_slices(cache["checkpoint"])
                    if slices is not None:
                        deferred = self._deferred_prefix_bin
                        if deferred is not None and deferred[1] == cache["checkpoint"]:
                            bin_path, cp = deferred
                            batch = [f"sync-file-in {cp} {bin_path}\n"]
                            batch.extend(
                                f"{fd_offset} {chunk_len}\n"
                                for _size, segments in slices
                                for fd_offset, chunk_len in segments
                            )
                            batch.append("end\n")
                            proc.stdin.write("".join(batch))
                            proc.stdin.flush()
                            if proc.stdout.readline().strip() != "synced":
                                self._close_warm_guest_locked()
                                raise AdapterError("Failed to sync prefix cache into warm guest", 502, "guest_error")
                            self._deferred_prefix_bin = None
                        else:
                            ranges = [(0, 4)] + [seg for _size, segments in slices for seg in segments]
                            batch = ["sync-in-batch\n"]
                            batch.extend(f"{fd_offset} {chunk_len}\n" for fd_offset, chunk_len in ranges)
                            batch.append("end\n")
                            proc.stdin.write("".join(batch))
                            proc.stdin.flush()
                            if proc.stdout.readline().strip() != "synced":
                                self._close_warm_guest_locked()
                                raise AdapterError("Failed to sync prefix cache into warm guest", 502, "guest_error")
                if self.prefix_cache_dir is not None and self._deferred_ram_slot_bins:
                    for slot_id, slot_bin_path, slot_cp in list(self._deferred_ram_slot_bins):
                        slot_slices = self._ram_slot_cache_slices(slot_id, slot_cp)
                        if slot_slices is None:
                            continue
                        batch = [f"sync-file-in 0 {slot_bin_path}\n"]
                        batch.extend(
                            f"{fd_offset} {chunk_len}\n"
                            for _size, segments in slot_slices
                            for fd_offset, chunk_len in segments
                        )
                        batch.append("end\n")
                        proc.stdin.write("".join(batch))
                        proc.stdin.flush()
                        if proc.stdout.readline().strip() != "synced":
                            self._close_warm_guest_locked()
                            raise AdapterError(
                                f"Failed to sync RAM slot {slot_id} prefix cache into warm guest",
                                502,
                                "guest_error",
                            )
                    self._deferred_ram_slot_bins = []
                if self.prefix_cache_dir is not None and self._mtp_active():
                    deferred_mtp = self._deferred_mtp_bin
                    if (
                        deferred_mtp is not None
                        and cache is not None
                        and deferred_mtp[1] == cache.get("checkpoint")
                    ):
                        mtp_path, mtp_cp = deferred_mtp
                        mtp_slices = mtp_slot0_slices(self.context, mtp_cp)
                        if mtp_slices is not None:
                            proc.stdin.write(
                                _format_draft_slices_cmd("sync-draft-in-slices", mtp_path, mtp_slices)
                            )
                            proc.stdin.flush()
                            _ = proc.stdout.readline().strip()
                        self._deferred_mtp_bin = None
                    if self._deferred_mtp_slot_bins:
                        for slot_id, mtp_slot_path, slot_cp in list(self._deferred_mtp_slot_bins):
                            mtp_slices = mtp_ram_slot_slices(self.context, slot_id, slot_cp)
                            if mtp_slices is None:
                                continue
                            proc.stdin.write(
                                _format_draft_slices_cmd("sync-draft-in-slices", mtp_slot_path, mtp_slices)
                            )
                            proc.stdin.flush()
                            _ = proc.stdout.readline().strip()
                        self._deferred_mtp_slot_bins = []
                return proc
        self._close_warm_guest_locked()
        raise AdapterError("Persistent metal guest failed to boot", 502, "guest_error")

    def _ensure_warm_guest(self):
        with self._warm_boot_lock:
            return self._ensure_warm_guest_locked()

    def start_warm_guest_background(self):
        if not self._can_use_warm_guest():
            return None
        existing = self._warm_boot_thread
        if existing is not None and existing.is_alive():
            return existing
        if self._warm_proc is not None and self._warm_proc.poll() is None:
            return existing

        def _boot():
            try:
                self._ensure_warm_guest()
            except Exception as error:
                print(f"metal-warm-preboot-failed error={error}", file=sys.stderr, flush=True)

        thread = threading.Thread(target=_boot, name="metal-warm-preboot", daemon=True)
        self._warm_boot_thread = thread
        thread.start()
        return thread

    def close(self):
        self._join_persist_thread()
        boot_thread = self._warm_boot_thread
        if boot_thread is not None and boot_thread.is_alive():
            boot_thread.join(timeout=2.0)
        self._close_warm_guest()
        child = self.child
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if isinstance(self.tokenizer, TokenizerProcess):
            self.tokenizer.close()
        self.invalidate_prefix_cache()
        if self.high_ram_fd is not None:
            os.close(self.high_ram_fd)
            self.high_ram_fd = None
        if self.high_ram_path is not None:
            try:
                os.unlink(self.high_ram_path)
            except FileNotFoundError:
                pass
            self.high_ram_path = None

    def tokenizer_request(self, op, payload):
        if isinstance(self.tokenizer, TokenizerProcess):
            return self.tokenizer.request({"op": op, **payload})
        # Adapter injection used by unit tests and embedding applications.
        return self.tokenizer(op, payload)

    @staticmethod
    def normalize_content(content, allow_none=False):
        if content is None and allow_none:
            return None
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "text" or not isinstance(item.get("text"), str):
                    raise AdapterError("message content must be text")
                parts.append(item["text"])
            return "".join(parts)
        raise AdapterError("message content must be text")

    def _build_template_payload(self, messages, response_format=None, tools=None, tool_choice=None, parallel_tool_calls=True):
        if isinstance(response_format, dict) and response_format.get("type") == "text":
            response_format = None
        if not isinstance(messages, list) or not messages:
            raise AdapterError("messages must be a non-empty list")
        prepared = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                raise AdapterError("messages must contain supported chat roles")
            role, content = message["role"], message.get("content")
            if role == "assistant" and message.get("tool_calls") is not None:
                calls = message["tool_calls"]
                if not isinstance(calls, list) or not calls:
                    raise AdapterError("assistant tool_calls must be a non-empty array")
                for call in calls:
                    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                        raise AdapterError("assistant tool call is malformed")
                    if not isinstance(call.get("id"), str) or not call["id"] or call.get("type", "function") != "function":
                        raise AdapterError("assistant tool call requires a function call ID")
                    fn = call["function"]
                    try:
                        args = json.loads(fn.get("arguments", ""))
                    except (TypeError, json.JSONDecodeError) as error:
                        raise AdapterError("assistant tool call arguments must be JSON") from error
                    if not isinstance(args, dict) or not isinstance(fn.get("name"), str):
                        raise AdapterError("assistant tool call is malformed")
                content = self.normalize_content(content, allow_none=True)
                prepared.append({"role": "assistant", "content": content, "tool_calls": calls})
                continue
            if role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise AdapterError("tool messages require tool_call_id")
                content = self.normalize_content(content)
                prepared.append({"role": "tool", "tool_call_id": call_id, "content": content})
                continue
            content = self.normalize_content(content)
            prepared.append({**message, "role": role, "content": content})
        if response_format is not None and (not isinstance(response_format, dict) or response_format.get("type") not in ("json_schema", "json_object")):
            raise AdapterError("Only JSON response formats are supported")
        if response_format is not None and response_format.get("type") == "json_schema":
            envelope = response_format.get("json_schema")
            if not isinstance(envelope, dict) or not isinstance(envelope.get("schema"), dict):
                raise AdapterError("json_schema requires a schema object")
            if not schema_supported(envelope["schema"]):
                raise AdapterError("json_schema uses unsupported validation keywords")
        prepared = self.prepare_messages(prepared, response_format)
        template_tools = (tools or []) if tool_choice != "none" else []
        template_choice = tool_choice or "auto"
        if template_choice not in ("auto", "none", "required"):
            template_tools = [item for item in template_tools if item["function"]["name"] == template_choice]
            template_choice = "required"
        template_payload = {"messages": prepared, "tools": template_tools, "tool_choice": template_choice, "parallel_tool_calls": parallel_tool_calls}
        if response_format is not None:
            template_payload["response_format"] = response_format
        return template_payload

    def _restore_template_state(self, messages, response_format=None, tools=None, tool_choice=None, parallel_tool_calls=True, tokens=None):
        template_payload = self._build_template_payload(
            messages, response_format, tools, tool_choice, parallel_tool_calls
        )
        template_key = json.dumps(template_payload, separators=(",", ":"), sort_keys=True)
        template = self.tokenizer_request("apply-template", template_payload)
        prompt = template.get("prompt") if isinstance(template, dict) else None
        if not isinstance(prompt, str):
            raise AdapterError("Tokenizer helper did not return a rendered prompt", 502, "tokenizer_error")
        last_think = prompt.rfind("<think>")
        last_end_think = prompt.rfind("</think>")
        opens_think = last_think >= 0 and last_end_think < last_think
        self.last_prompt_opens_think = opens_think
        self._last_template_key = template_key
        self._last_template_opens_think = opens_think
        self._last_template_tokens = list(tokens) if tokens is not None else None

    def prompt_tokens(self, messages, response_format=None, tools=None, tool_choice=None, parallel_tool_calls=True):
        template_payload = self._build_template_payload(
            messages, response_format, tools, tool_choice, parallel_tool_calls
        )
        template_key = None
        if isinstance(self.tokenizer, TokenizerProcess):
            template_key = json.dumps(template_payload, separators=(",", ":"), sort_keys=True)
            if template_key == self._last_template_key and self._last_template_tokens is not None:
                self.last_prompt_opens_think = self._last_template_opens_think
                return list(self._last_template_tokens)
        template = self.tokenizer_request("apply-template", template_payload)
        prompt = template.get("prompt") if isinstance(template, dict) else None
        if not isinstance(prompt, str):
            raise AdapterError("Tokenizer helper did not return a rendered prompt", 502, "tokenizer_error")
        last_think = prompt.rfind("<think>")
        last_end_think = prompt.rfind("</think>")
        opens_think = last_think >= 0 and last_end_think < last_think
        self.last_prompt_opens_think = opens_think
        encoded = self.tokenizer_request("prompt-tokens", {})
        tokens = encoded.get("tokens") if isinstance(encoded, dict) else None
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise AdapterError("Tokenizer helper returned invalid token IDs", 502, "tokenizer_error")
        if template_key is not None:
            self._last_template_key = template_key
            self._last_template_tokens = list(tokens)
            self._last_template_opens_think = opens_think
        return tokens

    @staticmethod
    def prepare_messages(messages, response_format):
        if response_format is None:
            return messages
        schema = response_format.get("json_schema", {}).get("schema") if response_format.get("type") == "json_schema" else None
        instruction = ("JSON Schema: " + json.dumps(schema, separators=(",", ":"))
                       if schema is not None else "Return exactly one complete JSON object.")
        if messages and messages[0].get("role") == "system":
            return [{**messages[0], "content": messages[0]["content"] + "\n" + instruction}, *messages[1:]]
        return [{"role": "system", "content": instruction}, *messages]

    @staticmethod
    def normalize_tools(raw):
        if raw is None:
            return []
        if not isinstance(raw, list) or len(raw) > 128:
            raise AdapterError("tools must be an array")
        result, names = [], set()
        for tool in raw:
            if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
                raise AdapterError("Only function tools are supported")
            spec = tool["function"]
            name, schema = spec.get("name"), spec.get("parameters", {})
            strict = spec.get("strict", False)
            if not isinstance(strict, bool):
                raise AdapterError("Tool strict must be a boolean")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name in names:
                raise AdapterError("Tool names must be unique valid identifiers")
            if not isinstance(schema, dict) or not schema_supported(schema):
                raise AdapterError("Tool parameters use unsupported JSON Schema keywords")
            if spec.get("description") is not None and not isinstance(spec["description"], str):
                raise AdapterError("Tool descriptions must be text")
            names.add(name)
            result.append({"type": "function", "function": {"name": name, "description": spec.get("description", ""), "parameters": schema, "strict": strict}})
        return result

    @staticmethod
    def normalize_tool_choice(tools, raw_choice):
        choice = raw_choice
        if choice not in ("auto", "none", "required", None):
            if (
                not isinstance(choice, dict)
                or choice.get("type") != "function"
                or not isinstance(choice.get("function"), dict)
                or not isinstance(choice["function"].get("name"), str)
            ):
                raise AdapterError("tool_choice must be auto, none, required, or a named function")
            choice = choice["function"]["name"]
        elif choice is None:
            choice = "auto"
        if choice == "required" and not tools:
            raise AdapterError("tool_choice requires at least one tool")
        if choice not in ("auto", "none", "required") and choice not in {t["function"]["name"] for t in tools}:
            raise AdapterError("tool_choice names an undeclared function")
        return choice

    def decode(self, tokens):
        result = self.tokenizer_request("detokenize", {"tokens": tokens})
        content = result.get("content") if isinstance(result, dict) else None
        if not isinstance(content, str):
            raise AdapterError("Tokenizer helper did not return decoded text", 502, "tokenizer_error")
        return content

    @staticmethod
    def _schema_sample_value(schema, depth=0):
        if not isinstance(schema, dict) or depth > 3:
            return ""
        if "const" in schema:
            return schema["const"]
        if isinstance(schema.get("enum"), list) and schema["enum"]:
            return schema["enum"][0]
        kind = schema.get("type")
        if kind == "object" or "properties" in schema:
            props = schema.get("properties")
            if isinstance(props, dict):
                return {
                    k: MetalAdapter._schema_sample_value(v, depth + 1)
                    for k, v in list(props.items())[:12]
                }
            return {}
        if kind == "array":
            item = schema.get("items")
            return [MetalAdapter._schema_sample_value(item, depth + 1)] if isinstance(item, dict) else []
        if kind == "boolean":
            return False
        if kind in ("integer", "number"):
            return 0
        return ""

    @classmethod
    def _schema_sample_variants(cls, schema, max_variants=4):
        base = cls._schema_sample_value(schema)
        if not isinstance(base, dict) or not base:
            return []
        variants = [base]
        props = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(props, dict):
            # Vary enum values (up to 3 alternatives) and empty-array forms so
            # constrained JSON decoding hits multi-token grammar drafts across
            # all common schema branches (e.g. "no finding", "unknown", "finding").
            for k, prop in list(props.items())[:12]:
                if not isinstance(prop, dict):
                    continue
                enum_vals = prop.get("enum")
                if isinstance(enum_vals, list) and len(enum_vals) > 1:
                    for alt in enum_vals[1:4]:
                        if len(variants) >= max_variants:
                            break
                        v = dict(base)
                        v[k] = alt
                        variants.append(v)
                elif prop.get("type") == "array" and base.get(k):
                    if len(variants) < max_variants:
                        v = dict(base)
                        v[k] = []
                        variants.append(v)
                if len(variants) >= max_variants:
                    break
        return variants

    @classmethod
    def _build_draft_hint_fragments(cls, fmt, tools, choice, messages=None):
        fragments = []
        seen = set()

        def add_frag(text):
            if text and text not in seen:
                seen.add(text)
                fragments.append(text)

        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            schema = (fmt.get("json_schema") or {}).get("schema")
            if isinstance(schema, dict):
                branches = []
                for key in ("oneOf", "anyOf"):
                    if isinstance(schema.get(key), list):
                        branches.extend(b for b in schema[key] if isinstance(b, dict))
                if not branches:
                    branches = [schema]
                for branch in branches[:4]:
                    variants = cls._schema_sample_variants(branch, max_variants=4)
                    for idx, sample in enumerate(variants):
                        compact = json.dumps(sample, separators=(",", ":"))
                        add_frag("</think>\n\n" + compact)
                        if idx < 2:
                            spaced = json.dumps(sample, separators=(", ", ": "))
                            if spaced != compact:
                                add_frag("</think>\n\n" + spaced)
                        if len(fragments) >= 8:
                            break
                    if len(fragments) >= 8:
                        break
        if tools and choice != "none":
            selected = (
                [t for t in tools if t["function"]["name"] == choice]
                if choice not in ("auto", "required")
                else tools[:6]
            )
            for tool in selected:
                fn = tool.get("function") or {}
                name = fn.get("name", "")
                if not name:
                    continue
                params = (fn.get("parameters") or {}).get("properties") or {}
                if not params:
                    add_frag(
                        f"</think>\n\n<tool_call>\n<function={name}>\n</function>\n</tool_call>"
                    )
                else:
                    param_items = list(params.items())[:8]
                    body = "".join(f"<parameter={p}>\n</parameter>\n" for p, _ in param_items)
                    add_frag(
                        f"</think>\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
                    )
                    # Seed enum parameter values when declared so grammar drafts
                    # can speculate straight through constrained argument values.
                    enum_parts = []
                    for p, pschema in param_items:
                        if isinstance(pschema, dict) and isinstance(pschema.get("enum"), list):
                            for ev in pschema["enum"][:3]:
                                enum_parts.append(f"<parameter={p}>\n{ev}\n</parameter>\n")
                    if enum_parts:
                        add_frag(
                            f"<tool_call>\n<function={name}>\n{''.join(enum_parts)}</function>\n</tool_call>"
                        )
        # Seed draft hints for unconstrained (!sampler_enabled) calls as well:
        # prompt-injected tool protocols, short tool-result receipts/values, and
        # explicit single-word reply directives.
        if isinstance(messages, list) and not fragments:
            protocol_names = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                raw_content = msg.get("content")
                if not isinstance(raw_content, str) or not raw_content:
                    continue
                if role in ("system", "developer") and "# Tool protocol" in raw_content:
                    for match in re.finditer(
                        r'(?m)^[-*]\s+`?([A-Za-z0-9_-]{1,64})`?\s*[:(]|"name"\s*:\s*"([A-Za-z0-9_-]{1,64})"',
                        raw_content,
                    ):
                        tname = match.group(1) or match.group(2)
                        if tname and tname not in protocol_names:
                            protocol_names.append(tname)
                            if len(protocol_names) >= 6:
                                break
                elif role == "tool" and len(raw_content) <= 512:
                    stripped = raw_content.strip()
                    try:
                        parsed_tool = json.loads(stripped)
                    except (ValueError, json.JSONDecodeError):
                        parsed_tool = None
                    if isinstance(parsed_tool, dict):
                        for val in list(parsed_tool.values())[:4]:
                            if isinstance(val, (str, int, float)) and not isinstance(val, bool):
                                text_val = str(val).strip()
                                if 2 <= len(text_val) <= 64:
                                    add_frag("</think>\n\n" + text_val)
                    elif 2 <= len(stripped) <= 64:
                        add_frag("</think>\n\n" + stripped)
            for tname in protocol_names:
                add_frag(f'</think>\n\n{{"tool_calls":[{{"name":"{tname}","arguments":{{}}}}]}}')
                add_frag(f"</think>\n\n<tool_call>\n<function={tname}>\n</function>\n</tool_call>")
            if not fragments:
                for msg in reversed(messages):
                    if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        m = re.search(r"\bword\s+['\"`]?([A-Za-z0-9_-]{1,32})['\"`]?", msg["content"])
                        if m:
                            add_frag("</think>\n\n" + m.group(1))
                        break
        return fragments

    def _prepare_draft_hints(self, fmt, tools, choice, messages=None):
        self._pending_hint_tokens = []
        self._pending_hint_key = None
        self._active_draft_hints = []
        fragments = self._build_draft_hint_fragments(fmt, tools, choice, messages=messages)
        if not fragments:
            return
        key = "\0".join(fragments)
        cached_seqs = self._hint_sequences_cache.get(key)
        if cached_seqs is None:
            cached_seqs = None
            if (
                isinstance(self.tokenizer, TokenizerProcess)
                and len(fragments) > 1
                and all("<|endoftext|>" not in f for f in fragments)
            ):
                try:
                    encoded = self.tokenizer_request(
                        "tokenize",
                        {
                            "content": "<|endoftext|>".join(fragments),
                            "add_special": False,
                            "parse_special": True,
                        },
                    )
                    toks = encoded.get("tokens") if isinstance(encoded, dict) else None
                    if isinstance(toks, list):
                        groups = []
                        cur = []
                        for t in toks:
                            if t == ENDOFTEXT_TOKEN_ID:
                                groups.append(cur)
                                cur = []
                            elif type(t) is int and 0 <= t < VOCAB:
                                cur.append(t)
                        groups.append(cur)
                        if len(groups) == len(fragments):
                            cached_seqs = [g for g in groups if len(g) >= 3]
                except Exception:
                    return
            if cached_seqs is None:
                cached_seqs = []
                for frag in fragments:
                    try:
                        encoded = self.tokenizer_request(
                            "tokenize",
                            {"content": frag, "add_special": False, "parse_special": True},
                        )
                    except Exception:
                        return
                    toks = encoded.get("tokens") if isinstance(encoded, dict) else None
                    if not isinstance(toks, list):
                        continue
                    valid = [t for t in toks if type(t) is int and 0 <= t < VOCAB]
                    if len(valid) >= 3:
                        cached_seqs.append(valid)
            if len(self._hint_sequences_cache) >= 64:
                self._hint_sequences_cache.clear()
            self._hint_sequences_cache[key] = cached_seqs
        if not cached_seqs:
            return
        self._active_draft_hints = cached_seqs
        if not self._can_use_warm_guest() or key in self._seeded_hint_keys:
            return
        if len(self._seeded_hint_keys) >= 256:
            self._seeded_hint_keys.clear()
        hint_tokens = []
        for valid in cached_seqs:
            if hint_tokens:
                hint_tokens.append(0xFFFFFFFF)
            hint_tokens.extend(valid)
            if len(hint_tokens) >= SAMPLER_HINT_MAX_TOKENS:
                hint_tokens = hint_tokens[:SAMPLER_HINT_MAX_TOKENS]
                break
        if hint_tokens:
            self._pending_hint_tokens = hint_tokens
            self._pending_hint_key = key

    def generate(self, tokens, count, on_token=None, sampler=None, cancel_event=None,
                 reuse_checkpoint=0, save_checkpoint=0, reuse_slot=None, save_ram_slot=None,
                 save_checkpoint_2=None, save_ram_slot_2=None):
        if reuse_slot is None:
            reuse_slot = getattr(self, "_pending_reuse_slot", 0)
        if save_ram_slot is None:
            save_ram_slot = getattr(self, "_pending_save_ram_slot", 0)
        if save_checkpoint_2 is None:
            save_checkpoint_2 = getattr(self, "_pending_save_checkpoint_2", 0)
        if save_ram_slot_2 is None:
            save_ram_slot_2 = getattr(self, "_pending_save_ram_slot_2", 0)
        if len(tokens) + count - 1 > self.context:
            raise AdapterError(f"Request exceeds the {self.context}-token guest context", 400, "context_length_exceeded")
        if not self.lock.acquire(blocking=False):
            raise AdapterError("The metal guest is busy", 503, "server_busy")
        started_at = time.monotonic()
        first_token_ms = None
        first_sample_ms = None
        sample_total_ms = 0.0
        generated = []
        sample_events = 0
        spec_events = 0
        spec_accepted_drafts = 0
        draft_events = 0
        draft_accepted = 0
        draft_drafted = 0
        vcpus = None
        isa = None
        profile = None
        error_code = "none"
        process = None
        timer = None
        sampler_path = None
        cache_restored = False
        last_saved = 0
        use_warm = False
        warm_completed = False
        skip_slot0_save = False
        guest_save_checkpoint = save_checkpoint
        run = GuestRunMachine()

        def stop_child():
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        def kill_on_cancel():
            if cancel_event is not None:
                while not cancel_monitor_stop.is_set():
                    if cancel_event.wait(0.05):
                        if run.transition(GuestRunState.CANCELLED):
                            stop_child()
                        return

        cancel_monitor_stop = threading.Event()
        cancel_monitor = None

        def cleanup_child():
            if use_warm:
                self._close_warm_guest()
                return
            stop_child()
            if process and process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()

        try:
            active_hints = self._active_draft_hints
            self._active_draft_hints = []
            hint_tokens = self._pending_hint_tokens[:SAMPLER_HINT_MAX_TOKENS]
            self._pending_hint_tokens = []
            hint_key = self._pending_hint_key
            self._pending_hint_key = None
            use_warm = self._can_use_warm_guest()
            skip_slot0_save = bool(
                use_warm
                and getattr(self, "_pending_skip_slot0_save", False)
                and reuse_slot > 0
                and save_checkpoint == reuse_checkpoint
                and save_ram_slot == 0
                and save_ram_slot_2 == 0
                and not getattr(self, "_persist_next_commit", False)
            )
            guest_save_checkpoint = 0 if skip_slot0_save else save_checkpoint
            if use_warm:
                token_csv = (",".join(map(str, tokens)) + "\0").encode("ascii")
                if len(token_csv) > SAMPLER_BYTES - TOKEN_BASE_BYTES:
                    raise AdapterError("Prompt exceeds guest token buffer", 400, "context_length_exceeded")
                process = self._ensure_warm_guest()
                vcpus = self._warm_vcpus
                isa = self._warm_isa
                if sampler is not None:
                    init_payload = {"logits_path": self._warm_sampler_path, **sampler}
                    if active_hints:
                        init_payload["draft_hints"] = active_hints
                    self.tokenizer_request("init-sampler", init_payload)
                if save_ram_slot > 0:
                    self._ram_prefix_slots.pop(save_ram_slot, None)
                if save_ram_slot_2 > 0:
                    self._ram_prefix_slots.pop(save_ram_slot_2, None)
                if hint_tokens:
                    _pwrite_all(
                        self._warm_sampler_fd,
                        struct.pack(f"<{len(hint_tokens)}I", *hint_tokens),
                        SAMPLER_HINT_TOKENS_BYTES,
                    )
                    if hint_key is not None:
                        self._seeded_hint_keys.add(hint_key)
                _pwrite_all(
                    self._warm_sampler_fd,
                    struct.pack("<I", len(hint_tokens)),
                    SAMPLER_HINT_COUNT_BYTES,
                )
                is_pure_greedy_sampler = (
                    sampler is not None
                    and (sampler.get("temperature", 0) == 0 or sampler.get("top_k") == 1)
                    and sampler.get("presence_penalty", 0) == 0
                    and sampler.get("frequency_penalty", 0) == 0
                )
                write_logits = 1 if (sampler is not None and not is_pure_greedy_sampler) else 0
                _pwrite_all(self._warm_sampler_fd, token_csv, TOKEN_BASE_BYTES)
                _pwrite_all(
                    self._warm_sampler_fd,
                    struct.pack(
                        "<13I",
                        count,
                        0,
                        1 if sampler is not None else 0,
                        reuse_checkpoint,
                        guest_save_checkpoint,
                        0,
                        reuse_slot,
                        save_ram_slot,
                        save_checkpoint_2,
                        save_ram_slot_2,
                        int(getattr(self, "_pending_reasoning_budget", 0) or 0),
                        int(getattr(self, "_pending_end_think_token", 0) or 0),
                        write_logits,
                    ),
                    PERSISTENT_REQ_BYTES,
                )
            else:
                if self._deferred_prefix_bin is not None:
                    self._materialize_deferred_prefix_bin()
                child_env = {**os.environ, "AIAH_CONTEXT": str(self.context)}
                if self.high_ram_path is not None:
                    child_env["AIAH_METAL_HIGH_RAM_FILE"] = self.high_ram_path
                    child_env["AIAH_METAL_REUSE_TOKENS"] = str(reuse_checkpoint)
                    child_env["AIAH_METAL_SAVE_TOKENS"] = str(save_checkpoint)
                elif reuse_checkpoint or save_checkpoint:
                    raise AdapterError("Prefix cache backing is unavailable", 500, "cache_error")
                if sampler is not None:
                    sampler_fd, sampler_path = tempfile.mkstemp(
                        prefix="aiah-metal-sampler-", dir=self._sampler_temp_dir()
                    )
                    os.ftruncate(sampler_fd, SAMPLER_BYTES)
                    os.close(sampler_fd)
                    child_env["AIAH_METAL_SAMPLER_FILE"] = sampler_path
                    init_payload = {"logits_path": sampler_path, **sampler}
                    if active_hints:
                        init_payload["draft_hints"] = active_hints
                    self.tokenizer_request("init-sampler", init_payload)
                launcher = Path(__file__).resolve().with_name("guest.mts")
                process = subprocess.Popen(
                    [os.environ.get("AIAH_NODE", "node"), str(launcher),
                     "run", self.guest, "--tokens-stdin", str(count)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
                    start_new_session=True,
                    env=child_env,
                )
            self.child = process
            if cancel_event is not None:
                cancel_monitor = threading.Thread(target=kill_on_cancel, daemon=True)
                cancel_monitor.start()

            def deadline():
                if run.transition(GuestRunState.TIMED_OUT):
                    if process and process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

            timer = threading.Timer(300, deadline)
            timer.daemon = True
            timer.start()
            if use_warm:
                process.stdin.write("go\n")
                process.stdin.flush()
            else:
                process.stdin.write(",".join(map(str, tokens)) + "\n")
                process.stdin.close()
            if run.transition(GuestRunState.RUNNING):
                for line in process.stdout:
                    if run.is_terminal:
                        break
                    diagnostic = line.strip()
                    if use_warm and diagnostic == "request-done":
                        warm_completed = True
                        break
                    if diagnostic in {
                        "Invalid model or boot input",
                        "guest invalid sampler token id",
                        "guest sampler returned forbidden end token",
                    }:
                        print(diagnostic, file=sys.stderr, flush=True)
                        continue
                    if line.startswith("SMP workers ready: "):
                        value = line.removeprefix("SMP workers ready: ").strip()
                        if value.isdecimal():
                            vcpus = int(value)
                        continue
                    if line.startswith("SMP unavailable"):
                        vcpus = 1
                        continue
                    if line.startswith("ISA: "):
                        isa = line.removeprefix("ISA: ").strip()
                        continue
                    if line.startswith("PROFILE: "):
                        parsed = {}
                        for item in line.removeprefix("PROFILE: ").split():
                            if "=" in item:
                                key, val = item.split("=", 1)
                                if val.isdecimal():
                                    parsed[key] = round(int(val) / 10, 1)
                        if parsed:
                            profile = parsed
                        continue
                    if line.startswith("spec-stats "):
                        parts = line.split()
                        if len(parts) == 3 and parts[1].isdecimal() and parts[2].isdecimal():
                            spec_events += int(parts[1])
                            spec_accepted_drafts += int(parts[2])
                        continue
                    if line.startswith("draft-stats "):
                        parts = line.split()
                        if (
                            len(parts) == 4
                            and parts[1].isdecimal()
                            and parts[2].isdecimal()
                            and parts[3].isdecimal()
                        ):
                            draft_events += int(parts[1])
                            draft_accepted += int(parts[2])
                            draft_drafted += int(parts[3])
                        continue
                    if line.startswith("cache restored: "):
                        cache_restored = line.strip() == f"cache restored: {reuse_checkpoint}"
                        continue
                    if line.startswith("cache saved: "):
                        position = line.removeprefix("cache saved: ").strip()
                        if not position.isdecimal() or not last_saved < int(position) <= guest_save_checkpoint:
                            raise AdapterError("Guest returned an invalid prefix checkpoint", 502, "guest_error")
                        last_saved = int(position)
                        continue
                    if line.strip() == "sample":
                        if sampler is None:
                            raise AdapterError("Guest requested an unavailable sampler", 502, "guest_error")
                        if not run.transition(GuestRunState.SAMPLING):
                            break
                        sample_started = time.monotonic()
                        if first_sample_ms is None:
                            first_sample_ms = round((sample_started - started_at) * 1000, 1)
                        if isinstance(self.tokenizer, TokenizerProcess):
                            token = self.tokenizer.sample_fast()
                        else:
                            sampled = self.tokenizer_request("sample", {})
                            token = sampled.get("token") if isinstance(sampled, dict) else None
                        sample_total_ms += (time.monotonic() - sample_started) * 1000
                        if type(token) is not int or not 0 <= token < VOCAB:
                            raise AdapterError("Native sampler returned an invalid token", 502, "tokenizer_error")
                        sample_events += 1
                        if not run.transition(GuestRunState.RUNNING):
                            break
                        continue
                    if line.strip() == "sample-spec":
                        if sampler is None:
                            raise AdapterError("Guest requested an unavailable sampler", 502, "guest_error")
                        if not run.transition(GuestRunState.SAMPLING):
                            break
                        sample_started = time.monotonic()
                        if first_sample_ms is None:
                            first_sample_ms = round((sample_started - started_at) * 1000, 1)
                        if isinstance(self.tokenizer, TokenizerProcess):
                            spec_tokens = self.tokenizer.sample_spec_fast()
                        else:
                            sampled = self.tokenizer_request("sample-spec", {})
                            spec_tokens = sampled.get("tokens") if isinstance(sampled, dict) else None
                        sample_total_ms += (time.monotonic() - sample_started) * 1000
                        if (
                            not isinstance(spec_tokens, list)
                            or not spec_tokens
                            or any(type(t) is not int or not 0 <= t < VOCAB for t in spec_tokens)
                        ):
                            raise AdapterError("Native sampler returned invalid speculative tokens", 502, "tokenizer_error")
                        sample_events += len(spec_tokens)
                        spec_events += 1
                        spec_accepted_drafts += len(spec_tokens) - 1
                        if not run.transition(GuestRunState.RUNNING):
                            break
                        continue
                    if line.startswith("token "):
                        value = line[6:].strip()
                        if not value.isdecimal():
                            raise AdapterError("Guest returned an invalid token", 502, "guest_error")
                        generated.append(int(value))
                        if first_token_ms is None:
                            first_token_ms = round((time.monotonic() - started_at) * 1000, 1)
                        if on_token and on_token(generated):
                            if run.transition(GuestRunState.STOPPED_BY_CALLBACK):
                                if use_warm:
                                    _pwrite_all(
                                        self._warm_sampler_fd,
                                        struct.pack("<I", 1),
                                        PERSISTENT_REQ_BYTES + 20,
                                    )
                                    for drain_line in process.stdout:
                                        ds = drain_line.strip()
                                        if ds == "request-done":
                                            warm_completed = True
                                            break
                                        if ds == "sample":
                                            _pwrite_all(
                                                self._warm_sampler_fd,
                                                b"\x00\x00\x00\x00",
                                                SAMPLER_SYNC_BYTES,
                                            )
                                        elif ds == "sample-spec":
                                            _pwrite_all(
                                                self._warm_sampler_fd,
                                                b"\x00\x00\x00\x00",
                                                SAMPLER_SYNC_BYTES + 128,
                                            )
                                            _pwrite_all(
                                                self._warm_sampler_fd,
                                                struct.pack("<I", 1),
                                                SAMPLER_SYNC_BYTES,
                                            )
                                        elif ds.startswith("draft-stats "):
                                            parts = ds.split()
                                            if (
                                                len(parts) == 4
                                                and parts[1].isdecimal()
                                                and parts[2].isdecimal()
                                                and parts[3].isdecimal()
                                            ):
                                                draft_events += int(parts[1])
                                                draft_accepted += int(parts[2])
                                                draft_drafted += int(parts[3])
                                else:
                                    stop_child()
                            break

            if use_warm:
                if warm_completed:
                    status = 0
                else:
                    self._close_warm_guest()
                    status = 1
            else:
                status = process.wait()
            if timer:
                timer.cancel()
            run.transition(GuestRunState.FAILED if status else GuestRunState.COMPLETED)
            terminal_state = run.state
            if terminal_state is GuestRunState.TIMED_OUT:
                raise AdapterError("Metal guest exceeded its 300 second deadline", 504, "guest_timeout")
            if terminal_state is GuestRunState.CANCELLED:
                if not reuse_checkpoint or cache_restored:
                    self._confirm_cancelled_prefix(last_saved, save_checkpoint)
                raise AdapterError("Client disconnected", 499, "client_cancelled")
            if terminal_state is GuestRunState.FAILED:
                raise AdapterError("Metal guest failed", 502, "guest_error")
            if terminal_state not in (GuestRunState.COMPLETED, GuestRunState.STOPPED_BY_CALLBACK):
                raise StateTransitionError(f"Unexpected guest run state: {terminal_state.value}")
            if not generated:
                raise AdapterError("Metal guest returned no tokens", 502, "guest_error")
            if sampler is not None and (
                (terminal_state is GuestRunState.COMPLETED and sample_events != len(generated))
                or (
                    terminal_state is GuestRunState.STOPPED_BY_CALLBACK
                    and not (len(generated) <= sample_events <= len(generated) + 12)
                )
            ):
                raise AdapterError("Guest and native sampler token counts differ", 502, "tokenizer_error")
            if reuse_checkpoint and not cache_restored:
                raise AdapterError("Guest did not restore the requested prefix checkpoint", 502, "guest_error")
            if guest_save_checkpoint != last_saved:
                raise AdapterError("Guest did not save the requested prefix checkpoint", 502, "guest_error")
            return generated
        except AdapterError as error:
            run.transition(GuestRunState.FAILED)
            error_code = error.code
            cleanup_child()
            raise
        except Exception as error:
            if run.state is GuestRunState.TIMED_OUT:
                error_code = "guest_timeout"
                cleanup_child()
                raise AdapterError("Metal guest exceeded its 300 second deadline", 504, "guest_timeout") from error
            if run.state is GuestRunState.CANCELLED:
                error_code = "client_cancelled"
                cleanup_child()
                if not reuse_checkpoint or cache_restored:
                    self._confirm_cancelled_prefix(last_saved, save_checkpoint)
                raise AdapterError("Client disconnected", 499, "client_cancelled") from error
            run.transition(GuestRunState.FAILED)
            error_code = "guest_error"
            cleanup_child()
            if isinstance(error, (BrokenPipeError, OSError)):
                raise AdapterError("Could not run the metal guest", 502, "guest_error") from error
            raise
        finally:
            cancel_monitor_stop.set()
            if cancel_monitor:
                cancel_monitor.join(timeout=0.2)
            if timer:
                timer.cancel()
            self.child = None
            telemetry = {
                "input_tokens": len(tokens), "first_token_ms": first_token_ms,
                "first_sample_ms": first_sample_ms, "sample_ms": round(sample_total_ms, 1),
                "output_tokens": len(generated), "sample_events": sample_events,
                "reused_prefix_tokens": reuse_checkpoint,
                "saved_prefix_tokens": save_checkpoint if skip_slot0_save else last_saved,
                "prefill_suffix_tokens": len(tokens) - reuse_checkpoint,
                "total_ms": round((time.monotonic() - started_at) * 1000, 1),
                "vcpus": vcpus,
                "isa": isa,
                "warm_guest": use_warm,
                "error": error_code,
            }
            if profile is not None:
                telemetry["profile"] = profile
            if spec_events > 0:
                telemetry["spec_events"] = spec_events
                telemetry["spec_accepted_drafts"] = spec_accepted_drafts
            if draft_events > 0:
                telemetry["draft_events"] = draft_events
                telemetry["draft_accepted"] = draft_accepted
                telemetry["draft_drafted"] = draft_drafted
            if reuse_slot > 0:
                telemetry["reuse_slot"] = reuse_slot
            if getattr(self, "last_prefix_mismatch_at", None) is not None:
                telemetry["prefix_mismatch_at"] = self.last_prefix_mismatch_at
            print(
                "metal-generation " + json.dumps(telemetry, separators=(",", ":")),
                flush=True,
            )
            if sampler_path:
                try:
                    os.unlink(sampler_path)
                except FileNotFoundError:
                    pass
            self.lock.release()

    def completion(self, body, on_text=None, cancel_event=None, on_tool=None):
        # apply-template captures parser/sampler state in the persistent native
        # helper, so keep it with prompt tokenization, generation and parsing.
        if not self.transaction_lock.acquire(timeout=self.lock_timeout):
            raise AdapterError("The metal guest is busy", 503, "server_busy")
        if self.prefix_machine.state in (
            PrefixCacheState.IN_FLIGHT,
            PrefixCacheState.CANCELLED_CONFIRMED,
        ):
            self.invalidate_prefix_cache()
        try:
            result = self._completion(body, on_text, cancel_event, on_tool)
            if self.prefix_machine.state in (
                PrefixCacheState.IN_FLIGHT,
                PrefixCacheState.CANCELLED_CONFIRMED,
            ):
                self._commit_prefix_cache()
            return result
        except AdapterError as error:
            if (
                error.code == "client_cancelled"
                and self.prefix_machine.state is PrefixCacheState.CANCELLED_CONFIRMED
            ):
                self._commit_prefix_cache()
            elif (
                (self.prefix_pending or {}).get("saved")
                and error.code in ("invalid_model_output", "incomplete_completion")
            ):
                self._commit_prefix_cache()
            elif error.status == 400 and not (self.prefix_pending or {}).get("started"):
                if self.prefix_machine.state in (
                    PrefixCacheState.IN_FLIGHT,
                    PrefixCacheState.CANCELLED_CONFIRMED,
                ):
                    self.invalidate_prefix_cache()
            else:
                self.invalidate_prefix_cache()
            raise
        except Exception:
            self.invalidate_prefix_cache()
            raise
        finally:
            self.transaction_lock.release()

    def _completion(self, body, on_text=None, cancel_event=None, on_tool=None):
        if not isinstance(body, dict):
            raise AdapterError("Request body must be a JSON object")
        allowed = {"model", "messages", "stream", "temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "response_format", "n", "stop", "seed", "presence_penalty", "frequency_penalty", "user", "stream_options", "tools", "tool_choice", "parallel_tool_calls", "cache_prompt", "slot_id", "metadata", "store", "reasoning_effort", "service_tier"}
        unsupported = set(body) - allowed
        if unsupported:
            raise AdapterError("Unsupported option: " + sorted(unsupported)[0])
        if "user" in body and not isinstance(body["user"], str):
            raise AdapterError("user must be a string")
        if "model" in body and (not isinstance(body["model"], str) or not body["model"].strip() or len(body["model"]) > 256):
            raise AdapterError("model must be a non-empty string of at most 256 characters")
        messages = body.get("messages")
        if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
            raise AdapterError("Only n=1 is supported")
        if "stream" in body and type(body["stream"]) is not bool:
            raise AdapterError("stream must be a boolean")
        if "cache_prompt" in body and type(body["cache_prompt"]) is not bool:
            raise AdapterError("cache_prompt must be a boolean")
        params = {
            "temperature": body.get("temperature", 0), "top_p": body.get("top_p", 1),
            "top_k": body.get("top_k", 1), "presence_penalty": body.get("presence_penalty", 0),
            "frequency_penalty": body.get("frequency_penalty", 0), "seed": body.get("seed"),
        }
        if type(params["temperature"]) not in (int, float) or not 0 <= params["temperature"] <= 2:
            raise AdapterError("temperature must be between 0 and 2")
        if body.get("top_k") is None:
            params["top_k"] = 40 if params["temperature"] > 0 else 1
        if type(params["top_p"]) not in (int, float) or not 0 < params["top_p"] <= 1:
            raise AdapterError("top_p must be greater than 0 and at most 1")
        if type(params["top_k"]) is not int or not 1 <= params["top_k"] <= VOCAB:
            raise AdapterError(f"top_k must be an integer from 1 to {VOCAB}")
        for key in ("presence_penalty", "frequency_penalty"):
            if type(params[key]) not in (int, float) or not -2 <= params[key] <= 2:
                raise AdapterError(key + " must be between -2 and 2")
        if params["seed"] is not None and (type(params["seed"]) is not int or not 0 <= params["seed"] <= 0xffffffff):
            raise AdapterError("seed must be an unsigned 32-bit integer")
        stop = body.get("stop")
        if stop is None:
            stop_sequences = []
        elif isinstance(stop, str) and stop:
            stop_sequences = [stop]
        elif isinstance(stop, list) and len(stop) <= 4 and all(isinstance(item, str) and item for item in stop):
            stop_sequences = stop
        else:
            raise AdapterError("stop must be a non-empty string or an array of up to four non-empty strings")
        stream_options = body.get("stream_options")
        if stream_options is not None and (not isinstance(stream_options, dict) or set(stream_options) - {"include_usage"} or type(stream_options.get("include_usage", False)) is not bool):
            raise AdapterError("stream_options.include_usage must be a boolean")
        tools = self.normalize_tools(body.get("tools"))
        choice = self.normalize_tool_choice(tools, body.get("tool_choice", "auto"))
        if "parallel_tool_calls" in body and type(body["parallel_tool_calls"]) is not bool:
            raise AdapterError("parallel_tool_calls must be a boolean")
        fmt = body.get("response_format")
        if fmt is not None and (not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_object", "json_schema")):
            raise AdapterError("Supported response formats are text, json_object, and json_schema")
        if isinstance(fmt, dict) and fmt.get("type") == "text":
            fmt = None
        if fmt is not None and tools and choice != "none":
            raise AdapterError("response_format and tools cannot be combined")
        parallel = body.get("parallel_tool_calls", True)
        # GGUF's template is authoritative. Schema-constrained review output is
        # checked locally before a successful response is emitted.
        tokens = self.prompt_tokens(messages, fmt, tools, choice, parallel)
        if cancel_event is not None and cancel_event.is_set():
            raise AdapterError("Client disconnected", 499, "client_cancelled")
        remaining = self.context - len(tokens) + 1
        if remaining < 1:
            raise AdapterError(
                f"Prompt uses {len(tokens)} tokens; the {self.context}-token context leaves 0 tokens for completion",
                400,
                "context_length_exceeded",
            )
        requested = body.get("max_completion_tokens", body.get("max_tokens", remaining))
        if type(requested) is not int or requested < 1:
            raise AdapterError("max_tokens must be a positive integer")
        if requested > remaining:
            raise AdapterError(
                f"Prompt uses {len(tokens)} tokens; {remaining} tokens remain, but the request asks for {requested}",
                400,
                "context_length_exceeded",
            )
        count = requested
        if count < 1:
            raise AdapterError("Prompt leaves no room for a completion", 400, "context_length_exceeded")
        if body.get("cache_prompt") is False:
            self.invalidate_prefix_cache()
            reuse_checkpoint, save_checkpoint = 0, 0
        else:
            static_checkpoint = 0
            has_static_header = bool(
                tools
                or fmt is not None
                or (
                    messages
                    and isinstance(messages[0], dict)
                    and messages[0].get("role") in ("system", "developer")
                )
            )
            if (
                (self.prefix_cache_dir is not None or self._can_use_warm_guest())
                and self.prefix_cache_enabled
                and self.high_ram_path is not None
                and has_static_header
                and not self._prefix_cache_hits(tokens)
                and self._best_ram_slot_hit(tokens)[1] == 0
            ):
                static_checkpoint = self.static_prefix_checkpoint(
                    messages,
                    response_format=fmt,
                    tools=tools,
                    tool_choice=choice,
                    parallel_tool_calls=parallel,
                    full_tokens=tokens,
                )
                # static_prefix_checkpoint invokes apply-template on the leading prefix;
                # re-apply the full prompt when using TokenizerProcess so parser/grammar state matches.
                if isinstance(self.tokenizer, TokenizerProcess) and self._last_static_probe_used_ipc:
                    self._restore_template_state(messages, fmt, tools, choice, parallel, tokens=tokens)
            reuse_checkpoint, save_checkpoint = self._prefix_plan(tokens, static_checkpoint=static_checkpoint)
        self.last_cached_tokens = reuse_checkpoint
        can_stream_text = on_text is not None and fmt is None and (not tools or choice == "none")
        can_stream_parsed_text = on_text is not None and fmt is None and bool(tools) and choice != "none"
        last_text = ""
        decoded_raw_cache = ""
        decoded_raw_len = 0
        stopped_by_sequence = False
        stop_window = max((len(item) for item in stop_sequences), default=0)
        streamed_tools = {}

        stop_ids = frozenset({1, 50, 106, 248044, 248046})
        prompt_opens_think = bool(getattr(self, "last_prompt_opens_think", False))

        def strip_thinking(raw_text):
            if not prompt_opens_think:
                return raw_text, True
            marker = "</think>"
            idx = raw_text.find(marker)
            if idx < 0:
                return "", False
            return raw_text[idx + len(marker):].lstrip("\n"), True

        def emit_partial_tool_calls(current_tokens):
            if not tools or choice == "none":
                return None
            visible = current_tokens[:-1] if current_tokens and current_tokens[-1] in stop_ids else current_tokens
            if not visible or (prompt_opens_think and 248069 not in visible):
                return None
            partial = self.tokenizer_request("parse-chat", {"tokens": visible, "partial": True})
            message = partial.get("message") if isinstance(partial, dict) else None
            if not isinstance(message, dict):
                raise AdapterError("Tokenizer returned malformed partial chat", 502, "tokenizer_error")
            calls = message.get("tool_calls", []) if isinstance(message, dict) else None
            if calls is None:
                return
            if not isinstance(calls, list):
                raise AdapterError("Tokenizer returned malformed partial tool calls", 502, "tokenizer_error")
            allowed_names = [tool["function"]["name"] for tool in tools]
            if choice not in ("auto", "required"):
                allowed_names = [name for name in allowed_names if name == choice]
            if len(calls) > 128:
                raise AdapterError("Guest emitted too many partial tool calls", 502, "invalid_model_output")
            for index, call in enumerate(calls):
                if not isinstance(call, dict):
                    raise AdapterError("Tokenizer returned malformed partial tool call", 502, "tokenizer_error")
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = function.get("name", "")
                arguments = function.get("arguments", "")
                if not isinstance(name, str):
                    raise AdapterError("Tokenizer returned malformed partial tool name", 502, "tokenizer_error")
                if isinstance(arguments, dict):
                    arguments = json.dumps(arguments, separators=(",", ":"))
                if not isinstance(arguments, str):
                    raise AdapterError("Tokenizer returned malformed partial tool arguments", 502, "tokenizer_error")
                state = streamed_tools.setdefault(index, {
                    "id": "call_" + uuid.uuid4().hex[:24],
                    "name": "",
                    "arguments": "",
                    "emitted_name": "",
                    "emitted_arguments": "",
                })
                if name and not any(candidate.startswith(name) for candidate in allowed_names):
                    raise AdapterError("Guest started an undeclared tool name", 502, "invalid_model_output")
                if not name.startswith(state["name"]):
                    raise AdapterError("Guest tool name changed during streaming", 502, "invalid_model_output")
                if not arguments.startswith(state["arguments"]):
                    raise AdapterError("Guest tool arguments changed during streaming", 502, "invalid_model_output")
                state["name"], state["arguments"] = name, arguments
                if not name:
                    continue
                if not name.startswith(state["emitted_name"]):
                    raise AdapterError("Guest tool name is not monotonic", 502, "invalid_model_output")
                if not arguments.startswith(state["emitted_arguments"]):
                    raise AdapterError("Guest tool arguments are not monotonic", 502, "invalid_model_output")
                name_delta = name[len(state["emitted_name"]):]
                arguments_delta = arguments[len(state["emitted_arguments"]):]
                if on_tool is not None and (name_delta or arguments_delta):
                    on_tool(index, state["id"], name_delta, arguments_delta, not state["emitted_name"])
                    state["emitted_name"] = name
                    state["emitted_arguments"] = arguments
            return message

        def emit_progress(current):
            nonlocal last_text, decoded_raw_cache, decoded_raw_len, stopped_by_sequence
            partial_message = emit_partial_tool_calls(current)
            if can_stream_parsed_text:
                content = partial_message.get("content", "") if partial_message is not None else ""
                if not isinstance(content, str):
                    raise AdapterError("Tokenizer returned malformed partial content", 502, "tokenizer_error")
                if not content.startswith(last_text):
                    raise AdapterError("Guest visible content changed during streaming", 502, "invalid_model_output")
                matches = [content.find(item) for item in stop_sequences if content.find(item) >= 0]
                if matches:
                    stopped_by_sequence = True
                    safe_text = content[:min(matches)]
                    delta = safe_text[len(last_text):]
                    if delta:
                        on_text(delta)
                    last_text = safe_text
                    return True
                safe_length = len(content) if stop_window == 0 else max(0, len(content) - stop_window + 1)
                safe_text = content[:safe_length]
                delta = safe_text[len(last_text):]
                if delta:
                    on_text(delta)
                last_text = safe_text
                return False
            if stop_window == 0 and not can_stream_text:
                return False
            visible = current[:-1] if current and current[-1] in stop_ids else current
            if prompt_opens_think and 248069 not in visible:
                return False
            if len(visible) < decoded_raw_len:
                decoded = self.decode(visible)
                decoded_raw_cache = decoded
                decoded_raw_len = len(visible)
            elif len(visible) == decoded_raw_len:
                decoded = decoded_raw_cache
            elif decoded_raw_len >= 8 and len(visible) - decoded_raw_len <= 16:
                ctx_start = decoded_raw_len - 4
                ctx_base = self.decode(visible[ctx_start:decoded_raw_len])
                if ctx_base and decoded_raw_cache.endswith(ctx_base):
                    ctx_full = self.decode(visible[ctx_start:])
                    if ctx_full.startswith(ctx_base):
                        decoded = decoded_raw_cache + ctx_full[len(ctx_base):]
                    else:
                        decoded = self.decode(visible)
                else:
                    decoded = self.decode(visible)
                decoded_raw_cache = decoded
                decoded_raw_len = len(visible)
            else:
                decoded = self.decode(visible)
                decoded_raw_cache = decoded
                decoded_raw_len = len(visible)
            decoded = decoded.rstrip("\ufffd")
            decoded, think_done = strip_thinking(decoded)
            if not think_done:
                return False
            matches = [decoded.find(item) for item in stop_sequences if decoded.find(item) >= 0]
            if matches:
                stopped_by_sequence = True
                safe_text = decoded[:min(matches)]
                if safe_text.startswith(last_text):
                    delta = safe_text[len(last_text):]
                    if delta and can_stream_text:
                        on_text(delta)
                    last_text = safe_text
                return True
            safe_length = len(decoded) if stop_window == 0 else max(0, len(decoded) - stop_window + 1)
            safe_text = decoded[:safe_length]
            if safe_text.startswith(last_text):
                delta = safe_text[len(last_text):]
                if delta and can_stream_text:
                    on_text(delta)
                last_text = safe_text
            return False

        constrained = bool(fmt is not None or (tools and choice != "none"))
        use_sampler = constrained or params["temperature"] != 0 or params["top_p"] != 1 or params["top_k"] != 1 or params["presence_penalty"] != 0 or params["frequency_penalty"] != 0 or params["seed"] is not None
        sampler_params = {key: value for key, value in params.items() if value is not None}
        if prompt_opens_think:
            guest_reasoning_budget = min(256, max(0, count - 64)) if count < 320 else 256
            if count < 320:
                sampler_params["reasoning_budget"] = guest_reasoning_budget
        else:
            guest_reasoning_budget = 0
        if params["presence_penalty"] != 0 or params["frequency_penalty"] != 0:
            sampler_params["prompt_tokens"] = tokens
        inspect_each_token = bool(stop_sequences) or can_stream_text or (bool(tools) and choice != "none" and on_tool is not None)
        self._prepare_draft_hints(fmt, tools, choice, messages=messages)
        self.prefix_machine.mark_started()
        self._pending_reasoning_budget = guest_reasoning_budget
        self._pending_end_think_token = 248069 if prompt_opens_think else 0
        output_tokens = self.generate(
            tokens,
            count,
            emit_progress if inspect_each_token else None,
            sampler=sampler_params if use_sampler else None,
            cancel_event=cancel_event,
            reuse_checkpoint=reuse_checkpoint,
            save_checkpoint=save_checkpoint,
        )
        self.prefix_machine.mark_saved()
        stopped = bool(output_tokens and output_tokens[-1] in stop_ids)
        visible_tokens = output_tokens[:-1] if stopped else output_tokens
        text = self.decode(visible_tokens)
        if not tools:
            text, _ = strip_thinking(text)
        stop_positions = [text.find(item) for item in stop_sequences if text.find(item) >= 0]
        if stop_positions:
            text = text[:min(stop_positions)]
            stopped_by_sequence = True
        if "\ufffd" in text:
            raise AdapterError("Guest output contains an incomplete UTF-8 sequence", 502, "invalid_model_output")
        stream_text = text
        if stopped_by_sequence:
            stopped = True
        native_calls = []
        if tools:
            parse_request = {"content": text} if stopped_by_sequence else {"tokens": visible_tokens}
            parsed_chat = self.tokenizer_request("parse-chat", parse_request)
            parsed_message = parsed_chat.get("message") if isinstance(parsed_chat, dict) else None
            if not isinstance(parsed_message, dict):
                raise AdapterError("Tokenizer could not parse the guest chat response", 502, "tokenizer_error")
            text = parsed_message.get("content") or ""
            native_calls = parsed_message.get("tool_calls") or []
            if not isinstance(native_calls, list):
                raise AdapterError("Tokenizer returned malformed tool calls", 502, "tokenizer_error")
            if can_stream_parsed_text:
                stream_text = text
        if (can_stream_text or can_stream_parsed_text) and stream_text.startswith(last_text):
            tail = stream_text[len(last_text):]
            if tail:
                on_text(tail)
        elif can_stream_parsed_text and last_text:
            raise AdapterError("Final visible content changed after partial output", 502, "invalid_model_output")
        if fmt:
            candidate = text.strip()
            if candidate.startswith("```json") and candidate.endswith("```"):
                text = candidate[7:-3].strip()
        finish_reason = "stop" if stopped else "length"
        parsed = None
        if fmt:
            try:
                parsed = json.loads(text)
            except (json.JSONDecodeError, TypeError) as error:
                raise AdapterError("Guest did not produce a complete JSON object", 502, "invalid_model_output") from error
            if not isinstance(parsed, dict):
                raise AdapterError("Guest JSON output is not an object", 502, "invalid_model_output")
            if fmt.get("type") == "json_schema":
                envelope = fmt.get("json_schema")
                schema = envelope.get("schema") if isinstance(envelope, dict) else None
                if not isinstance(schema, dict) or not validate_schema(parsed, schema):
                    raise AdapterError("Guest JSON output does not match the requested schema", 502, "invalid_model_output")
        tool_calls = []
        if native_calls and choice != "none":
            if not stopped or stopped_by_sequence:
                raise AdapterError("Guest reached its output limit before the tool call ended", 502, "incomplete_completion")
            for call in native_calls:
                if not isinstance(call, dict):
                    raise AdapterError("Tokenizer returned malformed tool call data", 502, "invalid_model_output")
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = function.get("name")
                if choice not in ("auto", "required") and name != choice:
                    raise AdapterError("Guest called a different function than requested", 502, "invalid_model_output")
                if not isinstance(name, str) or name not in {t["function"]["name"] for t in tools}:
                    raise AdapterError("Guest called an undeclared function", 502, "invalid_model_output")
                raw_arguments = function.get("arguments")
                if isinstance(raw_arguments, str):
                    try:
                        arguments = json.loads(raw_arguments)
                    except json.JSONDecodeError as error:
                        raise AdapterError("Guest tool arguments are not valid JSON", 502, "invalid_model_output") from error
                else:
                    arguments = raw_arguments
                if not isinstance(arguments, dict):
                    raise AdapterError("Tokenizer returned malformed tool call data", 502, "invalid_model_output")
                spec = next(t["function"] for t in tools if t["function"]["name"] == name)
                if not validate_schema(arguments, spec.get("parameters", {})):
                    if spec.get("strict", False):
                        raise AdapterError("Guest tool arguments do not match the declared schema", 502, "invalid_model_output")
                    print(f"metal-tool-schema-mismatch name={name}", file=sys.stderr, flush=True)
                arguments_text = raw_arguments if isinstance(raw_arguments, str) else json.dumps(arguments, separators=(",", ":"))
                state = streamed_tools.get(len(tool_calls))
                if state is not None:
                    if not name.startswith(state["name"]) or not arguments_text.startswith(state["arguments"]):
                        raise AdapterError("Final tool call changed after partial output", 502, "invalid_model_output")
                    call_id = state["id"]
                    name_delta = name[len(state["emitted_name"]):]
                    if not arguments_text.startswith(state["emitted_arguments"]):
                        raise AdapterError("Final tool arguments changed after partial output", 502, "invalid_model_output")
                    arguments_delta = arguments_text[len(state["emitted_arguments"]):]
                else:
                    call_id = "call_" + uuid.uuid4().hex[:24]
                    name_delta = name
                    arguments_delta = arguments_text
                tool_calls.append({"id": call_id, "name": name, "arguments": arguments})
                if on_tool is not None and (name_delta or arguments_delta):
                    on_tool(len(tool_calls) - 1, call_id, name_delta, arguments_delta, state is None or not state["emitted_name"])
            if len(streamed_tools) > len(tool_calls):
                raise AdapterError("A streamed tool call was missing from the final response", 502, "invalid_model_output")
        elif streamed_tools:
            raise AdapterError("A partial tool call was truncated before completion", 502, "incomplete_completion")
        if tool_calls:
            parsed = {"__tool_calls": tool_calls}
            finish_reason = "tool_calls"
        elif choice == "required" or (choice not in ("auto", "none") and tools):
            raise AdapterError("Guest did not produce the required tool call", 502, "invalid_model_output")
        if finish_reason != "stop" and fmt is not None:
            raise AdapterError("Guest reached its output limit before a stop token", 502, "incomplete_completion")
        return text, len(tokens), len(output_tokens), parsed, finish_reason


def validate_schema(value, schema):
    """Validate the strict JSON Schema subset used by focused review."""
    if "anyOf" in schema:
        return any(validate_schema(value, choice) for choice in schema["anyOf"])
    if "oneOf" in schema:
        return sum(validate_schema(value, choice) for choice in schema["oneOf"]) == 1
    if "const" in schema and not json_equal(value, schema["const"]):
        return False
    if "enum" in schema and not any(json_equal(value, item) for item in schema["enum"]):
        return False
    kind = schema.get("type")
    if kind == "null":
        return value is None
    if kind is None and schema.get("nullable") and value is None:
        return True
    if isinstance(kind, list):
        return any(validate_schema(value, {**schema, "type": item}) for item in kind)
    if kind == "object":
        if not isinstance(value, dict):
            return False
        if not all(key in value for key in schema.get("required", [])):
            return False
        props = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props and not validate_schema(item, props[key]):
                return False
            if key not in props and additional is False:
                return False
            if key not in props and isinstance(additional, dict) and not validate_schema(item, additional):
                return False
        return True
    if kind == "string":
        return (isinstance(value, str) and len(value) <= schema.get("maxLength", float("inf"))
                and len(value) >= schema.get("minLength", 0)
                and ("pattern" not in schema or re.search(schema["pattern"], value) is not None))
    if kind in ("integer", "number"):
        if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
            return False
        if kind == "integer" and type(value) is float and not value.is_integer():
            return False
        return (value >= schema.get("minimum", -math.inf)
                and value <= schema.get("maximum", math.inf)
                and value > schema.get("exclusiveMinimum", -math.inf)
                and value < schema.get("exclusiveMaximum", math.inf))
    if kind == "array":
        return (isinstance(value, list) and len(value) >= schema.get("minItems", 0)
                and len(value) <= schema.get("maxItems", float("inf"))
                and all(validate_schema(item, schema.get("items", {})) for item in value))
    if kind == "boolean":
        return type(value) is bool
    if kind is None:
        return True
    return False


def json_equal(left, right):
    """JSON equality without Python's bool/int equivalence."""
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    return left == right


def schema_supported(schema):
    supported = {"oneOf", "anyOf", "type", "const", "enum", "required", "properties", "additionalProperties", "maxLength", "minLength", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems", "items", "description", "title", "default", "examples", "$schema", "format", "nullable", "strict"}
    if not isinstance(schema, dict) or set(schema) - supported:
        return False
    if "oneOf" in schema or "anyOf" in schema:
        key = "oneOf" if "oneOf" in schema else "anyOf"
        return not (set(schema) - {key} - {"description", "title", "default", "examples", "$schema", "format"}) and isinstance(schema[key], list) and bool(schema[key]) and all(schema_supported(item) for item in schema[key])
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not kinds or any(item not in ("object", "string", "integer", "number", "array", "boolean", "null") for item in kinds):
            return False
        if "null" in kinds and len(kinds) == 1:
            return True
    types = schema.get("type") if isinstance(schema.get("type"), list) else [schema.get("type")]
    if any(key in schema for key in ("required", "properties", "additionalProperties")) and "object" not in types:
        return False
    if any(key in schema for key in ("maxLength", "minLength", "pattern")) and "string" not in types:
        return False
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if key in schema:
            bound = schema[key]
            if not ("integer" in types or "number" in types) or type(bound) not in (int, float):
                return False
            if type(bound) is float and not math.isfinite(bound):
                return False
    if any(key in schema for key in ("minItems", "maxItems")) and "array" not in types:
        return False
    if "items" in schema and "array" not in types:
        return False
    if "required" in schema and (not isinstance(schema["required"], list) or not all(isinstance(key, str) for key in schema["required"])):
        return False
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        return False
    if any(key in schema and (type(schema[key]) is not int or schema[key] < 0) for key in ("maxLength", "minLength", "minItems", "maxItems")):
        return False
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except (TypeError, re.error):
            return False
    if "properties" in schema and (not isinstance(schema["properties"], dict) or not all(schema_supported(item) for item in schema["properties"].values())):
        return False
    if "items" in schema and not schema_supported(schema["items"]):
        return False
    if "additionalProperties" in schema:
        value = schema["additionalProperties"]
        return type(value) is bool or schema_supported(value)
    return True


def create_server(adapter, host, port):
    class Handler(BaseHTTPRequestHandler):
        server_version = "AiahMetal/1"

        def send_json(self, status, value):
            payload = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def run_completion(self, body, on_text=None, on_tool=None):
            cancelled = threading.Event()
            stop_monitor = threading.Event()

            def watch_peer():
                while not stop_monitor.wait(0.05):
                    try:
                        readable, _, exceptional = select.select([self.connection], [], [self.connection], 0)
                        if exceptional:
                            cancelled.set()
                            return
                        if readable:
                            data = self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                            if not data:
                                cancelled.set()
                            return
                    except (OSError, ValueError):
                        cancelled.set()
                        return

            watcher = threading.Thread(target=watch_peer, daemon=True)
            watcher.start()
            try:
                return adapter.completion(body, on_text, cancelled, on_tool)
            finally:
                stop_monitor.set()
                watcher.join(timeout=0.2)

        def do_GET(self):
            if self.path in ("/health", "/healthz", "/v1/health", "/ready", "/v1/ready"):
                return self.send_json(200, {"status": "ok"})
            if self.path in ("/models", "/v1/models"):
                return self.send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "aiah"}]})
            self.send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 2 * 1024 * 1024:
                    raise AdapterError("Request body is empty or too large")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise AdapterError("Request body must be a JSON object")
                if self.path in ("/chat/completions/input_tokens", "/v1/chat/completions/input_tokens"):
                    messages = body.get("messages")
                    if not isinstance(messages, list):
                        raise AdapterError("messages must be a list")
                    if not adapter.transaction_lock.acquire(timeout=getattr(adapter, "lock_timeout", 0)):
                        raise AdapterError("The metal guest is busy", 503, "server_busy")
                    try:
                        tools = adapter.normalize_tools(body.get("tools"))
                        choice = adapter.normalize_tool_choice(tools, body.get("tool_choice", "auto"))
                        parallel = body.get("parallel_tool_calls", True)
                        if type(parallel) is not bool:
                            raise AdapterError("parallel_tool_calls must be a boolean")
                        tokens = adapter.prompt_tokens(messages, body.get("response_format"), tools, choice, parallel)
                    finally:
                        adapter.transaction_lock.release()
                    return self.send_json(200, {"input_tokens": len(tokens)})
                if self.path not in ("/chat/completions", "/v1/chat/completions"):
                    return self.send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})
                started = time.time()
                ident = "chatcmpl-" + uuid.uuid4().hex
                created = int(started)
                model_id = body.get("model") or MODEL_ID
                if body.get("stream") is True:
                    stream = StreamStateMachine()

                    def send_stream_headers_and_role():
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        role = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                        if (body.get("stream_options") or {}).get("include_usage"):
                            role["usage"] = None
                        self.wfile.write(("data: " + json.dumps(role, separators=(",", ":")) + "\n\n").encode())
                        self.wfile.flush()

                    def advance_stream(target):
                        was_idle = not stream.started
                        stream.transition(target)
                        if was_idle:
                            send_stream_headers_and_role()

                    def emit(delta):
                        advance_stream(StreamState.TEXT_STREAMING)
                        chunk = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                 "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                        if (body.get("stream_options") or {}).get("include_usage"):
                            chunk["usage"] = None
                        self.wfile.write(("data: " + json.dumps(chunk, separators=(",", ":")) + "\n\n").encode())
                        self.wfile.flush()

                    def emit_tool_delta(index, call_id, name_delta, arguments_delta, initial):
                        if not name_delta and not arguments_delta and not initial:
                            return
                        advance_stream(StreamState.TOOL_EMITTED)
                        call = {"index": index}
                        if initial:
                            call.update({"id": call_id, "type": "function"})
                        function = {}
                        if name_delta or initial:
                            function["name"] = name_delta
                        if arguments_delta or initial:
                            function["arguments"] = arguments_delta
                        call["function"] = function
                        chunk = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                 "choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}]}
                        if (body.get("stream_options") or {}).get("include_usage"):
                            chunk["usage"] = None
                        self.wfile.write(("data: " + json.dumps(chunk, separators=(",", ":")) + "\n\n").encode())
                        self.wfile.flush()

                    try:
                        response_format = body.get("response_format")
                        structured = response_format is not None and not (isinstance(response_format, dict) and response_format.get("type") == "text")
                        has_active_tools = bool(body.get("tools")) and body.get("tool_choice", "auto") != "none"
                        text, prompt_count, output_count, parsed, finish_reason = self.run_completion(
                            body,
                            None if structured else emit,
                            emit_tool_delta if has_active_tools else None,
                        )
                    except AdapterError as error:
                        if not stream.started:
                            raise
                        stream.transition(StreamState.FINISHED)
                        event = {"error": {"message": str(error), "type": error.code}}
                        try:
                            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        return
                    if structured:
                        emit(text)
                    advance_stream(StreamState.FINISHED)
                    end = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": model_id,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
                    if (body.get("stream_options") or {}).get("include_usage"):
                        end["usage"] = None
                    self.wfile.write(("data: " + json.dumps(end, separators=(",", ":")) + "\n\n").encode())
                    if (body.get("stream_options") or {}).get("include_usage"):
                        usage = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                 "choices": [], "usage": {
                                     "prompt_tokens": prompt_count,
                                     "completion_tokens": output_count,
                                     "total_tokens": prompt_count + output_count,
                                     "prompt_tokens_details": {"cached_tokens": getattr(adapter, "last_cached_tokens", 0)},
                                 }}
                        self.wfile.write(("data: " + json.dumps(usage, separators=(",", ":")) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                text, prompt_count, output_count, parsed, finish_reason = self.run_completion(body)
                usage = {
                    "prompt_tokens": prompt_count,
                    "completion_tokens": output_count,
                    "total_tokens": prompt_count + output_count,
                    "prompt_tokens_details": {"cached_tokens": getattr(adapter, "last_cached_tokens", 0)},
                }
                message = {"role": "assistant", "content": text}
                if parsed and "__tool_calls" in parsed:
                    message = {"role": "assistant", "content": None, "tool_calls": [
                        {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], separators=(",", ":"))}}
                        for call in parsed["__tool_calls"]
                    ]}
                return self.send_json(200, {"id": ident, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}], "usage": usage})
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": {"message": "Malformed JSON request", "type": "invalid_request_error"}})
            except AdapterError as error:
                print(f"metal-http error={error.code} status={error.status}", flush=True)
                try:
                    self.send_json(error.status, {"error": {"message": str(error), "type": error.code}})
                except (BrokenPipeError, ConnectionResetError):
                    return
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, fmt, *args):
            print("metal-http: " + (fmt % args), flush=True)

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        daemon_threads = True

    return Server((host, port), Handler)


def _write_pidfile(path):
    pid_path = Path(path)
    if pid_path.parent:
        os.makedirs(pid_path.parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=pid_path.parent if pid_path.parent else ".",
            prefix=f".{pid_path.name}.",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(f"{os.getpid()}\n")
            handle.flush()
        os.replace(tmp_path, pid_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guest-dir", dest="guest", required=True, help="prepared guest.mts guest directory")
    parser.add_argument("--model", required=True, help="verified model GGUF used by the native tokenizer")
    parser.add_argument("--draft-model", default=None, help="optional companion draft model GGUF")
    parser.add_argument("--tokenizer-bin", required=True, help="native persistent tokenizer/template helper executable")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8402)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument(
        "--wait-for-stage-file",
        default=None,
        help="start TokenizerProcess first, then poll until this stage-ready file appears before booting the warm guest",
    )
    parser.add_argument(
        "--pidfile",
        default=None,
        help="write server PID to this file immediately on startup",
    )
    args = parser.parse_args()
    if args.pidfile:
        _write_pidfile(args.pidfile)
    if not 1 <= args.context <= CONTEXT:
        parser.error(f"--context must be between 1 and {CONTEXT}")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        loopback_host = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback_host = args.host == "localhost"
    if not loopback_host:
        parser.error("--host must be a loopback address")
    adapter = MetalAdapter(
        args.guest,
        args.tokenizer_bin,
        args.context,
        args.model,
        draft_model=args.draft_model,
        start_warm_guest=True,
        wait_for_stage_file=args.wait_for_stage_file,
    )
    adapter._async_persist = True
    def stop(signum, frame):
        adapter.close()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with create_server(adapter, args.host, args.port) as server:
        host = f"[{args.host}]" if ":" in args.host else args.host
        print(f"metal-ready http://{host}:{server.server_port}", flush=True)
        adapter.start_warm_guest_background()
        server.serve_forever(poll_interval=0.05)


if __name__ == "__main__":
    main()
