"""Sample C4 decode handoffs without adding graph breaks or device waits."""

import json
import os
import time
from contextvars import ContextVar
from enum import IntEnum
from pathlib import Path

import torch

current_c4_sample = ContextVar("current_c4_sample", default=None)


class C4Stage(IntEnum):
    """Extra globaltimer pairs after the eight existing step control words."""

    QUERY_WAIT = 0
    GATHER = 2
    PREFETCH_JOIN = 4
    SWAP = 6

    def offset(self, slot: int, end: bool = False) -> int:
        # -1 is the first CSA, preceding the mailbox slots.
        return 8 + (slot + 1) * 8 + int(self) + int(end)


def stage_intervals(timers, slot):
    result = {}
    for stage, field in (
        (C4Stage.QUERY_WAIT, "d2h_wait_ms"),
        (C4Stage.GATHER, "tp_gather_ms"),
        (C4Stage.PREFETCH_JOIN, "prefetch_join_ms"),
        (C4Stage.SWAP, "swap_ms"),
    ):
        start, end = timers[stage.offset(slot) : stage.offset(slot) + 2]
        # Absent stages (e.g. TP=1 or no prefetch) have two zero markers.
        result[field] = (end - start) * 1e-6 if 0 < start <= end else 0.0
    return result


class ModelMark(IntEnum):
    START = 0
    ATTENTION = 1
    AFTER_ATTENTION = 2
    MLP = 3
    AFTER_MLP = 4
    END = 5
    PREDICT = 6
    AFTER_PREDICT = 7
    COMPRESS = 8
    AFTER_COMPRESS = 9
    QUERY = 10
    AFTER_QUERY = 11


class C4ModelTiming:
    """Main stream intervals. Query projection and index compression nest in attention.

    Use a separate mapped buffer so layers before the first CSA are observable.
    Graph nodes are present on *every* replay in this diagnostic mode.
    """

    def __init__(self, num_layers, device):
        from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

        self.host, self.device = alloc_mapped_host_buffer(
            (8 + num_layers * len(ModelMark),), torch.int64, device
        )
        self.host.zero_()
        self.ratios = {}

    def begin(self, sample):
        if sample is not None:
            self.host.zero_()
            sample.model_reader = self.report
        self.host[1] = int(sample is not None)

    def mark(self, layer, event):
        from sglang.kernels.ops.attention.dsv4.c4_tail_merge import c4_record_step_timer

        c4_record_step_timer(self.device, 8 + layer * len(ModelMark) + int(event))

    def report(self):
        # Only called once probe_end.query() succeeds. Missing optional events
        # (last CSA, or no compressor) should not count as observed zeroes.
        stamps = self.host[8:].view(-1, len(ModelMark)).tolist()
        layers = []
        for layer, ratio in sorted(self.ratios.items()):
            ts = stamps[layer]
            row = {"layer": layer, "ratio": ratio}
            for name, start, end in (
                ("attn_prepare_ms", ModelMark.START, ModelMark.ATTENTION),
                ("attention_ms", ModelMark.ATTENTION, ModelMark.AFTER_ATTENTION),
                ("mlp_prepare_ms", ModelMark.AFTER_ATTENTION, ModelMark.MLP),
                ("mlp_ms", ModelMark.MLP, ModelMark.AFTER_MLP),
                ("mlp_finish_ms", ModelMark.AFTER_MLP, ModelMark.END),
                ("predict_ms", ModelMark.PREDICT, ModelMark.AFTER_PREDICT),
                ("index_query_ms", ModelMark.QUERY, ModelMark.AFTER_QUERY),
                ("index_compress_ms", ModelMark.COMPRESS, ModelMark.AFTER_COMPRESS),
            ):
                if 0 < ts[start] <= ts[end]:
                    row[name] = (ts[end] - ts[start]) * 1e-6
            layers.append(row)
        return layers


def _event():
    return torch.cuda.Event(enable_timing=True)


class LayerTiming:
    """Reusable CUDA event storage for one local CSA in a sampled replay."""

    def __init__(self):
        self.q_begin, self.q_end = _event(), _event()
        self.writer, self.submit, self.copied = _event(), _event(), _event()

    def start(self, layer_id, rows):
        self.query_copied = False
        self.data = {
            "layer": layer_id,
            "rows": len(rows),
            "slots": sum(length for _, length in rows),
            "q_wait_ms": 0.0,
            "k_wait_ms": 0.0,
            "score_ms": 0.0,
            "select_ms": 0.0,
            "deferred": 0,
        }
        return self

    def report(self, previous):
        # All three intervals use the same main stream. Side-stream D2H
        # and CPU wall clocks overlap them and must not be added to them.
        return dict(
            self.data,
            preceding_ms=previous.elapsed_time(self.writer),
            gap_ms=self.writer.elapsed_time(self.submit),
            h2d_ms=self.submit.elapsed_time(self.copied),
            d2h_ms=(
                self.q_begin.elapsed_time(self.q_end) if self.query_copied else 0.0
            ),
        )


class C4Timing:
    """Compare three consecutive equal-size decode replays on the same rank.

    Record a completion marker, a lightly timed replay, then a replay with
    layer probes. The first two give a decode period free of the layer probes.
    A gap in the model's forward IDs (e.g. interleaved prefill) drops the trio.
    Only resolve events after the last main-stream marker has completed.
    """

    def __init__(self, directory, every, rank):
        if every < 5:
            raise ValueError("SGLANG_DSV4_C4_TIMING_EVERY must be at least 5")
        self.path = Path(directory) / f"c4-rank{rank}-pid{os.getpid()}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every = every
        self.rank = rank
        self.anchor = None
        self.pending = None
        self.layers = {}
        self.used = []
        self.previous_end, self.start, self.end = _event(), _event(), _event()
        self.probe_start, self.probe_end = _event(), _event()
        self.prepare_start, self.ready = _event(), _event()

    def replay(self, backend, key, batch, forward_id):
        if self.pending is not None:
            if not self.probe_end.query():
                return backend.replay(key, batch)
            self._flush()

        phase = forward_id % self.every
        shape = (batch.batch_size, key.size)
        if phase == 0:
            self.anchor = None
            result = backend.replay(key, batch)
            self.previous_end.record()
            self.anchor = (forward_id, shape)
            return result
        if phase == 1 and self.anchor == (forward_id - 1, shape):
            self.anchor = None
            self.start.record()
            result = backend.replay(key, batch)
            self.end.record()
            self.anchor = (forward_id, shape)
            return result
        if phase != 2 or self.anchor != (forward_id - 1, shape):
            return backend.replay(key, batch)

        self.anchor = None
        self.used.clear()
        self.details = {}
        self.prepare_ms = None
        self.in_graph_reader = None
        self.model_reader = None
        token = current_c4_sample.set(self)
        probe_time_ns = time.monotonic_ns()
        try:
            self.probe_start.record()
            result = backend.replay(key, batch)
            self.probe_end.record()
        finally:
            current_c4_sample.reset(token)
        # Inspect the captured bucket after recording the probe end. These
        # are host callbacks in the entire graph, excluding in-kernel waits.
        graphs = getattr(backend, "_graphs", None)
        graph = graphs.get(key) if isinstance(graphs, dict) else None
        if hasattr(graph, "_break_fns") and hasattr(graph, "_segments"):
            self.details.update(
                graph_breaks=len(graph._break_fns), graph_segments=len(graph._segments)
            )
        self.pending = {
            "rank": self.rank,
            "time_ns": probe_time_ns,
            "forward": forward_id,
            "bs": batch.batch_size,
            "bucket": key.size,
            "length_sum": batch.seq_lens_sum
            if isinstance(batch.seq_lens_sum, int)
            else None,
            "backend": type(backend).__name__,
            **self.details,
        }
        return result

    def stage(self, layer_id, rows):
        if layer_id not in self.layers:
            self.layers[layer_id] = LayerTiming()
        return self.layers[layer_id].start(layer_id, rows)

    def _flush(self):
        record = self.pending
        record.update(
            period_ms=self.previous_end.elapsed_time(self.end),
            graph_ms=self.start.elapsed_time(self.end),
            probe_ms=self.probe_start.elapsed_time(self.probe_end),
        )
        if self.used or self.in_graph_reader is not None:
            previous = self.ready
            layers = []
            for layer in self.used:
                layers.append(layer.report(previous))
                previous = layer.copied
            if self.in_graph_reader is not None:
                in_graph_layers, tail_ms, details = self.in_graph_reader(
                    previous, self.probe_end
                )
                record.update(details)
                if layers:
                    layers[-1].update(record.pop("first_cpu_stages", {}))
                layers.extend(in_graph_layers)
                self.in_graph_reader = None
            else:
                tail_ms = previous.elapsed_time(self.probe_end)
            record.update(
                head_ms=self.probe_start.elapsed_time(self.prepare_start),
                prepare_ms=self.prepare_ms,
                prepare_gap_ms=self.prepare_start.elapsed_time(self.ready),
                tail_ms=tail_ms,
                layers=layers,
            )
        if self.model_reader is not None:
            record["model_layers"] = self.model_reader()
            self.model_reader = None
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        self.pending = None
