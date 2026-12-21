"""Host-side decode launches, admission pressure and per-request PD intervals."""

import json
import os
import time
from collections import Counter
from pathlib import Path

from sglang.srt.layers.attention.dsv4.decode_config import c4_decode_stats_dir
from sglang.srt.runtime_context import get_parallel


class C4DecodeStats:
    @classmethod
    def maybe_create(cls):
        directory = c4_decode_stats_dir()
        if not directory:
            return None
        parallel = get_parallel()
        if parallel.attn_tp_rank or parallel.attn_cp_rank or parallel.pp_rank:
            return None
        return cls(directory)

    def __init__(self, directory):
        path = Path(directory) / f"decode-pid{os.getpid()}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.blocked = Counter()
        self.previous_launch = None

    def _write(self, record):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def admitted(self, requests):
        """One record per admitted group, no request IDs or payloads."""
        waits = []
        for req in requests:
            t = req.time_stats
            start = t.decode_prealloc_queue_entry_time
            bootstrap = t.bootstrap_done_time
            transfer = t.decode_transfer_queue_entry_time
            ready = t.wait_queue_entry_time
            forward = t.last_forward_entry_time
            row = {}
            for field, before, after in (
                ("pd_prealloc_ms", start, transfer),
                ("pd_bootstrap_ms", start, bootstrap),
                ("pd_after_bootstrap_ms", bootstrap, transfer),
                ("pd_transfer_queue_ms", transfer, ready),
                ("pd_waiting_ms", ready, forward),
            ):
                if 0 < before <= after:
                    row[field] = (after - before) * 1000
            waits.append(row)
        self._write(dict(event="admit", time_ns=time.monotonic_ns(), waits=waits))

    def launch(self, scheduler, batch):
        # Count requests on the actual launch before graph padding. The
        # scheduler's stored running_batch can lag a merge under overlap.
        now = time.monotonic_ns()
        record = dict(
            event="decode",
            time_ns=now,
            scheduler_forward=batch.forward_iter,
            decode_bs=len(batch.reqs),
            running_bs=len(scheduler.running_batch.reqs),
            limit=scheduler.max_running_requests,
            waiting=len(scheduler.waiting_queue),
            request_slots_free=scheduler.req_to_token_pool.available_size(),
            admission_stops=dict(self.blocked),
            after_idle=batch.after_idle_gap,
        )
        if self.previous_launch is not None and not batch.after_idle_gap:
            record["launch_interval_ms"] = (now - self.previous_launch) * 1e-6
        self.previous_launch = now
        self.blocked.clear()
        prealloc = scheduler.disagg_decode_prealloc_queue
        if prealloc is not None:
            record.update(
                prealloc=len(prealloc.queue),
                transferring=len(scheduler.disagg_decode_transfer_queue.queue),
                retracted=len(prealloc.retracted_queue),
                metadata_free=prealloc.req_to_metadata_buffer_idx_allocator.available_size(),
            )
        coordinator = scheduler.hisparse_coordinator
        if coordinator is not None and coordinator.is_dsv4_hisparse:
            allocator = coordinator.token_to_kv_pool_allocator
            logical = allocator.logical_attn_allocator
            record.update(
                full_free=logical.full_available_size(),
                swa_free=logical.swa_available_size(),
                c4_free=allocator.hisparse_attn_allocator.available_size(),
                host_c4_free=coordinator.mem_pool_host.available_size(),
            )
            blocks = allocator.shared_blocks
            if blocks is not None:
                record.update(
                    full_live_headroom=blocks.full_headroom(),
                    block_transfers=blocks.transfers,
                    block_sync_ms_total=blocks.sync_ns * 1e-6,
                )
        self._write(record)
