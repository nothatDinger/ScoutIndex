"""Request-based sizing for DSV4 paged HiSparse (opt in via --hisparse-config)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sglang.srt.mem_cache.dsv4_shared_pool import SharedLayout
from sglang.srt.runtime_context import get_memory, get_schedule
from sglang.srt.utils.common import ceil_align, ceil_div

logger = logging.getLogger(__name__)


@dataclass
class HiSparsePolicy:
    shared: bool
    context: int
    prompt: int
    staging: int
    buffer: int
    top_k: int
    min_context: int | None = None
    budget: int | None = None

    @classmethod
    def parse(cls, cfg, sparse, kvc):
        extra = sparse.sparse_extra_config
        mode = extra["pool_mode"]
        if mode not in ("auto", "shared"):
            raise ValueError("HiSparse pool_mode must be ratio, auto or shared")
        if (
            cfg.page_size != 256
            or cfg._unified
            or cfg.is_speculative
            or not cfg.sliding_window_size
            or not cfg.num_layers(4)
            or set(cfg.stage_owner_layers) - {4, 128}
            or not get_memory().disable_radix_cache
        ):
            raise ValueError(
                "Request-sized HiSparse requires paged DSV4 C4, page_size=256, "
                "--disable-radix-cache and no speculative decoding"
            )
        if mode == "shared" and (
            kvc.pp_size != 1 or cfg.disaggregation_mode not in ("null", "decode")
        ):
            raise ValueError(
                "Shared HiSparse requires PP=1 on a combined server or PD decode. "
                "Keep the PD prefill server on its normal KV layout."
            )

        def positive(name, default):
            value = extra.get(name, default)
            if type(value) is not int or value <= 0:
                raise ValueError(f"HiSparse {name} must be a positive integer")
            return value

        context = positive("target_context_len", cfg.context_len)
        prompt = positive("target_prompt_len", context)
        if not prompt <= context <= cfg.context_len:
            raise ValueError(
                "Require target_prompt_len <= target_context_len <= model context"
            )
        min_context = positive("min_context_len", context)
        if min_context > context:
            raise ValueError("Require min_context_len <= target_context_len")
        if mode != "shared" and min_context != context:
            raise ValueError("HiSparse min_context_len requires pool_mode 'shared'")
        staging = (
            0
            if cfg.disaggregation_mode == "decode"
            else positive("prefill_requests", 1)
        )
        b = sparse.device_buffer_size
        if type(b) is not int or b <= 0 or b % (cfg.page_size // 4):
            raise ValueError(
                "HiSparse device_buffer_size must be a positive multiple of the C4 page size"
            )
        model = kvc.model_config
        top_k = getattr(
            getattr(model, "hf_text_config", model.hf_config),
            "index_topk",
            sparse.top_k,
        )
        if type(top_k) is not int or not 0 < top_k <= b:
            raise ValueError(
                "HiSparse device_buffer_size must cover the model index_topk"
            )
        return cls(mode == "shared", context, prompt, staging, b, top_k, min_context)

    def _swa(self, cfg, requests, full, *, prompt: int | None = None):
        from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap

        p = cfg.page_size
        schedule = get_schedule()
        chunk = schedule.chunked_prefill_size
        prompt_len = self.prompt if prompt is None else prompt
        tokens = compute_swa_request_cap(
            page_size=p,
            window=cfg.sliding_window_size,
            attn_dp_size=1,
            max_running_requests=requests,
            prefill_chunk_size=chunk
            if chunk and chunk > 0
            else max(prompt_len, schedule.max_prefill_tokens or 0),
        )
        tokens += cfg.swa_prefix_tails * (cfg.sliding_window_size + p)
        if cfg.operator_swa_ratio is not None:
            tokens = max(tokens, int(full * cfg.operator_swa_ratio))
        return ceil_align(tokens, p)

    def _burst_requests(
        self,
        cfg,
        base_requests: int,
        total_blocks: int,
        pages_per_block: tuple[int, int, int],
        limit: int,
    ) -> int:
        """Largest short-request concurrency these shared blocks can run when
        borrowing idle Full (C128) blocks into SWA and C4."""
        min_ctx = self.min_context if self.min_context is not None else self.context
        if not self.shared or min_ctx >= self.context:
            return base_requests
        p = cfg.page_size
        c = p // 4
        d = self.buffer + c
        min_prompt = min(self.prompt, min_ctx)
        peak = max(0, ceil_div(min_prompt, p) * c - d)
        high = min(
            cfg.requested_max_running_requests_per_worker or 4096,
            limit // ceil_align(min_ctx, p),
        )
        if high <= base_requests:
            return base_requests
        low = base_requests
        while low < high:
            mid = (low + high + 1) // 2
            full_m = min(limit, (ceil_align(min_ctx, p) + p) * mid)
            swa_m = self._swa(cfg, mid, full_m, prompt=min_prompt)
            c4_m = (cfg._get_num_req_slots(mid) - 1) * d + min(mid, self.staging) * peak
            pages_m = (full_m // p, swa_m // p, c4_m // c)
            need_blocks = sum(
                (need + per - 1) // per for need, per in zip(pages_m, pages_per_block)
            )
            if need_blocks <= total_blocks:
                low = mid
            else:
                high = mid - 1
        return low

    def _reachable_live_tokens(
        self,
        cfg,
        *,
        total_blocks: int,
        slots: int,
        initial_full: int,
        pages_per_block: tuple[int, int, int],
        limit: int,
    ) -> int:
        """Tight upper bound on simultaneously live Full tokens across ``1..slots-1``
        active requests, accounting for the SWA and C4 blocks those requests hold."""
        p = cfg.page_size
        c = p // 4
        d_pages = (self.buffer + c) // c
        max_per_req = ceil_align(cfg.context_len, p) + p
        short_cap = min(max_per_req, ceil_align(cfg.sliding_window_size, p) + p)
        w_pages = max(1, ceil_div(cfg.sliding_window_size, p))
        full_per_block = pages_per_block[0] * p
        swa_per_block = pages_per_block[1]
        c4_per_block = pages_per_block[2]
        best = initial_full
        for r in range(1, slots):
            min_c4_pages = max(0, r - self.staging) * d_pages + min(r, self.staging)
            min_c4_blk = ceil_div(min_c4_pages, c4_per_block)

            def eval_k(k: int) -> tuple[int, int]:
                tok = k * max_per_req + (r - k) * short_cap
                swa_blk = ceil_div(r + k * (w_pages - 1), swa_per_block)
                blk = max(0, total_blocks - swa_blk - min_c4_blk) * full_per_block
                return tok, blk

            if w_pages <= 1 or max_per_req <= short_cap:
                tok, blk = eval_k(r)
                best = max(best, min(tok, blk))
                continue
            lo, hi = 0, r
            while lo < hi:
                mid = (lo + hi) // 2
                tok, blk = eval_k(mid)
                if tok < blk:
                    lo = mid + 1
                else:
                    hi = mid
            for k in (max(0, lo - 1), lo):
                tok, blk = eval_k(k)
                best = max(best, min(tok, blk))
        return min(limit, best)

    def _plan(self, cfg, requests, limit):
        from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

        p = cfg.page_size
        c = p // 4
        base_slots = cfg._get_num_req_slots(requests)
        # Allow one extra page per request for the scheduler's paged reservation.
        full = min(limit, (ceil_align(self.context, p) + p) * requests)
        swa = self._swa(cfg, requests, full)
        d = self.buffer + c
        # A staged request reuses its prefill pages for its hot buffer.
        peak = max(0, ceil_div(self.prompt, p) * c - d)
        c4 = (base_slots - 1) * d + min(requests, self.staging) * peak
        layers = (cfg.num_layers(128), cfg.num_swa_layers, cfg.num_layers(4))
        rows = (p // 128, p, c)
        page_bytes = tuple(
            round(cfg._get_paged_kv_bytes_per_token(r) * width)
            for r, width in zip((128, 0, 4), rows)
        )
        pages = (full // p, swa // p, c4 // c)
        blocks = None
        live = full
        max_requests = requests
        slots = base_slots
        if self.shared:
            layout = SharedLayout.plan(layers, page_bytes, pages)
            blocks = layout.counts
            kv_bytes = layout.nbytes
            total_blocks = sum(blocks)
            max_requests = self._burst_requests(
                cfg, requests, total_blocks, layout.pages_per_block, limit
            )
            slots = cfg._get_num_req_slots(max_requests)
            # Virtual ids can be sparse. The host KV backing only needs to
            # hold simultaneously live tokens reachable alongside SWA + C4.
            live = self._reachable_live_tokens(
                cfg,
                total_blocks=total_blocks,
                slots=slots,
                initial_full=full,
                pages_per_block=layout.pages_per_block,
                limit=limit,
            )
            full, swa, c4 = (
                layout.virtual_pages(i) * width for i, width in enumerate((p, p, c))
            )
        else:
            # Each pool pads by a global page, including compressed pools.
            kv_bytes = sum(
                (count + p // width) * size * n
                for count, width, size, n in zip(pages, rows, page_bytes, layers)
            )
        # SWA ids also address the C4 compressor rings. Charge those rings
        # even when the index keys themselves are offloaded.
        ring = cfg.ring_sizes[4]
        c4_state = swa // p * ring
        state_per_swa = cfg.bytes_per_swa_token - layers[1] * page_bytes[1] / p
        state_bytes = cfg._get_c128_state_fixed_bytes(max_requests)
        state_bytes += ceil_div(c4_state + ring + 1, 4) * 4 * state_per_swa * p / ring
        index_bytes = (full // 4 + p) * cfg.indexer_bytes_per_token * layers[2]
        if cfg.offload_index and self.staging:
            from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
                get_dsv4_indexer_bytes_per_token,
            )
            from sglang.srt.runtime_context import get_exec

            # PrefillIndexBatch keeps the device pages through the last
            # forward. A chunked prefix grows in powers of two plus page 0.
            page_count = ceil_div(self.prompt, p)
            temp_slots = ((1 << (page_count - 1).bit_length()) + 1) * c
            row_size = get_dsv4_indexer_bytes_per_token(
                cfg.indexer_head_dim, get_exec().kernel.enable_deepseek_v4_fp4_indexer
            )
            cpu_layers = layers[2] - int(cfg.indexer_bytes_per_token > 0)
            index_bytes += (
                min(max_requests, self.staging) * temp_slots * row_size * cpu_layers
            )
        # Full -> SWA, compressed -> C4, req -> token/host, padded slots,
        # top-k outputs and per-layer locations/token ids/LRU.
        metadata = (full + p + 1) * 8 + (full // 4 + c + 1) * 8
        metadata += slots * (
            (cfg.context_len + 1) * 4
            + (ceil_div(cfg.context_len + 1, 4) + c) * 8
            + d * 8
            + self.top_k * 8
            + layers[2] * (8 * d + 2 * self.buffer)
        )
        cost = int(kv_bytes + state_bytes + index_bytes + metadata)
        config = MemoryPoolConfig(
            max_total_num_tokens=live,
            max_running_requests=max_requests,
            full_max_total_num_tokens=full,
            swa_max_total_num_tokens=swa,
            c4_max_total_num_tokens=c4,
            c128_max_total_num_tokens=full // 128,
            c4_state_pool_size=c4_state,
            hisparse_blocks=blocks,
        )
        return cost, config

    def solve(self, cfg, budget, limit=None):
        self.budget = budget
        p = cfg.page_size
        if limit is None:
            limit = get_schedule().max_total_tokens
        limit = (limit if limit is not None else 2**63 - 1) // p * p
        high = min(
            cfg.requested_max_running_requests_per_worker or 4096,
            limit // ceil_align(self.context, p),
        )
        low = 0
        while low < high:
            mid = (low + high + 1) // 2
            if self._plan(cfg, mid, limit)[0] <= budget:
                low = mid
            else:
                high = mid - 1
        if not low:
            raise RuntimeError(
                f"HiSparse cannot fit one {self.context}-token request under the "
                "HBM/token limits. Check target_context_len and --max-total-tokens."
            )
        cost, config = self._plan(cfg, low, limit)
        if cfg.disaggregation_mode != "prefill":
            logger.info(
                "HiSparse SWA operator_ratio=%s request_count=%d reserved_tokens=%d",
                cfg.operator_swa_ratio,
                low,
                self._swa(
                    cfg, low, min(limit, (ceil_align(self.context, p) + p) * low)
                ),
            )
        logger.info(
            "HiSparse sizing target_requests=%d max_running_requests=%d "
            "target=%d min_context=%d live_tokens=%d HBM=%d/%d "
            "address spans full=%d swa=%d c4=%d blocks(full,swa,c4)=%s",
            low,
            config.max_running_requests,
            self.context,
            self.min_context or self.context,
            config.max_total_num_tokens,
            cost,
            budget,
            config.full_max_total_num_tokens,
            config.swa_max_total_num_tokens,
            config.c4_max_total_num_tokens,
            config.hisparse_blocks,
        )
        return config

    def constrain(self, cfg, tokens):
        if self.budget is None:
            raise ValueError(
                "Profile the HBM budget before constraining request-sized HiSparse"
            )
        return self.solve(cfg, self.budget, tokens)
