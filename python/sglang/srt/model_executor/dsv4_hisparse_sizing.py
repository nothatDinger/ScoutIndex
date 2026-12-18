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
        return cls(mode == "shared", context, prompt, staging, b, top_k)

    def _swa(self, cfg, requests, full):
        from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap

        p = cfg.page_size
        schedule = get_schedule()
        chunk = schedule.chunked_prefill_size
        tokens = compute_swa_request_cap(
            page_size=p,
            window=cfg.sliding_window_size,
            attn_dp_size=1,
            max_running_requests=requests,
            prefill_chunk_size=chunk
            if chunk and chunk > 0
            else max(self.prompt, schedule.max_prefill_tokens or 0),
        )
        tokens += cfg.swa_prefix_tails * (cfg.sliding_window_size + p)
        if cfg.operator_swa_ratio is not None:
            tokens = max(tokens, int(full * cfg.operator_swa_ratio))
        return ceil_align(tokens, p)

    def _plan(self, cfg, requests, limit):
        from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

        p = cfg.page_size
        c = p // 4
        slots = cfg._get_num_req_slots(requests)
        # Allow one extra page per request for the scheduler's paged reservation.
        full = min(limit, (ceil_align(self.context, p) + p) * requests)
        swa = self._swa(cfg, requests, full)
        d = self.buffer + c
        # A staged request reuses its prefill pages for its hot buffer.
        peak = max(0, ceil_div(self.prompt, p) * c - d)
        c4 = (slots - 1) * d + min(requests, self.staging) * peak
        layers = (cfg.num_layers(128), cfg.num_swa_layers, cfg.num_layers(4))
        rows = (p // 128, p, c)
        page_bytes = tuple(
            round(cfg._get_paged_kv_bytes_per_token(r) * width)
            for r, width in zip((128, 0, 4), rows)
        )
        pages = (full // p, swa // p, c4 // c)
        blocks = None
        live = full
        if self.shared:
            layout = SharedLayout.plan(layers, page_bytes, pages)
            blocks = layout.counts
            kv_bytes = layout.nbytes
            # Virtual ids can be sparse. The host KV backing only needs to
            # hold simultaneously live tokens, even with unused address space.
            live = min(
                limit,
                requests * (ceil_align(cfg.context_len, p) + p),
                sum(blocks) * layout.pages_per_block[0] * p,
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
        state_bytes = cfg._get_c128_state_fixed_bytes(requests)
        state_bytes += ceil_div(c4_state + ring + 1, 4) * 4 * state_per_swa * p / ring
        index_bytes = (full // 4 + p) * cfg.indexer_bytes_per_token * layers[2]
        # DMA and kernel preloads address the full span, including sparse
        # page IDs in shared mode. These buffers also exist on PD decode.
        index_bytes += cfg._get_index_staging_bytes(full)
        if cfg.host_indexer_bytes_per_token and self.staging:
            # PrefillIndexBatch keeps the device pages through the last
            # forward. A chunked prefix grows in powers of two plus page 0.
            page_count = ceil_div(self.prompt, p)
            temp_slots = ((1 << (page_count - 1).bit_length()) + 1) * c
            index_bytes += (
                min(requests, self.staging)
                * temp_slots
                * cfg.host_indexer_bytes_per_token
                * layers[2]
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
            max_running_requests=requests,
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
        logger.info(
            "HiSparse sizing pool_mode=%s requests=%d target=%d live_tokens=%d HBM=%d/%d "
            "address spans full=%d swa=%d c4=%d blocks(full,swa,c4)=%s "
            "index_staging_bytes=%d index_host_bytes=%d",
            "shared" if self.shared else "auto",
            low,
            self.context,
            config.max_total_num_tokens,
            cost,
            budget,
            config.full_max_total_num_tokens,
            config.swa_max_total_num_tokens,
            config.c4_max_total_num_tokens,
            config.hisparse_blocks,
            cfg._get_index_staging_bytes(config.full_max_total_num_tokens),
            (config.full_max_total_num_tokens // 4 + p)
            * cfg.host_indexer_bytes_per_token
            * cfg.num_layers(4),
        )
        return config

    def constrain(self, cfg, tokens):
        if self.budget is None:
            raise ValueError(
                "Profile the HBM budget before constraining request-sized HiSparse"
            )
        return self.solve(cfg, self.budget, tokens)
