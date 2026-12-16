# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""CUDA Graph replay for the native GRPO policy's paged decode."""

from __future__ import annotations

from itertools import chain

import torch

from ironcore.language_model import LanguageModel
from ironcore.layers.block_kv_cache import BlockKVCacheManager
from ironcore.layers.paged_attention import (
    PagedDecodeUnavailableError,
    tilelang_paged_decode_backend,
)
from ironcore.layers.positional_embedding.rotary import RotaryPositionalEmbedding
from ironcore.peft.lora import (
    LoRAColumnParallelLinear,
    LoRAConcatenatedColumnParallel,
    LoRALinear,
    grouped_decode_layout,
    use_lora_decode_layouts,
)
from ironcore.utils import profile_context


class PagedRolloutGraph:
    """Own the persistent page pool and one fixed-batch graph for a shared policy."""

    def __init__(self, policy: LanguageModel):
        self.policy = policy
        self.cache = BlockKVCacheManager(policy.config)
        self.graph = None
        self._capture_key = None
        self._unavailable = False
        self._lora_layouts: dict[LoRALinear, tuple[torch.Tensor, torch.Tensor]] = {}
        self._grouped_lora_layouts: dict[
            tuple[LoRALinear, ...], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._lora_versions: tuple[int, ...] = ()

    @staticmethod
    def supports(policy: torch.nn.Module, device: torch.device) -> bool:
        if not isinstance(policy, LanguageModel):
            return False
        cfg = policy.config
        cache = policy.block_kv_cache_manager
        return (
            device.type == "cuda"
            and torch.version.hip is None
            and cfg.trainer.tensor_model_parallel_size == 1
            and cfg.trainer.context_parallel_size == 1
            and not cfg.parallel.use_fsdp
            and not cfg.trainer.compile_model
            and not cfg.model.is_gemma4
            and not cfg.model.moe.use_moe
            and not (cfg.offload.enabled and cfg.offload.weight_offload)
            and not cfg.profiler.layer_timing
            and isinstance(policy.rotary_pos_emb, RotaryPositionalEmbedding)
            and cache is not None
            and cache.cache_config.paged_decode_backend == "auto"
        )

    def initialize(self, slots: int, device: torch.device) -> None:
        if self.cache.is_initialized:
            if self.cache.block_tables.size(0) == slots and self.cache.device == device:
                return
            self.close()
        self.cache.initialize(slots, len(self.policy.model.layers), device)

    def close(self) -> None:
        self._drop_graph()
        self.cache.release()

    def _drop_graph(self) -> None:
        self.graph = None
        self._capture_key = None
        self._input_ids = None
        self._sequence_ids = None
        self._logits = None
        self._lora_layouts.clear()
        self._grouped_lora_layouts.clear()
        self._lora_versions = ()

    def _adapter_versions(self) -> tuple[int, ...]:
        return tuple(
            parameter._version
            for adapter in self._lora_layouts
            for parameter in (adapter.lora_A, adapter.lora_B)
        )

    def _prepare_lora_layouts(self, enabled: bool, dtype: torch.dtype) -> None:
        self._lora_layouts.clear()
        self._grouped_lora_layouts.clear()
        if enabled and dtype == torch.bfloat16:
            if self.policy.config.model.hf_model_type == "qwen2":
                self._prepare_grouped_lora_layouts()
            for adapter in self.policy.modules():
                if not isinstance(adapter, LoRALinear) or adapter in self._lora_layouts:
                    continue
                parameters = (adapter.lora_A, adapter.lora_B)
                if all(p.dtype == torch.float32 and not p.is_inference() for p in parameters):
                    a, b = parameters
                    self._lora_layouts[adapter] = (
                        torch.empty(a.T.shape, device=a.device, dtype=dtype),
                        torch.empty(b.T.shape, device=b.device, dtype=dtype),
                    )
        self.refresh_lora_layouts()

    def _prepare_grouped_lora_layouts(self) -> None:
        for layer in self.policy.model.layers:
            query, kv, up = layer.linear_q, layer.linear_kv, layer.mlp.up_proj
            if (
                isinstance(query, LoRAColumnParallelLinear)
                and isinstance(kv, LoRAConcatenatedColumnParallel)
                and len(kv.lora_adapters) == kv.num_concatenated == 2
            ):
                self._add_grouped_lora_layout((query.lora, *kv.lora_adapters))
            if isinstance(up, LoRAConcatenatedColumnParallel) and (
                len(up.lora_adapters) == up.num_concatenated == 2
            ):
                self._add_grouped_lora_layout(tuple(up.lora_adapters))

    def _add_grouped_lora_layout(self, adapters: tuple[LoRALinear, ...]) -> None:
        if len(set(adapters)) != len(adapters) or any(
            adapter in self._lora_layouts for adapter in adapters
        ):
            return
        prepared = grouped_decode_layout(adapters)
        if prepared is not None:
            packed, views = prepared
            self._grouped_lora_layouts[adapters] = packed
            self._lora_layouts.update(views)

    @torch.no_grad()
    def refresh_lora_layouts(self) -> None:
        """Update only the graph's BF16 operands after the policy optimizer runs."""
        for adapter, (weight_a, weight_b) in self._lora_layouts.items():
            weight_a.copy_(adapter.lora_A.T)
            weight_b.copy_(adapter.lora_B.T)
        self._lora_versions = self._adapter_versions()

    def prepare(self, sequence_ids: torch.Tensor, end_positions: list[int]) -> bool:
        cache = self.cache
        if (
            self._unavailable
            or max(end_positions) > self.policy.rotary_pos_emb.max_seq_len_cached
            or tilelang_paged_decode_backend(
                cache.device, cache.dtype, cache.block_size, cache.head_dim
            )
            is None
            or not cache.reserve_decode_blocks(sequence_ids, end_positions)
        ):
            return False

        # Updates normally preserve all addresses. Re-capture if a parameter or
        # buffer was replaced, for example when the policy grows its RoPE tables.
        autocast = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
        addresses = tuple(
            t.data_ptr() for t in chain(self.policy.parameters(), self.policy.buffers())
        )
        key = (sequence_ids.numel(), autocast, addresses)
        if key != self._capture_key:
            self._drop_graph()
            self._capture_key = key
            self._input_ids = sequence_ids.new_empty((sequence_ids.numel(), 1))
            self._sequence_ids = sequence_ids.clone()
            self._autocast = autocast
            self._prepare_lora_layouts(*autocast)
        else:
            self._sequence_ids.copy_(sequence_ids)
            if self._adapter_versions() != self._lora_versions:
                self.refresh_lora_layouts()
        return True

    def decode(self, tokens: torch.Tensor) -> torch.Tensor | None:
        self._input_ids.copy_(tokens)
        if self.graph is None and not self._capture():
            return None
        with profile_context("grpo_paged_graph_replay"):
            self.graph.replay()
        return self._logits

    def _forward(self) -> torch.Tensor:
        enabled, dtype = self._autocast
        # Cache only explicitly refreshed LoRA operands. Other FP32 parameters
        # must still be cast inside capture so replay sees in-place updates.
        with (
            use_lora_decode_layouts(self._lora_layouts, self._grouped_lora_layouts),
            torch.autocast("cuda", dtype=dtype, enabled=enabled, cache_enabled=False),
        ):
            return self.policy(
                self._input_ids,
                seq_id=self._sequence_ids,
                block_kv_cache_manager=self.cache,
            )[0]

    def _capture(self) -> bool:
        device = self._input_ids.device
        with torch.cuda.device(device), profile_context("grpo_paged_graph_capture"):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            try:
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._forward()
            except PagedDecodeUnavailableError:
                # Resolve TileLang readiness before entering graph capture.
                self._unavailable = True
                self._drop_graph()
                return False
            finally:
                stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._logits = self._forward()
            self.graph = graph
        return True
