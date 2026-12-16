# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from ironcore.config import LoRAConfig
from ironcore.parallel.random import tensor_parallel_rng_fork

_DECODE_LAYOUTS: ContextVar[dict[LoRALinear, tuple[torch.Tensor, torch.Tensor]] | None] = (
    ContextVar("_DECODE_LAYOUTS", default=None)
)
_GROUPED_DECODE_LAYOUTS: ContextVar[
    dict[tuple[LoRALinear, ...], tuple[torch.Tensor, torch.Tensor]] | None
] = ContextVar("_GROUPED_DECODE_LAYOUTS", default=None)


@contextmanager
def use_lora_decode_layouts(
    layouts: dict[LoRALinear, tuple[torch.Tensor, torch.Tensor]],
    grouped: dict[tuple[LoRALinear, ...], tuple[torch.Tensor, torch.Tensor]] | None = None,
):
    """Bind pretransposed LoRA operands for rank-local graph capture."""
    token = _DECODE_LAYOUTS.set(layouts)
    grouped_token = _GROUPED_DECODE_LAYOUTS.set(grouped)
    try:
        yield
    finally:
        _GROUPED_DECODE_LAYOUTS.reset(grouped_token)
        _DECODE_LAYOUTS.reset(token)


def grouped_decode_layout(adapters: tuple[LoRALinear, ...]):
    """Allocate packed operands whose slices serve as the existing adapter layouts."""
    from ironcore.peft.grouped_decode import available

    if len(adapters) not in (2, 3):
        return None
    first = adapters[0]
    if not available() or not all(
        adapter.rank == 32
        and adapter.scaling == first.scaling
        and adapter.in_features == first.in_features
        and adapter.out_features > 0
        and adapter.out_features % 32 == 0
        and all(
            p.is_cuda
            and p.dtype == torch.float32
            and p.device == first.lora_A.device
            and not p.is_inference()
            for p in (adapter.lora_A, adapter.lora_B)
        )
        for adapter in adapters
    ):
        return None
    widths = [adapter.out_features for adapter in adapters]
    options = {"device": first.lora_A.device, "dtype": torch.bfloat16}
    a = torch.empty((len(adapters) * 32, first.in_features), **options)
    b = torch.empty((sum(widths), 32), **options)
    slices = dict(zip(adapters, zip(a.split(32), b.split(widths), strict=True), strict=True))
    return (a, b), slices


def _expand_decode_group(x, adapters, weights, base, remaining=None):
    from ironcore.peft.grouped_decode import expand_grouped_lora

    if (
        base.dtype != torch.bfloat16
        or base.numel() == 0
        or not base.is_contiguous()
        or (
            remaining is not None
            and (remaining.dtype != base.dtype or not remaining.is_contiguous())
        )
    ):
        return None
    a, b = weights
    return expand_grouped_lora(
        F.linear(x, a),
        b,
        [adapter.out_features for adapter in adapters],
        adapters[0].scaling,
        base,
        remaining,
    )


def try_grouped_qkv(query, key_value, x):
    """Keep the base Q and KV projections and group their three LoRA updates."""
    grouped = _GROUPED_DECODE_LAYOUTS.get()
    if (
        not grouped
        or not isinstance(query, LoRAColumnParallelLinear)
        or not isinstance(key_value, LoRAConcatenatedColumnParallel)
        or len(key_value.lora_adapters) != 2
    ):
        return None
    adapters = (query.lora, *key_value.lora_adapters)
    weights = grouped.get(adapters)
    if weights is None:
        return None
    return _expand_decode_group(x, adapters, weights, query.base_layer(x), key_value.base_layer(x))


class LoRALinear(nn.Module):
    """
    Base LoRA adapter.

    Implements low-rank adaptation: h = (B @ A)(x) * scaling
    where A is initialized with Kaiming uniform and B is initialized with zeros.

    Args:
        in_features: Input dimension
        out_features: Output dimension
        rank: LoRA rank (r)
        alpha: LoRA scaling parameter
        dropout: Dropout probability for LoRA activations
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # LoRA matrices: A (in -> rank), B (rank -> out)
        self.lora_A = nn.Parameter(torch.zeros(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        for parameter in (self.lora_A, self.lora_B):
            parameter.preserve_offload_precision = True
        # Adapter parameters are full replicas. Only transient computation views
        # are partitioned at the column/row-parallel boundaries.
        self.column_parallel = False
        self.row_parallel = False
        self.concatenated_weights = 1
        for parameter in (self.lora_A, self.lora_B):
            parameter.is_tp_sharded = False
            parameter.tp_shard_dim = None

        # Dropout (optional)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

        # Initialize weights
        self._init_weights()

    def _init_weights(self, generator: torch.Generator | None = None) -> None:
        """Initialize LoRA weights following standard practice."""
        # A: Kaiming uniform (ensures gradient flow)
        # Native A is [input, rank], the transpose of nn.Linear's [rank, input].
        # Calculate fan-in from the input width, not from the LoRA rank.
        nn.init.kaiming_uniform_(self.lora_A.T, a=math.sqrt(5), generator=generator)
        # B: zeros (ensures LoRA starts as identity - no effect initially)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through LoRA adapter.

        Args:
            x: Input tensor [batch, seq, in_features]

        Returns:
            LoRA output tensor [batch, seq, out_features]
        """
        # x @ A: [batch, seq, in_features] @ [in_features, rank] -> [batch, seq, rank]
        result = F.linear(x, self.lora_A.T.contiguous())

        # Apply dropout to intermediate activations if configured
        if self.dropout is not None:
            result = self.dropout(result)

        # result @ B: [batch, seq, rank] @ [rank, out_features] -> [batch, seq, out_features]
        result = F.linear(result, self.lora_B.T.contiguous())

        # Apply scaling
        return self.scaling * result

    def _dropout(self, hidden: torch.Tensor, seed: int) -> torch.Tensor:
        if self.dropout is not None and self.training:
            with tensor_parallel_rng_fork(seed, hidden.device):
                hidden = self.dropout(hidden)
        return hidden

    def _forward_decode_layout(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.training or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return None
        layouts = _DECODE_LAYOUTS.get()
        if layouts is None or (operands := layouts.get(self)) is None:
            return None
        weight_a, weight_b = operands
        return self.scaling * F.linear(F.linear(x, weight_a), weight_b)

    def forward_column(self, x: torch.Tensor, seed: int) -> torch.Tensor:
        """Split B's compute view; sum low-rank gradients before replicated A."""
        from ironcore.parallel.tensor_parallel import comm

        decoded = self._forward_decode_layout(x)
        if decoded is not None:
            return decoded

        # Match nn.Linear's [output, input] operand layout. Algebraically
        # equivalent transposed GEMMs can choose different BF16 kernels.
        hidden = self._dropout(F.linear(x, self.lora_A.T.contiguous()), seed)
        hidden = comm.copy_inputs_to_model_parallel_workers(hidden)
        local_b = comm.scatter_input_to_model_parallel_workers(self.lora_B)
        return self.scaling * F.linear(hidden, local_b.T.contiguous())

    def forward_row(self, x: torch.Tensor, seed: int) -> torch.Tensor:
        """Reduce partial low-rank activations before dropout and replicated B."""
        from ironcore.parallel.tensor_parallel import comm

        decoded = self._forward_decode_layout(x)
        if decoded is not None:
            return decoded

        local_a = comm.scatter_input_to_model_parallel_workers(self.lora_A.T).T
        hidden = comm.reduce_inputs_from_model_parallel_workers(F.linear(x, local_a.T.contiguous()))
        hidden = self._dropout(hidden, seed)
        return self.scaling * F.linear(hidden, self.lora_B.T.contiguous())

    def __repr__(self):
        return (
            f"LoRALinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, rank={self.rank}, "
            f"alpha={self.alpha}, scaling={self.scaling:.4f})"
        )


class LoRAColumnParallelLinear(nn.Module):
    """
    LoRA wrapper for ColumnParallelLinear with replicated adapters.

    In column-parallel layers, the output dimension is sharded across TP ranks.
    A and B remain full parameters. B's temporary compute view follows the
    base projection's output partition; backward gathers B and sums A gradients.

    Args:
        base_layer: The underlying ColumnParallelLinear layer
        lora_config: LoRA configuration
    """

    def __init__(self, base_layer, lora_config: LoRAConfig):
        super().__init__()
        self.base_layer = base_layer

        # Both adapter matrices are replicated across TP ranks.
        self.tp_rank = base_layer.tensor_model_parallel_rank
        self.tp_size = base_layer.tensor_model_parallel_size
        self.output_size_per_partition = base_layer.output_size

        self.lora = LoRALinear(
            in_features=base_layer.input_size,
            out_features=self.output_size_per_partition * self.tp_size,
            rank=lora_config.r,
            alpha=lora_config.alpha,
            dropout=lora_config.dropout,
        )
        # Expose attributes for checkpointing logic
        self.column_parallel = True
        self.row_parallel = False
        self.concatenated_weights = base_layer.concatenated_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with replicated adapters and a local output partition.

        Args:
            x: Input tensor [batch, seq, in_features]

        Returns:
            Combined output [batch, seq, out_features_per_partition]
        """
        # Base computation (already sharded)
        base_output = self.base_layer(x)  # [batch, seq, out_features/tp_size]

        lora_output = self.lora.forward_column(x, self.base_layer.config.init.seed)
        if self.base_layer.gather_output:
            from ironcore.parallel.tensor_parallel import comm

            lora_output = comm.gather_from_model_parallel_workers(
                lora_output, {"column_parallel": True}
            )

        # Combine base and LoRA (both are sharded same way)
        return base_output + lora_output

    def __repr__(self):
        return f"LoRAColumnParallelLinear(\n  {self.base_layer}\n  {self.lora}\n)"


class LoRAConcatenatedColumnParallel(nn.Module):
    """
    Replicated adapters for ColumnParallelLinear with concatenated_weights > 1.

    Each concatenated portion (e.g., K, V) gets its own full adapter; only
    its output computation is split to match the base layer's TP partition.
    """

    def __init__(
        self,
        base_layer,
        lora_config: LoRAConfig,
        target_modules: list[str],
    ):
        super().__init__()
        self.base_layer = base_layer

        if base_layer.concatenated_weights <= 1:
            raise ValueError("LoRAConcatenatedColumnParallel requires concatenated_weights > 1")

        self.num_concatenated = base_layer.concatenated_weights
        self.output_size_per_concat = base_layer.output_size // self.num_concatenated

        self.tp_rank = base_layer.tensor_model_parallel_rank
        self.tp_size = base_layer.tensor_model_parallel_size

        # Create separate LoRA for each target module
        self.lora_adapters = nn.ModuleList()
        self.adapter_map = {}  # index -> adapter_idx in lora_adapters

        for i in range(self.num_concatenated):
            # Check if this index should have LoRA
            name = target_modules[i] if i < len(target_modules) else None
            if name and name in lora_config.target_modules:
                # Keep the full adapter and partition its computation at runtime.
                adapter = LoRALinear(
                    in_features=base_layer.input_size,
                    out_features=self.output_size_per_concat * self.tp_size,
                    rank=lora_config.r,
                    alpha=lora_config.alpha,
                    dropout=lora_config.dropout,
                )
                self.lora_adapters.append(adapter)
                self.adapter_map[i] = len(self.lora_adapters) - 1

        # Expose attributes for checkpointing logic
        self.column_parallel = True
        self.row_parallel = False
        self.concatenated_weights = base_layer.concatenated_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with replicated adapters for concatenated projections.
        """
        if self.base_layer.config.model.is_granitemoe:
            from ironcore.parallel.tensor_parallel import comm

            parts = []
            for i, weight in enumerate(self.base_layer.weight.chunk(self.num_concatenated, -1)):
                # Keep each input-gradient boundary separate too: a shared
                # copy node would sum K/V BF16 dX before the TP reduction.
                part = F.linear(
                    comm.copy_inputs_to_model_parallel_workers(x), weight.T.contiguous()
                )
                if i in self.adapter_map:
                    part = part + self.lora_adapters[self.adapter_map[i]].forward_column(
                        x, self.base_layer.config.init.seed
                    )
                parts.append(part)
            output = torch.cat(parts, -1)
            if self.base_layer.gather_output:
                output = comm.gather_from_model_parallel_workers(
                    output,
                    {"column_parallel": True, "concatenated_weights": self.num_concatenated},
                )
            return output
        # Base computation
        base_output = self.base_layer(x)  # [batch, seq, total_out/tp_size]

        if not self.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            grouped = _GROUPED_DECODE_LAYOUTS.get()
            if grouped:
                adapters = tuple(self.lora_adapters)
                if (weights := grouped.get(adapters)) is not None:
                    decoded = _expand_decode_group(x, adapters, weights, base_output)
                    if decoded is not None:
                        return decoded[0]

        # Apply LoRA to targeted portions
        combined_splits = []
        for i in range(self.num_concatenated):
            if i in self.adapter_map:
                adapter = self.lora_adapters[self.adapter_map[i]]
                combined_splits.append(adapter.forward_column(x, self.base_layer.config.init.seed))
            else:
                combined_splits.append(x.new_zeros(*x.shape[:-1], self.output_size_per_concat))

        # Concatenate back
        delta = torch.cat(combined_splits, dim=-1)
        if self.base_layer.gather_output:
            from ironcore.parallel.tensor_parallel import comm

            delta = comm.gather_from_model_parallel_workers(
                delta, {"column_parallel": True, "concatenated_weights": self.num_concatenated}
            )
        return base_output + delta

    def __repr__(self):
        return (
            f"LoRAConcatenatedColumnParallel(concatenated_weights={self.num_concatenated},\n"
            f"  {self.base_layer}\n"
            f"  {len(self.lora_adapters)} LoRA adapters\n)"
        )


class LoRARowParallelLinear(nn.Module):
    """
    LoRA wrapper for RowParallelLinear with replicated adapters.

    In row-parallel layers, the input dimension is sharded.
    A's temporary compute view follows the input partition. Its low-rank
    activation is reduced before multiplying B, preserving full adapter gradients.
    """

    def __init__(self, base_layer, lora_config: LoRAConfig):
        super().__init__()
        self.base_layer = base_layer

        # Both matrices stay replicated; forward_row partitions A's compute view.
        self.lora = LoRALinear(
            in_features=base_layer.input_size * base_layer.tensor_model_parallel_size,
            out_features=base_layer.output_size,
            rank=lora_config.r,
            alpha=lora_config.alpha,
            dropout=lora_config.dropout,
        )

        # Expose attributes for checkpointing logic
        self.column_parallel = False
        self.row_parallel = True
        self.concatenated_weights = 1

    def forward(self, x: torch.Tensor, async_communication: bool = False):
        """
        Forward pass with replicated adapters and input partitions.
        """
        from ironcore.parallel.tensor_parallel import comm

        if self.base_layer.input_is_parallel:
            parallel_x = x
        else:
            parallel_x = comm.scatter_input_to_model_parallel_workers(x)

        base_partial = (
            F.linear(parallel_x, self.base_layer.weight.T.contiguous())
            if self.base_layer.config.model.is_granitemoe
            else torch.matmul(parallel_x, self.base_layer.weight)
        )
        output = comm.reduce_inputs_from_model_parallel_workers(base_partial)
        output = output + self.lora.forward_row(parallel_x, self.base_layer.config.init.seed)

        if async_communication:
            # Collectives stay autograd-aware. Bias is added by finalize(),
            # matching the existing synchronous fallback's async interface.
            return output, None

        if self.base_layer.bias is not None:
            output = output + self.base_layer.bias
        return output

    def finalize(self, output: torch.Tensor, handle):
        """
        Complete async operation by waiting for all-reduce and adding bias.
        """
        # Wait for the single combined all-reduce to complete
        if handle is not None:
            handle.wait()

        # Add bias to the final result
        if self.base_layer.bias is not None:
            output = output + self.base_layer.bias

        return output

    def __repr__(self):
        return f"LoRARowParallelLinear(\n  {self.base_layer}\n  {self.lora}\n)"
