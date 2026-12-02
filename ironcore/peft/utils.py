# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import torch

from ironcore.config import LoRAConfig


def wrap_with_lora_if_target(
    layer,
    module_names: str | list[str],
    lora_config: LoRAConfig,
    concatenated: bool = False,
):
    """
    Wrap a layer with LoRA if it's in the target modules.
    """
    # Lazy imports to avoid circular dependency
    from ironcore.parallel.tensor_parallel.layers import (
        ColumnParallelLinear,
        RowParallelLinear,
    )

    from .lora import (
        LoRAColumnParallelLinear,
        LoRAConcatenatedColumnParallel,
        LoRARowParallelLinear,
    )

    if isinstance(module_names, str):
        module_names = [module_names]

    # Check if any of these modules should have LoRA applied
    is_target = any(name in lora_config.target_modules for name in module_names)

    if not is_target:
        return layer

    # Determine the appropriate LoRA wrapper based on layer type
    if isinstance(layer, ColumnParallelLinear):
        if concatenated and layer.concatenated_weights > 1:
            # Special handling for concatenated weights (K+V, Gate/Up)
            return LoRAConcatenatedColumnParallel(
                layer,
                lora_config,
                target_modules=module_names,
            )
        else:
            return LoRAColumnParallelLinear(layer, lora_config)
    elif isinstance(layer, RowParallelLinear):
        return LoRARowParallelLinear(layer, lora_config)
    else:
        # Not a parallelized layer, return as-is
        return layer


def freeze_base_model(model, peft_method: str):
    """
    Freeze base model parameters and only keep PEFT adapters trainable.

    Args:
        model: The model to freeze
        peft_method: The PEFT method being used (e.g., "lora")
    """
    if peft_method == "none":
        return

    for name, param in model.named_parameters():
        # Freeze all parameters except PEFT adapters
        if not any(keyword in name for keyword in ["lora_", "adapter_", "prefix_"]):
            param.requires_grad = False
    vision = getattr(getattr(model, "embedding", None), "vision", None)
    if vision is not None:
        vision.requires_grad_(True)


def count_lora_parameters(model) -> tuple[int, int, int]:
    """
    Count LoRA parameters in a model.

    Args:
        model: The model to analyze

    Returns:
        Tuple of (trainable_params, total_params, lora_params)
    """
    trainable_params = 0
    total_params = 0
    lora_params = 0

    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params

        if param.requires_grad:
            trainable_params += num_params

            # Check if this is a LoRA parameter
            if any(keyword in name for keyword in ["lora_A", "lora_B"]):
                lora_params += num_params

    return trainable_params, total_params, lora_params


def merge_lora_weights(model):
    """
    Merge LoRA weights into base weights for inference.

    This operation is destructive: it modifies base_layer.weight in-place and
    replaces each LoRA wrapper with its (now-merged) base layer, so a
    subsequent forward pass no longer pays the extra LoRA matmuls. Call this
    on a copy of the model if you still need to keep training the adapters
    afterward.

    Args:
        model: Model with LoRA layers (TP-replicated adapters, per
            docs/peft_guide.md — merging is local to each rank, no
            communication needed since every rank holds the same adapter).

    Returns:
        The same model, mutated in-place, for convenience.
    """
    from ironcore.layers.gemma4 import Gemma4Expert
    from ironcore.layers.moe.granitemoe import GraniteExpert, folded_expert_parameters

    from .lora import (
        LoRAColumnParallelLinear,
        LoRAConcatenatedColumnParallel,
        LoRARowParallelLinear,
    )

    def _delta(lora, column_parallel: bool, row_parallel: bool) -> torch.Tensor:
        # weight layout is [in_features, out_features] (this layer's forward
        # computes x @ weight); lora_A is [in, r], lora_B is [r, out], so
        # lora_A @ lora_B already matches base_layer.weight's shape.
        from ironcore.parallel.tensor_parallel import comm

        delta = lora.scaling * (lora.lora_A.float() @ lora.lora_B.float())
        return comm.split_to_model_parallel_workers(
            delta,
            {
                "column_parallel": column_parallel,
                "row_parallel": row_parallel,
                "concatenated_weights": 1,
            },
        )

    @torch.no_grad()
    def _merge_module(module: torch.nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, GraniteExpert):
                parameters, _, _ = folded_expert_parameters([child], [0])
                child.up_proj.weight.copy_(parameters[0])
                child.down_proj.weight.copy_(parameters[1])
                for projection in ("gate_up_proj", "down_proj"):
                    if hasattr(child, f"lora_{projection}"):
                        delattr(child, f"lora_{projection}")
            elif isinstance(child, Gemma4Expert):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    adapter_name = f"lora_{projection}"
                    adapter = getattr(child, adapter_name, None)
                    if adapter is None:
                        continue
                    if projection == "down_proj":
                        weight = child.down_proj.weight
                        delta = _delta(adapter, False, True)
                    else:
                        index = 0 if projection == "gate_proj" else 1
                        weight = child.up_proj.weight.chunk(2, dim=-1)[index]
                        delta = _delta(adapter, True, False)
                    weight.add_(delta.to(weight.dtype))
                    delattr(child, adapter_name)
            elif isinstance(child, (LoRAColumnParallelLinear, LoRARowParallelLinear)):
                base_weight = child.base_layer.weight.data
                base_weight.add_(
                    _delta(child.lora, child.column_parallel, child.row_parallel).to(
                        base_weight.dtype
                    )
                )
                setattr(module, name, child.base_layer)
            elif isinstance(child, LoRAConcatenatedColumnParallel):
                base_weight = child.base_layer.weight.data
                slices = list(torch.split(base_weight, child.output_size_per_concat, dim=1))
                for i, adapter_idx in child.adapter_map.items():
                    adapter = child.lora_adapters[adapter_idx]
                    slices[i] = slices[i] + _delta(adapter, True, False).to(base_weight.dtype)
                base_weight.copy_(torch.cat(slices, dim=1))
                setattr(module, name, child.base_layer)
            else:
                _merge_module(child)

    _merge_module(model)
    return model
