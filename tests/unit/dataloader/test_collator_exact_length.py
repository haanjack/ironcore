# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""SFT rows pad to the longest occupied width in the batch."""

import pytest
import torch

from ironcore.dataloader.collator import UniversalCollator


def _sample(tokens):
    return {"token_ids": torch.tensor(tokens), "metadata": {}}


def test_packed_rows_pad_to_longest_bin():
    collator = UniversalCollator("sft", max_seq_len=8, return_full_attention_mask=True)

    batch = collator(
        [_sample([10, 11, 12, 13, 14]), _sample([20, 21, 22, 23]), _sample([30, 31, 32])]
    )

    torch.testing.assert_close(
        batch["input_ids"], torch.tensor([[10, 11, 12, 13, 30, 31], [20, 21, 22, 0, 0, 0]])
    )
    torch.testing.assert_close(
        batch["labels"], torch.tensor([[11, 12, 13, 14, 31, 32], [21, 22, 23, -100, -100, -100]])
    )
    torch.testing.assert_close(
        batch["position_ids"], torch.tensor([[0, 1, 2, 3, 0, 1], [0, 1, 2, 0, 0, 0]])
    )
    torch.testing.assert_close(
        batch["loss_sample_ids"], torch.tensor([[0, 0, 0, 0, 1, 1], [2, 2, 2, -1, -1, -1]])
    )
    assert [lengths.tolist() for lengths in batch["cu_seqlens"]] == [[0, 4, 6], [0, 3]]

    expected_mask = torch.zeros((2, 6, 6), dtype=torch.bool)
    expected_mask[0, :4, :4] = True
    expected_mask[0, 4:, 4:] = True
    expected_mask[1, :3, :3] = True
    torch.testing.assert_close(batch["attention_mask"], expected_mask)


def test_oversized_packed_sample_crops_to_written_pairs():
    collator = UniversalCollator("sft", max_seq_len=4)

    batch = collator([_sample([10, 11, 12, 13, 14])])

    torch.testing.assert_close(batch["input_ids"], torch.tensor([[10, 11, 12]]))
    torch.testing.assert_close(batch["labels"], torch.tensor([[11, 12, 13]]))
    assert batch["cu_seqlens"][0].tolist() == [0, 3]


@pytest.mark.parametrize(
    ("tokens", "expected_ids", "expected_labels"),
    [
        ([10, 11, 12], [10, 11, 0, 0], [11, 12, -100, -100]),
        ([10, 11, 12, 13, 14], [10, 11, 12, 13], [11, 12, 13, 14]),
    ],
)
def test_unpacked_row_keeps_configured_width(tokens, expected_ids, expected_labels):
    collator = UniversalCollator(
        "sft", max_seq_len=4, pack_sequences=False, use_flash_attention=False
    )

    batch = collator([_sample(tokens)])

    torch.testing.assert_close(batch["input_ids"], torch.tensor([expected_ids]))
    torch.testing.assert_close(batch["labels"], torch.tensor([expected_labels]))
    assert "loss_sample_ids" not in batch
