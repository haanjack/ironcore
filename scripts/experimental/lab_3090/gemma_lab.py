"""Use an actual Gemma checkpoint to sample reservation traces in a finite schema."""

from __future__ import annotations

import os
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from common import DATA, DEVICE, bf16, check_device, cuda, fit, measured, metric, mlp, write
from transformers import AutoModelForImageTextToText, AutoProcessor

TEACHER = Path(os.environ.get("LAB_GEMMA_DIR", "/gemma"))
NAMES = "ABCD"
COUNT = 4


def scenario(rng, *, heldout=False):
    while True:
        ids = tuple(map(int, rng.integers(COUNT, size=2)))
        if ((ids[0] * 2 + ids[1]) % 4 == 0) == heldout:
            break
    other = [(i + int(rng.integers(1, COUNT))) % COUNT for i in ids]
    # Each trace has the same schema and token length. Ordering hides the correct branch.
    options = list(product((ids[0], other[0]), (ids[1], other[1])))
    rng.shuffle(options)
    return {"observed_ids": ids, "options": options}


def features(case):
    identity = np.eye(COUNT, dtype=np.float32)
    return (
        identity[list(case["observed_ids"])].flatten().tolist()
        + identity[np.asarray(case["options"])].flatten().tolist()
    )


def execute(case, branch):
    picked = case["options"][branch]
    tape = [
        {"call": "lookup", "slot": "first", "observed_id": case["observed_ids"][0]},
        {"call": "lookup", "slot": "second", "observed_id": case["observed_ids"][1]},
        {"call": "reserve", "slot": "first", "item_id": picked[0]},
        {"call": "reserve", "slot": "second", "item_id": picked[1]},
    ]
    assert len(tape) == 4 and all(set(row).issuperset({"call", "slot"}) for row in tape)
    # Separate bins prevent a correct ID in one bin from fixing the other.
    actual = [np.zeros(COUNT, dtype=int), np.zeros(COUNT, dtype=int)]
    expected = [np.zeros(COUNT, dtype=int), np.zeros(COUNT, dtype=int)]
    for i, item in enumerate(picked):
        actual[i][item] += 1
        expected[i][case["observed_ids"][i]] += 1
    return tape, all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))


def question(case):
    a, b = case["observed_ids"]
    lines = "\n".join(
        f"{letter}) first={i}, second={j}"
        for letter, (i, j) in zip(NAMES, case["options"], strict=True)
    )
    return (
        "Pick two arguments for a sandbox reservation tool. "
        "The two lookup observations are trustworthy and belong to different slots. "
        "Select the option that passes both observed IDs to their respective slots. "
        f"Lookup observation: first={a}; second={b}.\n{lines}\nReply with A, B, C, or D."
    )


@torch.inference_mode()
def teacher_branches(cases):
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(TEACHER, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = (
        AutoModelForImageTextToText.from_pretrained(
            TEACHER,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        .to(DEVICE)
        .eval()
    )
    tokenizer = processor.tokenizer
    letter_tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in NAMES]
    assert all(len(ids) == 1 for ids in letter_tokens), letter_tokens
    ids = torch.tensor([tokens[0] for tokens in letter_tokens], device=DEVICE)
    result = []
    for i in range(0, len(cases), 8):
        messages = [
            [{"role": "user", "content": [{"type": "text", "text": question(row)}]}]
            for row in cases[i : i + 8]
        ]
        data = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(DEVICE)
        with bf16():
            logits = model(**data, use_cache=False).logits[:, -1].float()
        result.extend((logits[:, ids] / 3.5).softmax(-1).cpu().tolist())
    elapsed = time.perf_counter() - start
    del model
    torch.cuda.empty_cache()
    return result, elapsed


def main():
    check_device()
    rng = np.random.default_rng(190)
    cases = [scenario(rng) for _ in range(128)]
    holdout = [scenario(rng, heldout=True) for _ in range(96)]
    probabilities, elapsed = teacher_branches(cases)
    matched = []
    prompt_trace = []
    accepted = 0
    candidates = 0
    for case, p in zip(cases, probabilities, strict=True):
        picks = rng.choice(4, size=12, p=np.asarray(p) / sum(p))
        verified = []
        for pick in picks:
            branch = int(pick)
            trace, ok = execute(case, branch)
            candidates += 1
            accepted += int(ok)
            if ok:
                verified.append(branch)
        if verified:
            matched.append((case, int(picks[0]), verified[0]))
        prompt_trace.append(
            {
                "case": case,
                "probabilities": p,
                "sampled_branches": picks.tolist(),
                "verified_branches": verified,
            }
        )
    assert accepted > 0 and len(matched) >= 24
    write(
        DATA / "gemma_tool_trace_pool.json",
        {"model": "google/gemma-4-E2B-it", "pool": prompt_trace, "holdout": holdout},
    )
    x = cuda([features(row) for row, _, _ in matched])
    test = cuda([features(row) for row in holdout])
    scores = {}
    for label, slot in (("JSON Schema", 1), ("최종 상태 검산", 2)):
        model = mlp(x.shape[1], 4, 123)
        labels = cuda([row[slot] for row in matched], torch.long)
        training = fit(model, x, labels, 200, batch=64, seed=124)
        with torch.inference_mode(), bf16():
            indexes = model(test).argmax(-1).tolist()
        outcomes = [execute(q, guess) for q, guess in zip(holdout, indexes, strict=True)]
        scores[label] = {
            "valid": 1.0,
            "success": sum(ok for _, ok in outcomes) / len(outcomes),
            "training": training,
            "sft_action_tokens": len(matched) * 4,
        }
    measured(
        "TOOL-08",
        [
            metric("Gemma Trace 최종 상태 채택률", accepted / candidates, "ratio"),
            metric(
                "Student Holdout 성공률",
                [(label, row["success"]) for label, row in scores.items()],
                "ratio",
            ),
            metric(
                "Student 유효 호출 비율",
                [(label, row["valid"]) for label, row in scores.items()],
                "ratio",
            ),
            metric("Teacher 로딩·후보 생성 시간", elapsed, "s"),
        ],
        "공개 Gemma 4 E2B의 Logit으로 제한된 예약 후보를 샘플링했어요. Lookup은 같은 규칙으로 만들고 Student의 후보 길이와 SFT 예산을 맞췄어요.",
        {
            "teacher": "google/gemma-4-E2B-it",
            "revision": (TEACHER / "revision.txt").read_text().strip(),
            "teacher_sampling_temperature": 3.5,
            "generated_candidates": candidates,
            "accepted_after_execution": accepted,
            "shared_prompts": len(matched),
            "condition": scores,
            "heldout": len(holdout),
        },
    )


if __name__ == "__main__":
    main()
