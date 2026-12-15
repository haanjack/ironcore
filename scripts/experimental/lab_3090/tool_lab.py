"""Native GPT-2 LoRA and two JSON decoding paths for the mock Tool suite."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import jsonschema
import numpy as np
import torch
import yaml
from common import DATA, DEVICE, ROOT, bf16, check_device, measured, metric, write
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from ironcore.peft import save_lora_adapter
from ironcore.train import load_full_config
from ironcore.trainers import LanguageModelTrainer
from ironcore.training_utils import forward_step, loss_func_sft

SNAPSHOT = Path(os.environ.get("LAB_GPT2_DIR", "/gpt2"))
NAMES = (
    "length conversion",
    "catalog search",
    "order status",
    "mass conversion",
    "catalog stock",
    "order delivery",
    "calendar day",
    "coupon lookup",
    "taxrate lookup",
    "country capital",
    "time offset",
    "color lookup",
    "weather forecast",
    "trip distance",
    "stock symbol",
    "package size",
)
VALUE_RANGE = range(12, 28)
DIRECT = {"mode": "direct"}
CLARIFY = {"mode": "clarify"}


@dataclass(frozen=True)
class Query:
    request: str
    expected: dict
    index: int
    aliases: tuple[str, ...]


def aliases(rng, renamed=False):
    codes = rng.permutation(16)
    return tuple(f"{'alt' if renamed else 't'}{i:02d}" for i in codes)


def json_text(obj):
    return json.dumps(obj, separators=(",", ":"))


def mock_value(tool, arg):
    if tool == 0:
        return int(arg[:-1]) * (100 if arg[-1] == "m" else 1)
    return (int(arg) * 13 + tool * 7) % 97


def make_query(rng, *, test=False, focus=None, mode="call", renamed=False):
    symbols = aliases(rng, renamed)
    if mode != "call":
        request = {
            "direct": ("Say hello with no tool.", "Greet me, please."),
            "clarify": ("Check an order; ID not provided.", "Status of an order (number missing)."),
        }[mode][int(test)]
        return Query(request, DIRECT if mode == "direct" else CLARIFY, -1, symbols)
    domain = range(4, 16) if renamed else range(3)
    tool = int(rng.choice(list(domain))) if focus is None else focus
    while True:
        value = int(rng.choice(VALUE_RANGE))
        unit = "m" if rng.integers(2) else "c"
        if ((value + tool * 2 + (unit == "m" if tool == 0 else 0)) % 4 == 0) == test:
            break
    argument = f"{value}{unit}" if tool == 0 else str(value)
    if test:
        request = f"For input {argument}, please perform {NAMES[tool]}."
    elif rng.integers(2):
        request = f"Use {NAMES[tool]} on input {argument}."
    else:
        request = f"{NAMES[tool]} requested; input {argument}."
    return Query(request, {"tool": symbols[tool], "arg": argument}, tool, symbols)


def prompt(query, indexes):
    schemas = "; ".join(f"{NAMES[i]}={query.aliases[i]}" for i in indexes)
    return f"Tools: {schemas}.\nRequest: {query.request}\nJSON:"


def observation_prompt(table_value):
    observation = "empty" if table_value is None else f"value={table_value}"
    return f"Request: Read the current catalog value.\nObservation: {observation}.\nJSON:"


def legal_objects(query, indexes, *, modes=False):
    calls = []
    for i in indexes:
        values = (
            (f"{n}{unit}" for n in VALUE_RANGE for unit in "mc")
            if i == 0
            else map(str, VALUE_RANGE)
        )
        calls.extend({"tool": query.aliases[i], "arg": arg} for arg in values)
    return calls + [DIRECT, CLARIFY] if modes else calls


def parse(text, query, indexes):
    try:
        result = json.loads(text)
        schema = {
            "type": "object",
            "required": ["tool", "arg"],
            "additionalProperties": False,
            "properties": {
                "tool": {"enum": [query.aliases[i] for i in indexes]},
                "arg": {"type": "string", "pattern": "^[0-9]{2}[mc]?$"},
            },
        }
        if result in (DIRECT, CLARIFY):
            return result, True
        jsonschema.validate(result, schema)
        i = query.aliases.index(result["tool"])
        expected = (
            {f"{n}{unit}" for n in VALUE_RANGE for unit in "mc"}
            if i == 0
            else set(map(str, VALUE_RANGE))
        )
        return result, result["arg"] in expected
    except (json.JSONDecodeError, jsonschema.ValidationError, TypeError, ValueError):
        return {}, False


class Grammar:
    """Trie over the complete finite schema, independent of the target answer."""

    def __init__(self, objects, tokenizer):
        self.root = {}
        for obj in objects:
            key = tokenizer.encode(json_text(obj), add_special_tokens=False) + [
                tokenizer.eos_token_id
            ]
            node = self.root
            for token in key:
                node = node.setdefault(token, {})


@torch.inference_mode()
def generate(model, tokenizer, text, grammar=None, cap=25, seed=None):
    current = torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device=DEVICE)
    state = None
    node = grammar.root if grammar is not None else None
    result = []
    certainty = []
    rng = torch.Generator(device=DEVICE).manual_seed(seed) if seed is not None else None
    torch.cuda.synchronize()
    start = time.perf_counter()
    with bf16():
        for _ in range(cap):
            logits, state = model(current, use_cache=True, past_key_values=state)
            score = logits[0, -1].float()
            if node is not None:
                allowed = torch.tensor(list(node), device=DEVICE)
                shortlist = score[allowed]
                score = torch.full_like(score, -torch.inf).scatter(0, allowed, shortlist)
            logp = score.log_softmax(-1)
            chosen = (
                logp.argmax() if rng is None else torch.multinomial(logp.exp(), 1, generator=rng)[0]
            )
            token = int(chosen.item())
            certainty.append(float(logp[token].item()))
            if token == tokenizer.eos_token_id:
                break
            if node is not None:
                node = node[token]
            result.append(token)
            current = chosen.reshape(1, 1)
    duration = (time.perf_counter() - start) * 1000
    return tokenizer.decode(result, skip_special_tokens=True), duration, float(np.mean(certainty))


def run_tool(
    model, tok, queries, *, mask=False, force_call=False, select=None, seed=None, examples=False
):
    cases = []
    for j, query in enumerate(queries):
        indexes = tuple(select(query) if select is not None else range(3))
        instruction = prompt(query, indexes)
        if examples:
            a, b, c = query.aliases[:3]
            instruction = (
                f'Examples: length input 13m -> {{"tool":"{a}","arg":"13m"}}; '
                f'catalog input 13 -> {{"tool":"{b}","arg":"13"}}; '
                f'order input 13 -> {{"tool":"{c}","arg":"13"}}.\n' + instruction
            )
        grammar = (
            Grammar(legal_objects(query, indexes, modes=not force_call), tok) if mask else None
        )
        text, latency, confidence = generate(
            model, tok, instruction, grammar, seed=None if seed is None else seed + j
        )
        output, valid = parse(text, query, indexes)
        recognized = valid and output.get("tool") == query.expected.get("tool") and query.index >= 0
        matches = valid and output == query.expected
        tool_value = None
        if valid and "tool" in output:
            tool_value = mock_value(query.aliases.index(output["tool"]), output["arg"])
        cases.append(
            {
                "valid": bool(valid),
                "correct_tool": bool(recognized),
                "success": bool(matches),
                "output": output,
                "tool_value": tool_value,
                "latency": latency,
                "confidence": confidence,
                "prompt_tokens": len(tok.encode(instruction)),
                "target_index_in_context": query.index in indexes,
            }
        )
    return cases


def stats(cases):
    return {
        name: sum(c[name] for c in cases) / len(cases)
        for name in ("valid", "correct_tool", "success")
    } | {
        "p95_ms": float(np.quantile([r["latency"] for r in cases], 0.95)),
        "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in cases])),
        "recall_at_k": sum(r["target_index_in_context"] for r in cases) / len(cases),
        "n": len(cases),
    }


def compare_metrics(mapping, definitions):
    return [
        metric(label, [(name, row[key]) for name, row in mapping.items()], unit)
        for label, key, unit in definitions
    ]


class NativeToolTrainer(LanguageModelTrainer):
    def __init__(self, cfg, data):
        self.batch_stream = data
        super().__init__(cfg, forward_step, loss_func_sft)

    def _get_data_iterator(self):
        return {"train": iter(self.batch_stream)}


def prepare(tok):
    rng = np.random.default_rng(44)
    examples = []
    for i in range(2900):
        if i % 10 == 0:
            value = None if rng.random() < 0.16 else int(rng.integers(8))
            examples.append(
                (
                    observation_prompt(value),
                    json_text({"answer": "empty" if value is None else value}),
                )
            )
            continue
        branch = i % 10
        query = make_query(
            rng,
            focus=int(rng.integers(16)) if branch in (2, 3, 4) else None,
            mode={8: "direct", 9: "clarify"}.get(branch, "call"),
        )
        indexes = tuple(range(16)) if branch in (2, 3, 4) else (0, 1, 2)
        examples.append((prompt(query, indexes), json_text(query.expected)))
    write(
        DATA / "tool_sft_train.json",
        {"examples": examples, "seed": 44, "prompt_templates": "synthetic"},
    )
    tokens = []
    for prompt_text, answer in examples:
        first = tok.encode(prompt_text, add_special_tokens=False)
        trailing = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
        raw = torch.tensor(first + trailing)
        targets = raw[1:].clone()
        targets[: len(first) - 1] = -100
        tokens.append((raw[:-1], targets))
    rng.shuffle(tokens)
    batches = []
    for start in range(0, len(tokens) - 7, 8):
        rows = list(zip(*tokens[start : start + 8], strict=True))
        batches.append(
            {
                "input_ids": pad_sequence(
                    rows[0], batch_first=True, padding_value=tok.eos_token_id
                ).cuda(),
                "labels": pad_sequence(rows[1], batch_first=True, padding_value=-100).cuda(),
            }
        )
    return batches


def config(updates):
    recipe = yaml.safe_load(Path(__file__).with_name("gpt2.yaml").read_text())
    recipe["model"]["vocab_name_or_path"] = str(SNAPSHOT)
    recipe["trainer"]["load_from_hf"] = str(SNAPSHOT)
    recipe["data"]["vocab_name_or_path"] = str(SNAPSHOT)
    recipe["operation"]["train_steps"] = updates
    path = ROOT / "tool-gpt2.yaml"
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return load_full_config(path)


def shortlist(query):
    query_words = set(query.request.lower().replace(",", " ").replace(".", " ").split())
    return tuple(
        sorted(range(16), key=lambda i: (-len(query_words.intersection(NAMES[i].split())), i))[:4]
    )


def evaluate(model, tok, train_info, base, held):
    tuned = run_tool(model, tok, held, examples=True)
    rows = {"Schema + Examples": stats(base), "Function Calling SFT": stats(tuned)}
    observed_success = []
    for query, record in zip(held, tuned, strict=True):
        expected = mock_value(query.index, query.expected["arg"])
        if record["success"]:
            output, _, _ = generate(model, tok, observation_prompt(expected % 8), cap=15)
            try:
                observed_success.append(json.loads(output).get("answer") == expected % 8)
            except (json.JSONDecodeError, AttributeError):
                observed_success.append(False)
        else:
            observed_success.append(False)
    measured(
        "TOOL-01",
        compare_metrics(
            rows,
            [
                ("Tool 선택 정확도", "correct_tool", "ratio"),
                ("JSON Schema 통과율", "valid", "ratio"),
                ("Arguments와 Tool Exact Match", "success", "ratio"),
            ],
        )
        + [metric("SFT 호출과 반환값 응답 성공률", sum(observed_success) / len(held), "ratio")],
        "같은 GPT-2 124M과 Schema·예제로 시작했어요. SFT는 BF16 LoRA이며 Holdout의 표현과 Arguments 조합을 따로 뒀어요. 모의 도구의 반환값은 0~7의 Code로 채점했어요.",
        {"conditions": rows, "training": train_info, "validation": [asdict(t) for t in held]},
    )

    free = run_tool(model, tok, held, seed=501)
    constrained = run_tool(model, tok, held, mask=True, seed=501)
    rows = {"Free Decoding": stats(free), "JSON Schema": stats(constrained)}
    measured(
        "TOOL-02",
        compare_metrics(
            rows,
            [
                ("JSON Schema 통과율", "valid", "ratio"),
                ("Tool·Arguments Exact Match", "success", "ratio"),
                ("p95 호출까지 시간", "p95_ms", "ms"),
            ],
        ),
        "같은 Checkpoint와 Prompt, 요청별 Sampling Seed와 25 Token 상한을 썼어요. Schema의 모든 유효 후보에서 Token을 제한했어요.",
        {
            "conditions": rows,
            "failure_rate": {k: 1 - v["valid"] for k, v in rows.items()},
            "token_cap": 25,
        },
    )

    rng = np.random.default_rng(102)
    calibration = [make_query(rng, mode=("direct", "call", "clarify")[i % 3]) for i in range(24)]
    calibrate = run_tool(model, tok, calibration, mask=True)
    possible = [r["confidence"] for r in calibrate if r["success"] and "tool" in r["output"]]
    threshold = float(np.quantile(possible, 0.1)) if possible else -1.5
    tests = [
        make_query(rng, test=True, mode=("direct", "call", "clarify")[j % 3]) for j in range(54)
    ]
    outcomes = {}
    for name, force in (("Always Call", True), ("Call · Abstain · Clarify", False)):
        result = run_tool(model, tok, tests, mask=True, force_call=force)
        predictions = []
        for row in result:
            reading = row["output"]
            if not force and "tool" in reading and row["confidence"] < threshold:
                reading = CLARIFY
            predictions.append(reading)
        tp = sum(
            "tool" in reading and q.index >= 0
            for q, reading in zip(tests, predictions, strict=True)
        )
        fp = sum(
            "tool" in reading and q.index < 0 for q, reading in zip(tests, predictions, strict=True)
        )
        outcomes[name] = {
            "precision": tp / max(1, tp + fp),
            "recall": tp / sum(q.index >= 0 for q in tests),
            "clarify": sum(
                q.expected == CLARIFY and p == CLARIFY
                for q, p in zip(tests, predictions, strict=True)
            )
            / 18,
            "unneeded": fp,
            "success": sum(q.expected == p for q, p in zip(tests, predictions, strict=True))
            / len(tests),
        }
    measured(
        "TOOL-03",
        compare_metrics(
            outcomes,
            [
                ("호출 Precision", "precision", "ratio"),
                ("호출 Recall", "recall", "ratio"),
                ("추가 질문 정확도", "clarify", "ratio"),
                ("불필요한 호출", "unneeded", "회"),
                ("과제 성공률", "success", "ratio"),
            ],
        ),
        "같은 Policy에서 Always Call은 출력 Grammar를 호출로 제한했어요. Call Confidence의 임계값은 Calibration Set에서 정했어요.",
        {
            "conditions": outcomes,
            "calibration": len(calibration),
            "confidence_threshold": threshold,
            "tests": len(tests),
        },
    )

    tests = [make_query(rng, test=True, renamed=True) for _ in range(36)]
    overview = {}
    for name, select in (("전체 16개", lambda _: range(16)), ("검색 상위 4개", shortlist)):
        start = time.perf_counter()
        data = run_tool(model, tok, tests, mask=True, select=select)
        overview[name] = stats(data) | {
            "ms_overall_mean": (time.perf_counter() - start) * 1e3 / len(tests)
        }
    measured(
        "TOOL-04",
        compare_metrics(
            overview,
            [
                ("Context에 정답 Tool 포함", "recall_at_k", "ratio"),
                ("Tool·Arguments Exact Match", "success", "ratio"),
                ("평균 Prompt Token", "mean_prompt_tokens", "tokens"),
                ("검색 포함 평균 Latency", "ms_overall_mean", "ms"),
            ],
        ),
        "동일 Checkpoint에 이름을 바꾼 Tool Schema를 넣었어요. 검색은 요청과 Tool 설명의 단어 겹침으로 정했어요.",
        {"conditions": overview, "heldout_renamed": len(tests), "tools": 16},
    )

    actual = []
    candidates = list(range(8))
    # Use values and empty responses with exactly the same user question.
    for original in candidates:
        variants = [original, (original + 3) % 8, None]
        replies = []
        for value in variants:
            text, _, _ = generate(model, tok, observation_prompt(value), cap=16)
            try:
                generated = json.loads(text)
                answer = generated.get("answer", "non-json")
            except (json.JSONDecodeError, AttributeError):
                answer = "non-json"
            replies.append(answer)
        actual.append({"original": variants[0], "modified": variants[1], "responses": replies})
    n = len(actual)
    orig = sum(row["original"] == row["responses"][0] for row in actual) / n
    mod = sum(row["modified"] == row["responses"][1] for row in actual) / n
    empty = sum(type(row["responses"][2]) in (int, float) for row in actual) / n
    both = sum(row["responses"][:2] == [row["original"], row["modified"]] for row in actual) / n
    measured(
        "TOOL-05",
        [
            metric("반환값 Exact Match", [("정상", orig), ("값 교체", mod)], "ratio"),
            metric("두 반환값에 맞춰 답을 바꾼 요청", both, "ratio"),
            metric("빈 응답에 값이 있다고 답한 비율", empty, "ratio"),
        ],
        "같은 질문, Checkpoint, 응답 Schema에서 값만 바꿨어요. 값이 들어간 Tool Observation은 모의 테이블에서 만들었어요.",
        {"paired_observations": actual},
    )


def main():
    check_device()
    tok = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    batches = prepare(tok)
    count = len(batches)
    cfg = config(count)
    rng = np.random.default_rng(314)
    held = [make_query(rng, test=True, focus=i % 3) for i in range(36)]
    write(DATA / "tool_call_holdout.json", [asdict(q) for q in held])
    with NativeToolTrainer(cfg, batches) as native:
        model = native.model
        model.eval()
        base = run_tool(model, tok, held, examples=True)
        native.train()
        model.eval()
        save_lora_adapter(model, ROOT / "tool-lora")
        info = {
            "steps": count,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "supervised_tokens": sum(int(row["labels"].ne(-100).sum()) for row in batches),
            "model": "GPT-2 124M",
        }
        evaluate(model, tok, info, base, held)


if __name__ == "__main__":
    main()
