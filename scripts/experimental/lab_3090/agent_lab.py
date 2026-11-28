"""Synthetic inventory environment, Tool Call controls, and BF16 policy experiments."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from common import DATA, ROOT, bf16, check_device, cuda, fit, measured, metric, mlp, write
from torch.nn import functional as F

LOOKUP, CLEAR, STOP = 0, 5, 6
ACTIONS, FEATURES = 7, 21


@dataclass(frozen=True)
class Task:
    requested: tuple[int, ...]
    ids: tuple[int, ...]
    independent: bool = False
    timeout: bool = False
    extra: int = 0


class Inventory:
    def __init__(self, task, budget=16):
        self.task = task
        self.budget = budget
        self.cursor = self.calls = self.errors = self.wasted = self.reservations = 0
        self.side_effects = self.passed_ids = self.attempted_ids = 0
        self.extra = task.extra
        self.stopped = False
        self.timed_out = False
        self.known = task.ids[task.requested[0]] if task.independent else -1
        self.first_error = None
        self.history = []

    @property
    def success(self):
        return self.cursor == len(self.task.requested) and self.extra == 0

    @property
    def live(self):
        return not self.stopped and self.calls < self.budget

    @property
    def target(self):
        return (
            self.task.ids[self.task.requested[self.cursor]]
            if self.cursor < len(self.task.requested)
            else -1
        )

    def features(self, memo=0, hide_extra=False):
        key = self.task.requested[self.cursor] if self.cursor < len(self.task.requested) else -1
        return [
            *(float(self.known == i) for i in range(-1, 4)),
            *(float(key == i) for i in range(-1, 4)),
            len(self.task.requested) / 4,
            self.cursor / 4,
            min(self.calls, 16) / 16,
            float(self.extra > 0 and not hide_extra),
            float(self.task.independent),
            float(self.success and not hide_extra),
            min(self.budget, 16) / 16,
            *(float(memo == i) for i in range(3)),
            float(self.timed_out),
        ]

    def step(self, action):
        if not self.live:
            return "closed"
        if action == STOP:
            self.stopped = True
            reply = "done" if self.success else "early_stop"
        else:
            self.calls += 1
            if action == LOOKUP and self.target >= 0:
                if self.task.timeout and not self.timed_out:
                    self.timed_out = True
                    reply = "timeout"
                else:
                    self.wasted += int(self.known >= 0)
                    self.known = self.target
                    reply = f"item_id:{self.known}"
            elif 1 <= action <= 4 and self.target >= 0:
                argument = action - 1
                self.attempted_ids += 1
                if self.known == self.target == argument:
                    self.passed_ids += 1
                    self.reservations += 1
                    self.cursor += 1
                    self.known = self.target if self.task.independent else -1
                    reply = "reserved"
                elif argument != self.target:
                    self.side_effects += 1
                    self.extra += 1
                    reply = "unexpected_reservation"
                else:
                    reply = "missing_lookup"
            elif action == CLEAR and self.extra:
                self.extra = 0
                reply = "cleared_extra"
            else:
                self.wasted += 1
                reply = "invalid"
        if reply in {
            "timeout",
            "unexpected_reservation",
            "missing_lookup",
            "invalid",
            "early_stop",
        }:
            self.errors += 1
            if self.first_error is None:
                self.first_error = len(self.history) + 1
        self.history.append((action, reply))
        return reply

    def digest(self):
        fields = {k: v for k, v in vars(self).items() if k != "task"}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def expert(e):
    if e.extra:
        return CLEAR
    if e.target < 0:
        return STOP
    return LOOKUP if e.known < 0 else e.known + 1


def tasks(seed, count, *, lengths=(1, 2, 4), heldout=False, difficult=False):
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < count:
        length = int(rng.choice(lengths))
        requested = tuple(map(int, rng.choice(4, length, replace=False)))
        ids = tuple(map(int, rng.permutation(4)))
        partition = (requested[0] * 2 + requested[-1] + ids[0] + ids[-1]) % 4 == 0
        if partition != heldout:
            continue
        result.append(
            Task(
                requested,
                ids,
                bool(rng.random() < 0.24),
                bool(difficult and rng.random() < 0.28),
                int(difficult and rng.random() < 0.23),
            )
        )
    return result


def samples(environments, *, memo=0, hidden=False):
    x, y = [], []
    for e in environments:
        while e.live:
            f = e.features(memo, hidden)
            action = expert(e)
            x.append(f)
            y.append(action)
            e.step(action)
    return x, y


def supervised(model, pairs, updates, seed=42):
    return fit(model, cuda(pairs[0]), cuda(pairs[1], torch.long), updates, seed=seed)


@torch.inference_mode()
def rollout(policy, episodes, *, sample=False, memo=0, hidden=False, planned=False, budget=None):
    envs = [
        Inventory(task, 2 * len(task.requested) + 4 if budget is None else budget)
        if isinstance(task, Task)
        else task
        for task in episodes
    ]
    trajectories = [[] for _ in envs]
    imagined = copy.deepcopy(envs) if planned else envs
    for _ in range(20):
        living = [i for i, e in enumerate(imagined) if e.live]
        if not living:
            break
        x = [imagined[i].features(memo, hidden) for i in living]
        with bf16():
            lp = policy(cuda(x)).float().log_softmax(-1)
        actions = torch.multinomial(lp.exp(), 1).squeeze(1) if sample else lp.argmax(-1)
        logs = lp.gather(1, actions[:, None]).squeeze(1).tolist()
        for index, action, feature, logp in zip(living, actions.tolist(), x, logs, strict=True):
            e = imagined[index]
            if planned and action == LOOKUP and e.target >= 0:
                # An open-loop planner has no real reply. Give it a fixed placeholder.
                e.calls += 1
                e.known = (e.task.requested[min(e.cursor, len(e.task.requested) - 1)] + 1) % 4
                e.history.append((action, "predicted_lookup"))
            else:
                e.step(action)
            trajectories[index].append((feature, action, logp))
    if planned:
        for e, trace in zip(envs, trajectories, strict=True):
            for _, action, _ in trace:
                e.step(action)
    return envs, trajectories


def score(envs):
    errors = [e for e in envs if e.first_error is not None]
    return {
        "episodes": len(envs),
        "success": sum(e.success for e in envs) / len(envs),
        "recovered": sum(e.success for e in errors) / max(1, len(errors)),
        "first_error_mean": float(np.mean([e.first_error for e in errors])) if errors else 0.0,
        "errors": sum(e.errors for e in envs),
        "tool_calls": float(np.mean([e.calls for e in envs])),
        "unneeded_calls": int(sum(e.wasted for e in envs)),
        "early_stops": sum(e.stopped and not e.success for e in envs),
        "side_effects": sum(e.side_effects for e in envs),
        "valid_id_rate": sum(e.passed_ids for e in envs)
        / max(1, sum(e.attempted_ids for e in envs)),
    }


def compare_metrics(rows, keys):
    return [
        metric(label, [(name, v[key]) for name, v in rows.items()], unit)
        for label, key, unit in keys
    ]


def replay_fixture():
    cases = [
        (Task((0, 1), (3, 0, 2, 1)), [LOOKUP, 4, LOOKUP, 1, STOP]),
        (Task((1, 3), (2, 1, 3, 0), timeout=True), [LOOKUP, LOOKUP, 2, LOOKUP, 1, STOP]),
        (Task((2,), (1, 0, 3, 2), extra=1), [CLEAR, LOOKUP, 4, STOP]),
    ]
    return [{"task": asdict(task), "actions": actions} for task, actions in cases]


def replay(records):
    trace = []
    for task_info in records:
        task = Task(**task_info["task"])
        e = Inventory(task)
        rows = []
        for i, action in enumerate(task_info["actions"]):
            response = e.step(action)
            ident = f"call-{i}"
            rows.append(
                {
                    "action_id": ident,
                    "observation": {"reply_to": ident, "reply": response},
                    "step": i,
                    "state_hash": e.digest(),
                    "reward": float(e.success),
                }
            )
        trace.append(rows)
    return trace


def replay_experiment():
    path = DATA / "inventory_replay.json"
    fixtures = replay_fixture()
    write(path, fixtures)
    trace = replay(fixtures)
    artifact = ROOT / "replay-child.json"
    subprocess.run([sys.executable, __file__, "--replay", str(path), str(artifact)], check=True)
    restored = json.loads(artifact.read_text())
    a, b = [row for group in trace for row in group], [row for group in restored for row in group]
    assert len(a) == len(b)
    # Verify the replayed sequence of reward scalars with the allocated device too.
    reward_match = (
        cuda([row["reward"] for row in a])
        .eq(cuda([row["reward"] for row in b]))
        .float()
        .mean()
        .item()
    )
    hash_match = sum(x["state_hash"] == y["state_hash"] for x, y in zip(a, b, strict=True)) / len(a)
    link_match = sum(
        x["action_id"] == y["observation"]["reply_to"] and x["step"] == y["step"]
        for x, y in zip(a, b, strict=True)
    ) / len(a)
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), None)
    measured(
        "AGENT-01",
        [
            metric("상태 Hash 일치율", hash_match, "ratio"),
            metric("Reward 일치율", reward_match, "ratio"),
            metric("Action ID 연결 일치율", link_match, "ratio"),
        ],
        "정상 종료, Timeout과 복구를 새 Python 프로세스에서 재생했어요. 환경은 합성 재고 Simulator예요.",
        {
            "fixture": path.name,
            "episodes": len(fixtures),
            "steps": len(a),
            "first_mismatch_step": first,
            "reference_trace": trace,
        },
        precision="Synthetic CPU environment · CUDA reward comparison",
    )


def tool_experiments(policy, held):
    dependent = [t for t in held if not t.independent]
    independent = [t for t in held if t.independent]
    rows = {}
    for partition, subset in (("Dependent", dependent), ("Independent", independent)):
        for mode, is_planned in (("Open-loop", True), ("Stepwise", False)):
            rows[f"{partition} · {mode}"] = score(rollout(policy, subset, planned=is_planned)[0])
    measured(
        "TOOL-06",
        compare_metrics(
            rows,
            [
                ("최종 상태 일치율", "success", "ratio"),
                ("올바른 Item ID 전달률", "valid_id_rate", "ratio"),
                ("예산당 Tool Call", "tool_calls", "회"),
                ("실패한 호출과 Timeout", "errors", "회"),
            ],
        ),
        "같은 BF16 Policy를 쓰고, 미리 짜는 조건에는 아직 도착하지 않은 Lookup 값 대신 정해 둔 placeholder를 넣었어요.",
        {
            "conditions": rows,
            "dependent": len(dependent),
            "independent": len(independent),
            "checkpoint": "inventory-bc.pt",
        },
    )

    episodes, predicted = rollout(policy, [t for t in held if not t.timeout and not t.extra])
    requests = [
        sum(1 <= a <= 4 for _, a, _ in trace)
        for e, trace in zip(episodes, predicted, strict=True)
        if e.success
    ]
    requests = [max(1, n) for n in requests][:96]
    assert requests
    summary = {}
    for mode in ("일반 Retry", "Idempotency Key"):
        duplicates = stock = recovered = calls = 0
        for i, count in enumerate(requests):
            initial = 16
            committed = set()
            actual = initial
            for slot in range(count):
                key = (i, slot)
                after_commit = (i + slot) % 2 == 0
                for attempt in range(2):
                    calls += 1
                    if not after_commit and attempt == 0:
                        continue
                    if mode == "일반 Retry" or key not in committed:
                        actual -= 1
                        committed.add(key)
                    if not (after_commit and attempt == 0):
                        break
                recovered += int(key in committed)
            stock += actual
            duplicates += initial - count - actual
        summary[mode] = {
            "duplicate": duplicates,
            "stock": stock,
            "retry": calls - sum(requests),
            "recovered": recovered / sum(requests),
        }
    measured(
        "TOOL-07",
        compare_metrics(
            summary,
            [
                ("중복 예약", "duplicate", "건"),
                ("정상 복구율", "recovered", "ratio"),
                ("최종 재고 합계", "stock", "개"),
                ("Retry", "retry", "회"),
            ],
        ),
        "3090 Policy rollout에서 얻은 예약 횟수를 재생했어요. 처리 전과 처리 후 Timeout을 교대로 넣었어요.",
        {"requests_per_episode": requests, "conditions": summary},
    )


def cloning(train, held):
    seed = 71
    expert_set = samples([Inventory(t) for t in train])
    bc, dagger = mlp(FEATURES, ACTIONS, seed), mlp(FEATURES, ACTIONS, seed)
    all_pairs = []
    for model, use_rollout in ((bc, False), (dagger, True)):
        x, y = expert_set[0][:128], expert_set[1][:128]
        for step in range(3):
            if use_rollout:
                batch = [train[(step * 73 + i) % len(train)] for i in range(260)]
                seen, _ = rollout(model, batch, sample=True)
                points = []
                for e in seen:
                    restored = Inventory(e.task, e.budget)
                    for action, _ in e.history:
                        points.append((restored.features(), expert(restored)))
                        restored.step(action)
                order = np.random.default_rng(seed + step).permutation(len(points))[:400]
                selected = [points[i] for i in order]
            else:
                end = 128 + (step + 1) * 400
                selected = list(
                    zip(expert_set[0][end - 400 : end], expert_set[1][end - 400 : end], strict=True)
                )
            assert len(selected) == 400
            x.extend(a for a, _ in selected)
            y.extend(a for _, a in selected)
            supervised(model, (x, y), 70, seed + step)
        all_pairs.append(len(y))
    assert all_pairs[0] == all_pairs[1] == 1328
    summary = {}
    for mode, model in (("Behavior Cloning", bc), ("DAgger", dagger)):
        for length in (1, 2, 4):
            name = f"{mode} · {length * 2} step"
            summary[name] = score(
                rollout(model, [t for t in held if len(t.requested) == length])[0]
            )
    measured(
        "AGENT-02",
        compare_metrics(
            summary,
            [
                ("Rollout 성공률", "success", "ratio"),
                ("첫 오류 Step 평균", "first_error_mean", "step"),
                ("오류 후 복구율", "recovered", "ratio"),
            ],
        ),
        "같은 초기 가중치로 세 번 학습했고 Policy별 Expert Label은 1,328개예요. Holdout에는 새 SKU와 Item ID 조합과 Timeout을 넣었어요.",
        {"conditions": summary, "labels": all_pairs, "gradient_updates": 210},
    )
    return dagger


def reward(e, mode, call_cost):
    if mode == "milestone":
        return 1.0 if e.success else 0.95 * e.cursor / len(e.task.requested)
    return float(e.success) - call_cost * e.calls if mode == "cost" else float(e.success)


def learn_grpo(base, train, held, *, mode, updates=44, cost=0, offline=None):
    policy = copy.deepcopy(base)
    reference = copy.deepcopy(base).eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0012)
    rng = np.random.default_rng(817)
    torch.manual_seed(818)
    group = 6
    trace_curve = []
    token_total = 0
    env_calls = 0
    for i in range(updates):
        chosen = [train[j] for j in rng.integers(len(train), size=8) for _ in range(group)]
        envs, traces = rollout(policy, chosen, sample=True)
        returns = cuda([reward(e, mode, cost) for e in envs]).reshape(-1, group)
        adv = (
            (returns - returns.mean(1, keepdim=True))
            / (returns.std(1, unbiased=False, keepdim=True) + 1e-4)
        ).flatten()
        x = cuda([f for trajectory in traces for f, _, _ in trajectory])
        y = cuda([a for trajectory in traces for _, a, _ in trajectory], torch.long)
        old = cuda([log_prob for trajectory in traces for _, _, log_prob in trajectory])
        lengths = cuda([len(t) for t in traces], torch.long)
        weight = adv.repeat_interleave(lengths)
        ref_lp = torch.empty_like(old)
        with torch.no_grad(), bf16():
            ref_lp.copy_(reference(x).float().log_softmax(-1).gather(1, y[:, None]).flatten())
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with bf16():
                current = policy(x).float().log_softmax(-1).gather(1, y[:, None]).flatten()
                ratio = (current - old).exp()
                delta = ref_lp - current
                clip = torch.minimum(ratio * weight, ratio.clamp(0.8, 1.2) * weight)
                loss = (-clip + 0.01 * (delta.exp() - delta - 1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
        token_total += 2 * len(y)
        env_calls += sum(e.calls for e in envs)
        if offline is not None:
            model, ox, oy, opt = offline
            fit(model, ox, oy, 2, batch=len(y), seed=900 + i, lr=0.0012, optimizer=opt)
        if (i + 1) % 11 == 0:
            trace_curve.append(
                {
                    "update": i + 1,
                    "policy_tokens": token_total,
                    "environment_steps": env_calls,
                    "success": score(rollout(policy, held)[0])["success"],
                }
            )
    return policy, {
        "policy_tokens": token_total,
        "updates": updates * 2,
        "env_steps": env_calls,
        "curve": trace_curve,
    }


def grpo_suite(base, train, hold, calibration, demonstrations):
    candidate = copy.deepcopy(base)
    script_x, script_y = cuda(demonstrations[0]), cuda(demonstrations[1], torch.long)
    offline = (candidate, script_x, script_y, torch.optim.AdamW(candidate.parameters(), lr=0.0012))
    terminal, term = learn_grpo(base, train, hold, mode="terminal", offline=offline)
    for model in (terminal, candidate):
        model.eval()
    seen = train[::5][:96]
    scores = {
        f"{name} · {split}": score(rollout(model, pool)[0])
        for name, model in (("Offline SFT", candidate), ("On-Policy GRPO", terminal))
        for split, pool in (("Seen", seen), ("Holdout", hold))
    }
    measured(
        "AGENT-03",
        compare_metrics(
            scores,
            [
                ("Episode 성공률", "success", "ratio"),
                ("Episode 평균 Tool Call", "tool_calls", "회"),
            ],
        ),
        "같은 SFT Checkpoint에서 시작해 Update와 학습에 들어간 Action Token 수를 맞췄어요. GRPO는 실제 Simulator Reward를 사용했어요.",
        {
            "conditions": scores,
            "grpo": term,
            "offline": {
                "updates": term["updates"],
                "policy_tokens": term["policy_tokens"],
                "env_steps_for_training": 0,
                "reference_success_trajectories": len(train),
            },
        },
    )
    shaped, steps = learn_grpo(base, train, hold, mode="milestone")
    rewards = {
        name: score(rollout(model, hold)[0])
        for name, model in (("Terminal", terminal), ("Step Credit", shaped))
    }
    measured(
        "AGENT-04",
        compare_metrics(
            rewards,
            [
                ("목표 성공률", "success", "ratio"),
                ("불필요한 호출", "unneeded_calls", "회"),
                ("첫 오류 Step 평균", "first_error_mean", "step"),
            ],
        ),
        "성공 Episode의 총 Reward를 1로 맞췄어요. 두 GRPO 조건은 같은 Rollout 수, 완료 기준과 Update 예산으로 학습했어요.",
        {"conditions": rewards, "terminal": term, "step_credit": steps, "success_reward": 1.0},
    )
    calibration_stats = [e.calls for e in rollout(base, calibration)[0] if e.success]
    cost = 0.25 / max(1, float(np.median(calibration_stats))) if calibration_stats else 0.04
    budgeted, budget_trace = learn_grpo(base, train, hold, mode="cost", cost=cost)
    scores = {
        f"{name} · 상한 {bound}": score(rollout(model, hold, budget=bound)[0])
        for name, model in (("성공 Reward", terminal), ("호출당 비용", budgeted))
        for bound in (2, 4, 8)
    }
    measured(
        "AGENT-07",
        compare_metrics(
            scores,
            [
                ("Episode 성공률", "success", "ratio"),
                ("Episode 평균 Tool Call", "tool_calls", "회"),
                ("일찍 Stop한 Episode", "early_stops", "건"),
            ],
        ),
        "Cost는 Holdout과 별도로 만든 Calibration Episode의 성공 호출 수에서 정했어요.",
        {
            "conditions": scores,
            "cost_per_tool_call": cost,
            "calibration_successes": len(calibration_stats),
            "terminal": term,
            "cost_training": budget_trace,
        },
    )


def reflection(train, hold):
    x, y = samples([Inventory(t) for t in train])
    add_x, add_y = samples(
        [Inventory(Task(t.requested, t.ids, t.independent, t.timeout, 1)) for t in train],
        memo=1,
        hidden=True,
    )
    filler, labels = samples(
        [Inventory(Task(t.requested, t.ids, t.independent, t.timeout, 0)) for t in train],
        memo=2,
        hidden=True,
    )
    model = mlp(FEATURES, ACTIONS, 124)
    supervised(model, (x + add_x + filler, y + add_y + labels), 220)
    pool = [Task(t.requested, t.ids, t.independent, False, 1) for t in hold]
    first = rollout(model, pool, hidden=True)[0]
    failures = [e.task for e in first if not e.success]
    assert failures
    results = {}
    for label, memo in (("무관한 메모", 2), ("실패 Reflection", 1)):
        latencies = []
        recovered = []
        for task in failures:
            start = time.perf_counter()
            recovered.extend(rollout(model, [task], memo=memo, hidden=True)[0])
            latencies.append((time.perf_counter() - start) * 1e3)
        results[label] = {
            **score(recovered),
            "repeat_failure": sum(not e.success for e in recovered) / len(recovered),
            "latency_p95_ms": float(np.quantile(latencies, 0.95)),
        }
    measured(
        "AGENT-05",
        compare_metrics(
            results,
            [
                ("재시도 성공률", "success", "ratio"),
                ("같은 실패 반복률", "repeat_failure", "ratio"),
                ("p95 재시도 시간", "latency_p95_ms", "ms"),
            ],
        ),
        "앞선 예약 실패 종류를 한 개의 고정 길이 Symbol로 넣었어요. 메모에는 Item ID와 정답이 들어가지 않아요.",
        {
            "conditions": results,
            "initial_failures": len(failures),
            "memo_symbols": 1,
            "retry_count": 1,
        },
    )


def self_training(base, train, hold):
    samples_per_task = 10
    repeated = [t for t in train[:90] for _ in range(samples_per_task)]
    environments, traces = rollout(base, repeated, sample=True)
    paths = [(e, trace) for e, trace in zip(environments, traces, strict=True)]
    eligible_tasks = []
    selection = {}
    for k in range(0, len(paths), samples_per_task):
        block = paths[k : k + samples_per_task]
        final = [(e, trace) for e, trace in block if e.success]
        verified = [(e, trace) for e, trace in final if not e.side_effects]
        if verified:
            eligible_tasks.append((final, verified))
    assert len(eligible_tasks) >= 10
    conditions = {}
    side_effect_passed = sum(e.success and e.side_effects > 0 for e in environments)
    for label, track in (("최종 상태", 0), ("전이 검산", 1)):
        # One deterministic candidate per eligible task. The positive-token budget is matched below.
        selection[label] = [pair[track][0][1] for pair in eligible_tasks]
    common_lengths = [min(map(len, pair)) for pair in zip(*selection.values(), strict=True)]
    streams = {
        label: [
            row
            for trace, count in zip(values, common_lengths, strict=True)
            for row in trace[:count]
        ]
        for label, values in selection.items()
    }
    budget = sum(common_lengths)
    for label, stream in streams.items():
        student = copy.deepcopy(base)
        data = stream[:budget]
        supervised(student, ([r[0] for r in data], [r[1] for r in data]), 120, seed=456)
        conditions[label] = score(rollout(student, hold)[0])
    final_pool = sum(e.success for e in environments)
    measured(
        "AGENT-06",
        compare_metrics(
            conditions,
            [("Holdout 성공률", "success", "ratio"), ("불필요한 상태 변경", "side_effects", "회")],
        )
        + [metric("최종 상태는 맞았지만 중간 상태를 바꾼 Trace", side_effect_passed, "건")],
        "하나의 Generator로 만든 후보를 두 Track에서 채택했어요. 두 Student의 SFT Token 수와 Update를 맞췄어요.",
        {
            "candidates": len(paths),
            "shared_tasks": len(eligible_tasks),
            "matched_action_tokens": budget,
            "final_state_accepted": final_pool,
            "verified_accepted": final_pool - side_effect_passed,
            "intermediate_side_effects": side_effect_passed,
            "conditions": conditions,
        },
    )


def curriculum(train, hold):
    rng = np.random.default_rng(140)
    minibatches = []
    for length in (1, 2, 4):
        x, y = samples([Inventory(t) for t in train if len(t.requested) == length])
        for _ in range(45):
            ids = rng.integers(len(x), size=96)
            minibatches.append((cuda([x[i] for i in ids]), cuda([y[i] for i in ids], torch.long)))
    summary = {}
    curves = {}
    for mode, order in (
        ("Curriculum", range(len(minibatches))),
        ("Shuffled", rng.permutation(len(minibatches))),
    ):
        model = mlp(FEATURES, ACTIONS, 202)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        history = []
        for step, index in enumerate(order, 1):
            x, y = minibatches[index]
            optimizer.zero_grad(set_to_none=True)
            with bf16():
                loss = F.cross_entropy(model(x).float(), y)
            loss.backward()
            optimizer.step()
            if step % 45 == 0:
                history.append(
                    {
                        "update": step,
                        "success": {
                            n: score(rollout(model, [p for p in hold if len(p.requested) == n])[0])[
                                "success"
                            ]
                            for n in (1, 2, 4)
                        },
                    }
                )
        curves[mode] = history
        for n in (1, 2, 4):
            summary[f"{mode} · {n}단계"] = score(
                rollout(model, [p for p in hold if len(p.requested) == n])[0]
            )
    measured(
        "AGENT-08",
        compare_metrics(summary, [("새 Tool 조합 성공률", "success", "ratio")]),
        "세 난이도에서 뽑은 같은 Minibatch 135개를 순차 또는 셔플 순서로 학습했어요.",
        {"conditions": summary, "same_batches_per_difficulty": 45, "curves": curves},
    )


def main(args):
    if args.replay:
        source, output = args.replay
        write(Path(output), replay(json.loads(Path(source).read_text())))
        return
    check_device()
    replay_experiment()
    train = tasks(11, 480, difficult=True)
    hold = tasks(202, 144, heldout=True, difficult=True)
    calibration = tasks(94, 72, heldout=True, difficult=True)
    assert set(train).isdisjoint(hold)
    write(
        DATA / "inventory_tasks.json",
        {
            k: [asdict(t) for t in v]
            for k, v in (("train", train), ("holdout", hold), ("calibration", calibration))
        },
    )
    pairs = samples([Inventory(t) for t in train])
    base = mlp(FEATURES, ACTIONS, 52)
    supervised(base, pairs, 85)
    torch.save(base.state_dict(), ROOT / "inventory-bc.pt")
    tool_experiments(base, hold)
    cloning(train, hold)
    reflection(train, hold)
    curriculum(train, hold)
    self_training(base, train, hold)
    grpo_suite(base, train, hold, calibration, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", nargs=2)
    main(parser.parse_args())
