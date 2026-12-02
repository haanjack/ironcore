"""RTX 3090 policies evaluated in a deterministic MuJoCo pick-and-place scene."""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch
from common import (
    DATA,
    DEVICE,
    ROOT,
    bf16,
    check_device,
    cuda,
    fit,
    measured,
    metric,
    mlp,
    mse,
    timed,
    write,
)
from pick_place import (
    CONTROL_DT,
    HORIZON,
    OFFSET,
    PHASES,
    SCALE,
    SCENE,
    PickPlace,
    Scene,
    rollout_expert,
    scenes,
)
from scipy.fft import dct, idct
from torch import nn

FEATURES, CHUNK = 21, 8


def compare(rows, requests):
    return [
        metric(label, [(name, row[key]) for name, row in rows.items()], unit)
        for label, key, unit in requests
    ]


def capture(env):
    return {
        "qpos": env.data.qpos.tolist(),
        "qvel": env.data.qvel.tolist(),
        "contacts": env.contacts(),
        "success": env.success,
    }


def replay_snapshots(source):
    fixture = json.loads(Path(source).read_text())
    result = []
    for checkpoint in fixture["snapshots"]:
        env = PickPlace(Scene(**fixture["scene"]))
        env.restore(
            checkpoint["state"], checkpoint["clock"], checkpoint["lifted"], checkpoint["drop"]
        )
        current = []
        for action in fixture["actions"][checkpoint["clock"] :]:
            env.step(action)
            current.append(capture(env))
        result.append(current)
    return result


def replay():
    room = scenes(218, 1, heldout=True)[0]
    env = PickPlace(room)
    frames = []
    actions = []
    states = []
    before = None
    for _ in range(HORIZON):
        state = {
            "state": env.snapshot(),
            "clock": env.clock,
            "lifted": env.lifted,
            "drop": env.drop,
        }
        action = env.expert()
        actions.append(action.tolist())
        seen = env.grasp_contacts
        env.step(action)
        frames.append(capture(env))
        if before is None and seen == 0 and env.grasp_contacts:
            before = state
            after = {
                "state": env.snapshot(),
                "clock": env.clock,
                "lifted": env.lifted,
                "drop": env.drop,
            }
            states.extend((before, after))
    assert len(states) == 2 and env.success
    source = DATA / "mujoco_replay.json"
    write(
        source,
        {
            "scene": asdict(room),
            "actions": actions,
            "snapshots": states,
            "mujoco": mujoco.__version__,
        },
    )
    target = ROOT / "mujoco_replay_child.json"
    subprocess.run([sys.executable, __file__, "--replay", str(source), str(target)], check=True)
    captures = json.loads(target.read_text())
    reference = json.loads(json.dumps(frames))
    errors = {}
    for name, state, result in zip(("접촉 전", "접촉 후"), states, captures, strict=True):
        expected = reference[state["clock"] :]
        values = {}
        for field in ("qpos", "qvel"):
            a = cuda([row[field] for row in expected], torch.float64)
            b = cuda([row[field] for row in result], torch.float64)
            values[field] = (a - b).abs().max().item()
        values["contacts"] = sum(
            a["contacts"] == b["contacts"] for a, b in zip(expected, result, strict=True)
        ) / len(expected)
        values["success_agreement"] = sum(
            a["success"] == b["success"] for a, b in zip(expected, result, strict=True)
        ) / len(expected)
        values["first_difference"] = next(
            (
                state["clock"] + i + 1
                for i, (a, b) in enumerate(zip(expected, result, strict=True))
                if a["contacts"] != b["contacts"]
                or a["success"] != b["success"]
                or np.max(np.abs(np.array(a["qpos"]) - b["qpos"])) > 1e-10
            ),
            None,
        )
        errors[name] = values
    measured(
        "ROBO-01",
        compare(
            errors,
            [
                ("Joint·Block Pose 최대 절대오차", "qpos", None),
                ("Joint·Block 속도 최대 절대오차", "qvel", None),
                ("Contact 일치율", "contacts", "ratio"),
                ("성공 판정 일치율", "success_agreement", "ratio"),
            ],
        ),
        "MuJoCo 3.4.0에서 두 Jaw가 블록과 접촉하기 전후에 Snapshot을 저장했어요. 새 프로세스에서 재생하고 CUDA로 상태 오차를 계산했어요.",
        {
            "mujoco": mujoco.__version__,
            "time_step_s": 0.004,
            "conditions": errors,
            "steps": len(actions),
            "snapshot_steps": [s["clock"] for s in states],
        },
        precision="MuJoCo CPU simulation · CUDA FP64 replay comparison",
    )


def demonstrations(rooms):
    observations = []
    images = []
    actions = []
    successful = 0
    for room in rooms:
        env, trace = rollout_expert(room)
        successful += int(env.success)
        x, rgb, y = zip(*trace, strict=True)
        observations.append(x)
        images.append(rgb)
        actions.append(y)
    return np.asarray(observations), np.asarray(images), np.asarray(actions), successful


def action_fit(inputs, output, seed=440, model=None, updates=420):
    head = model if model is not None else mlp(FEATURES, output.shape[-1], seed, hidden=128)
    stats = fit(
        head,
        cuda(inputs.reshape(-1, FEATURES)),
        cuda(output.reshape(-1, output.shape[-1])),
        updates,
        loss=mse,
        seed=seed + 1,
        batch=128,
        lr=0.002,
    )
    return head, stats


@torch.inference_mode()
def infer(model, envs, rgb):
    x = cuda([env.features(rgb) for env in envs])
    with bf16():
        return model(x).float().cpu().numpy()


def summarize(envs, poses, times, *, recovered=None):
    count = len(envs)
    jerk = np.diff(np.asarray(poses), n=3, axis=0) / (CONTROL_DT**3)
    results = {
        "episodes": count,
        "success": sum(e.success for e in envs) / count,
        "missed": sum(not e.lifted for e in envs),
        "drops": sum(e.drop for e in envs),
        "pose_error_cm": 100 * float(np.mean([e.pose_error for e in envs])),
        "jerk_rms": float(np.sqrt(np.mean(jerk**2))) if jerk.size else 0,
        "p95_control_ms": float(np.quantile(times, 0.95)),
    }
    if recovered is not None:
        successes = [value for value in recovered if value is not None]
        results["reacquired"] = len(successes) / count
        results["steps_to_reacquire"] = float(np.mean(successes)) if successes else 0.0
    return results


def trial(model, rooms, *, rgb=False, ensemble=None, codec=None, perturb=False, collect=False):
    envs = [PickPlace(room) for room in rooms]
    stack = []
    action_chunk = None
    times = []
    positions = []
    data = []
    recovered = [None] * len(envs) if perturb else None
    disturbance = 29
    horizon = disturbance + HORIZON if perturb else HORIZON
    for step in range(horizon):
        if perturb and step == disturbance:
            for i, env in enumerate(envs):
                env.disturb((0.055 if i % 2 == 0 else -0.055, 0.023))
        if collect and step >= disturbance:
            data.extend((env.features(rgb), env.expert()) for env in envs)
        start = perf_counter()
        if codec is not None:
            if step % CHUNK == 0:
                pred = infer(model, envs, rgb).reshape(-1, CHUNK, 4)
                action_chunk = np.stack([codec(row) for row in pred])
            action = action_chunk[:, step % CHUNK]
        else:
            pred = infer(model, envs, rgb)
            if pred.shape[1] == 4:
                action = pred
            else:
                stack.append(pred.reshape(-1, CHUNK, 4))
                stack = stack[-CHUNK:]
                if ensemble is None:
                    action = stack[-1][:, 0]
                else:
                    aligned = [entry[:, age] for age, entry in enumerate(reversed(stack))]
                    weights = np.exp(-ensemble * np.arange(len(aligned)))
                    action = np.average(aligned, axis=0, weights=weights)
        for i, (env, control) in enumerate(zip(envs, action, strict=True)):
            env.step(control)
            if perturb and step >= disturbance and env.lifted and recovered[i] is None:
                recovered[i] = step - disturbance + 1
        times.append((perf_counter() - start) * 1000)
        positions.append(np.stack([env.data.qpos[:3].copy() for env in envs]))
    return summarize(envs, positions, times, recovered=recovered), data


def cloning_and_chunks(train, hold, calibration):
    state, rgb, acts, successful = demonstrations(train)
    assert successful >= round(len(train) * 0.95)
    test_state, test_rgb, test_actions, _ = demonstrations(hold)
    rows = {}
    models = {}
    for tag, source, test in (("State", state, test_state), ("64×64 RGB", rgb, test_rgb)):
        model, training = action_fit(source, acts, seed=441)
        models[tag] = model
        with torch.inference_mode(), bf16():
            pred = model(cuda(test.reshape(-1, FEATURES))).float().cpu().numpy()
        rows[tag], _ = trial(model, hold, rgb=(tag == "64×64 RGB"))
        rows[tag]["offline_mae"] = float(np.abs(pred - test_actions.reshape(-1, 4)).mean())
        rows[tag]["training"] = training
    measured(
        "ROBO-02",
        compare(
            rows,
            [
                ("Offline Action MAE", "offline_mae", None),
                ("Closed-Loop 성공률", "success", "ratio"),
                ("놓친 집기", "missed", "회"),
                ("운반 중 낙하", "drops", "회"),
                ("p95 Control Batch 시간", "p95_control_ms", "ms"),
            ],
        ),
        "MuJoCo의 물체 Pose를 State 또는 64×64 Top-view RGB의 색 중심으로 받았어요. 두 모델은 같은 Proprioception과 BF16 Action Head를 써요. RGB 화면 밖으로 나간 블록은 Visibility Mask로 표시했어요.",
        {
            "conditions": rows,
            "demonstrations": len(train),
            "expert_successes": successful,
            "eval_episodes": len(hold),
            "input_image": [64, 64],
            "action_scale": SCALE.tolist(),
        },
    )

    offsets = np.arange(HORIZON)[:, None] + np.arange(CHUNK)[None, :]
    chunk = acts[:, np.minimum(offsets, HORIZON - 1)].reshape(len(train), HORIZON, CHUNK * 4)
    agent, training = action_fit(state, chunk, seed=445, updates=480)
    rankings = {}
    for coef in (0.15, 0.45, 0.75):
        rankings[coef] = trial(agent, calibration, ensemble=coef)[0]
    selected = max(
        rankings,
        key=lambda k: (
            rankings[k]["success"],
            -rankings[k]["pose_error_cm"],
            -rankings[k]["jerk_rms"],
        ),
    )
    rows = {
        name: trial(agent, hold, ensemble=coeff)[0]
        for name, coeff in (("Latest Chunk", None), ("Temporal Ensembling", selected))
    }
    measured(
        "ROBO-03",
        compare(
            rows,
            [
                ("Episode 성공률", "success", "ratio"),
                ("끝단 Jerk RMS", "jerk_rms", "m/s³"),
                ("최종 물체 Pose 오차", "pose_error_cm", "cm"),
                ("p95 Control Batch 시간", "p95_control_ms", "ms"),
            ],
        ),
        "ACT-style 8-Step Chunk를 예측하는 같은 MLP Policy를 고정했어요. Ensemble 계수는 별도 Calibration에서 정했어요.",
        {
            "conditions": rows,
            "train": training,
            "chunk": CHUNK,
            "calibration": rankings,
            "selected_decay": selected,
            "control_rate_hz": 1 / CONTROL_DT,
        },
    )
    torch.save(agent.state_dict(), ROOT / "robot-action-chunk.pt")
    return agent, models["64×64 RGB"], acts, test_actions


def encode_codes(values, levels):
    return np.rint((np.asarray(values).clip(-1.2, 1.2) + 1.2) * (levels - 1) / 2.4).astype(np.int64)


def decode_codes(codes, levels):
    return np.asarray(codes, dtype=np.float32) * 2.4 / (levels - 1) - 1.2


def merge_pairs(row, pair, code):
    output = []
    i = 0
    while i < len(row):
        if i + 1 < len(row) and (row[i], row[i + 1]) == pair:
            output.append(code)
            i += 2
        else:
            output.append(row[i])
            i += 1
    return output


def build_bpe(data):
    rows = [list(map(int, row)) for row in data]
    rules = []
    for code in range(64, 128):
        pairs = Counter(pair for row in rows for pair in zip(row[:-1], row[1:], strict=True))
        if not pairs:
            break
        pair = max(pairs, key=lambda p: (pairs[p], p))
        rules.append((pair, code))
        rows = [merge_pairs(row, pair, code) for row in rows]
    return rules


def action_tokenizers(model, train_actions, test_actions, hold):
    indexes = np.arange(0, HORIZON - CHUNK + 1, CHUNK)[:, None] + np.arange(CHUNK)[None, :]
    train = train_actions[:, indexes].reshape(-1, CHUNK, 4)
    test = test_actions[:, indexes].reshape(-1, CHUNK, 4)
    rules = build_bpe(
        encode_codes(dct(train, axis=1, norm="ortho") / math.sqrt(CHUNK), 64).reshape(-1, 32)
    )
    expansions = {code: pair for pair, code in rules}

    def fast(row, count=False):
        coeff = dct(row, axis=0, norm="ortho") / math.sqrt(CHUNK)
        symbols = list(map(int, encode_codes(coeff, 64).flatten()))
        stream = symbols.copy()
        for pair, code in rules:
            stream = merge_pairs(stream, pair, code)
        total = len(stream)
        for code in reversed(expansions):
            stream = [z for item in stream for z in (expansions[code] if item == code else (item,))]
        assert stream == symbols
        reconstruct = idct(
            decode_codes(np.asarray(stream).reshape(CHUNK, 4), 64) * math.sqrt(CHUNK),
            axis=0,
            norm="ortho",
        )
        return (reconstruct, total) if count else reconstruct

    def uniform(row):
        return decode_codes(encode_codes(row, 128), 128)

    rows = {}
    for label, code in (("Uniform Quantization", uniform), ("DCT + Quantization + BPE", fast)):
        estimates = []
        lengths = []
        for row in test:
            dec, n = fast(row, True) if code is fast else (uniform(row), row.size)
            estimates.append(dec)
            lengths.append(n)
        rows[label], _ = trial(model, hold, codec=code)
        rows[label]["tokens_per_chunk"] = float(np.mean(lengths))
        rows[label]["reconstruction_mae"] = float(np.abs(np.stack(estimates) - test).mean())
    measured(
        "ROBO-05",
        compare(
            rows,
            [
                ("Action Chunk당 Token", "tokens_per_chunk", "tokens"),
                ("정규화 Action 복원 MAE", "reconstruction_mae", None),
                ("Closed-Loop 성공률", "success", "ratio"),
                ("물체 Pose 오차", "pose_error_cm", "cm"),
            ],
        ),
        "동일 BF16 Chunk Policy의 출력을 복원해 MuJoCo에 넣었어요. 두 Tokenizer의 Vocabulary 예산은 128이고 BPE는 Train Split만 사용했어요.",
        {
            "conditions": rows,
            "bpe_merge_count": len(rules),
            "train_chunks": len(train),
            "holdout_chunks": len(test),
            "vocab_budget": 128,
        },
    )
    write(DATA / "robot_action_bpe.json", {"merges": rules, "vocab": 128})


def dynamics_and_recovery(base, train, hold):
    rng = np.random.default_rng(893)
    random_train = [
        replace(room, mass=float(rng.uniform(0.035, 0.13)), friction=float(rng.uniform(0.35, 1.15)))
        for room in train
    ]
    comparisons = {}
    for label, rooms in (("고정 Dynamics", train), ("Dynamics Randomization", random_train)):
        state, _, actions, expert_successes = demonstrations(rooms)
        model, learning = action_fit(state, actions, seed=781, updates=340)
        for name, params in (
            ("기본", (0.07, 0.8)),
            ("질량 160g · 마찰 0.36", (0.16, 0.36)),
            ("질량 39g · 마찰 0.22", (0.039, 0.22)),
        ):
            altered = [replace(room, mass=params[0], friction=params[1]) for room in hold]
            result, _ = trial(model, altered)
            comparisons[f"{label} · {name}"] = result | {
                "training": learning,
                "expert_successes": expert_successes,
            }
    measured(
        "ROBO-06",
        compare(
            comparisons,
            [
                ("Dynamics별 성공률", "success", "ratio"),
                ("놓친 집기", "missed", "회"),
                ("운반 중 낙하", "drops", "회"),
            ],
        ),
        "같은 Pose와 Controller에서 물체 질량·마찰을 고정하거나 바꿔 학습했어요. 평가한 두 변형 조합은 Train 범위 바깥이에요.",
        {"conditions": comparisons, "same_num_train_episodes": len(train)},
    )

    scripted = []
    for j, room in enumerate(train[:40]):
        env = PickPlace(room)
        for _ in range(29):
            env.step(env.expert())
        env.disturb((0.055 if j % 2 == 0 else -0.055, 0.023))
        for _ in range(HORIZON):
            control = env.expert()
            scripted.append((env.features(rgb=True), control))
            env.step(control)
    _, visited = trial(base, train[:40], rgb=True, perturb=True, collect=True)
    assert len(scripted) == len(visited) > 0
    rows = {}
    for label, entries in (("Scripted Recovery", scripted), ("DAgger Recovery", visited)):
        x, y = zip(*entries, strict=True)
        student = copy.deepcopy(base)
        trained = fit(student, cuda(x), cuda(y), 240, loss=mse, seed=767, lr=0.001)
        recovered, _ = trial(student, hold, rgb=True, perturb=True)
        clean, _ = trial(student, hold, rgb=True)
        rows[label] = recovered | {"clean_success": clean["success"], "learning": trained}
    measured(
        "ROBO-07",
        compare(
            rows,
            [
                ("흔들린 뒤 다시 집은 비율", "reacquired", "ratio"),
                ("회복까지 평균 Action", "steps_to_reacquire", "step"),
                ("교란 후 완료율", "success", "ratio"),
                ("정상 상태 완료율", "clean_success", "ratio"),
            ],
        ),
        "양쪽 모두 같은 64×64 RGB Policy에서 시작했어요. MuJoCo 블록을 같은 시점과 거리로 이동시키고 Rollout에서 방문한 상태에 Expert 교정을 붙였어요.",
        {
            "conditions": rows,
            "expert_labels_per_track": len(scripted),
            "disturbance_at_step": 29,
            "xy_disturbance_m": [0.055, 0.023],
        },
    )


def routes(seed, count):
    rng = np.random.default_rng(seed)
    x, y = [], []
    times = np.linspace(0.10, 1.0, CHUNK)
    for i in range(count):
        bx = float(rng.uniform(-0.028, 0.028))
        side = -1 if i % 2 else 1
        gain = float(rng.uniform(0.103, 0.122))
        actual_x = side * gain * np.sin(np.pi * times) + bx * times
        actual_y = -0.15 + 0.23 * times
        actual = np.stack((actual_x, actual_y, np.full(CHUNK, 0.105), np.zeros(CHUNK)), -1)
        x.append([bx / 0.21, 0.08 / 0.21])
        y.append(((actual - OFFSET) / SCALE).flatten())
    return cuda(x), cuda(y)


def gaussian_head(source, target, mode):
    model = mlp(CHUNK * 4 + 3, CHUNK * 4, 881, hidden=128)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    generator = torch.Generator(device=DEVICE).manual_seed(889)
    trace = []
    for i in range(650):
        index = torch.randint(len(source), (96,), device=DEVICE, generator=generator)
        clean = target[index]
        noise = torch.randn(clean.shape, device=DEVICE, generator=generator)
        t = torch.rand((len(clean), 1), device=DEVICE, generator=generator)
        if mode == "Flow Matching":
            state = clean * t + (1 - t) * noise
            label = clean - noise
        else:
            signal = torch.cos(t * 1.48)
            variance = (1 - signal.square()).sqrt()
            state = clean * signal + noise * variance
            label = clean
        opt.zero_grad(set_to_none=True)
        with bf16():
            prediction = model(torch.cat((state, source[index], t), 1))
            loss = mse(prediction, label)
        loss.backward()
        opt.step()
        if i % 50 == 49:
            trace.append(loss.item())
    return model.eval(), trace


@torch.inference_mode()
def denoise(model, condition, noise, mode, steps):
    draw = noise.clone()
    with bf16():
        for i in range(steps):
            t = i / steps if mode == "Flow Matching" else (steps - i) / steps
            step = math.floor(t * steps) / steps
            v = model(
                torch.cat((draw, condition, torch.full((1, 1), step, device=DEVICE)), 1)
            ).float()
            if mode == "Flow Matching":
                draw = draw + v / steps
            else:
                previous = max(0, step - 1 / steps)
                a, b = math.cos(step * 1.48), math.cos(previous * 1.48)
                eps = (draw - a * v) / max(0.0001, math.sqrt(1 - a**2))
                draw = b * v + math.sqrt(1 - b**2) * eps
    return draw.clip(-1.1, 1.1).cpu().numpy().reshape(CHUNK, 4)


def trajectories():
    x, y = routes(810, 700)
    generator = torch.Generator(device=DEVICE).manual_seed(892)
    later, _ = routes(891, 28)
    noise = torch.randn((len(later), CHUNK * 4), device=DEVICE, generator=generator)
    conditions = {}
    for mode in ("Diffusion Policy", "Flow Matching"):
        model, trace = gaussian_head(x, y, mode)
        for nfe in (4, 8):
            cases = []
            lengths = []
            for i, prompt in enumerate(later):
                # The same generated approach is used before the shared grasp-and-place controller.
                act, duration = timed(denoise, model, prompt[None], noise[i : i + 1], mode, nfe)
                bx = float(prompt[0].item()) * 0.21
                room = Scene((bx, 0.08), (0.12, 0.10), (0, -0.15), barrier=True)
                env = PickPlace(room)
                for control in act:
                    env.step(control)
                env.clock = 0
                for _ in range(HORIZON):
                    env.step(env.expert())
                middle = float(act[2:5, 0].mean())
                cases.append((middle < 0, env.success, env.obstacle_contacts > 0))
                lengths.append(duration)
            conditions[f"{mode} · NFE {nfe}"] = {
                "left": sum(c[0] for c in cases) / len(cases),
                "success": sum(c[1] for c in cases) / len(cases),
                "contacts": sum(c[2] for c in cases),
                "p95_ms": float(np.quantile(lengths, 0.95)),
                "training_loss": trace,
            }
    measured(
        "ROBO-04",
        compare(
            conditions,
            [
                ("왼쪽 Approach 비율", "left", "ratio"),
                ("Episode 성공률", "success", "ratio"),
                ("장애물 접촉 Episode", "contacts", "건"),
                ("p95 Chunk 생성 시간", "p95_ms", "ms"),
            ],
        ),
        "같은 8-Step Approach Demonstration과 MLP를 썼어요. Head가 만든 좌우 경로를 MuJoCo에 실행하고 같은 Controller로 나머지 단계를 진행했어요.",
        {
            "conditions": conditions,
            "demonstrations": len(x),
            "eval_episodes_per_condition": len(later),
            "equal_updates_per_head": 650,
            "nfe": [4, 8],
        },
    )


class SkillLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(16, 32)
        self.sequence = nn.GRU(32, 48, batch_first=True)
        self.head = nn.Linear(48, 3)

    def forward(self, tokens):
        hidden, _ = self.sequence(self.words(tokens))
        return self.head(hidden[:, -1])


def skill_context(color, history):
    return [0] * (3 - len(history[-3:])) + [1 + color, 6] + [8 + skill for skill in history[-3:]]


def skills(hold):
    torch.manual_seed(945)
    model = SkillLM().cuda()
    examples = []
    labels = []
    for k in range(500):
        color = k % 4
        path = [0, 1, 2] if k % 5 else [1, 2]
        for i, label in enumerate(path):
            examples.append(skill_context(color, path[:i]))
            labels.append(label)
    fit(model, cuda(examples, torch.long), cuda(labels, torch.long), 200, lr=0.004)
    results = {}
    for mode in ("Language Model", "LM + Affordance"):
        scores = []
        invalid = 0
        failures = [0, 0, 0]
        latencies = []
        for i, scene in enumerate(hold):
            env = PickPlace(scene)
            if i % 3 == 0:
                # Scene starts with the previous skill already complete.
                for _ in range(sum(PHASES[:4])):
                    env.step(env.expert())
            scanned = i % 3 == 1
            history = []
            start = perf_counter()
            for _ in range(3):
                held = env.lifted and env.pose[2] > 0.047
                # The actual controller state determines reachability.
                possible = [not scanned, scanned and not held and env.clock == 0, held]
                with torch.inference_mode(), bf16():
                    logits = model(cuda([skill_context((i + 1) % 4, history)], torch.long)).float()[
                        0
                    ]
                if mode == "LM + Affordance":
                    logits = logits + cuda([0 if can else -10 for can in possible])
                selected = int(logits.argmax())
                history.append(selected)
                if not possible[selected]:
                    invalid += 1
                    failures[selected] += 1
                    continue
                if selected == 0:
                    scanned = True
                elif selected == 1:
                    for _ in range(sum(PHASES[:4])):
                        env.step(env.expert())
                else:
                    for _ in range(HORIZON - env.clock):
                        env.step(env.expert())
                if env.success:
                    break
            scores.append(env.success)
            latencies.append((perf_counter() - start) * 1e3)
        results[mode] = {
            "success": sum(scores) / len(scores),
            "invalid": invalid,
            "mean_ms": float(np.mean(latencies)),
            "failure_by_skill": dict(zip(("inspect", "pick", "place"), failures, strict=True)),
        }
    measured(
        "ROBO-08",
        compare(
            results,
            [
                ("Scene 목표 충족률", "success", "ratio"),
                ("실행 불가능한 Skill 호출", "invalid", "회"),
                ("전체 평균 Latency", "mean_ms", "ms"),
            ],
        ),
        "같은 소형 GRU Language Policy와 MuJoCo Controller를 썼어요. Affordance 점수는 실제 Gripper와 블록 상태에서 정해요.",
        {
            "conditions": results,
            "skill_call_cap": 3,
            "heldout_scenes": len(hold),
            "subgoal_failure_in_evidence": True,
        },
    )


def run():
    check_device()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "pick_place.xml").write_text(SCENE)
    replay()
    train = scenes(427, 110)
    hold = scenes(579, 36, heldout=True)
    calibration = scenes(122, 9, heldout=True)
    write(
        DATA / "mujoco_scene_splits.json",
        {
            "train": [asdict(s) for s in train],
            "holdout": [asdict(s) for s in hold],
            "calibration": [asdict(s) for s in calibration],
        },
    )
    chunk, rgb, train_actions, test_actions = cloning_and_chunks(train, hold, calibration)
    action_tokenizers(chunk, train_actions, test_actions, hold)
    dynamics_and_recovery(rgb, train, hold)
    skills(hold)
    trajectories()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", nargs=2, metavar=("SOURCE", "OUTPUT"))
    args = parser.parse_args()
    if args.replay:
        source, output = args.replay
        write(Path(output), replay_snapshots(source))
    else:
        run()
