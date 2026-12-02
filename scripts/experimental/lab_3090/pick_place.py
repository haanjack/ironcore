"""Small deterministic Cartesian gripper and block scene for the MuJoCo trials."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from common import ROOT, write

SCENE = """
<mujoco model="lab-cartesian-pick-place">
  <compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" cone="elliptic" iterations="80"/>
  <default>
    <joint damping="0.5"/>
    <geom friction="0.8 0.005 0.0002" solref="0.008 1"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="0.35 0.35 0.03"/>
    <geom name="barrier" type="box" pos="0 0 -0.25" size="0.034 0.025 0.095" mass="1"/>
    <body name="carrier" pos="0 0 0">
      <joint name="x" type="slide" axis="1 0 0" range="-0.23 0.23"/>
      <joint name="y" type="slide" axis="0 1 0" range="-0.23 0.23"/>
      <joint name="z" type="slide" axis="0 0 1" range="0.046 0.25"/>
      <geom name="hand" type="box" size="0.018 0.026 0.012" mass="0.16" contype="0" conaffinity="0"/>
      <body name="left" pos="-0.047 0 -0.015">
        <joint name="left_in" type="slide" axis="1 0 0" range="0 0.036"/>
        <geom name="jaw_l" type="box" size="0.007 0.032 0.026" mass="0.035"/>
      </body>
      <body name="right" pos="0.047 0 -0.015">
        <joint name="right_in" type="slide" axis="-1 0 0" range="0 0.036"/>
        <geom name="jaw_r" type="box" size="0.007 0.032 0.026" mass="0.035"/>
      </body>
    </body>
    <body name="block" pos="0 0 0.02">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.019 0.019 0.019" mass="0.07"/>
    </body>
  </worldbody>
  <actuator>
    <position name="sx" joint="x" kp="95" kv="7" ctrlrange="-0.22 0.22"/>
    <position name="sy" joint="y" kp="95" kv="7" ctrlrange="-0.22 0.22"/>
    <position name="sz" joint="z" kp="165" kv="7" ctrlrange="0.046 0.23"/>
    <position name="sl" joint="left_in" kp="340" kv="1.5" ctrlrange="0 0.036" forcerange="-7 7"/>
    <position name="sr" joint="right_in" kp="340" kv="1.5" ctrlrange="0 0.036" forcerange="-7 7"/>
  </actuator>
</mujoco>
"""
SUBSTEPS = 8
CONTROL_DT = 0.004 * SUBSTEPS
PHASES = (10, 9, 7, 10, 12, 9, 13)
HORIZON = sum(PHASES)
SCALE = np.array([0.21, 0.21, 0.12, 0.036], dtype=np.float32)
OFFSET = np.array([0, 0, 0.13, 0], dtype=np.float32)
SNAPSHOT = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class Scene:
    block: tuple[float, float]
    goal: tuple[float, float]
    initial: tuple[float, float]
    mass: float = 0.07
    friction: float = 0.8
    barrier: bool = False


class PickPlace:
    """One episode owns all of its MuJoCo state and contact measurements."""

    def __init__(self, scene):
        self.scene = scene
        self.model = mujoco.MjModel.from_xml_string(SCENE)
        self.data = mujoco.MjData(self.model)
        self.block_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "block")
        self.block_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "block_geom")
        self.barrier_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "barrier")
        self.fingers = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("jaw_l", "jaw_r")
        }
        self.model.body_inertia[self.block_body] *= (
            scene.mass / self.model.body_mass[self.block_body]
        )
        self.model.body_mass[self.block_body] = scene.mass
        self.model.geom_friction[self.block_id, 0] = scene.friction
        for idx in self.fingers:
            self.model.geom_friction[idx, 0] = scene.friction
        if scene.barrier:
            self.model.geom_pos[self.barrier_id] = (0, -0.050, 0.094)
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:3] = (*scene.initial, 0.158 if not scene.barrier else 0.095)
        self.data.qpos[5:12] = (*scene.block, 0.019, 1, 0, 0, 0)
        self.data.ctrl[:3] = self.data.qpos[:3]
        mujoco.mj_forward(self.model, self.data)
        self.clock = 0
        self.lifted = False
        self.drop = False
        self.obstacle_contacts = 0
        self.grasp_contacts = 0

    @property
    def pose(self):
        return self.data.qpos[5:8]

    @property
    def phase(self):
        return int(np.searchsorted(np.cumsum(PHASES)[:-1], self.clock, side="right"))

    @property
    def pose_error(self):
        return float(np.linalg.norm(self.pose[:2] - self.scene.goal))

    @property
    def success(self):
        return bool(self.lifted and self.pose_error < 0.033 and self.pose[2] < 0.056)

    def features(self, rgb=False):
        block = self.pose[:2].copy()
        visible = True
        if rgb:
            image = render_top_down(block, self.data.qpos[:2], self.scene.goal)
            y, x = np.nonzero(image[:, :, 2])
            visible = x.size > 0
            block = np.array([x.mean(), y.mean()]) * (0.5 / 63) - 0.25 if visible else np.zeros(2)
        return np.asarray(
            [
                *(self.data.qpos[:3] / 0.21),
                *(self.data.qvel[:3] * 0.3),
                *(block / 0.21),
                *(np.asarray(self.scene.goal) / 0.21),
                *(self.data.qpos[3:5] / 0.036),
                *(float(self.phase == phase) for phase in range(7)),
                self.clock / HORIZON,
                float(visible),
            ],
            dtype=np.float32,
        )

    def expert(self):
        phase = self.phase
        if phase <= 2:
            xy = self.pose[:2]
        elif phase == 3:
            # Keep the lift above the block until it clears the table.
            xy = self.pose[:2]
        else:
            xy = self.scene.goal
        z = (0.162, 0.053, 0.053, 0.158, 0.158, 0.060, 0.081)[phase]
        grip = 0.035 if 2 <= phase <= 5 else 0.0
        return ((np.asarray([*xy, z, grip], dtype=np.float32) - OFFSET) / SCALE).clip(-1.2, 1.2)

    def contacts(self):
        return tuple(sorted(tuple(sorted((int(c.geom1), int(c.geom2)))) for c in self.data.contact))

    def step(self, normalized_action):
        action = np.asarray(normalized_action) * SCALE + OFFSET
        if not np.isfinite(action).all():
            raise ValueError("A MuJoCo control action must be finite")
        self.data.ctrl[:] = action[[0, 1, 2, 3, 3]]
        self.data.ctrl[:] = np.clip(
            self.data.ctrl, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
        )
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            pairs = self.contacts()
            self.obstacle_contacts += int(any(self.barrier_id in pair for pair in pairs))
            self.grasp_contacts += int(
                any(self.block_id in pair and self.fingers.intersection(pair) for pair in pairs)
            )
        self.lifted |= bool(self.pose[2] > 0.057)
        self.drop |= bool(self.lifted and self.phase in (3, 4) and self.pose[2] < 0.026)
        self.clock += 1

    def disturb(self, delta):
        self.data.qpos[5] += delta[0]
        self.data.qpos[6] += delta[1]
        self.data.qpos[7] = max(0.020, self.data.qpos[7])
        mujoco.mj_forward(self.model, self.data)
        self.clock = 0
        self.lifted = False

    def snapshot(self):
        values = np.empty(mujoco.mj_stateSize(self.model, SNAPSHOT))
        mujoco.mj_getState(self.model, self.data, values, SNAPSHOT)
        return values.tolist()

    def restore(self, values, clock, lifted, drop):
        mujoco.mj_setState(self.model, self.data, np.asarray(values, dtype=np.float64), SNAPSHOT)
        mujoco.mj_forward(self.model, self.data)
        self.clock = clock
        self.lifted = lifted
        self.drop = drop


def render_top_down(block, gripper, goal):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    for channel, position in enumerate((gripper, goal, block)):
        x, y = np.rint((np.asarray(position) + 0.25) * 126).astype(int)
        top, bottom = np.clip((y - 2, y + 3), 0, 64)
        left, right = np.clip((x - 2, x + 3), 0, 64)
        image[top:bottom, left:right, channel] = 255
    return image


def scenes(seed, count, heldout=False, *, randomize=False, shifts=False):
    rng = np.random.default_rng(seed)
    output = []
    seen = set()
    while len(output) < count:
        ix, iy, jx, jy = map(int, rng.integers(0, 15, size=4))
        if ((ix + 2 * iy + jx + 3 * jy) % 5 == 0) != heldout:
            continue
        key = ix, iy, jx, jy
        if key in seen:
            continue
        seen.add(key)
        at = tuple(np.asarray((ix, iy)) * 0.014 - 0.098)
        target = tuple(np.asarray((jx, jy)) * 0.014 - 0.098)
        if np.linalg.norm(np.asarray(at) - target) < 0.064:
            continue
        mass, friction = (0.07, 0.8)
        if randomize:
            mass, friction = float(rng.uniform(0.035, 0.13)), float(rng.uniform(0.35, 1.15))
        if shifts:
            mass, friction = (0.16, 0.36) if len(output) % 2 == 0 else (0.039, 0.22)
        start = tuple(rng.uniform(-0.12, 0.12, size=2))
        output.append(Scene(at, target, start, mass, friction))
    return output


def rollout_expert(scene):
    env = PickPlace(scene)
    trace = []
    for _ in range(HORIZON):
        action = env.expert()
        trace.append((env.features(), env.features(rgb=True), action))
        env.step(action)
    return env, trace


def test_scene():
    rows = []
    for scene in scenes(15, 12, heldout=True):
        env, trace = rollout_expert(scene)
        rows.append(
            {
                "success": env.success,
                "lift": env.lifted,
                "error": env.pose_error,
                "contacts": env.grasp_contacts,
                "position": env.pose.tolist(),
            }
        )
    print(
        {
            "mujoco": mujoco.__version__,
            "episodes": len(rows),
            "success": sum(r["success"] for r in rows),
            "lift": sum(r["lift"] for r in rows),
            "example": rows[0],
        },
        flush=True,
    )
    write(ROOT / "controller-smoke.json", rows)
    assert sum(r["success"] for r in rows) >= 9


if __name__ == "__main__":
    test_scene()
