"""Fauna Sprout (27 joints) for the hand tracking task (blinkmimic.hands).

The robot model, the DC motor actuators and the default pose come from the sprout_tests repository
(``sprout_tests.robot``), so both repositories simulate the same robot. The actuators have no command delay here:
``TrackingSim.reset_masked`` does not support delays. The action scales are those of the track-v9 tracker: 0.25 rad
for the waist and the legs, 0.5 rad for the arms, and 0 for the neck and the fingers, which keep their default targets.
"""

from __future__ import annotations

import os
import sys
from functools import partial

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SPROUT_TESTS = os.environ.get("SPROUT_TESTS", os.path.join(os.path.dirname(REPO), "sprout_tests"))
if os.path.join(SPROUT_TESTS, "src") not in sys.path:
    sys.path.insert(0, os.path.join(SPROUT_TESTS, "src"))

from sprout_tests.robot import DEFAULT_POSE, SPROUT_XML, get_spec, get_sprout_cfg  # noqa: E402

from blinkmimic.dr import DomainRandCfg  # noqa: E402
from blinkmimic.robot import RobotSpec  # noqa: E402

# The model joint order (the MJCF order, as the simulator and the clips use it).
JOINT_NAMES = (
    "waist_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_joint",
    "neck_yaw_joint", "neck_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_gripper_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_gripper_joint",
)  # fmt: skip

# The root first; the hand reward needs the feet (stance frame) and the gripper links (tips).
TRACKED_BODIES = ("torso_link", "left_foot_link", "right_foot_link", "left_gripper_lower_link", "right_gripper_lower_link")


def action_scale(name: str) -> float:
    if name.startswith("neck") or "gripper" in name:
        return 0.0
    if any(part in name for part in ("shoulder", "elbow", "wrist")):
        return 0.5
    return 0.25


def get_robot_cfg():
    cfg = get_sprout_cfg(delay_steps=(0, 0))
    cfg.spec_fn = partial(get_spec, jaw_pads=True)
    return cfg


def _unused_motion_loader(path: str):
    raise NotImplementedError("Sprout has no motion clips: use --task hands --clips <file>")


SPEC = RobotSpec(
    name="sprout",
    mjcf_path=str(SPROUT_XML),
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=dict(DEFAULT_POSE),
    action_scale={name: action_scale(name) for name in JOINT_NAMES},
    com_body="torso_link",
    com_range=((-0.02, 0.02), (-0.02, 0.02), (-0.02, 0.02)),
    robot_cfg=get_robot_cfg,
    motion_dir="",
    motion_glob="",
    load_motion=_unused_motion_loader,
    # The clips stand on both feet: small reset offsets keep the feet on the floor.
    dr=DomainRandCfg(
        friction_range=(0.4, 1.2),
        reset_pos=(0.02, 0.02, 0.005),
        reset_rot=(0.03, 0.03, 0.05),
        reset_lin_vel=(0.1, 0.1, 0.05),
        reset_ang_vel=(0.1, 0.1, 0.1),
        reset_joint_pos=0.03,
    ),
)
