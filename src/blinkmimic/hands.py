"""Hand pose tracking on Sprout: the target library and the MDP, with the interfaces of MotionLib and MDP.

The clips come from ``scripts/record_hand_clips.py`` of sprout_tests: runs of the PPO tracker track-v9 on hand target
trajectories. A clip holds the robot state at 50 Hz (for resets in the middle of a trajectory) and the hand targets:
the positions and orientations of both gripper tips in the stance frame, which the feet define. The policy goal is
the hand targets only, 1, 10 and 25 frames ahead (0.02, 0.2 and 0.5 s), as the targets now, in 0.2 s and in 0.5 s
of track-v9. The recorded robot states never enter the goal or the reward.

The hand poses come from the differentiable forward kinematics of the state, so the same reward labels simulator and
world-model transitions. The reward terms follow track-v9 (two position and two orientation terms, an upright torso,
still feet), with fixed widths in place of its curriculum. The largest step reward is 5 * dt, the MAX_STEP_REWARD of
the motion task, so the return normalization of the trainer stays valid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .kinematics import Kinematics
from .mdp import invariant_features
from .motion import BIN_FRAMES, CONTROL_DT
from .robot import RobotSpec
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, rot_angle_sq

LOOKAHEAD = (1, 10, 25)  # goal frames after the current frame
GRIPPER_TIPS = {  # tip offsets on the gripper links (GRIPPER_SITES of sprout_tests.robot, fauna-lab model frames)
    "left_gripper_lower_link": (-0.0216, 0.141705, -0.015811),
    "right_gripper_lower_link": (-0.0215, -0.141705, -0.015811),
}
STANCE_POINTS = ("left_toe_link", "left_heel_link", "right_toe_link", "right_heel_link", "left_sole_link", "right_sole_link")


class HandClipLib:
    """Recorded clips as one frame axis, with the clip and bin bookkeeping of MotionLib."""

    def __init__(self, path: str, robot: RobotSpec, device: str, kin: Kinematics | None = None):
        data = np.load(path)
        if tuple(str(name) for name in data["joint_names"]) != tuple(robot.joint_names):
            raise ValueError(f"the joint order of {path} differs from the robot")
        if not math.isclose(float(data["dt"]), CONTROL_DT):
            raise ValueError(f"clip dt {float(data['dt'])} differs from {CONTROL_DT}")
        count, length = data["root_pos"].shape[:2]
        flat = lambda key: torch.tensor(data[key].reshape(count * length, *data[key].shape[2:]), dtype=torch.float32, device=device)  # noqa: E731
        self.device = device
        self.names = [f"trajectory{int(index)}" for index in data["trajectory_ids"]]
        self.root_p, self.root_R = flat("root_pos"), quat_to_mat(flat("root_quat"))
        self.root_v, self.root_w = flat("root_lin_vel"), flat("root_ang_vel")
        self.q, self.qd = flat("joint_pos"), flat("joint_vel")
        self.target_p, self.target_R = flat("target_pos"), quat_to_mat(flat("target_quat"))  # (F, 2, 3), (F, 2, 3, 3)
        self.recorded_error = flat("pos_error")  # the hand position errors of track-v9 (F, 2)
        self.num_frames = count * length
        self.clip_len = torch.full((count,), length, dtype=torch.long, device=device)
        self.clip_start = torch.arange(count, device=device) * length
        self.clip_end = self.clip_start + length - 1
        self.clip_id = torch.arange(count, device=device).repeat_interleave(length)
        bins_per_clip = math.ceil(length / BIN_FRAMES)
        self.bin_clip = torch.arange(count, device=device).repeat_interleave(bins_per_clip)
        offsets = torch.arange(bins_per_clip, device=device) * BIN_FRAMES
        self.bin_start = (self.clip_start.unsqueeze(1) + offsets).flatten()
        self.num_bins = count * bins_per_clip
        within = torch.arange(length, device=device) // BIN_FRAMES
        self.frame_bin = (torch.arange(count, device=device).unsqueeze(1) * bins_per_clip + within).flatten()
        self.lookahead = torch.tensor(LOOKAHEAD, device=device)
        # The feet stay in place in the clips (track-v9 ends an episode when a foot moves 10 cm). Their positions in each
        # frame are the anchor of the foot termination of HandMDP.
        self.foot_p = None
        if kin is not None:
            feet = [list(robot.tracked_bodies).index(name) for name in ("left_foot_link", "right_foot_link")]
            parts = []
            with torch.no_grad():
                for start in range(0, self.num_frames, 65536):
                    end = min(start + 65536, self.num_frames)
                    bp = kin.forward(self.root_p[start:end], self.root_R[start:end], self.root_v[start:end], self.root_w[start:end],
                                     self.q[start:end], self.qd[start:end])[0]  # fmt: skip
                    parts.append(bp[:, feet])
            self.foot_p = torch.cat(parts)  # (F, 2, 3)

    def goal_dim(self, K: int) -> int:
        del K
        return len(LOOKAHEAD) * 2 * (3 + 6)

    def future_frames(self, f: torch.Tensor) -> torch.Tensor:
        end = self.clip_end[self.clip_id[f]]
        return torch.minimum(f.unsqueeze(-1) + self.lookahead, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """The hand targets at the LOOKAHEAD frames: positions and 6D orientations of both tips in the stance frame."""
        del K
        future = self.future_frames(f)  # (B, L)
        feats = torch.cat((self.target_p[future], mat_to_6d(self.target_R[future])), -1)  # (B, L, 2, 9)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


@dataclass(frozen=True)
class HandRewardCfg:
    position_stds: tuple[float, float] = (0.3, 0.05)  # m
    position_weights: tuple[float, float] = (1.0, 1.5)
    orientation_stds: tuple[float, float] = (1.0, 0.3)  # rad
    orientation_weights: tuple[float, float] = (0.5, 1.0)
    upright_weight: float = 0.5
    feet_still_weight: float = 0.5
    w_action_rate: float = -0.02
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    fall_tilt: float = math.radians(50.0)
    fall_height: float = 0.4  # m, torso height
    foot_moved: float = 0.1  # m, a foot this far from its clip position ends the episode (needs HandClipLib.foot_p)


class HandMDP:
    """Observation, reward and termination of hand tracking; the methods and fields that the trainer uses of MDP."""

    def __init__(self, kin: Kinematics, motion: HandClipLib, default_q: torch.Tensor, xi_dim: int, robot: RobotSpec,
                 cfg: HandRewardCfg = HandRewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        device = default_q.device
        J = default_q.shape[0]
        self.num_j, self.xi_dim = J, xi_dim
        self.feet: list[int] = []  # no contact reward
        tracked = list(robot.tracked_bodies)
        self.foot_index = [tracked.index("left_foot_link"), tracked.index("right_foot_link")]
        self.hand_index = [tracked.index(name) for name in GRIPPER_TIPS]
        model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        offsets, parents = [], []
        for name in STANCE_POINTS:
            body = model.body(name)
            parent = model.body(int(model.body_parentid[body.id])).name
            parents.append(tracked.index(parent))
            offsets.append(model.body_pos[body.id].copy())
        self.stance_parent = parents
        self.stance_offset = torch.tensor(np.array(offsets), dtype=torch.float32, device=device)  # (6, 3)
        self.tip_offset = torch.tensor(list(GRIPPER_TIPS.values()), dtype=torch.float32, device=device)  # (2, 3)
        # observation: q - q0 - offset, qd, angular velocity, gravity, previous action, hand positions, 6D orientations
        self.obs_dim = 3 * J + 6 + 6 + 12
        noise = [0.01] * J + [1.5] * J + [0.2] * 3 + [0.05] * 3 + [0.0] * J + [0.005] * 6 + [0.0] * 12
        self.obs_noise = torch.tensor(noise, device=device)
        # critic: hand position errors (6), orientation errors as 6D (12), foot velocities (6), sim context
        self.critic_extra = 6 + 12 + 6 + xi_dim

    # ---------------- kinematics ----------------
    def hands(self, S):
        """Tip positions (..., 2, 3) and orientations (..., 2, 3, 3) in the stance frame, and foot velocities (..., 2, 3)."""
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        points = torch.stack(
            [bp[..., j, :] + mv3(bR[..., j, :, :], self.stance_offset[i]) for i, j in enumerate(self.stance_parent)], -2
        )
        left_toe, left_heel, right_toe, right_heel, left_sole, right_sole = points.unbind(-2)
        forward = left_toe - left_heel + right_toe - right_heel
        forward = forward / forward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        up = torch.cross(forward, left_sole - right_sole, dim=-1)
        up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        stance_R = torch.stack((forward, torch.cross(up, forward, dim=-1), up), -1)  # columns: x, y, z of the frame
        origin = 0.5 * (left_sole + right_sole)
        hand_p, hand_R = bp[..., self.hand_index, :], bR[..., self.hand_index, :, :]
        tips = hand_p + mv3(hand_R, self.tip_offset)
        stance_T = stance_R.transpose(-1, -2).unsqueeze(-3)
        tip_p = mv3(stance_T, tips - origin.unsqueeze(-2))
        tip_R = mm3(stance_T, hand_R)
        return tip_p, tip_R, bv[..., self.foot_index, :], bw[..., self.foot_index, :]

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        del f
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]
        tip_p, tip_R, _, _ = self.hands(S)
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, tip_p.flatten(-2), mat_to_6d(tip_R).flatten(-2)), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        del w_contact
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        tip_p, tip_R, foot_v, foot_w = self.hands(S)
        d2 = ((tip_p - m.target_p[f]) ** 2).sum(-1)  # (B, 2)
        a2 = rot_angle_sq(tip_R, m.target_R[f])  # (B, 2)
        r_pos = sum(weight * torch.exp(-d2 / std**2).mean(-1) for weight, std in zip(c.position_weights, c.position_stds))
        r_ori = sum(weight * torch.exp(-a2 / std**2).mean(-1) for weight, std in zip(c.orientation_weights, c.orientation_stds))
        g_xy = (R[..., 2, :2] ** 2).sum(-1)  # the horizontal part of the gravity direction in the torso frame
        r_upright = c.upright_weight * torch.exp(-g_xy / 0.2)
        still = (foot_v**2).sum((-1, -2)) + 0.1 * (foot_w**2).sum((-1, -2))
        r_feet = c.feet_still_weight * torch.exp(-still / 0.05)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r_track = r_pos + r_ori + r_upright + r_feet
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": d2.sqrt().mean(-1),  # the hand position error (m), under the name the trainer logs
                "e_body_ori": a2.sqrt().mean(-1),
                "e_root_pos": still,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def foot_distance(self, S, f) -> torch.Tensor | None:
        """The distance of each foot from its position in the clip (..., 2), or None without clip foot positions."""
        if self.motion is None or getattr(self.motion, "foot_p", None) is None:
            return None
        bp = self.kin.forward(*S)[0]
        return (bp[..., self.foot_index, :] - self.motion.foot_p[f]).norm(dim=-1)

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        done = (R[..., 2, 2] < math.cos(self.cfg.fall_tilt)) | (p[..., 2] < self.cfg.fall_height)
        distance = self.foot_distance(S, f)
        if distance is not None:
            done = done | (distance > self.cfg.foot_moved).any(-1)
        return done

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, tf: float = 0.01) -> torch.Tensor:
        p, R = S[0], S[1]
        alive = (1 - torch.sigmoid((math.cos(self.cfg.fall_tilt) - R[..., 2, 2]) / tt)) * (
            1 - torch.sigmoid((self.cfg.fall_height - p[..., 2]) / tz)
        )
        distance = self.foot_distance(S, f)
        if distance is not None:
            alive = alive * (1 - torch.sigmoid((distance - self.cfg.foot_moved) / tf)).prod(-1)
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        m = self.motion
        tip_p, tip_R, foot_v, _ = self.hands(S)
        e_pos = (m.target_p[f] - tip_p).flatten(-2)
        e_rot = mat_to_6d(mm3(tip_R.transpose(-1, -2), m.target_R[f])).flatten(-2)
        return torch.cat((invariant_features(S), e_pos, e_rot, foot_v.flatten(-2), xi), -1)
