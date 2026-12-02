"""Evaluate Sprout hand tracking checkpoints (--task hands) on held-out clips of sprout_tests/scripts/record_hand_clips.py.

Each clip plays once from its first frame (the start of the settle phase), with no randomization and no noise. A clip
fails when the training termination triggers (a fall, or a foot 10 cm from its clip position). The hand errors count the frames after TRACK_SECONDS (the end
of the blend from the start pose to the trajectory) of the clips without a fall. The PPO tracker track-v9 made the
clips, and its own hand position error on the same frames is in the clip file, so the report shows both.

    PYTHONPATH=src uv run python tools/eval_hands.py --run_dir logs/sprout_hands --clips <hand_clips_holdout.npz>
    PYTHONPATH=src uv run python tools/eval_hands.py --ckpt logs/sprout_hands/ckpt_003500.pt --clips <file>
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.hands import HandClipLib, HandMDP
from blinkmimic.kinematics import Kinematics
from blinkmimic.motion import CONTROL_DT
from blinkmimic.networks import Policy, policy_kwargs
from blinkmimic.robot import get_robot

TRACK_SECONDS = 2.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--clips", type=str, required=True)
    parser.add_argument("--every", type=int, default=1)
    args = parser.parse_args()

    dev = "cuda:0"
    robot = get_robot("sprout")
    kin = Kinematics(robot, dev)
    lib = HandClipLib(args.clips, robot, dev, kin=kin)
    mdp = HandMDP(kin, lib, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot)
    count = len(lib.names)
    env = TrackingSim(make_sim(robot), count, robot, lib, mdp, dev, eval_mode=True)
    track_from = round(TRACK_SECONDS / CONTROL_DT)
    length = int(lib.clip_len[0])
    baseline = lib.recorded_error.view(count, length, 2)[:, track_from:].mean().item()
    print(f"{count} held-out clips; track-v9 hand position error on them: {100 * baseline:.2f} cm")

    ckpts = [args.ckpt] if args.ckpt else sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[:: args.every]
    rows = []
    for path in ckpts:
        ck = torch.load(path, map_location=dev, weights_only=False)
        result = evaluate(env, lib, mdp, robot, ck, track_from, dev)
        minutes = ck.get("wall_time", float("nan")) / 60
        rows.append((ck.get("iteration", -1), minutes, *result))
        print(f"iteration {rows[-1][0]:5d} ({minutes:5.1f} min): falls {result[0]}/{count}, hand position error "
              f"{100 * result[1]:.2f} cm (p95 {100 * result[2]:.2f}), orientation error {np.degrees(result[3]):.1f} deg", flush=True)
    if args.run_dir and not args.ckpt:
        with open(os.path.join(args.run_dir, "eval_hands.csv"), "w") as out:
            out.write("iteration,train_minutes,falls,pos_error_m,pos_error_p95_m,ori_error_rad\n")
            for row in rows:
                out.write(",".join(str(value) for value in row) + "\n")


@torch.no_grad()
def evaluate(env, lib, mdp, robot, ck, track_from, dev):
    a_ = ck["args"]
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
    pi = Policy(mdp.obs_dim, lib.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
                dec_hidden=widths("dec_hidden", "2048,1024,512,256"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(ck["pi"])
    pi.eval()
    count = env.N
    ids = torch.arange(count, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, lib.clip_start.clone())
    clip_end = lib.clip_end
    hist = None
    pos, ori = [], []
    step = 0
    while not bool(env.done_eval.all()):
        o = env.observe()
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        alive = ~env.done_eval.clone()
        out = env.step(pi(hist, lib.goal(env.f, K)))
        if step >= track_from:
            pos.append(torch.where(alive, out["terms"]["e_body_pos"], torch.nan))
            ori.append(torch.where(alive, out["terms"]["e_body_ori"], torch.nan))
        env.f = torch.minimum(env.f, clip_end - 1)
        step += 1
    kept = ~env.failed_eval
    pos = torch.stack(pos, 1)[kept]
    ori = torch.stack(ori, 1)[kept]
    pos, ori = pos[~pos.isnan()], ori[~ori.isnan()]
    if pos.numel() == 0:  # every clip fell
        return int(env.failed_eval.sum()), float("nan"), float("nan"), float("nan")
    return int(env.failed_eval.sum()), pos.mean().item(), pos.quantile(0.95).item(), ori.mean().item()


if __name__ == "__main__":
    main()
