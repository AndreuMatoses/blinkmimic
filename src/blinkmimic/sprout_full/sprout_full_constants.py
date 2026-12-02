"""Sprout for hand tracking with the randomization of blinkmimic.sprout_dr, plus two terms of track-v9:

- a payload of 0 to 0.5 kg at the center of mass of each gripper link (a held object), for each episode;
- outside finger targets for each episode: an opening of -0.1 to 1.3 rad, or closed in 30% of the episodes (the
  random_fingers event of track-v9 changes them every 1 to 4 s; here they change at episode starts only).
"""

from __future__ import annotations

import dataclasses

from blinkmimic.sprout_dr.sprout_dr_constants import SPEC as BASE

SPEC = dataclasses.replace(
    BASE,
    name="sprout_full",
    dr=dataclasses.replace(
        BASE.dr,
        payload_bodies=("left_gripper_lower_link", "right_gripper_lower_link"),
        payload_range=(0.0, 0.5),
        finger_joints=("left_gripper_joint", "right_gripper_joint"),
        finger_open_range=(-0.1, 1.3),
        finger_closed_fraction=0.3,
    ),
)
