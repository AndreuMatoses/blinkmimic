"""Sprout for hand tracking with more of the track-v9 training randomization.

Added to blinkmimic.sprout: command delays of 2 to 4 physics steps (10 to 20 ms at the 5 ms step of BlinkMimic; the
world model then also gets the previous action), pushes as in track-v9 (root velocity kicks every 3 to 6 s), and motor
gain scales of 0.9 to 1.1 for each episode. These need the eager collection path: no --reset_masked, no --collect_graph.
"""

from __future__ import annotations

import dataclasses
from functools import partial

from blinkmimic.sprout.sprout_constants import SPEC as BASE
from sprout_tests.robot import ACTUATOR_GROUPS, get_spec, get_sprout_cfg

DELAY_STEPS = (2, 4)


def get_robot_cfg():
    cfg = get_sprout_cfg(delay_steps=DELAY_STEPS)
    cfg.spec_fn = partial(get_spec, jaw_pads=True)
    return cfg


SPEC = dataclasses.replace(
    BASE,
    name="sprout_dr",
    robot_cfg=get_robot_cfg,
    dr=dataclasses.replace(
        BASE.dr,
        push_interval_s=(3.0, 6.0),
        push_velocity=(0.15, 0.15, 0.0, 0.2, 0.2, 0.0),
        pd_gain_scale=((tuple(range(len(ACTUATOR_GROUPS))), (0.9, 1.1), (0.9, 1.1)),),  # the mjlab actuators: one for each motor group
    ),
)
