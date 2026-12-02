"""blinkmimic.sprout_full with a new finger target every 1 to 4 s during the episode, as the random_fingers event of
track-v9."""

from __future__ import annotations

import dataclasses

from blinkmimic.sprout_full.sprout_full_constants import SPEC as BASE

SPEC = dataclasses.replace(BASE, name="sprout_full2", dr=dataclasses.replace(BASE.dr, finger_interval_s=(1.0, 4.0)))
