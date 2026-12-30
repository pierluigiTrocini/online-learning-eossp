"""BSK-RL satellite class used by eosol (observation and action specs).

Action indices (per satellite): 0 = Charge, 1 = Downlink, 2 + k = Image the k-th upcoming
unimaged target, k < ``n_ahead_image``.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from bsk_rl import act, obs, sats
from bsk_rl.sim import dyn, fsw

ACTION_CHARGE = 0
ACTION_DOWNLINK = 1
ACTION_IMAGE_OFFSET = 2

#: [s] duration of the Charge and Downlink actions before the satellite asks for a new task.
CHARGE_DURATION_S = 60.0
DOWNLINK_DURATION_S = 60.0


def make_satellite_class(n_ahead_image: int, timed: bool = False) -> type[sats.ImagingSatellite]:
    """Agile imaging satellite with ground-station downlink, battery and eclipse.

    The class is built per scenario because ``n_ahead_image`` fixes the action space.

    Args:
        n_ahead_image: Number of upcoming targets of the Image action.
        timed: Actions carry a time, as joint plans need: duration for Charge and Downlink,
            offset of the acquisition for Image (whose target is given by object).
    """

    class EOSatellite(sats.ImagingSatellite):
        """Agile EO satellite: steering imager FSW, ground-station dynamics."""

        dyn_type = dyn.GroundStationDynModel
        fsw_type = fsw.SteeringImagerFSWModel
        observation_spec: ClassVar[list] = [
            obs.SatProperties(
                dict(prop="storage_level_fraction"),
                dict(prop="battery_charge_fraction"),
            ),
            obs.OpportunityProperties(
                dict(prop="priority"),
                dict(prop="opportunity_open", norm=5700.0),
                n_ahead_observe=n_ahead_image,
            ),
            obs.Time(),
        ]
        action_spec: ClassVar[list] = [
            act.Charge(duration=None if timed else CHARGE_DURATION_S, hybrid=timed),
            act.Downlink(duration=None if timed else DOWNLINK_DURATION_S, hybrid=timed),
            act.Image(n_ahead_image=n_ahead_image, hybrid=timed),
        ]

        def set_action(self, action) -> None:
            """BSK-RL ignores a second Image command in a row on the same target; a timed one
            is a new observation, so the previous action is forgotten."""
            if timed:
                self.action_builder.prev_action_key = None
            super().set_action(action)

    return EOSatellite


def image_tolerance_s(observation_s: float) -> tuple[float, float]:
    """Time accepted by the instrument before and after t_p; the image always ends within d_p."""
    return 0.5, float(np.clip(observation_s - 3.0, 1.0, 5.0))


def opportunity_object_id(opportunity: dict) -> str:
    """Stable id of the object of a BSK-RL opportunity: target id or ground-station name."""
    obj = opportunity["object"]
    if opportunity["type"] == "ground_station":
        return str(obj).removeprefix("GroundStation")  # BSK-RL ModelTag = "GroundStation" + name
    return obj.name


def in_eclipse(satellite) -> bool:
    """True when the satellite is in Earth's shadow (Basilisk shadow factor < 0.5)."""
    d = satellite.dynamics
    msg = d.world.eclipseObject.eclipseOutMsgs[d.eclipse_index].read()
    return bool(msg.shadowFactor < 0.5)
