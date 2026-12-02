"""BSK-RL satellite class used by eosol (observation and action specs).

Action indices (per satellite): 0 = Charge, 1 = Downlink, 2 + k = Image the k-th upcoming
unimaged target, k < ``n_ahead_image``.
"""

from __future__ import annotations

from typing import ClassVar

from bsk_rl import act, obs, sats
from bsk_rl.sim import dyn, fsw

ACTION_CHARGE = 0
ACTION_DOWNLINK = 1
ACTION_IMAGE_OFFSET = 2

#: [s] duration of the Charge and Downlink actions before the satellite asks for a new task.
CHARGE_DURATION_S = 60.0
DOWNLINK_DURATION_S = 60.0


def make_satellite_class(n_ahead_image: int) -> type[sats.ImagingSatellite]:
    """Agile imaging satellite with ground-station downlink, battery and eclipse.

    The class is built per scenario because ``n_ahead_image`` fixes the action space.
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
            act.Charge(duration=CHARGE_DURATION_S),
            act.Downlink(duration=DOWNLINK_DURATION_S),
            act.Image(n_ahead_image=n_ahead_image),
        ]

    return EOSatellite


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
