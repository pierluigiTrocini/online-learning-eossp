"""Scenario epoch: the UTC string given to Basilisk, parsed for the Sun position and the RAAN."""

from __future__ import annotations

from datetime import datetime


def parse_epoch(epoch_utc: str) -> datetime:
    """Parse the Basilisk epoch format, e.g. ``"2021 JUN 21 00:00:00.000 (UTC)"``.

    Fractional seconds and the ``(UTC)`` suffix are optional.

    Raises:
        ValueError: The string has another format, or it is not a valid date.
    """
    text = epoch_utc.strip().removesuffix("(UTC)").strip()
    seconds = "%S.%f" if "." in text else "%S"
    try:
        return datetime.strptime(text, f"%Y %b %d %H:%M:{seconds}")
    except ValueError:
        raise ValueError(f'invalid epoch {epoch_utc!r}: expected e.g. "2021 JUN 21 00:00:00.000 (UTC)"') from None
