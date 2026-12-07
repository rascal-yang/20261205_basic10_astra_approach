"""Common measured-motion threshold for the Basic 10 experiment."""
from math import isfinite

MIN_CHANGE_M = .05


def meets_motion_gate(change_m):
    return change_m is not None and isfinite(change_m) and change_m >= MIN_CHANGE_M
