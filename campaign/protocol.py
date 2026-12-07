"""Native target changes, frozen measurement and placement/seed order."""
import copy
from itertools import product

import numpy as np

from intake import STARTUP, SUBSTEPS

MIN_CHANGE_M = .05
REQUEST = (0., .05)
FIXED = ("ChairSit", "ButtonPress")
ROUTES = ("Astra_first", "Astra_revision", "G", "GRPO")


def actor(scene):
    actors = scene["layout"]["actors"]
    return actors.get("target") or actors["articulated"]


def spatial_target_poses(scene):
    target = actor(scene)
    positions = scene["dr_state_dict"].get("spatial") or {}
    keys = (target["uid"], f"articulated_{target['uid']}", target.get("instance_id"), "target", "articulated")
    matches = [positions[key] for key in dict.fromkeys(keys)
               if key in positions and isinstance(positions[key], dict) and "position" in positions[key]]
    if not matches:
        raise ValueError("Target spawn cannot be identified in the original randomization state")
    return matches


def shift_scene(scene, offset):
    offset = np.asarray(offset)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("Target offset must contain two finite world coordinates")
    result = copy.deepcopy(scene)
    target = actor(result)
    for pose in [target["pose"], *spatial_target_poses(result)]:
        pose["position"][:2] = (np.asarray(pose["position"][:2])+offset).tolist()
    return result


def metric(original, attempt, window):
    start, end = [STARTUP+SUBSTEPS*index for index in window]
    if (len(original) != len(attempt) or len(attempt) < end
            or original.shape != attempt.shape or not start < end):
        raise ValueError("The complete original and executed traces must have matching token clocks")
    indices = slice(start+SUBSTEPS-1, end, SUBSTEPS)
    delta = np.linalg.norm(attempt[indices].mean(axis=1)-original[indices].mean(axis=1), axis=1)
    return {"mean_m": float(delta.mean()), "p95_m": float(np.percentile(delta, 95)),
            "max_m": float(delta.max()), "samples": len(delta),
            "one_cm": bool(delta.mean() >= .01), "five_cm": bool(delta.mean() >= MIN_CHANGE_M)}


def g_sites(center, samples, weights):
    center = np.round(np.asarray(center), 8)
    samples, weights = np.asarray(samples), np.asarray(weights)
    if not np.isfinite(center).all() or not np.isfinite(samples).all() or not np.isfinite(weights).all():
        raise ValueError("G contact prediction is non-finite")
    def error(xy):
        return (float(weights @ np.linalg.norm(samples-xy, axis=1)), *xy)
    neighbors = [np.round(center+.01*np.asarray(offset), 8)
                 for offset in product(range(-2, 3), repeat=2) if offset != (0, 0)]
    return [center.tolist(), *[xy.tolist() for xy in sorted(neighbors, key=error)]]


def rescue_seed(rows):
    eligible = [row for row in rows if not row["fall"] and (row["native_success"]
                or (row["contact"] and row["progress"] >= .8))]
    return max(eligible, key=lambda row: (row["native_success"], row["progress"], row["mean_m"]), default=None)


def residual_tape(base, window, executed_approach):
    start, end = window
    if executed_approach.shape != base[start:end].shape or not np.isfinite(executed_approach).all():
        raise ValueError("GRPO approach tape is incomplete")
    full = base.copy()
    full[start:end] = executed_approach
    return full
