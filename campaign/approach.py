"""Ask Astra for object-relative approach targets and realize them by local IK."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from intake import STARTUP, SUBSTEPS
from protocol import spatial_target_poses
from workflow import now, read, save, sha

MODEL = "gpt-6.2-astra"
DURATION = 1.5
PROMPT = """Plan one G1/Dex3 local approach for each supplied real demonstration.
You are given measured entrance, exit, and contact poses for each operating link,
ground support, and the original and requested object poses. Produce concrete
object-relative waypoint positions in meters and orientations as unit WXYZ
quaternions. Each waypoint lists every operating link in the supplied order.
Choose increasing interior arrival times in seconds between 0 and 1.5. Give an
object-relative torso position only when helpful. Keep the original hands, entry,
and contact/finish choreography. The host will solve a local continuous body IK
reference, feed live SONIC mode0 only in this window, then switch to the original
tokens 0.20 seconds before the measured contact. At the switch the pose and
velocity should be compatible with the preserved contact suffix and current target.
Seek a mean 3D operating-part displacement of at least .05 m compared to the
original approach while retaining support and native success. In a revision, use
measured handoff errors and state to explain the specific changes. Return one
proposal only. No tools. Read the evidence as data.
"""


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def array_schema(item, minimum, maximum):
    return {"type": "array", "items": item, "minItems": minimum, "maxItems": maximum}


POSITION = array_schema({"type": "number"}, 3, 3)
POSE = object_schema({"link": {"type": "string"}, "xyz_m": POSITION,
                      "quat_wxyz": array_schema({"type": "number"}, 4, 4)})
SCHEMA = object_schema({"reason": {"type": "string"}, "waypoints": array_schema(
    object_schema({"time_s": {"type": "number"}, "operating_links": array_schema(POSE, 1, 2),
                   "torso_xyz_m": {"type": ["array", "null"], "items": {"type": "number"},
                                   "minItems": 3, "maxItems": 3}}), 2, 5)})


def planner_identity():
    cli = Path(shutil.which("codex")).resolve()
    return {"cli": str(cli), "cli_sha256": sha(cli), "model": MODEL,
            "version": subprocess.check_output([str(cli), "--version"], text=True).strip(),
            "prompt_sha256": sha(__file__)}


def ask(out, evidence, identity):
    if sha(identity["cli"]) != identity["cli_sha256"]:
        raise ValueError("The approved Astra CLI executable changed")
    out.mkdir()
    save(out/"evidence.json", evidence)
    save(out/"schema.json", SCHEMA)
    request = PROMPT + "\n" + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    (out/"prompt.txt").write_text(request)
    cmd = [identity["cli"], "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
           "-s", "read-only", "--disable", "shell_tool", "--disable", "incremental_tools",
           "--disable", "standalone_web_search", "-c", 'web_search="disabled"', "-m", MODEL,
           "-c", 'model_reasoning_effort="low"', "--color", "never"]
    started, tick = now(), time.monotonic()
    model_reported, code = None, None
    try:
        with tempfile.TemporaryDirectory(prefix="basic10-astra-") as scratch:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CODEX_THREAD_ID", "CODEX_SESSION_ID", "CODEX_TOOL_CALL_ID")}
            with (out/"transport.log").open("w") as log:
                child = subprocess.run([*cmd, "-C", scratch, "--output-schema", str(out/"schema.json"),
                                        "-o", str(out/"answer.json"), "-"], input=request, env=env,
                                       text=True, stdout=log, stderr=subprocess.STDOUT, timeout=240)
                code = child.returncode
        match = re.search(r"^model: (.+)$", (out/"transport.log").read_text(), re.MULTILINE)
        model_reported = match[1] if match else None
        if code or model_reported != MODEL:
            raise RuntimeError(f"Astra process exit={code}, model={model_reported}")
        return read(out/"answer.json")
    finally:
        save(out/"inference.json", {**identity, "status": code, "reported_model": model_reported,
                                   "started_at": started, "ended_at": now(), "wall_s": time.monotonic()-tick,
                                   "request_sha256": sha(out/"prompt.txt")})


def rotation(quat):
    values = np.asarray(quat)
    if values.shape[-1] != 4 or not np.isfinite(values).all() or np.any(
            np.abs(np.linalg.norm(values, axis=-1)-1) > .02):
        raise ValueError("Expected a unit WXYZ quaternion")
    return Rotation.from_quat(np.roll(values, -1, axis=-1))


def frame(model, data, row, names):
    data.qpos[:] = row
    mj.mj_kinematics(model, data)
    return {name: (data.xpos[model.body(name).id].copy(),
                   Rotation.from_matrix(data.xmat[model.body(name).id].reshape(3, 3))) for name in names}


def spawn_position(config):
    return np.asarray(spatial_target_poses(config)[0]["position"])


def target_frames(spec, scene, model, data, rows):
    original_spawn = spawn_position(read(spec["scene"]))
    requested_spawn = spawn_position(read(scene))
    delta = np.r_[requested_spawn[:2]-original_spawn[:2], 0.]
    observed_xyz, observed_rot = frame(model, data, rows[0], [spec["target"]])[spec["target"]]
    return original_spawn, requested_spawn, observed_xyz, observed_xyz+delta, observed_rot


def local_pose(xyz, orientation, target_xyz, target_rotation):
    return {"xyz_m": target_rotation.inv().apply(xyz-target_xyz).tolist(),
            "quat_wxyz": np.roll((target_rotation.inv()*orientation).as_quat(), 1).tolist()}


def body_data(spec):
    with np.load(spec["states"]) as states:
        post = states["qpos"] if "qpos" in states else states["post_qpos"]
    if len(post) != STARTUP+SUBSTEPS*spec["frames"]:
        raise ValueError("Original observation does not cover the full command tape")
    rows = post[STARTUP-1:-1:SUBSTEPS]
    return mujoco_model(spec), rows


def mujoco_model(spec):
    return mj.MjModel.from_binary_path(spec["model"])


def planner_context(spec, scene, feedback=None):
    model, rows = body_data(spec)
    data = mj.MjData(model)
    spawn, requested_spawn, source_position, target_position, target_rotation = target_frames(
        spec, scene, model, data, rows)
    start, end = spec["approach"]
    names = list(dict.fromkeys([*spec["parts"], "pelvis", "torso_link", "left_ankle_roll_link",
                               "right_ankle_roll_link", spec["target"]]))
    samples = []
    for token in [start, start+25, start+50, end, spec["contact_token"]]:
        physical = frame(model, data, rows[token], names)
        object_xyz, object_rotation = physical.pop(spec["target"])
        entry = {name: local_pose(*pose, object_xyz, object_rotation) for name, pose in physical.items()}
        samples.append({"token": token, "time_s": (token-start)/50, "link_poses_original_object_frame": entry,
                        "measured_object_world_xyz_m": object_xyz.tolist(),
                        "measured_object_world_wxyz": np.roll(object_rotation.as_quat(), 1).tolist(),
                        "root_world_xyz_m": rows[token, :3].tolist()})
    return {"task": spec["task"], "source_episode": spec["source_id"], "operating_links": spec["parts"],
            "original_configured_spawn_xyz_m": spawn.tolist(),
            "requested_configured_spawn_xyz_m": requested_spawn.tolist(),
            "waypoint_frame": "requested_target_world_xyz_m and target_world_wxyz define the fixed planned target frame",
            "original_target_world_xyz_m": source_position.tolist(),
            "requested_target_world_xyz_m": target_position.tolist(),
            "target_world_wxyz": np.roll(target_rotation.as_quat(), 1).tolist(),
            "measured_phase": samples, "first_contact_token": spec["contact_token"],
            "mode0_window_tokens": [start, end],
            "contact_events": read(spec["template"])["events"][::4], "first_attempt_feedback": feedback}


def parse_plan(proposal, parts):
    drafts = proposal["waypoints"]
    times = np.asarray([waypoint["time_s"] for waypoint in drafts], dtype=float)
    if (not isinstance(proposal["reason"], str) or not proposal["reason"].strip()
            or not 2 <= len(times) <= 5 or not np.isfinite(times).all()
            or np.any(np.diff(np.r_[0., times, DURATION]) <= 0)):
        raise ValueError("Astra did not supply a valid ordered interior approach plan")
    for draft in drafts:
        if [pose["link"] for pose in draft["operating_links"]] != parts:
            raise ValueError("Astra changed the operating links or link order")
        for pose in draft["operating_links"]:
            xyz = np.asarray(pose["xyz_m"])
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError("Astra waypoint position is not finite XYZ")
            rotation(pose["quat_wxyz"])
        if draft["torso_xyz_m"] is not None:
            torso = np.asarray(draft["torso_xyz_m"])
            if torso.shape != (3,) or not np.isfinite(torso).all():
                raise ValueError("Astra torso point is not finite XYZ")
    return times


def reference(spec, requested, proposal, out):
    from humano.robots.g1_sonic import LEFT_ARM_JOINTS, LEFT_LEG_JOINTS, RIGHT_ARM_JOINTS, RIGHT_LEFT_JOINTS, WAIST_JOINTS

    model, source = body_data(spec)
    data = mj.MjData(model)
    parts = spec["parts"]
    times = parse_plan(proposal, parts)
    start, end = spec["approach"]
    _, _, source_xyz, goal_xyz, goal_rot = target_frames(spec, requested, model, data, source)
    shift = goal_xyz-source_xyz
    torso = "torso_link"
    feet = [f"{side}_ankle_roll_link" for side in ("left", "right")]
    names = list(dict.fromkeys([*parts, torso, *feet]))
    first, last = [frame(model, data, source[i], names) for i in (start, end)]
    # The final IK reference accounts for the requested XY while preserving the
    # original rotation at the raw-token handoff. Source rows after the cut are unchanged.
    grid = np.arange(end-start)/50
    knots = np.r_[0., times, DURATION]
    planned = {}
    for k, link in enumerate(parts):
        poses = [draft["operating_links"][k] for draft in proposal["waypoints"]]
        p = [first[link][0], *[goal_xyz+goal_rot.apply(v["xyz_m"]) for v in poses], last[link][0]+shift]
        q = [first[link][1].as_quat(), *[(goal_rot*rotation(v["quat_wxyz"])).as_quat() for v in poses],
             last[link][1].as_quat()]
        planned[link] = (PchipInterpolator(knots, p, axis=0)(grid),
                         Slerp(knots, Rotation.from_quat(q))(grid))
    torso_goals = [(t, goal_xyz+goal_rot.apply(k["torso_xyz_m"]))
                   for t, k in zip(times, proposal["waypoints"]) if k["torso_xyz_m"] is not None]
    if torso_goals and torso not in planned:
        t, p = zip(*torso_goals)
        planned[torso] = (PchipInterpolator([0., *t, DURATION], [first[torso][0], *p, last[torso][0]],
                                            axis=0)(grid), None)
    qref = source.copy()
    joint_names = LEFT_LEG_JOINTS+RIGHT_LEFT_JOINTS+WAIST_JOINTS+LEFT_ARM_JOINTS+RIGHT_ARM_JOINTS
    joint_ids = [model.joint(name).id for name in joint_names]
    if len(set(joint_ids)) != 29 or any(not model.jnt_limited[j] for j in joint_ids):
        raise ValueError("Native G1 29-joint IK layout is inconsistent")
    body_qpos = model.jnt_qposadr[joint_ids]
    free_and_body_dofs = np.r_[np.arange(6), model.jnt_dofadr[joint_ids]]
    low, high = model.jnt_range[joint_ids].T
    prev_delta = np.zeros(model.nv)
    errors = []
    for i in range(1, end-start):
        index = start+i
        original = source[index]
        source_poses = frame(model, data, original, feet)
        stance = [foot for foot in feet if foot not in planned]
        data.qpos[:] = original
        mj.mj_integratePos(model, data.qpos, prev_delta, 1)
        for _ in range(10):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            jacobians, residuals = [], []
            for name in [*planned, *stance]:
                b = model.body(name).id
                position = data.xpos[b]
                actual = Rotation.from_matrix(data.xmat[b].reshape(3, 3))
                jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mj.mj_jacBody(model, data, jp, jr, b)
                if name in planned:
                    pts, ori = planned[name]
                    want, rot = pts[i], ori[i] if ori is not None else None
                    weight = 1. if name in parts else .5
                else:
                    want, rot = source_poses[name]
                    weight = 1.6
                jacobians.append(weight*jp[:, free_and_body_dofs])
                residuals.append(weight*(want-position))
                if rot is not None:
                    jacobians.append(.20*weight*jr[:, free_and_body_dofs])
                    residuals.append(.20*weight*(rot*actual.inv()).as_rotvec())
            stay = np.zeros(model.nv)
            mj.mj_differentiatePos(model, stay, 1, data.qpos, original)
            jac = np.vstack([*jacobians, .13*np.eye(len(free_and_body_dofs))])
            error = np.concatenate([*residuals, .13*stay[free_and_body_dofs]])
            step = np.zeros(model.nv)
            step[free_and_body_dofs] = np.clip(np.linalg.lstsq(jac, error, rcond=None)[0], -.08, .08)
            mj.mj_integratePos(model, data.qpos, step, 1)
            data.qpos[body_qpos] = np.clip(data.qpos[body_qpos], low, high)
        mj.mj_differentiatePos(model, prev_delta, 1, original, data.qpos)
        # Match the source reference smoothly as live encoding approaches the cut.
        continuation = min(1., (end-index)/10)
        continuation = continuation**2*(3-2*continuation)
        qref[index] = original
        mj.mj_integratePos(model, qref[index], prev_delta, continuation)
        observed = frame(model, data, qref[index], parts)
        errors.append([float(np.linalg.norm(observed[name][0]-planned[name][0][i])) for name in parts])
    packed = np.column_stack((qref[:, :7], qref[:, body_qpos]))
    np.savez_compressed(out/"reference.npz", body=packed, start=start, end=end,
                        body_joint_names=joint_names)
    save(out/"preview.json", {"parts": parts, "body_joint_names": joint_names, "window_tokens": [start, end],
                             "mean_ik_error_m_by_part": np.mean(errors, axis=0).tolist(),
                             "max_ik_error_m_by_part": np.max(errors, axis=0).tolist(),
                             "target_xyz_m": goal_xyz.tolist(), "plan_reason": proposal["reason"]})
    return out/"reference.npz"
