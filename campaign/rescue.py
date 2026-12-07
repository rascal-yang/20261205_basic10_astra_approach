"""Bind and supervise one approach-only historical continuous GRPO rescue."""
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

import mujoco as mj
import numpy as np

from grpo_reference import build_reference, descendants
from grpo_rescue import BASELINE, FINAL_S, SEED, TOTAL_S, TRAIN_S
from intake import STARTUP, SUBSTEPS, WRAPPER, verify_tapes
from workflow import HUMANO, RUN, now, read, save, sha
from intake import BACKGROUND


def contact_reference(spec, out):
    archive = Path(spec["baseline_path"])
    if (archive/"contacts.json").is_file():
        return archive, "saved native force trace"
    model = mj.MjModel.from_binary_path(spec["model"])
    data = mj.MjData(model)
    objects = descendants(model, model.body(spec["target"]).id)
    allowed = {model.body(name).id for name in spec["operating_contact_bodies"]}
    force = np.zeros(6)
    rows = []
    with np.load(spec["states"]) as capture:
        qpos, qvel, ctrl = [capture[key] for key in ("qpos", "qvel", "ctrl")]
        for i in range(STARTUP, len(qpos)):
            # The qualified replay retained integrated state and controller inputs;
            # derive contact forces at those stored states without new physics steps.
            data.qpos[:] = qpos[i]
            data.qvel[:] = qvel[i]
            data.ctrl[:] = ctrl[i]
            mj.mj_forward(model, data)
            for c, contact in enumerate(data.contact):
                a, b = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
                if not ((a in objects and b in allowed) or (b in objects and a in allowed)):
                    continue
                mj.mj_contactForce(model, data, c, force)
                if force[0] > .1:
                    rows.append({"step": i+1, "bodies": [model.body(a).name, model.body(b).name],
                                 "normal_N": float(force[0])})
    reference = out/"source_reference"
    reference.mkdir()
    for name in ("compiled_model.mjb", "states.npz"):
        (reference/name).symlink_to(archive/name)
    save(reference/"contacts.json", rows)
    return reference, "force recomputed by mj_forward on stored source qpos/qvel/ctrl"


def prepare(spec, base, out):
    start = time.monotonic()
    out.mkdir()
    chosen, scene = Path(base["commands"]), Path(base["scene"])
    with np.load(chosen) as tape, np.load(spec["tape"]) as original:
        verify_tapes(original["tokens"], original["hands"], tape["tokens"], tape["hands"], spec["approach"])
    archive, force_source = contact_reference(spec, out)
    observation = read(Path(spec["path"])/"observation.json")
    observation["parts"] = spec["parts"]
    observation["allowed_contact_bodies"] = spec["operating_contact_bodies"]
    reference = build_reference(spec["task"], archive, observation, spec["frames"], out/"reference.npz")
    from protocol import actor
    origin_scene = read(spec["scene"])
    offset = np.subtract(actor(read(scene))["pose"]["position"][:2],
                         actor(origin_scene)["pose"]["position"][:2]).tolist()
    first, end = spec["approach"]
    reference.update(rewind_token=first, residual_end_token=end,
                     psi_tokens=[i for i in (first+50, first+75, first+100) if i < end],
                     metric_parts=spec["parts"], metric_window_tokens=[first, end], scene_shift_xy_m=offset)
    old = read(BASELINE/"protocol.json")
    if (old["max_rounds"], old["episodes_per_round"], old["train_gain"], old["periodic_gains"]) != (
            64, 8, 1., [1., 3.]):
        raise ValueError("Historical GRPO budget/interface does not match the declared protocol")
    case_file = Path(spec["folder"])/"case.json"
    files = [chosen, scene, case_file, RUN/"experiment.json", RUN/"contract.sha256", RUN/"runtime.json",
             out/"reference.npz", archive/"contacts.json", BACKGROUND/"code/grpo_session.py", *Path(__file__).parent.glob("*.py"),
             *[BASELINE/name for name in ("protocol.json", "adaptation.py", "grpo.py", "teacher.py",
                                          "objective.py", "physics.py", "grouped_runner.py")]]
    contract = {"task": spec["task"], "seed": SEED, "baseline": str(BASELINE), "historical_protocol": old,
                "native_task_reward_baseline": {"file": str(BACKGROUND/"code/grpo_session.py"),
                                                "sha256": sha(BACKGROUND/"code/grpo_session.py"),
                                                "rule": "Unchanged historical Basic 10 task-specific Session.reward"},
                "case_manifest": str(case_file), "case_sha256": sha(case_file), "choice": base,
                "model_hashes": read(RUN/"runtime.json")["model_sha256"], "reference": reference,
                "source_hashes": {str(p): sha(p) for p in set(files)},
                "planning_s": time.monotonic()-start, "force_reference_source": force_source,
                "actual_modes_to_verify": ["native WBC", "default SONIC", "fixed prefix",
                                           "continuous residual approach", "fixed suffix"],
                "budget": {"training_s": TRAIN_S, "deployment_s": FINAL_S, "total_s": TOTAL_S,
                           "groups": 64, "group_size": 8},
                "frozen_at": now()}
    save(out/"grpo_contract.json", contract)
    (out/"grpo_contract.sha256").write_text(sha(out/"grpo_contract.json")+"\n")


def deploy(spec, base, candidate, deadline):
    from campaign import g_trial, project, run_attempt

    tape = candidate/"commands.npz"
    with np.load(tape) as commands, np.load(base["commands"]) as reference:
        verify_tapes(reference["tokens"], reference["hands"], commands["tokens"], commands["hands"],
                     spec["approach"])
    try:
        direct = run_attempt(spec, candidate/"deployment", Path(base["scene"]), tape, deadline, "GRPO")
    except subprocess.TimeoutExpired:
        return [], "budget_truncated"
    trials = [direct]
    if direct["certified"]:
        return trials, "certified"
    folder = candidate/"placement"
    placement = project(spec, direct, folder)
    from protocol import actor
    fixed = np.subtract(actor(read(base["scene"]))["pose"]["position"][:2],
                        actor(read(spec["scene"]))["pose"]["position"][:2])
    for index, xy in enumerate(placement["offsets_m"]):
        if time.monotonic() >= deadline:
            return trials, "budget_truncated"
        if np.allclose(xy, fixed, rtol=0, atol=5e-9):
            save(folder/f"site_{index:02d}_reuse.json", {"evidence": direct["evidence"], "offset": xy})
            continue
        row = g_trial(spec, direct, folder, index, xy, deadline, "GRPO")
        trials.append(row)
        if row["certified"]:
            return trials, "certified"
        if row.get("status") == "budget_truncated":
            return trials, "budget_truncated"
    return trials, "search_complete"


def run_rescue(spec, base):
    out = Path(spec["folder"])/"grpo"
    try:
        prepare(spec, base, out)
        tick, started = time.monotonic(), now()
        command = [str(WRAPPER), str(Path(__file__).with_name("grpo_rescue.py")), str(out)]
        with (out/"execution.log").open("x") as log:
            child = subprocess.Popen(command, cwd=HUMANO, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                child.wait(timeout=TOTAL_S)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                partial = read(out/"training_partial.json") if (out/"training_partial.json").is_file() else {}
                result = {**partial, "status": "budget_truncated", "detail": "Supervisor reached 900 s",
                          "started_at": started, "ended_at": now(), "wall_s": time.monotonic()-tick}
                save(out/"supervisor.json", result)
                return result
        if child.returncode != 0:
            raise RuntimeError(f"GRPO worker exited with code {child.returncode}")
        return read(out/"summary.json")
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        (Path(spec["folder"])/"grpo_error.log").write_text(traceback.format_exc())
        return {"status": "technical_error", "error": type(error).__name__, "base": base}
