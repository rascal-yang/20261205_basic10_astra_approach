"""Run Astra approach calibration, fixed-command G and continuous GRPO rescue."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import mujoco as mj
import numpy as np

import approach
from intake import (BACKGROUND, COUNT, NATIVE, STARTUP, SUBSTEPS, SUITE, TEMPLATE,
                    WRAPPER, approach_window, exact, validate_runtime, verify_tapes)
from observations import projection, state_rows
from protocol import FIXED, REQUEST, ROUTES, g_sites, metric, rescue_seed, shift_scene
from rollout import report_handoff
from workflow import HUMANO, ROOT, RUN, compare, now, read, save, sha

CODE = Path(__file__).resolve().parent
PREPARATION_RUN = ROOT/"experiments/2026-12/04/20261204_2352_basic10_astra_approach"
VERIFICATION = PREPARATION_RUN/"input_verification_v2"
G_BATCH_S, G_CASE_S = 600, 120
TIMEOUT_S = 180
EXCEPTIONS = (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError)
HISTORICAL_G = ROOT/"experiments/2026-12/03/20261203_2149_humano_basic10_unrestricted_g"
HISTORICAL_GRPO = ROOT/"experiments/2026-11/06/20261106_0903_single_position_grpo_ab"


def check_manifest():
    manifest = RUN/"sample_manifest.json"
    if not manifest.is_file() or sha(manifest) != (RUN/"sample_manifest.sha256").read_text().strip():
        raise ValueError("A complete frozen cohort is required before the campaign can launch")
    if sha(manifest) != (RUN/"sample_manifest.sha256").read_text().strip():
        raise ValueError("The immutable sample manifest changed")
    cohort = read(manifest)
    tasks = read(SUITE)["tasks"]
    if set(cohort) != set(tasks) or any(
            len(rows) != COUNT or len({row["signature"] for row in rows}) != COUNT
            or len({(row["source_dataset"], row["source_id"]) for row in rows}) != COUNT
            or any(row["status"] != "qualified" for row in rows) for rows in cohort.values()):
        raise ValueError("Every suite task needs ten distinct verified complete original tapes")
    return {task: cohort[task] for task in tasks}


def prepare_case(row):
    row = dict(row)
    folder = RUN/"cases"/row["task"]/f"export_{row['archive_episode']:06d}"
    folder.mkdir(parents=True)
    source = read(row["scene"])
    requested = source if any(task in row["task"] for task in FIXED) else shift_scene(source, REQUEST)
    save(folder/"requested_scene.json", requested)
    template = read(row["template"])
    observation = read(Path(row["path"])/"observation.json")
    allowed = observation["allowed_contact_bodies"]
    if len(row["parts"]) == 1 and row["parts"][0].startswith(("right_wrist_", "left_wrist_")):
        # A given demonstration can use both hands even when the task also has single-hand demonstrations.
        sides = Counter(event["robot_body"].split("_", 1)[0] for event in template["events"])
        if min(sides["left"], sides["right"]) >= 3:
            row["parts"] = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    if len(row["parts"]) == 1 and row["parts"][0].startswith(("left_", "right_")):
        side = row["parts"][0].split("_")[0]
        allowed = [name for name in allowed if name.startswith(side+"_")]
    template["operating_contact_bodies"] = allowed
    # Qualifying a source requires a robust G template. The cut uses the
    # separately recorded first observed operating contact, including earlier
    # contact before that sustained G sampling window.
    first_step = template["window"]["first_contact_task_index"]
    first_token = first_step//SUBSTEPS
    row.update(qualification_approach=row["approach"], qualification_contact_step=row["contact_step"],
               contact_step=first_step, contact_token=first_token,
               approach=list(approach_window(first_token, row["frames"])))
    save(folder/"contact_template.json", template)
    row.update(requested=str(folder/"requested_scene.json"), folder=str(folder),
               template=str(folder/"contact_template.json"), original_template=row["template"],
               operating_contact_bodies=allowed)
    for key in ("scene", "tape", "model", "states", "template", "requested", "trace"):
        row[f"{key}_sha256"] = sha(row[key])
    save(folder/"case.json", row)
    return row


def freeze():
    if (RUN/"experiment.json").exists():
        raise FileExistsError("The campaign record already exists")
    cohort = check_manifest()
    runtime = validate_runtime()
    if sha(VERIFICATION/"experiment.json") != (VERIFICATION/"contract.sha256").read_text().strip():
        raise ValueError("Frozen input verification record changed")
    pinned = Path(os.environ["CAP_SIM_HUMANO_ROOT"])
    previous_hashes = read(VERIFICATION/"source_hashes.json")
    native_hashes = {filename: expected for filename, expected in previous_hashes.items()
                     if Path(filename).is_relative_to(HUMANO) or Path(filename).is_relative_to(pinned)}
    if not native_hashes or str(NATIVE) not in native_hashes:
        raise ValueError("Qualification omitted native runtime provenance")
    identity = approach.planner_identity()
    save(RUN/"planner_identity.json", identity)
    cases = {task: [prepare_case(row) for row in rows] for task, rows in cohort.items()}
    save(RUN/"control_windows.json", {task: [
        {k: row[k] for k in ("source_dataset", "source_id", "archive_episode", "contact_step",
                             "contact_token", "approach", "parts", "frames")} for row in rows]
        for task, rows in cases.items()})
    past = read(BACKGROUND/"experiment.json")
    files = [RUN/"approved-plan.md", RUN/"runtime.json", RUN/"planner_identity.json", RUN/"sample_manifest.json",
             RUN/"sample_manifest.sha256", RUN/"control_windows.json", RUN/"launch_campaign.sh", TEMPLATE, SUITE, WRAPPER, NATIVE,
             VERIFICATION/"experiment.json", VERIFICATION/"contract.sha256", VERIFICATION/"source_hashes.json",
             PREPARATION_RUN/"experiment.json", PREPARATION_RUN/"contract.sha256",
             BACKGROUND/"experiment.json", BACKGROUND/"code/grpo_session.py", HISTORICAL_G/"experiment.json",
             Path(projection.__file__), RUN/"campaign_tests.log",
             *(CODE.glob("*.py")), *sorted((RUN/"code_v2").glob("*.py"))]
    files.extend(HISTORICAL_GRPO/name for name in (
        "protocol.json", "adaptation.py", "grpo.py", "teacher.py", "objective.py", "physics.py",
        "grouped_runner.py"))
    for rows in cases.values():
        for row in rows:
            files += [Path(row["folder"])/"case.json",
                      *[Path(row[key]) for key in ("scene", "tape", "model", "states", "template", "requested", "trace")]]
    observation_config = HUMANO/"third_party/gear_sonic_deploy/policy/release/observation_config.yaml"
    files.append(observation_config)
    # Keep the qualification's original digests for shared runtime and scene assets.
    save(RUN/"source_hashes.json", {**{str(p): sha(p) for p in sorted(set(files))}, **native_hashes})
    changes = ["The approved 100-source Astra → G → GRPO protocol replaces the one-source-per-task procedure.",
               "Astra chooses object-relative approach waypoints; local body IK and live mode0 apply only inside its window.",
               "G uses an unfiltered fixed 1 cm grid. GRPO uses one eligible measured candidate, with residuals only on approach.",
               "The previous 5 cm batch is descriptive historical context. This run is an incremental yield study.",
               "The preparation campaign was stopped before physics because the preview assumed contiguous joint addresses. "
               "The current IK and mode0 packing use native named body joints. The qualified source tape cohort is identical."]
    invariants = ["Original Dex3 hand commands throughout the whole task tape.",
                  "Native scene construction, WBC startup, SONIC CPU, physics and task/fall predicates.",
                  "Source prefix and suffix values and original precision are preserved.",
                  "Target Z and orientation kept in the scene; G changes initial XY only."]
    save(RUN/"comparison_diff.json", {"historical": str(BACKGROUND), "changes": changes,
                                     "invariants": invariants, "paired_ablation": False})
    contract = read(TEMPLATE)
    contract.update(record_status="frozen", experiment_id=RUN.name, created_at=(RUN/"created_at.txt").read_text().strip(),
                    cases=cases)
    contract["purpose"].update(hypothesis="Astra can recalibrate approaches and rejoin source contact trajectories.",
                               baseline_paths=[str(BACKGROUND), str(HISTORICAL_G), str(HISTORICAL_GRPO)],
                               planned_changes=changes, invariants=invariants,
                               preparation_evidence=str(VERIFICATION),
                               known_confounders=["The source cohorts differ from the historical comparison.",
                                                  "Source actions are visible to the execution pipeline."])
    contract["runtime"].update(actual_loaded_session_evidence="runtime.json",
                               model_hashes=runtime["model_sha256"], python_version=sys.version,
                               gear_sonic_package_version=runtime["sonic_package_version"],
                               render_device="No video rendering in the approved protocol")
    contract["physics"].update(past["physics"])
    contract["physics"].update(asset_and_initial_state_manifest="Frozen source qualification assets plus case scenes and compiled models",
                               acceptance_thresholds="Complete native success, no fall, >=0.05 m mean 3D motion, independent exact replay",
                               safety_gates="Original native fall detector and finite-state check")
    raw = past["control"]["stage_interfaces"][2]
    contract["control"]["stage_interfaces"] = [
        *past["control"]["stage_interfaces"][:2],
        dict(raw, stage="Original movement prefix", native_prefix_source_and_hash="Per-case original commands.npz and SHA256",
             handoff_rule="No reset after native startup"),
        dict(raw, stage="Astra approach", mode="SONIC live encoder mode0 to decoder",
             lower_body_interface="Local IK body reference through frozen SONIC",
             upper_body_interface="Local IK body reference through frozen SONIC; source hands",
             target_source="Astra object-relative timed waypoints; local numerical IK",
             ik_used=True, handoff_rule="Both handoffs keep integration, controller history and hand commands"),
        dict(raw, stage="Original contact and finish suffix", handoff_rule="Raw SONIC source tokens from first contact minus 10 frames"),
        dict(raw, stage="G and independent replay", target_source="Fixed full executed token/hand tape"),
        dict(raw, stage="GRPO approach", mode="64D continuous post-FSQ residual through same SONIC decoder",
             target_source="Chosen complete Astra/G tape and seed73 Actor+Adam",
             handoff_rule="Exact fixed prefix/suffix; full history retained and PSI branches restore full state",
             action_fields_units_frames="0.6*previous + 0.4*0.06*tanh(raw*gain); 5 tokens/decision; source hand radians")]
    contract["control"]["window_manifest"] = "control_windows.json"
    contract["control"]["contact_anchor"] = (
        "Earliest archived geometric operating-part contact, even before the sustained G window. "
        "First contact physics index floors to its 50 Hz token. Cut 10 tokens earlier; start 75 tokens before cut."
    )
    contract["control"]["actual_mode_log"] = "Per physics attempt receipt.npz, result.json and encoder_inputs.npz"
    contract["pipeline"].update(entrypoint=str(RUN/"launch_campaign.sh"),
                                ordered_steps=["freeze qualified cohort", "Astra first", "one measured Astra revision",
                                               "fixed-tape task G", "eligible GRPO and deployment G", "aggregate"],
                                source_snapshot_and_hashes="source_hashes.json and original qualification source hashes",
                                git_commit_and_dirty_patch="Experiment-owned source with hashed read-only runtime sources",
                                planner_identity_and_prompt_hash="planner_identity.json and per-session prompt receipts",
                                external_model_calls="Separate Codex CLI gpt-6.2-astra sessions",
                                original_actions_visible=True, feedback_and_reflection_rules="One revision based on measured handoff",
                                allowed_retry_changes=["Astra timed pose proposals", "G initial XY", "GRPO continuous approach residual"],
                                optimization_enabled=True,
                                grpo_native_reward_baseline=str(BACKGROUND/"code/grpo_session.py"),
                                grpo_continuous_control_baseline=str(HISTORICAL_GRPO/"protocol.json"))
    contract["budget"].update(attempts_per_case="One initial Astra plus at most one revision",
                              recovery_attempts="Two workers, center barrier then round-robin 1 cm neighbor placements",
                              simulation_seconds_per_attempt="2 + N × 0.02, full tape; 180s protection",
                              feedback_calls=1, optimization_attempts=64, g_task_wall_s=G_BATCH_S,
                              g_source_active_wall_s=G_CASE_S, grpo_train_wall_s=720,
                              grpo_deploy_wall_s=180, grpo_episodes_per_group=8)
    contract["metrics"].update(target_definition="Actual operating wrist(s), swing foot or pelvis relative to frozen source",
                               sampling_and_alignment="Last 200 Hz substep in each of 75 matched token periods",
                               tracking_error_definition="Mean world Euclidean change; two-wrist midpoint before norm",
                               endpoint_error_definition="Target-relative operator position, orientation and velocity at each cut",
                               orientation_error_definition="Geodesic relative rotation in radians",
                               base_drift_definition="Native root state and grounds at the cut",
                               failure_truncation_rule="No admission for technical errors, truncated tapes or replay")
    contract["preflight"].update(comparison_diff_path="comparison_diff.json", passed=True,
                                 evidence_paths=["source_hashes.json", "sample_manifest.json", "runtime.json",
                                                 "planner_identity.json", "campaign_tests.log"])
    contract["execution"].update(started_at="execution_audit.json", ended_at="execution_audit.json",
                                 audit_path="execution_audit.json", contract_sha256="contract.sha256",
                                 timing_path="execution_audit.json", results_path="REPORT.md")
    save(RUN/"experiment.json", contract)
    (RUN/"contract.sha256").write_text(sha(RUN/"experiment.json")+"\n")
    return contract


def launch(spec, out, scene, tape, deadline, reference=None, certification=False):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired("native launch", 0)
    out.mkdir()
    started = now()
    spec_file = Path(spec["folder"])/"case.json"
    receipt = {"started_at": started, "scene": str(scene), "scene_sha256": sha(scene), "tape": str(tape),
               "tape_sha256": sha(tape), "case_sha256": sha(spec_file), "independent_replay": certification}
    save(out/"input.json", receipt)
    args = [str(WRAPPER), str(CODE/"rollout.py"), str(spec_file), str(scene), str(tape), str(out)]
    if reference:
        args += ["--reference", str(reference)]
    if certification:
        args.append("--certification")
    try:
        with (out/"execution.log").open("w") as log:
            subprocess.run(args, timeout=min(TIMEOUT_S, remaining), check=True, cwd=HUMANO,
                           stdout=log, stderr=subprocess.STDOUT)
        result = read(out/"result.json")
        runtime = read(RUN/"runtime.json")
        if (result["runtime"]["decoder_sha256"] != runtime["model_sha256"]["policy/release/model_decoder.onnx"]
                or result["runtime"]["decoder_providers"] != ["CPUExecutionProvider"]):
            raise ValueError("Executed decoder hash/provider differs from frozen runtime")
        if reference and (result["encoder_sha256"] != runtime["model_sha256"]["policy/release/model_encoder.onnx"]
                          or result["encoder_providers"] != ["CPUExecutionProvider"]):
            raise ValueError("Executed mode0 encoder hash/provider differs from frozen runtime")
        return result
    finally:
        save(out/"exit.json", {**receipt, "ended_at": now()})


def operator_trace(model, qpos, parts):
    data = mj.MjData(model)
    indices = [model.body(name).id for name in parts]
    trace = np.empty((len(qpos), len(parts), 3))
    for index, value in enumerate(qpos):
        data.qpos[:] = value
        mj.mj_kinematics(model, data)
        trace[index] = data.xpos[indices]
    return trace


def assess(spec, out, scene, tape, result, deadline, route):
    source_rows = state_rows(spec["states"])
    current_rows = state_rows(out/"states.npz")
    original_model = mj.MjModel.from_binary_path(spec["model"])
    model = mj.MjModel.from_binary_path(str(out/"compiled_model.mjb"))
    original = operator_trace(original_model, source_rows, spec["parts"])
    actual = operator_trace(model, current_rows, spec["parts"])
    move = metric(original, actual, spec["approach"])
    native = result["native_success"]
    assessment = {"id": out.name, "route": route, "evidence": str(out), "scene": str(scene),
                  "commands": str(tape), "native_success": native, "fall": result["fall_detected"],
                  "progress": result["peak_native_progress"], "contact": result["valid_operating_contact"],
                  "physics_steps": result["physics_steps"], **move, "certified": False}
    if route.startswith("Astra"):
        assessment["handoff"] = report_handoff(spec, out, model, current_rows, source_rows, scene)
    save(out/"assessment.json", assessment)
    if native and not assessment["fall"] and move["five_cm"]:
        replay = out/"certification"
        try:
            checked = launch(spec, replay, scene, tape, deadline, certification=True)
            with np.load(out/"states.npz") as first, np.load(replay/"states.npz") as second:
                state = compare(dict(first), dict(second))
            with np.load(out/"receipt.npz") as first, np.load(replay/"receipt.npz") as second:
                behavior = compare({k: first[k] for k in ("hands", "progress", "contact")},
                                   {k: second[k] for k in ("hands", "progress", "contact")})
            certified = bool(time.monotonic() < deadline and result["accepted"] and checked["accepted"]
                             and state["exact"] and behavior["exact"]
                             and checked["scene_sha256"] == result["scene_sha256"]
                             and checked["tape_sha256"] == result["tape_sha256"])
            audit = {"certified": certified, "state": state, "receipt": behavior, "replay": str(replay),
                     "attempt_tape_sha256": result["tape_sha256"], "independent_tape_sha256": checked["tape_sha256"]}
            save(replay/"certification.json", audit)
            assessment.update(certified=certified, replay=str(replay),
                              certification_status=("certified" if certified else "budget_truncated"
                                                    if time.monotonic() >= deadline else "failed_exact_replay"),
                              replay_steps=checked["physics_steps"])
        except EXCEPTIONS as error:
            assessment.update(replay_error=type(error).__name__, certification_status=(
                "budget_truncated" if isinstance(error, subprocess.TimeoutExpired) else "technical_error"))
            (out/"certification_error.log").write_text(traceback.format_exc())
        save(out/"assessment.json", assessment)
    return assessment


def run_attempt(spec, folder, scene, tape, deadline, route, reference=None):
    result = launch(spec, folder, scene, tape, deadline, reference=reference)
    executed = Path(result["command_path"])
    return assess(spec, folder, scene, executed, result, deadline, route)


def astra(spec, identity, cohort_base):
    case = Path(spec["folder"])
    versions, problems = [], []
    for route in ROUTES[:2]:
        if route == "Astra_revision" and not versions:
            break
        plan = case/(route+"_plan")
        try:
            evidence = approach.planner_context(spec, spec["requested"], versions[-1]["handoff"] if versions else None)
            answer = approach.ask(plan, evidence, identity)
            ref = approach.reference(spec, spec["requested"], answer, plan)
            trial = run_attempt(spec, case/route, Path(spec["requested"]), Path(spec["tape"]),
                                time.monotonic()+TIMEOUT_S, route, reference=ref)
            versions.append(trial)
            print(spec["task"], spec["archive_episode"], route, trial["mean_m"], trial["certified"], flush=True)
            if trial["certified"]:
                break
        except EXCEPTIONS as error:
            problems.append({"route": route, "error": type(error).__name__})
            (case/(route+"_error.log")).write_text(traceback.format_exc())
    outcome = {**cohort_base, "versions": versions, "technical_errors": problems,
               "winner": next((row for row in versions if row["certified"]), None),
               "g_trials": [], "grpo": {"status": "not_triggered"}}
    save(case/"outcome.json", outcome)
    return outcome


def project(spec, version, out):
    template = read(spec["template"])
    attempt = Path(version["evidence"])
    model = mj.MjModel.from_binary_path(str(attempt/"compiled_model.mjb"))
    data = mj.MjData(model)
    qpos = state_rows(attempt/"states.npz")[STARTUP:]
    weights = projection._balanced_weights(template["events"])
    samples = []
    for event in template["events"]:
        data.qpos[:] = qpos[event["task_index"]]
        mj.mj_kinematics(model, data)
        part = model.body(event["robot_body"]).id
        anchor = data.xpos[part]+data.xmat[part].reshape(3, 3)@event["robot_local_anchor"]
        samples.append((anchor-np.asarray(event["original_contact_world"]))[:2])
    samples = np.asarray(samples)
    center = [projection._weighted_median(samples[:, axis], weights) for axis in range(2)]
    sites = g_sites(center, samples, weights)
    record = {"status": "proposed", "center_offset_m": center, "offsets_m": sites,
              "ranked_contact_error_m": [float(weights@np.linalg.norm(samples-x, axis=1)) for x in sites],
              "measured_pilot": str(attempt/"states.npz"), "pilot_sha256": sha(attempt/"states.npz"),
              "template_sha256": sha(spec["template"]), "commands_sha256": sha(version["commands"])}
    out.mkdir()
    save(out/"projection.json", record)
    return record


def compact_failed_trial(directory, files):
    inventory = []
    for name in files:
        path = directory/name
        if path.is_file():
            inventory.append({"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size})
            path.unlink()
    if inventory:
        save(directory/"cleanup_inventory.json", inventory)


def g_trial(spec, version, folder, index, xy, deadline, route):
    before = time.monotonic()
    target = folder/f"site_{index:02d}"
    scene = folder/f"site_{index:02d}_scene.json"
    save(scene, shift_scene(read(spec["scene"]), xy))
    try:
        expected_tape = read(folder/"projection.json")["commands_sha256"]
        if sha(version["commands"]) != expected_tape:
            raise ValueError("G commands differ from the measured fixed tape")
        row = run_attempt(spec, target, scene, Path(version["commands"]), deadline, route)
        if not row["certified"] and row.get("certification_status") not in ("technical_error", "budget_truncated"):
            compact_failed_trial(target, ("compiled_model.mjb", "states.npz", "receipt.npz"))
            if row.get("replay"):
                compact_failed_trial(Path(row["replay"]), ("states.npz", "receipt.npz"))
    except EXCEPTIONS as error:
        row = {"status": "budget_truncated" if isinstance(error, subprocess.TimeoutExpired) else "technical_error",
               "error": type(error).__name__, "evidence": str(target), "certified": False}
        (folder/f"site_{index:02d}_error.log").write_text(traceback.format_exc())
    row.update(parent_version=version["route"], xy_offset_m=xy, active_wall_s=time.monotonic()-before)
    save(folder/f"site_{index:02d}_outcome.json", row)
    return row


def reusable_g_evidence(row):
    excluded = {"technical_error", "budget_truncated"}
    return ("progress" in row and row.get("status") not in excluded
            and row.get("certification_status") not in excluded)


def placement_campaign(specs, outcomes, route="G", deadline=None):
    preparation_started, planning_clock = now(), time.monotonic()
    waiting = {spec["folder"]: deque() for spec in specs}
    active = Counter()
    reusable, projected = {}, []
    for spec, outcome in zip(specs, outcomes):
        if outcome["winner"]:
            continue
        for version in outcome["versions"]:
            if version["certified"]:
                continue
            folder = Path(spec["folder"])/f'{version["route"]}_placement'
            try:
                proposal = project(spec, version, folder)
            except EXCEPTIONS:
                outcome["technical_errors"].append({"route": route, "version": version["route"], "error": "projection_error"})
                (Path(spec["folder"])/f'{version["route"]}_placement_error.log').write_text(traceback.format_exc())
                continue
            projected.append((spec, outcome, version, folder, proposal))
            start_cfg = read(version["scene"])
            original_cfg = read(spec["scene"])
            if start_cfg == original_cfg:
                offset = [0., 0.]
            else:
                from protocol import actor
                offset = np.subtract(actor(start_cfg)["pose"]["position"][:2],
                                     actor(original_cfg)["pose"]["position"][:2]).tolist()
            with np.load(version["commands"]) as tape:
                signature = hashlib.sha256(tape["tokens"].tobytes()+tape["hands"].tobytes()).hexdigest()
            known = (signature, proposal["template_sha256"], tuple(np.round(offset, 8)))
            if reusable_g_evidence(version):
                reusable[known] = version
            waiting[spec["folder"]].append((version, folder, proposal, signature, 0))

    preparation_s = time.monotonic()-planning_clock
    cutoff = deadline if deadline is not None else time.monotonic()+G_BATCH_S
    started = now()
    # Barrier between center trials and neighbors, with at most one live trial per source.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for centers in (True, False):
            ring = deque(zip(specs, outcomes))
            while time.monotonic() < cutoff:
                submissions = []
                for _ in range(len(ring)):
                    spec, outcome = ring[0]
                    ring.rotate(-1)
                    key = spec["folder"]
                    queue = waiting[key]
                    if outcome["winner"] or active[key] >= G_CASE_S or not queue:
                        continue
                    if centers and queue[0][-1] != 0:
                        continue
                    version, folder, proposal, signature, index = queue.popleft()
                    xy = proposal["offsets_m"][index]
                    identity = (signature, proposal["template_sha256"], tuple(xy))
                    before = time.monotonic()
                    if identity in reusable:
                        row = {**reusable[identity], "reused_evidence": True, "xy_offset_m": xy,
                               "parent_version": version["route"], "reused_from": reusable[identity]["evidence"]}
                        outcome["g_trials"].append(row)
                        save(folder/f"site_{index:02d}_outcome.json", row)
                        if row["certified"]:
                            outcome["winner"] = {**row, "route": route}
                        if index+1 < len(proposal["offsets_m"]):
                            queue.append((version, folder, proposal, signature, index+1))
                        continue
                    future = pool.submit(g_trial, spec, version, folder, index, xy,
                                         min(cutoff, before+G_CASE_S-active[key]), route)
                    submissions.append((future, spec, outcome, version, folder, proposal, signature,
                                        index, identity, before))
                    if len(submissions) == 2:
                        break
                if not submissions:
                    eligible = [waiting[s["folder"]] for s, o in zip(specs, outcomes)
                                if not o["winner"] and active[s["folder"]] < G_CASE_S]
                    if any(q and (not centers or q[0][-1] == 0) for q in eligible):
                        continue
                    break
                for future, spec, outcome, version, folder, proposal, signature, index, identity, before in submissions:
                    row = future.result()
                    elapsed = row["active_wall_s"]
                    active[spec["folder"]] += elapsed
                    outcome["g_trials"].append(row)
                    if row.get("certified"):
                        outcome["winner"] = {**row, "route": route}
                    if reusable_g_evidence(row):
                        reusable[identity] = row
                    if index+1 < len(proposal["offsets_m"]):
                        waiting[spec["folder"]].append((version, folder, proposal, signature, index+1))
    for spec, outcome, version, folder, proposal in projected:
        rows = [r for r in outcome["g_trials"] if r["parent_version"] == version["route"]]
        completed = [row for row in rows if reusable_g_evidence(row)]
        if any(row.get("certified") for row in rows):
            stopped = "certified"
        elif outcome["winner"]:
            stopped = "another_version_certified"
        elif len(completed) == len(proposal["offsets_m"]):
            stopped = "search_complete"
        elif time.monotonic() >= cutoff or active[spec["folder"]] >= G_CASE_S or any(
                row.get("status") == "budget_truncated" or row.get("certification_status") == "budget_truncated"
                for row in rows):
            stopped = "budget_truncated"
        else:
            stopped = "technical_error"
        save(folder/"search_result.json", {"preparation_started_at": preparation_started,
                                           "batch_preparation_wall_s": preparation_s,
                                           "started_at": started, "ended_at": now(), "stop_reason": stopped,
                                           "launched": sum(not r.get("reused_evidence", False) for r in rows),
                                           "executed": sum(not r.get("reused_evidence", False) for r in completed),
                                           "technical_errors": sum(
                                               r.get("status") == "technical_error" or r.get("certification_status") == "technical_error"
                                               for r in rows),
                                           "reused": sum(r.get("reused_evidence", False) for r in rows),
                                           "candidates": len(proposal["offsets_m"]),
                                           "cumulative_source_active_s": active[spec["folder"]]})
    return outcomes


def report(contract, outcomes, started, tick):
    task_rows = []
    for task in contract["cases"]:
        rows = [row for row in outcomes if row["task"] == task]
        result = Counter(row["winner"]["route"] for row in rows if row["winner"])
        for row in rows:
            attempts = row["versions"]+row["g_trials"]+row.get("grpo", {}).get("deployments", [])
            result["native"] += any(r.get("native_success") for r in attempts)
            result["one_cm"] += any(r.get("one_cm") for r in attempts)
            result["technical"] += bool(row["technical_errors"] or any(
                r.get("status") == "technical_error" or r.get("certification_status") == "technical_error" for r in attempts)
                or row["grpo"]["status"] == "technical_error")
            folder = Path(row["spec"]).parent
            g_cutoff = any(read(p)["stop_reason"] == "budget_truncated"
                           for p in folder.glob("*_placement/search_result.json"))
            result["budget"] += bool(g_cutoff or row["grpo"].get("training_budget_truncated")
                                     or row["grpo"]["status"] == "budget_truncated" or any(
                r.get("status") == "budget_truncated" or r.get("certification_status") == "budget_truncated" for r in attempts))
            result["grpo_not_triggered"] += row["grpo"]["status"] == "not_triggered"
        task_rows.append((task, result))
    timings = [read(path) for path in (RUN/"cases").rglob("timing.json")]
    physics_steps = sum(x["physics_steps"] for x in timings)
    physics_steps += sum(row["grpo"].get(key, 0) for row in outcomes for key in
                         ("training_physics_steps", "evaluation_physics_steps", "initialization_physics_steps"))
    audit = {"started_at": started, "ended_at": now(), "wall_s": time.monotonic()-tick,
             "planning_s": sum(read(p)["wall_s"] for p in (RUN/"cases").rglob("inference.json")),
             "simulation_wall_s": sum(x["simulation_wall_s"] for x in timings),
             "grpo_training_wall_s": sum(row["grpo"].get("training_wall_s", 0) for row in outcomes),
             "rendering_s": 0, "physics_steps": physics_steps, "cases": len(outcomes)}
    save(RUN/"execution_audit.json", audit)
    save(RUN/"results.json", outcomes)
    totals = Counter()
    lines = [f'# {RUN.name}', "", f'正式执行 {started} 至 {audit["ended_at"]}。墙钟 {audit["wall_s"]:.1f} 秒，新增物理步 {physics_steps}。',
             "", "Astra 校准接近段，G 固定命令摆位，随后对符合条件的候选实施连续 GRPO。正式认证要求原生成功、无跌倒、均值 5 cm 和独立精确回放。",
             "", "| 任务 | 首次直出 | 修订直出 | G 新增 | GRPO 新增 | 最终 | 原生通过 | 1 cm | 技术错误 | 预算截断 | 未触发 GRPO |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task, count in task_rows + [("整体", totals)]:
        if task != "整体":
            totals.update(count)
        denominator = 100 if task == "整体" else COUNT
        final = sum(count[route] for route in ROUTES)
        fields = [*[count[route] for route in ROUTES], final, count["native"], count["one_cm"],
                  count["technical"], count["budget"], count["grpo_not_triggered"]]
        lines.append(f"| {task} | "+" | ".join(f"{n}/{denominator}" for n in fields)+" |")
    lines += ["", "每项以十条源示范为分母。历史 5 cm 结果仅作背景。", "",
              "[100 条明细](results.json) · [样本](sample_manifest.json) · [执行审计](execution_audit.json)",
              ""]
    (RUN/"REPORT.md").write_text("\n".join(lines))


def run():
    contract = freeze()
    if sha(RUN/"experiment.json") != (RUN/"contract.sha256").read_text().strip():
        raise ValueError("Formal experiment record changed")
    for filename, expected in read(RUN/"source_hashes.json").items():
        if sha(filename) != expected:
            raise ValueError(f"Formal input changed: {filename}")
    started, tick = now(), time.monotonic()
    outcomes = []
    identity = read(RUN/"planner_identity.json")
    # Independent CLI/physics processes avoid sharing native controller hooks.
    for task in read(SUITE)["tasks"]:
        print(now(), task, "Astra started", flush=True)
        specs = contract["cases"][task]
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(astra, spec, identity, {"task": task, "source_id": spec["source_id"],
                        "archive_episode": spec["archive_episode"], "source_dataset": spec["source_dataset"],
                        "spec": str(Path(spec["folder"])/"case.json")}) for spec in specs]
            current = [future.result() for future in pending]
        print(now(), task, "G started", flush=True)
        placement_campaign(specs, current)
        for spec, outcome in zip(specs, current):
            if outcome["winner"]:
                outcome["grpo"]["reason"] = "already_certified"
            else:
                outcome["grpo"]["reason"] = "no_eligible_complete_candidate"
                base = rescue_seed([r for r in outcome["versions"]+outcome["g_trials"] if "progress" in r])
                if base is not None:
                    print(now(), task, spec["archive_episode"], "GRPO started", flush=True)
                    from rescue import run_rescue
                    outcome["grpo"] = run_rescue(spec, base)
                    if outcome["grpo"].get("winner"):
                        outcome["winner"] = {**outcome["grpo"]["winner"], "route": "GRPO"}
            save(Path(spec["folder"])/"outcome.json", outcome)
        outcomes.extend(current)
        save(RUN/"partial_results.json", outcomes)
        print(now(), task, "completed", sum(bool(row["winner"]) for row in current), "/", len(current), flush=True)
    report(contract, outcomes, started, tick)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["check-cohort", "run"])
    if cli.parse_args().action == "run":
        run()
    else:
        print(sum(map(len, check_manifest().values())))
