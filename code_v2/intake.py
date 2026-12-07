"""Qualify the original Basic 10 tapes before opening the formal experiment."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np

from workflow import HUMANO, ROOT, RUN, now, read, save, sha

SOURCE = ROOT / "experiments/2026-10/13/20261013_cap_ten_tasks/dataset"
ARCHIVE_ROOT = ROOT / "experiments/2026-10/31"
BACKGROUND = ROOT / "experiments/2026-12/03/20261203_2018_humano_basic10_5cm"
SUITE = HUMANO / "configs/suites/basic.json"
TEMPLATE = ROOT / "cap-sim/docs/experiment-record.template.json"
WRAPPER = ROOT / "cap-sim/scripts/humano_python.sh"
NATIVE = HUMANO / "scripts/run/replay_motion_tokens_handoff.py"
VERIFICATION = RUN / "input_verification_v2"
CODE = Path(__file__).resolve().parent
STARTUP, SUBSTEPS = 400, 4
COUNT, SEED = 10, 73


def ordered_episodes(rows):
    by_source = {}
    for row in sorted(rows, key=lambda row: (row["source_id"], row.get("remote_dataset", ""), row["episode"])):
        by_source.setdefault((row.get("remote_dataset"), row["source_id"]), row)
    ordered = list(by_source.values())
    random.Random(SEED).shuffle(ordered)
    return ordered


def approach_window(contact, length):
    """Use the first token period that contains valid contact."""
    end = contact - 10
    start = end - 75
    if not 0 < start < end < contact < length:
        raise ValueError(f"Contact at token {contact} leaves no complete approach and prefix")
    return start, end


def exact(first, second):
    return (first.shape == second.shape and first.dtype == second.dtype
            and first.tobytes() == second.tobytes())


def verify_tapes(original, hands, deployed, deployed_hands, window):
    start, end = window
    if (original.shape != deployed.shape or original.dtype != deployed.dtype
            or not 0 < start < end < len(original)
            or not exact(original[:start], deployed[:start])
            or not exact(original[end:], deployed[end:])
            or not exact(hands, deployed_hands) or not np.isfinite(deployed).all()):
        raise ValueError("Command shape, precision, preserved token segments or hand commands changed")


def validate_runtime():
    runtime = read(RUN / "runtime.json")
    if (not runtime["passed"] or not runtime["sessions_loaded"]
            or runtime["versions"]["onnxruntime"] != "1.23.2"
            or runtime["versions"]["tensorrt"] != "10.13.0.35"
            or runtime["sonic_version"] != "1.0"
            or set(runtime["model_sha256"]) != set(runtime["actual_session_providers"])
            or len(runtime["model_sha256"]) != 3
            or set(map(tuple, runtime["actual_session_providers"].values())) != {("CPUExecutionProvider",)}):
        raise ValueError("Runtime check must prove that all three pinned SONIC sessions loaded on CPU")
    return runtime


def scan(task):
    dataset = SOURCE / task
    info = read(dataset / "meta/info.json")
    metadata = dataset / "meta/episodes.jsonl"
    expected_remote = read(SUITE)["evaluation_time_budget"]["tasks"][task]["training_dataset_path"]
    raw_apple = "/home/lipy/bsh/HUMANO/data/sonic_pico_lerobot_native/basic/" + task
    qualified = "/home/lipy/bsh/data/HUMANO/token_replay_default_qualified/basic/" + task
    eligible, excluded = [], Counter()
    for line in metadata.read_text().splitlines():
        row = json.loads(line)
        replay = row["sonic_replay"]
        original = replay["result"]
        episode = row["episode_index"]
        if replay["source"] not in {expected_remote, raw_apple, qualified}:
            excluded["unresolved_original_provenance"] += 1
        elif replay.get("extra_tail_frames", 0) or replay.get("retry_branch"):
            excluded["modified_original_tape"] += 1
        elif replay["source"] == qualified and not (
                replay.get("native_endpoint") and replay["native_endpoint"]["recorded_tokens"] == row["length"]):
            excluded["missing_original_tape_endpoint_evidence"] += 1
        elif row.get("success") is False or row.get("partial_reason") or episode in info.get("discarded_episode_indices", []):
            excluded["discarded_or_partial_source"] += 1
        elif not (replay["accepted"] and original["final_success"] and not original["fall_detected"]):
            excluded["original_success_not_supported"] += 1
        elif not row["length"] == original["recorded_tokens_consumed"] == original["recorded_token_count"]:
            excluded["incomplete_archived_tape"] += 1
        elif not (replay["fps"] == 50 and replay["physics_dt"] == .005 and replay["steps_per_token"] == 4):
            excluded["unsupported_recorded_clock"] += 1
        else:
            eligible.append({"source_id": replay["source_episode_index"], "episode": episode,
                             "remote_dataset": replay["source"], "archive_provider": replay["provider"],
                             "archive_startup": replay["mode"], "frames": row["length"],
                             "parquet": str(dataset / info["data_path"].format(
                                 episode_chunk=episode // info["chunks_size"], episode_index=episode)),
                             "record": row})
    ordered = ordered_episodes(eligible)
    excluded["repeated_original_episode"] = len(eligible) - len(ordered)
    return {"task": task, "dataset": str(dataset), "metadata": str(metadata),
            "info": str(dataset/"meta/info.json"), "ordered": ordered,
            "total_exported": len(metadata.read_text().splitlines()), "excluded": dict(excluded)}


def load_commands(candidate):
    import pyarrow.parquet as pq

    columns = ["action.motion_token", "action.wbc", "teleop.left_hand_joints",
               "teleop.right_hand_joints", "sim.time", "sim.qpos", "sim.qvel",
               "sim.nq", "sim.nv", "hand_type", "sonic_tick", "sonic_run_id"]
    table = pq.read_table(candidate["parquet"], columns=columns)
    tokens = np.stack(table["action.motion_token"].to_pylist())
    hands = np.stack(table["action.wbc"].to_pylist())[:, 29:43]
    recorded_hands = np.column_stack(
        [np.stack(table[key].to_pylist()) for key in columns[2:4]])
    times = table["sim.time"].to_numpy()
    ticks = table["sonic_tick"].to_numpy()
    if (tokens.shape != (candidate["frames"], 64) or hands.shape != (len(tokens), 14)
            or tokens.dtype != np.float64 or hands.dtype != np.float64
            or not np.isfinite(tokens).all() or not np.isfinite(hands).all()
            or not exact(hands, recorded_hands) or set(table["hand_type"].to_pylist()) != {"dex3"}
            or not np.all(np.diff(ticks) == 1) or len(set(table["sonic_run_id"].to_pylist())) != 1
            or not np.allclose(np.diff(times), .02, rtol=0, atol=1e-7)):
        raise ValueError("Archived command values, hand identity or 50 Hz timing cannot be verified")
    return tokens, hands


def binding_files(scans):
    old = read(BACKGROUND/"experiment.json")
    earlier_assets = set()
    for archive in sorted(ARCHIVE_ROOT.glob("*humano_native_*")):
        if (archive/"source_asset_manifest.json").is_file():
            earlier_assets.update(read(archive/"source_asset_manifest.json"))
    resources = HUMANO/"data/resources"
    files = [RUN/"approved-plan.md", RUN/"runtime.json", RUN/"launch_verify.sh", SUITE, TEMPLATE, WRAPPER,
             NATIVE, BACKGROUND/"experiment.json", BACKGROUND/"runtime.json",
             *CODE.glob("*.py"), *[Path(p) for p in earlier_assets if Path(p).is_file()]]
    files += list((HUMANO/"src/humano").rglob("*.py"))
    files += [p for p in (resources/"robots").rglob("*") if p.is_file()]
    files += [p for p in (HUMANO/"third_party/decoupled_wbc").rglob("*.onnx") if p.is_file()]
    for scan_result in scans:
        files += [Path(scan_result["metadata"]), Path(scan_result["info"])]
        for candidate in scan_result["ordered"]:
            files.append(Path(candidate["parquet"]))
            cfg = json.loads(candidate["record"]["environment_config"])
            for actor in cfg["layout"]["actors"].values():
                path = (actor.get("asset") or {}).get("usd_path", "")
                if "data/resources/" in path:
                    asset = resources / path.split("data/resources/", 1)[1]
                    if asset.is_file():
                        files += [p for p in asset.parent.rglob("*") if p.is_file()]
            scene = (cfg["dr_state_dict"].get("scene") or {}).get("data_dir")
            if scene:
                folder = resources/scene
                if folder.is_dir():
                    files += [p for p in folder.rglob("*") if p.is_file()]
    for name in validate_runtime()["model_sha256"]:
        files.append(Path(os.environ["CAP_SIM_HUMANO_ROOT"])/"third_party/gear_sonic_deploy"/name)
    files.append(HUMANO/"third_party/gear_sonic_deploy/policy/release/model_decoder.onnx")
    return {str(path): sha(path) for path in sorted(set(files))}, old


def freeze(scans):
    if VERIFICATION.exists():
        raise FileExistsError("Input verification already exists. Preserve its frozen protocol.")
    VERIFICATION.mkdir()
    hashes, baseline = binding_files(scans)
    save(VERIFICATION/"source_hashes.json", hashes)
    save(VERIFICATION/"inventory.json", scans)
    differences = {
        "baseline": str(BACKGROUND),
        "scope": "Original scene and original exact tape only; qualify a source pool, no candidate generation.",
        "archive_startup_provider": "Historical export provider and startup are retained as metadata. "
        "Missing pinned-runtime evidence is checked under the background native default startup and CPU.",
        "unchanged": ["Native physics and reset", "Native success and fall predicates", "Exact original hand tape"],
        "timing": "Native 200 Hz, 50 Hz command tape. Full source tape, no early break at success.",
    }
    save(VERIFICATION/"comparison_diff.json", differences)
    book = read(TEMPLATE)
    book.update(record_status="frozen", experiment_id=RUN.name, record_role="input_verification",
                created_at=now(), cases={s["task"]: len(s["ordered"]) for s in scans})
    book["purpose"].update(hypothesis="Qualify ten independently usable original source tapes per Basic task.",
                           baseline_paths=[str(BACKGROUND), str(SOURCE)],
                           planned_changes=[differences["scope"]], invariants=differences["unchanged"],
                           known_confounders=[differences["archive_startup_provider"]])
    book["runtime"].update(actual_loaded_session_evidence="../runtime.json",
                           model_hashes=validate_runtime()["model_sha256"], python_version=sys.version,
                           gear_sonic_package_version=validate_runtime()["sonic_package_version"],
                           render_device="No rendering scheduled")
    book["physics"].update(baseline["physics"])
    book["physics"].update(asset_and_initial_state_manifest="source_hashes.json and per-episode original scene",
                           acceptance_source_and_hash="Hashed native task source and replay entry",
                           acceptance_thresholds="Native successful full tape, no fall, valid contact and full approach")
    book["control"].update(stage_interfaces=baseline["control"]["stage_interfaces"][:3],
                           actual_mode_log="Per-attempt states.npz, result.json and timing.json")
    book["pipeline"].update(entrypoint=str(RUN/"launch_verify.sh"), ordered_steps=[
        "scan exported genuine original recordings", "seed 73 order", "reuse matching pinned source evidence or native replay",
        "measure contact", "freeze selection only when all tasks reach ten"],
        source_snapshot_and_hashes="source_hashes.json and inventory.json",
        git_commit_and_dirty_patch="Experiment-scoped scripts and hashed native tree",
        planner_identity_and_prompt_hash="No planner in source verification", external_model_calls=False,
        original_actions_visible=True, feedback_and_reflection_rules="Only collect original evidence",
        allowed_retry_changes=[])
    book["budget"].update(attempts_per_case=1, recovery_attempts=0, feedback_calls=0,
                          simulation_seconds_per_attempt="2 + N × .02; 180s per original source")
    book["metrics"].update(target_definition="Original configured asset and task-specific operating link",
                           sampling_and_alignment="First effective contact from 200 Hz contact evidence; floor to containing 50 Hz token",
                           tracking_error_definition="Not applicable to original-tape qualification",
                           endpoint_error_definition="Native full-tape success and fall status",
                           orientation_error_definition="Contact body and target poses retained",
                           base_drift_definition="Native recorded initial and full trajectory state",
                           failure_truncation_rule="Technical exceptions retained. No partial tape qualifies.")
    book["preflight"].update(comparison_diff_path="comparison_diff.json", passed=True,
                             evidence_paths=["../runtime.json", "source_hashes.json", "inventory.json"])
    book["execution"].update(started_at="execution_audit.json", ended_at="execution_audit.json",
                             audit_path="execution_audit.json", contract_sha256="contract.sha256",
                             timing_path="execution_audit.json", results_path="results.json")
    save(VERIFICATION/"experiment.json", book)
    (VERIFICATION/"contract.sha256").write_text(sha(VERIFICATION/"experiment.json")+"\n")


def archived_source(task, config, tokens, hands):
    name = task.removeprefix("G1Wholebody").removesuffix("Teleop")
    for directory in ARCHIVE_ROOT.glob(f"*humano_native_{name}"):
        result = read(directory/"result.json")
        if not result["accepted"] or result["fall_detected"] or config != read(directory/"environment_config.json"):
            continue
        runtime = read(directory/"runtime.json")
        if runtime["model_sha256"] != validate_runtime()["model_sha256"]:
            continue
        with np.load(directory/"inputs.npz", allow_pickle=False) as tape:
            if exact(tape["tokens"], tokens) and exact(tape["hands"], hands):
                return directory, result
    return None


def replay_command(task, scene, tape, out):
    return [str(WRAPPER), str(CODE/"physics.py"), task, str(scene), str(tape), str(out)]


def qualify(task, candidate, hashes, signatures):
    import observations as obs

    episode = candidate["source_id"]
    out = VERIFICATION/"cases"/task/f"export_{candidate['episode']:06d}"
    out.mkdir(parents=True)
    config = json.loads(candidate["record"]["environment_config"])
    uid = config["uid"]
    expected = task.removeprefix("G1Wholebody").removesuffix("Teleop")
    if not uid.startswith("g1_wholebody_") or not uid.endswith("_teleop") or (
            uid.removeprefix("g1_wholebody_").removesuffix("_teleop").replace("_", "") != expected.lower()):
        raise ValueError("Scene and Basic task identity differ")
    if sha(candidate["parquet"]) != hashes[candidate["parquet"]]:
        raise ValueError("Frozen source parquet changed")
    tokens, hands = load_commands(candidate)
    signature = hashlib.sha256(tokens.tobytes() + hands.tobytes()).hexdigest()
    if signature in signatures:
        return {"source_id": episode, "status": "duplicate_tape", "path": str(out)}
    scene, tape = out/"scene.json", out/"commands.npz"
    save(scene, config)
    np.savez_compressed(tape, tokens=tokens, hands=hands)
    save(out/"input.json", {"task": task, "source_id": episode, "archive_episode": candidate["episode"],
                           "provider": candidate["archive_provider"], "startup": candidate["archive_startup"],
                           "scene_sha256": sha(scene), "tape_sha256": sha(tape), "parquet": candidate["parquet"],
                           "parquet_sha256": hashes[candidate["parquet"]], "started_at": now()})
    previous = archived_source(task, config, tokens, hands)
    baseline = out
    if previous is not None:
        baseline, result = previous
    else:
        with (out/"execution.log").open("w") as log:
            command = replay_command(task, scene, tape, out)
            subprocess.run(command, cwd=HUMANO, timeout=180, check=True, stdout=log, stderr=subprocess.STDOUT)
        result = read(out/"result.json")
    accepted = result["accepted"] and not result["fall_detected"]
    detail = {"source_id": episode, "archive_episode": candidate["episode"], "path": str(out), "baseline_path": str(baseline),
              "reused_original_evidence": previous is not None, "native_success": result["final_success"],
              "fall": result["fall_detected"], "physics_steps": 0 if previous else result["physics_steps"]}
    if not accepted:
        return dict(detail, status="native_replay_failed")
    model = baseline/"compiled_model.mjb"
    states = baseline/"states.npz"
    _, observation, template = obs.measures(task, config, model, states, out)
    if not template["window"] or not observation["parts"]:
        return dict(detail, status="no_valid_contact")
    contact_step = min(e["task_index"] for e in template["events"])
    contact = contact_step // SUBSTEPS
    try:
        start, end = approach_window(contact, len(tokens))
    except ValueError:
        return dict(detail, status="insufficient_approach_window", contact_step=contact_step, contact_token=contact)
    signatures.add(signature)
    return dict(detail, status="qualified", task=task, uid=uid, source_dataset=candidate["remote_dataset"],
                frames=len(tokens), hand="dex3", signature=signature,
                scene=str(scene), tape=str(tape), baseline_path=str(baseline),
                scene_sha256=sha(scene), tape_sha256=sha(tape), model=str(model), states=str(states),
                contact_step=contact_step, contact_token=contact, approach=[start, end],
                parts=observation["parts"], target=observation["target"],
                template=str(out/"contact_template.json"), trace=str(out/"pose_trace.npz"))


def qualify_task(scan_result, hashes):
    task = scan_result["task"]
    rows, accepted, signatures = [], [], set()
    for candidate in scan_result["ordered"]:
        started, tick = now(), time.monotonic()
        source_id = candidate["source_id"]
        out = VERIFICATION/"cases"/task/f"export_{candidate['episode']:06d}"
        try:
            row = qualify(task, candidate, hashes, signatures)
        except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError):
            out.mkdir(parents=True, exist_ok=True)
            (out/"error.log").write_text(traceback.format_exc())
            row = {"source_id": source_id, "archive_episode": candidate["episode"], "status": "technical_error", "path": str(out)}
            if (out/"timing.json").is_file():
                row["physics_steps"] = read(out/"timing.json")["physics_steps"]
        row.update(started_at=started, ended_at=now(), wall_s=time.monotonic()-tick)
        save(out/"qualification.json", row)
        rows.append(row)
        print(task, source_id, row["status"], flush=True)
        if row["status"] == "qualified":
            accepted.append(row)
        if len(accepted) == COUNT:
            break
    return {"task": task, "selected": accepted, "attempted": rows, "eligible_inventory": len(scan_result["ordered"]),
            "excluded": scan_result["excluded"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["scan", "verify"])
    action = parser.parse_args().action
    tasks = read(SUITE)["tasks"]
    scans = [scan(task) for task in tasks]
    if action == "scan":
        for s in scans:
            print(s["task"], len(s["ordered"]), s["excluded"])
        return
    from gymnasium.envs.registration import registry
    import humano.envs
    missing_registrations = [task for task in tasks if f"humano/{task}-v0" not in registry]
    if missing_registrations:
        raise ValueError(f"Basic tasks are missing Gym registrations: {missing_registrations}")
    freeze(scans)
    if sha(VERIFICATION/"experiment.json") != (VERIFICATION/"contract.sha256").read_text().strip():
        raise ValueError("Frozen qualification record changed")
    started, tick = now(), time.monotonic()
    hashes = read(VERIFICATION/"source_hashes.json")
    with ThreadPoolExecutor(max_workers=2) as workers:
        by_task = list(workers.map(lambda scan_result: qualify_task(scan_result, hashes), scans))
    save(VERIFICATION/"results.json", by_task)
    missing = {item["task"]: COUNT-len(item["selected"]) for item in by_task if len(item["selected"]) < COUNT}
    audit = {"started_at": started, "ended_at": now(), "wall_s": time.monotonic()-tick,
             "simulation_wall_s": sum(read(Path(r["path"])/"timing.json")["simulation_wall_s"]
                                      for task in by_task for r in task["attempted"]
                                      if (Path(r["path"])/"timing.json").is_file()),
             "planning_s": 0, "rendering_s": 0, "physics_steps": sum(
                 r.get("physics_steps", 0) for task in by_task for r in task["attempted"]),
             "missing": missing}
    save(VERIFICATION/"execution_audit.json", audit)
    if missing:
        raise SystemExit(f"Preparation gate blocked: {missing}")
    sample = {item["task"]: item["selected"] for item in by_task}
    save(RUN/"sample_manifest.json", sample)
    (RUN/"sample_manifest.sha256").write_text(sha(RUN/"sample_manifest.json")+"\n")
    print("Frozen cohort: 10 tasks × 10 distinct verified originals", flush=True)


if __name__ == "__main__":
    main()
