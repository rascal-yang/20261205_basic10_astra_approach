"""Execute native reset-and-replay with optional in-place live approach encoding."""
import argparse
from pathlib import Path
import os

import mujoco as mj
import numpy as np

from approach import frame, local_pose
from intake import STARTUP, SUBSTEPS, exact, verify_tapes
from mode0 import Encoder
from observations import projection
import physics
from workflow import read, save, sha

ENCODER = Path(os.environ["CAP_SIM_HUMANO_ROOT"])/"third_party/gear_sonic_deploy/policy/release/model_encoder.onnx"


def phase(index, window, live):
    if not live:
        return "fixed_raw_tokens"
    start, end = window
    if index < start:
        return "original_prefix"
    if index < end:
        return "live_mode0"
    return "original_suffix"


def attach(native, spec, encoder, receipt):
    original_run = native.run_mode
    controller_class = native.SonicController
    original_prime = native.reset_and_prime_for_recorded_tokens
    original_action = native.sonic_action
    original_eval = native.evaluate_physics_step
    model_parts = None

    def forward(dataset, config, tokens, hands, *args, **kwargs):
        class Controller(controller_class):
            token_index = 0
            primes = 0

            def step(self, robot_state, token):
                if self.primes == 2 and self.needs_new_token:
                    index = self.token_index
                    self.token_index += 1
                    mode = phase(index, spec["approach"], encoder is not None)
                    if mode == "live_mode0":
                        tokens[index] = encoder(index, robot_state)
                        token = tokens[index]
                    receipt["modes"].append(mode)
                return super().step(robot_state, token)

        def prime(controller, state):
            original_prime(controller, state)
            controller.primes += 1

        native.SonicController = Controller
        native.reset_and_prime_for_recorded_tokens = prime
        return original_run(dataset, config, tokens, hands, *args, **kwargs)

    def action(command, hand):
        result = original_action(command, hand)
        executed = np.array([m.q for side in ("left_hand_cmd", "right_hand_cmd")
                             for m in result.parameters[side].motor_cmd])
        if not np.array_equal(executed, hand.astype(np.float32)):
            raise ValueError("Native motor hand commands differ from the native hand conversion")
        receipt["hands"].append(hand.copy())
        return result

    def evaluate(raw, fall, task_phase):
        nonlocal model_parts
        fall, success = original_eval(raw, fall, task_phase)
        if not task_phase:
            return fall, success
        model, data, task = raw.mjModel, raw.mjData, raw.task
        if model_parts is None:
            target_body = model.body(spec["target"]).id
            objects = projection._descendants(model, target_body)
            contact_names = set(read(spec["template"])["operating_contact_bodies"])
            allowed = {model.body(name).id for name in contact_names}
            model_parts = objects, allowed, data.xpos[target_body, :2].copy()
        objects, allowed, initial_xy = model_parts
        contact_force = np.zeros(6)
        contact = False
        for i, item in enumerate(data.contact):
            a, b = [int(model.geom_bodyid[g]) for g in (item.geom1, item.geom2)]
            if not ((a in objects and b in allowed) or (b in objects and a in allowed)):
                continue
            mj.mj_contactForce(model, data, i, contact_force)
            if contact_force[0] > .1:
                contact = True
                receipt["contacts"].append({"step": STARTUP+len(receipt["progress"])+1,
                                            "bodies": [model.body(a).name, model.body(b).name],
                                            "normal_N": float(contact_force[0])})
        if "Pick" in spec["task"]:
            # The native lift evaluator already applies the source height and exact task scaling.
            progress = raw._task_evaluation[1] / task.success_criteria
        elif "ButtonPress" in spec["task"]:
            progress = task._button_hold_count / task.hold_steps
        elif "ChairSit" in spec["task"]:
            progress = task._sit_hold_count / task.hold_steps
        else:
            origin = next((getattr(task, key) for key in ("_init_target_xy", "_init_chair_xy", "_init_dolly_xy")
                           if getattr(task, key, None) is not None), initial_xy)
            progress = np.linalg.norm(data.xpos[model.body(spec["target"]).id, :2]-np.asarray(origin)[:2])
            progress /= task.move_threshold_m
        receipt["progress"].append(float(progress))
        receipt["contact"].append(contact)
        return fall, success

    native.run_mode = forward
    native.sonic_action = action
    native.evaluate_physics_step = evaluate
    return native


def run(spec_path, scene, tape, out, reference=None, certification=False):
    from humano.mt.sonic import controller
    import onnxruntime as ort

    original_print = getattr(controller, "print", print)
    def quiet(*args, **kwargs):
        if not args or not str(args[0]).startswith("[SONIC][DEBUG]"):
            original_print(*args, **kwargs)
    controller.print = quiet

    # Thread settings affect wall time only. Both candidate and independent
    # replay execute the same pinned CPU sessions with the same settings.
    original_session = ort.InferenceSession
    def session(model, sess_options=None, *args, **kwargs):
        options = sess_options if sess_options is not None else ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return original_session(model, options, *args, **kwargs)
    ort.InferenceSession = session

    spec = read(spec_path)
    with np.load(tape) as commands:
        original, hands = commands["tokens"], commands["hands"]
    saved = tape
    encoder = None
    if reference:
        with np.load(reference) as r:
            if [int(r["start"]), int(r["end"])] != spec["approach"] or r["body"].shape != (len(original), 36):
                raise ValueError("Live reference differs from frozen approach window and tape length")
            encoder = Encoder(ENCODER, r["body"], start=spec["approach"][0])
        saved = out/"commands.npz"
        np.savez_compressed(saved, tokens=original, hands=hands)
    receipt = {"modes": [], "hands": [], "contacts": [], "progress": [], "contact": []}
    native_loader = physics.load_native
    physics.load_native = lambda: attach(native_loader(), spec, encoder, receipt)
    try:
        physics.run(spec["task"], scene, saved, out, verification=certification or None)
    finally:
        physics.load_native = native_loader
    with np.load(out/"states.npz") as captured:
        executed = captured["tokens"][STARTUP::SUBSTEPS]
    actual = np.asarray(receipt["hands"])[-len(original)*SUBSTEPS:]
    if not exact(actual, np.repeat(hands, SUBSTEPS, axis=0)):
        raise RuntimeError("The applied native hands differ from the frozen source hand tape")
    wanted = [phase(i, spec["approach"], encoder is not None) for i in range(len(original))]
    if receipt["modes"] != wanted:
        raise RuntimeError("Native token phase receipt does not match the frozen boundaries")
    if reference:
        start, end = spec["approach"]
        verify_tapes(original, hands, executed, actual[::SUBSTEPS], (start, end))
        if not np.array_equal(executed[start:end], encoder.tokens):
            raise RuntimeError("Executed approach tokens differ from live encoder outputs")
        np.savez_compressed(saved, tokens=executed, hands=actual[::SUBSTEPS])
        np.savez_compressed(out/"encoder_inputs.npz", observation=encoder.inputs, tokens=encoder.tokens,
                            tokens_indices=np.arange(start, end), mode=np.asarray(receipt["modes"]))
    elif not exact(executed, original):
        raise RuntimeError("Fixed replay changed a token value or its precision")
    np.savez_compressed(out/"receipt.npz", hands=actual, modes=receipt["modes"],
                        progress=receipt["progress"], contact=receipt["contact"])
    if not certification:
        save(out/"contacts.json", receipt["contacts"])
    result = read(out/"result.json")
    result.update(tape_sha256=sha(saved), original_tape_sha256=sha(tape), command_path=str(saved),
                  execution_modes=list(dict.fromkeys(receipt["modes"])), hands_exact=True,
                  peak_native_progress=max(receipt["progress"]), valid_operating_contact=any(receipt["contact"]))
    if encoder is not None:
        result.update(encoder_sha256=sha(ENCODER), encoder_providers=encoder.session.get_providers(),
                      reference_sha256=sha(reference), executed_mode0_tokens=len(encoder.tokens))
    save(out/"result.json", result)


def report_handoff(spec, trial, model, trial_rows, original_rows, scene):
    data = mj.MjData(model)
    target, parts = spec["target"], spec["parts"]
    names = list(dict.fromkeys([target, *parts, "pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]))
    end = spec["approach"][1]
    at = STARTUP+SUBSTEPS*end-1
    first = frame(model, data, trial_rows[at-SUBSTEPS], names)
    current = frame(model, data, trial_rows[at], names)
    desired = frame(model, data, original_rows[at], names)
    with np.load(trial/"states.npz") as states:
        velocity = states["qvel"][at].copy()
    out = {}
    for part in parts:
        local = local_pose(*current[part], *current[target])
        wanted = local_pose(*desired[part], *desired[target])
        speed = (current[part][0]-first[part][0]-current[target][0]+first[target][0])/.02
        actual_orientation = current[target][1].inv()*current[part][1]
        source_orientation = desired[target][1].inv()*desired[part][1]
        out[part] = {"measured_target_frame": local, "source_target_frame": wanted,
                     "position_error_m": float(np.linalg.norm(np.subtract(local["xyz_m"], wanted["xyz_m"]))),
                     "orientation_error_rad": float((actual_orientation.inv()*source_orientation).magnitude()),
                     "velocity_relative_to_target_world_m_s": speed.tolist()}
    supports = {}
    data.qpos[:] = trial_rows[at]
    data.qvel[:] = velocity
    mj.mj_forward(model, data)
    for name in names[-2:]:
        descendants = projection._descendants(model, model.body(name).id)
        supports[name] = {"xyz_m": current[name][0].tolist(), "ground_contact": any(
            ((int(model.geom_bodyid[c.geom1]) in descendants and model.geom_bodyid[c.geom2] == 0)
             or (int(model.geom_bodyid[c.geom2]) in descendants and model.geom_bodyid[c.geom1] == 0))
            and c.dist <= 0 for c in data.contact)}
    return {"token": end, "operating_parts": out, "root_qpos": trial_rows[at, :7].tolist(),
            "root_velocity": velocity[:6].tolist(), "supports": supports, "scene": str(scene)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("spec_path", "scene", "tape", "out"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--certification", action="store_true")
    run(**vars(cli.parse_args()))
