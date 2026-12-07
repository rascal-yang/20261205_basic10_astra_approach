"""Fresh native HUMANO replay with complete per-step evidence."""
import argparse
import importlib.util
import logging
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from workflow import HUMANO, now, read, save, sha

NATIVE = HUMANO / 'scripts/run/replay_motion_tokens_handoff.py'
MODE = 'wbc_sonic_default'


def load_native():
    spec = importlib.util.spec_from_file_location('basic18_native', NATIVE)
    native = importlib.util.module_from_spec(spec)
    source = NATIVE.read_text()
    early_stop = 'if final_success and last_token_steps == STEPS_PER_TOKEN:'
    if source.count(early_stop) != 1:
        raise RuntimeError('Reviewed native full-tape adaptation no longer applies')
    exec(compile(source.replace(early_stop, 'if False:  # full source tape budget'),
                 str(NATIVE), 'exec'), native.__dict__)
    return native


def run(task, scene, tape, out, verification=None):
    logging.disable(logging.DEBUG)
    os.chdir(HUMANO)
    native = load_native()
    cfg = read(scene)
    with np.load(tape) as commands:
        tokens, hands = commands['tokens'], commands['hands']
    timings = {'started_at': now(), 'planning_s': 0, 'rendering_s': 0}
    tic = time.monotonic()
    phases, positions, velocities, controls, success, motors, used_tokens, initial = (
        [], [], [], [], [], [], [], [])
    runtime = {}
    initialize = native.initialize_controller
    evaluate = native.evaluate_physics_step

    def initializer(raw, mode, provider):
        result = initialize(raw, mode, provider)
        decoder = result[1]._policy._session
        runtime.update(decoder_providers=decoder.get_providers(),
                       decoder_sha256=sha(native.MODEL),
                       mujoco_version=mujoco.__version__, physics_dt=raw.mjModel.opt.timestep)
        if runtime['decoder_providers'] != ['CPUExecutionProvider']:
            raise RuntimeError('Unexpected loaded decoder provider')
        initial.append(raw.mjData.qpos.copy())
        return result

    def record(_export, _raw, controller, action, *, phase, **_kw):
        phases.append(phase)
        token = controller._token_data
        used_tokens.append(np.zeros(64) if token is None else token.copy())
        motors.append([motor for name in ('low_cmd', 'left_hand_cmd', 'right_hand_cmd')
                       for command in [action.parameters.get(name)] if command is not None
                       for m in command.motor_cmd for motor in (m.q, m.dq, m.kp, m.kd, m.tau)])

    def observer(raw, fall, task_phase):
        fall, ok = evaluate(raw, fall, task_phase)
        data = raw.mjData
        model = raw.mjModel
        if not positions and verification is None:
            mujoco.mj_saveModel(model, str(out/'compiled_model.mjb'), None)
        positions.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
        controls.append(data.ctrl.copy())
        success.append(ok)
        return fall, ok

    native.initialize_controller, native.record_control_tick, native.evaluate_physics_step = (
        initializer, record, observer)
    try:
        result = native.run_mode(Path(task), cfg, tokens, hands, MODE, None, 'cpu', 'default')
        if (result['recorded_tokens_consumed'] != len(tokens) or
            len(positions) != 400 + 4 * len(tokens) or runtime['physics_dt'] != .005):
            raise RuntimeError(f'Executed timing departed from the frozen contract: {result}')
        observed = np.asarray(used_tokens)[400::4]
        if not np.array_equal(observed, tokens):
            raise RuntimeError('Observed decoder tokens differ from exported commands')
        result.update(native_success=result['final_success'],
                      success_at_tape_end=success[-1], physics_steps=len(positions),
                      tape_sha256=sha(tape), scene_sha256=sha(scene), runtime=runtime,
                      stop_reason='full_source_tape', actual_phases=list(dict.fromkeys(phases)))
        save(out/'result.json', result)
    finally:
        n = len(positions)
        if n:
            np.savez_compressed(out/'states.npz', initial=np.asarray(initial), qpos=positions,
                                qvel=velocities, ctrl=controls, success=success,
                                phase=phases[:n], tokens=used_tokens[:n],
                                motors=np.array([np.pad(x, (0, max(map(len, motors))-len(x)))
                                                 for x in motors[:n]]))
        timings.update(ended_at=now(), physics_steps=n, simulation_wall_s=time.monotonic()-tic,
                       simulated_s=n*native.DT)
        save(out/'timing.json', timings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task')
    for name in ('scene', 'tape', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--certification', action='store_true')
    args = parser.parse_args()
    run(args.task, args.scene, args.tape, args.output, args.certification or None)
