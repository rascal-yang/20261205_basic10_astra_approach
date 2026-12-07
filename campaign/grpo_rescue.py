"""Freeze and run one native Basic-task GRPO rescue condition."""
import argparse
from contextlib import contextmanager
import copy
import importlib.util
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from motion_gate import MIN_CHANGE_M, meets_motion_gate
from grpo_reference import STARTUP, SUBSTEPS, build_reference
from grpo_session import DeadlineReached, Session, enforce_deadline, runtime_sessions
from workflow import HUMANO, ROOT, RUN, now, read, save, sha
from intake import exact, verify_tapes
from protocol import residual_tape

BASELINE = ROOT/'experiments/2026-11/06/20261106_0903_single_position_grpo_ab'
WRAPPER = ROOT/'cap-sim/scripts/humano_python.sh'
SEED = 73
TRAIN_S = 720
TOTAL_S = 900
FINAL_S = 180


def load_frozen(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def archived_modules():
    objective = load_frozen('basic10_grpo_objective', BASELINE/'objective.py')
    archived_physics = load_frozen('basic10_grpo_physics', BASELINE/'physics.py')
    names = {'physics': archived_physics, 'objective': objective}
    previous = {name: sys.modules.get(name) for name in names}
    sys.modules.update(names)
    try:
        actor = load_frozen('basic10_grpo_teacher', BASELINE/'teacher.py').Actor
        update = load_frozen('basic10_grpo_update', BASELINE/'grpo.py').grpo_update
        rank = load_frozen('basic10_grpo_rank', BASELINE/'adaptation.py').physical_evidence
        yield actor, update, objective, rank
    finally:
        for name, prior in previous.items():
            if prior is not None:
                sys.modules[name] = prior
            else:
                sys.modules.pop(name)


def append(path, row):
    import json
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False)+'\n')


def verify_contract(out):
    contract = out/'grpo_contract.json'
    if sha(contract) != (out/'grpo_contract.sha256').read_text().strip():
        raise RuntimeError('GRPO contract hash changed')
    spec = read(contract)
    for name, expected in spec['source_hashes'].items():
        if sha(name) != expected:
            raise RuntimeError(f'GRPO frozen input hash changed: {name}')
    case = Path(spec['case_manifest'])
    if spec["case_sha256"] != sha(case):
        raise RuntimeError('Native scene/asset contract hash changed')
    return spec


def arrays(path):
    with np.load(path) as tape:
        return dict(tape)


def choose_group(pool, schedule):
    coin, quantile = schedule.random(2)
    phases = sorted(pool)
    phase = phases[min(int(quantile*len(phases)), len(phases)-1)] if phases else None
    psi = copy.deepcopy(pool[phase]) if coin < .25 and phase is not None else None
    return psi, {'coin': float(coin), 'quantile': float(quantile), 'available_phases': phases}


def pose_change(session, source):
    a, b = session.spec['metric_window_tokens']
    consumed = session.index
    terminal = min(b, consumed, len(source))
    if a >= terminal:
        return None
    pose = np.concatenate((session.prefix_poses, np.asarray(session.poses)))
    return float(np.linalg.norm(pose[STARTUP//SUBSTEPS+a:STARTUP//SUBSTEPS+terminal].mean(axis=1) -
                                source[a:terminal].mean(axis=1), axis=-1).mean())


def optimized_pose_reference(out, spec):
    import mujoco
    manifest = read(spec['case_manifest'])
    baseline = Path(manifest['baseline_path'])
    model = mujoco.MjModel.from_binary_path(str(baseline/'compiled_model.mjb'))
    data = mujoco.MjData(model)
    reference = arrays(out/'reference.npz')
    names = spec['reference']['metric_parts']
    indexes = [model.body(name).id for name in names]
    positions = []
    for qpos in reference['qpos'][:spec['reference']['reference_executed_tokens']]:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        positions.append(data.xpos[indexes].copy())
    return np.asarray(positions)


def roll(session, actor, torch, gain, deadline, rank, source, psi=None, stochastic=False):
    begin = time.monotonic()
    before = session.physics_steps
    session.begin(psi)
    start_token = session.index
    start_hash = session.start_digest()
    rows, candidates = [], []
    done = False
    suffix_steps = 0
    while not done:
        enforce_deadline(deadline)
        active = session.index < session.spec["residual_end_token"]
        obs = session.observation() if active else None
        if actor is None or not active:
            raw, prob, value = np.zeros(64, dtype=np.float32), 0., 0.
        else:
            with torch.no_grad():
                dist, scalar = actor(torch.from_numpy(obs))
                sample = dist.sample() if stochastic else dist.mean
                raw, prob, value = sample.numpy(), float(dist.log_prob(sample).sum()), float(scalar)
        reward, done = session.step(raw, gain)
        if active:
            rows.append((obs, raw, prob, value, reward, done))
        elif rows:
            suffix_steps += 1
            observation, action, logp, estimate, accumulated, _ = rows[-1]
            rows[-1] = (observation, action, logp, estimate,
                        accumulated+(.99**suffix_steps)*reward, done)
        if stochastic and active:
            candidate = session.candidate()
            if candidate is not None:
                candidates.append(candidate)
    changes = pose_change(session, source)
    summary = {'native_success': session.native_success, 'accepted': session.accepted,
               'fall': bool(session.fall.fall_detected),
               'max_progress': max(v['lift_m'] for v in session.metrics),
               'physical_rank': rank(session.metrics, session.interaction_metrics,
                                     {'success': session.accepted, 'fall': session.fall.fall_detected})['physical_rank'],
               'gain': gain, 'start_token': start_token, 'complete_tape': session.index == len(session.tokens),
               'start_sha256': start_hash, 'steps': session.physics_steps-before, 'decisions': len(rows),
               'mean_change_m': changes, 'rollout_s': time.monotonic()-begin,
               'return_sum': sum(row[4] for row in rows)}
    return rows, candidates, summary


def candidate_tape(out, session, meta, actor):
    target = Path(out)/'candidates'/meta['id']
    target.mkdir(parents=True)
    executed = np.asarray(session.executed)
    tokens = np.concatenate((session.tokens[:session.prefix], executed))
    window = (session.prefix, session.spec["residual_end_token"])
    end = window[1]
    if tokens.shape != session.tokens.shape or not exact(tokens[end:], session.tokens[end:]):
        raise RuntimeError("GRPO execution changed the fixed suffix or did not finish")
    tokens = residual_tape(session.tokens, window, executed[:end-session.prefix])
    verify_tapes(session.tokens, session.hands, tokens, session.hands, window)
    np.savez_compressed(target/"commands.npz", tokens=tokens, hands=session.hands,
                        reference_tokens=session.tokens, residual=tokens[session.prefix:end]-session.tokens[session.prefix:end],
                        residual_window_tokens=window)
    if actor is not None:
        import torch
        torch.save({'state_dict': actor.state_dict(), 'obs_dim': 243, 'candidate': meta}, target/'policy.pt')
    save(target/'selection.json', {**meta, 'tape_sha256': sha(target/'commands.npz')})
    return target


def qualifying(meta):
    return (meta['accepted'] and meta['start_token'] == meta['full_start_token']
            and meets_motion_gate(meta['mean_change_m']))


def train_worker(out):
    import torch
    spec = verify_contract(out)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    schedule = np.random.default_rng(SEED+2000)
    start = time.monotonic()
    training_deadline = start+TRAIN_S
    hard_deadline = start+TOTAL_S
    ref = spec['reference']
    task = spec['task']
    protocol = spec['historical_protocol']
    case = read(spec["case_manifest"])
    changes = optimized_pose_reference(out, spec)
    tape = arrays(spec['choice']['commands'])
    sessions = runtime_sessions()
    summary = {'seed': SEED, 'started_at': now(), 'groups': 0, 'episodes': 0, 'decisions': 0,
               'training_physics_steps': 0, 'evaluation_physics_steps': 0, 'g_attempts': 0,
               'simulator_modes': spec['actual_modes_to_verify'], 'planning_s': spec['planning_s'],
               'rendering_s': 0., 'deployments': [], 'status': 'pending'}
    init, best, certified_candidate = None, None, None
    session = None
    try:
        with archived_modules() as (Actor, update, objective, rank):
            session = Session(task, read(spec['choice']['scene']), tape, arrays(out/'reference.npz'),
                              ref, objective, training_deadline)
            save(out/'loaded_sessions.json', sessions)
            decoder = [s for s in sessions if (s['model'] or '').endswith('model_decoder.onnx')]
            if len(decoder) != 1 or decoder[0]['sha256'] != spec['model_hashes']['policy/release/model_decoder.onnx']:
                raise RuntimeError('Actual GRPO decoder hash differs from runtime record')
            summary['initialization_physics_steps'] = session.physics_steps
            actor = Actor(243)
            initial_value = copy.deepcopy(actor.value.state_dict())
            optimizer = torch.optim.Adam(actor.parameters(), lr=protocol['learning_rate'])
            torch.save({'state_dict': actor.state_dict(), 'optimizer': optimizer.state_dict(),
                        'obs_dim': 243, 'seed': SEED}, out/'policy_initial.pt')
            init = {'id': 'zero_residual', 'groups': 0, 'seed': SEED, 'success_origin': 'pre_update'}
            _, _, metrics = roll(session, None, torch, 1., training_deadline, rank, changes)
            init.update(metrics, full_start_token=session.prefix)
            summary['evaluation_physics_steps'] += metrics['steps']
            append(out/'evaluations.jsonl', init)
            if qualifying(init):
                certified_candidate = candidate_tape(out, session, init, actor)
            else:
                best = candidate_tape(out, session, init, actor) if metrics['complete_tape'] and not metrics['fall'] else None
            pool, best_rank = {}, tuple(init['physical_rank']) if best else None
            for group in range(protocol['max_rounds']):
                if certified_candidate is not None:
                    break
                if time.monotonic() >= training_deadline:
                    summary['training_stop'] = 'wall_cutoff'
                    break
                psi, schedule_record = choose_group(pool, schedule)
                episodes, pending, digests = [], [], []
                for _ in range(protocol['episodes_per_round']):
                    before = session.physics_steps
                    try:
                        rows, candidates, meta = roll(session, actor, torch, protocol['train_gain'],
                                                       training_deadline, rank, changes, psi, stochastic=True)
                    except DeadlineReached:
                        summary['training_physics_steps'] += session.physics_steps-before
                        summary['training_stop'] = 'partial_group_deadline'
                        break
                    episodes.append(rows)
                    digests.append(meta['start_sha256'])
                    if len(set(digests)) != 1:
                        raise RuntimeError('Group branches differ in full starting state')
                    summary['episodes'] += 1
                    summary['decisions'] += meta['decisions']
                    summary['training_physics_steps'] += meta['steps']
                    index = summary['episodes']
                    append(out/'episodes.jsonl', {**meta, 'episode': index, 'group': group})
                    if index % 4:
                        for candidate in candidates:
                            candidate.update(source_episode=index)
                            pending.append(candidate)
                    meta.update(id=f'sample_{index:03d}', groups=summary['groups'], seed=SEED,
                                full_start_token=session.prefix,
                                success_origin='after_update' if summary['groups'] else 'pre_update')
                    if qualifying(meta):
                        certified_candidate = candidate_tape(out, session, meta, actor)
                        break
                append(out/'groups.jsonl', {**schedule_record, 'group': group, 'start_state_hashes': digests,
                       'episodes': len(episodes), 'complete': len(episodes) == protocol['episodes_per_round']})
                if certified_candidate or len(episodes) != protocol['episodes_per_round']:
                    break
                for candidate in pending:
                    key = candidate['state']['index']
                    if key not in pool or candidate['quality'] > pool[key]['quality']:
                        pool[key] = candidate
                if time.monotonic() >= training_deadline:
                    summary['training_stop'] = 'group_finished_at_cutoff_no_update'
                    break
                timer = time.monotonic()
                update_info = update(actor, optimizer, episodes, epochs=protocol['ppo_epochs'])
                if not all(torch.equal(initial_value[n], v) for n, v in actor.value.state_dict().items()):
                    raise RuntimeError('The frozen GRPO value head unexpectedly changed')
                summary['groups'] += 1
                append(out/'updates.jsonl', {**update_info, 'group': group,
                                            'wall_s': time.monotonic()-timer})
                torch.save({'state_dict': actor.state_dict(), 'optimizer': optimizer.state_dict(),
                            'obs_dim': 243, 'groups': summary['groups'], 'seed': SEED}, out/'policy_latest.pt')
                for gain in protocol['periodic_gains']:
                    before = session.physics_steps
                    try:
                        _, _, meta = roll(session, actor, torch, gain, training_deadline, rank, changes)
                    except DeadlineReached:
                        summary['evaluation_physics_steps'] += session.physics_steps-before
                        summary['training_stop'] = 'periodic_eval_budget_cutoff'
                        break
                    summary['evaluation_physics_steps'] += meta['steps']
                    meta.update(id=f'group_{group:02d}_gain{gain:g}', groups=summary['groups'], seed=SEED,
                                full_start_token=session.prefix, success_origin='after_update')
                    append(out/'evaluations.jsonl', meta)
                    if qualifying(meta):
                        certified_candidate = candidate_tape(out, session, meta, actor)
                        break
                    if meta['complete_tape'] and not meta['fall'] and (best_rank is None or
                            tuple(meta['physical_rank']) > best_rank):
                        best = candidate_tape(out, session, meta, actor)
                        best_rank = tuple(meta['physical_rank'])
        summary['training_wall_s'] = time.monotonic()-start
        summary.setdefault('training_stop', 'qualifying_candidate' if certified_candidate else 'group_limit')
        save(out/"training_partial.json", summary)
        session.close()
        session = None
        target = certified_candidate or best
        if target is None:
            summary.update(status='physical_failure', detail='No complete non-fallen deployment candidate')
            return
        selected = read(target/'selection.json')
        summary.update(selected=selected, success_origin=selected['success_origin'], gain=selected['gain'])
        deployment_deadline = min(hard_deadline, time.monotonic()+FINAL_S)
        from rescue import deploy
        attempts, g_stop = deploy(case, spec["choice"], target, deployment_deadline)
        summary["deployment_g_stop"] = g_stop
        summary.update(deployments=attempts, g_attempts=len(attempts)-1)
        certified = next((row for row in attempts if row['certified']), None)
        if certified:
            summary.update(status='certified', certified=True, route='GRPO',
                           commands=str(target/'commands.npz'), scene=certified['scene'],
                           evidence=certified['evidence'], replay=certified['replay'],
                           offset_m=certified['mean_m'], winner=certified)
        elif any(row.get('exact') is False for row in attempts):
            summary.update(status='certification_failed')
        elif g_stop == 'budget_truncated':
            summary.update(status='budget_truncated')
        elif any(row.get('native_success') and not row.get('fall') for row in attempts):
            summary.update(status='native_success_change_unconfirmed')
        else:
            summary.update(status='physical_failure')
    except DeadlineReached:
        summary.update(status='budget_truncated', detail='Wall deadline prevented complete rollout or independent replay')
    except (RuntimeError, OSError, ValueError, KeyError, FloatingPointError, subprocess.CalledProcessError):
        summary.update(status='technical_error', detail=str(out/'error.txt'))
        (out/'error.txt').write_text(traceback.format_exc())
    finally:
        if session is not None:
            session.close()
        deployment_dir = out/'candidates'
        completed = [read(p) for p in deployment_dir.glob('*/*/assessment.json')]
        if completed and not summary['deployments']:
            summary['deployments'] = completed
            summary['g_attempts'] = sum(Path(p['evidence']).name.startswith('G') for p in completed)
        if summary.get("training_stop", "").endswith("cutoff") or summary.get("training_stop") in (
                "partial_group_deadline", "group_finished_at_cutoff_no_update"):
            summary["training_budget_truncated"] = True
        summary.update(ended_at=now(), elapsed_s=time.monotonic()-start)
        save(out/'summary.json', summary)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    train_worker(parser.parse_args().out)
