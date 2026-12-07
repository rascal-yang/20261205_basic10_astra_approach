"""Extract task-specific contact evidence and adapt the archived G projector."""
from collections import Counter
import importlib.util
from pathlib import Path

import mujoco
import numpy as np

from workflow import ROOT, read

G = next((ROOT/'experiments/2026-12/01').glob('*1718*/code/g_projection.py'))
spec = importlib.util.spec_from_file_location('archived_contact_projection', G)
projection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(projection)

FINGERS = ('wrist', 'hand', 'thumb', 'index', 'middle', 'pinky', 'ring', 'palm', 'finger')


def target_body(model, config):
    actors = config['layout']['actors']
    if 'target' in actors:
        name = actors['target']['uid'].split('/')[-1]
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
            return name
    for name in ('articulate_base', 'button002_base', 'drawer_base'):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
            return name
    roots = [model.body(i).name for i in range(1, model.nbody)
             if model.body_parentid[i] == 0 and model.body(i).name not in ('pelvis', 'table')]
    if len(roots) != 1:
        raise ValueError(f'Cannot identify a unique object root: {roots}')
    return roots[0]


def state_rows(path):
    with np.load(path) as state:
        return state['qpos'] if 'qpos' in state else state['post_qpos']


def measures(task, config, model_path, states, output, contacts_path=None):
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    target = target_body(model, config)
    obj_id = model.body(target).id
    robot_ids = projection._descendants(model, model.body('pelvis').id)
    target_ids = projection._descendants(model, obj_id)
    if 'BallKick' in task:
        allowed = {model.body(i).name for i in robot_ids if 'ankle' in model.body(i).name or 'foot' in model.body(i).name}
    elif 'ChairSit' in task:
        allowed = {model.body(i).name for i in robot_ids
                   if any(s in model.body(i).name for s in ('pelvis', 'hip', 'thigh'))}
    else:
        allowed = {model.body(i).name for i in robot_ids if any(s in model.body(i).name for s in FINGERS)}
    names = ['left_wrist_yaw_link', 'right_wrist_yaw_link', 'left_ankle_roll_link',
             'right_ankle_roll_link', 'pelvis', target]
    indices = [model.body(name).id for name in names]
    rows = state_rows(states)
    trace = []
    for row in rows:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        trace.append(data.xpos[indices].copy())
    trace = np.array(trace)
    np.savez_compressed(output/'pose_trace.npz', pose=trace, names=names)
    bridge = output/'projection_reference.npz'
    np.savez_compressed(bridge, prefix_trace=rows, trace=rows[:0])
    template = projection.extract_template(bridge, model_path, 'pelvis', target,
                                           allowed_contact_bodies=allowed)
    if template['window'] is None and 'BallKick' in task:
        template = projection.extract_template(bridge, model_path, 'pelvis', target, window_s=.015,
                                               allowed_contact_bodies=allowed)
    counts = Counter(e['robot_body'].split('_')[0] for e in template['events']
                     if e['robot_body'].startswith(('left_', 'right_')))
    side = counts.most_common(1)[0][0] if counts else None
    if side is None and contacts_path is not None:
        contacts = read(contacts_path)
        bodies = {model.body(i).name for i in target_ids}
        contacts = [row for row in contacts if row['step'] > 400 and
                    bool(set(row['bodies']) & bodies) and bool(set(row['bodies']) & allowed)]
        counts = Counter(link.split('_')[0] for row in contacts for link in row['bodies'] if link in allowed)
        side = counts.most_common(1)[0][0] if counts else None
    if any(name in task for name in ('BoxPick', 'PlatePick')):
        parts = names[:2]
    elif 'ChairSit' in task:
        parts = ['pelvis']
    elif side:
        suffix = 'ankle_roll_link' if 'BallKick' in task else 'wrist_yaw_link'
        parts = [f'{side}_{suffix}']
    else:
        parts = []
    info = {'target': target, 'parts': parts, 'side_contact_event_counts': dict(counts),
            'contact_window': template['window'], 'contact_status': template['status'],
            'allowed_contact_bodies': sorted(allowed)}
    from workflow import save
    save(output/'contact_template.json', template)
    save(output/'observation.json', info)
    bridge.unlink()
    return trace, info, template


def projection_trials(template, pilot, model, out):
    pose = state_rows(pilot/'states.npz')
    if not template['events']:
        return {'status': 'no_contact_template', 'candidates': []}
    bridge = out/'pilot_bridge.npz'
    np.savez_compressed(bridge, trace=pose[400:])
    try:
        result = projection.propose(template, bridge, model, grasp_start_index=0,
                                    nominal_position=template['initial_object_position_m'])
    finally:
        bridge.unlink()
    center = np.asarray(template['initial_object_position_m'])[:2]
    choices = []
    for candidate in result['candidates']:
        xy = np.asarray(candidate['position_m'][:2])-center
        if np.linalg.norm(xy) >= .005:
            choices.append((candidate['id'], xy))
    picks = sorted(choices, key=lambda c: (c[0] != 'center', np.linalg.norm(c[1]-result['delta_xy_m'])))[:3]
    result['trial_offsets_m'] = [xy.tolist() for _, xy in picks]
    result['pilot_original_states'] = str(pilot/'states.npz')
    return result
