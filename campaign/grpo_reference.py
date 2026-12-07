"""Build the fixed, task-specific 243D GRPO observation reference."""
from collections import Counter

import mujoco
import numpy as np

from workflow import read
from observations import state_rows

STARTUP = 400
SUBSTEPS = 4
CONTACT_N = .1


def descendants(model, root):
    ids = {root}
    for i in range(root + 1, model.nbody):
        if int(model.body_parentid[i]) in ids:
            ids.add(i)
    return ids


def contact_mask(force, tokens):
    return np.array([np.any(force[max(0, (k-2)*SUBSTEPS):(k+3)*SUBSTEPS] > CONTACT_N)
                     for k in range(tokens)], dtype=bool)


def summarize_contacts(model, target, allowed, contacts, count):
    target_ids = descendants(model, model.body(target).id)
    names = {model.body(i).name for i in target_ids}
    force = np.zeros(count * SUBSTEPS)
    load = Counter()
    for row in contacts:
        k = row['step'] - STARTUP - 1
        if k < 0 or k >= len(force):
            continue
        bodies = set(row['bodies'])
        active = bodies & names
        if active and bodies.intersection(allowed):
            force[k] += row['normal_N']
            for body in active:
                load[body] += row['normal_N']
    return force, load


def reward_landmarks(model, task, parts):
    if len(parts) == 2:
        names = [p for part in parts for p in (part, part.replace('wrist_yaw', 'hand_index_1'))]
    elif 'BallKick' in task:
        side = parts[0].split('_', 1)[0]
        names = [f'{side}_{joint}_link' for joint in ('ankle_roll', 'ankle_pitch', 'knee', 'hip_pitch')]
    elif 'ChairSit' in task:
        names = ['pelvis', 'left_hip_pitch_link', 'right_hip_pitch_link', 'waist_yaw_link']
    else:
        side = parts[0].split('_', 1)[0]
        names = [parts[0], *(f'{side}_hand_{s}_link' for s in ('thumb_2', 'middle_1', 'index_1'))]
    for name in names:
        model.body(name)
    return names


def local_surface(model, data, obj, subtree):
    """Use collision mesh vertices, with same-frame box vertices for primitives."""
    origin = data.xpos[obj]
    rotation = data.xmat[obj].reshape(3, 3)
    cloud = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in subtree or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            first = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[first:first+model.mesh_vertnum[mesh]]
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            # Quadrature of the surface avoids the degenerate one-point center.
            azimuth = np.linspace(0, 2*np.pi, 24, endpoint=False)
            heights = np.linspace(-1, 1, 13)
            vertices = np.array([(np.sqrt(1-z*z)*np.cos(t), np.sqrt(1-z*z)*np.sin(t), z)
                                 for z in heights for t in azimuth]) * model.geom_size[g, 0]
        else:
            faces = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                              [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
            vertices = faces * model.geom_size[g]
        world = vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        cloud.append((world - origin) @ rotation)
    if not cloud:
        raise ValueError(f'No collision surface for {model.body(obj).name}')
    return np.concatenate(cloud)


def build_reference(task, baseline, info, count, out):
    model = mujoco.MjModel.from_binary_path(str(baseline/'compiled_model.mjb'))
    qpos = state_rows(baseline/'states.npz')
    archived_count = (len(qpos) - STARTUP) // SUBSTEPS
    if archived_count <= 0:
        raise ValueError('Empty original physical reference')
    allowed = info['allowed_contact_bodies']
    parts = info['parts']
    if not parts:
        raise ValueError('No operating part in archived successful demonstration')
    # Spatially paired operations retain both manipulating hands.
    if len(parts) == 1 and parts[0].startswith(('left_', 'right_')):
        side = parts[0].split('_', 1)[0]
        allowed = [name for name in allowed if name.startswith(side+'_')]
    force, load = summarize_contacts(model, info['target'], allowed, read(baseline/'contacts.json'), count)
    obj_name = load.most_common(1)[0][0] if 'ButtonPress' in task and load else info['target']
    obj = model.body(obj_name).id
    names = reward_landmarks(model, task, parts)
    kids = [model.body(n).id for n in names]
    tick = np.minimum(np.arange(count), archived_count - 1)
    rows = qpos[STARTUP+SUBSTEPS*tick+SUBSTEPS-1]
    positions, rotations, relrot, near, vectors = [], [], [], [], []
    data = mujoco.MjData(model)
    subtree = descendants(model, obj)
    for row in rows:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        rotation = data.xmat[obj].reshape(3, 3).copy()
        position = data.xpos[obj].copy()
        local = (data.xpos[kids] - position) @ rotation
        cloud = local_surface(model, data, obj, subtree)
        anchor = cloud[np.square(local[:, None] - cloud).sum(axis=-1).argmin(axis=-1)]
        positions.append(position)
        rotations.append(rotation)
        relrot.append(rotation.T @ data.xmat[kids[0]].reshape(3, 3))
        near.append(anchor)
        vectors.append(local-anchor)
    mask = contact_mask(force, count)
    if not mask.any():
        raise ValueError('Archived reference has no operating-part contact force above 0.1 N')
    np.savez_compressed(out, obj=positions, rot=rotations, handrot=relrot,
                        root=rows[:, :3], body=rows[:, 7:22], near=near, vec=vectors,
                        contact_required=mask, qpos=rows)
    data.qpos[:] = qpos[0]
    mujoco.mj_kinematics(model, data)
    initial = data.xpos[obj].copy()
    info_out = {'landmarks': names, 'contact_bodies': allowed, 'reward_object_body': obj_name,
                'target_root_body': info['target'], 'reference_executed_tokens': archived_count,
                'reference_hold_tokens': max(0, count-archived_count), 'initial_object_xyz': initial.tolist(),
                'contact_first_nonzero_token': int(np.flatnonzero(mask)[0])}
    if 'ButtonPress' in task:
        joint = model.body_jntadr[obj]
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_SLIDE:
            raise ValueError('Selected button cap lacks its native prismatic joint')
        adr = int(model.jnt_qposadr[joint])
        info_out['button_joint'] = model.joint(joint).name
        info_out['button_source_travel_m'] = float(np.max(np.abs(rows[:, adr]-qpos[0, adr])))
        if info_out['button_source_travel_m'] <= 1e-6:
            raise ValueError('Archived press has no measured native button travel')
    return info_out
