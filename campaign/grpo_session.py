"""Historical continuous GRPO sampler on a task-specific native HUMANO scene."""
import copy
import hashlib
import logging
import os
import pickle
import random
import time
from pathlib import Path

import mujoco
import numpy as np

from grpo_reference import CONTACT_N, STARTUP, SUBSTEPS, contact_mask, descendants
from physics import MODE, load_native
from workflow import HUMANO, now, sha

RESIDUAL_LIMIT = .06
PREVIOUS_WEIGHT = .6
ACTION_WEIGHT = .4
DECISION_TOKENS = 5


class DeadlineReached(Exception):
    """The frozen wall deadline elapsed during an operation."""


def action_target(previous, raw, gain):
    return PREVIOUS_WEIGHT*previous + ACTION_WEIGHT*(RESIDUAL_LIMIT*np.tanh(raw*gain))


def enforce_deadline(deadline):
    if time.monotonic() >= deadline:
        raise DeadlineReached


def runtime_sessions():
    """Use the same CPU session limits as the frozen GRPO comparison."""
    import onnxruntime as ort
    from humano.mt.sonic import controller
    logging.disable(logging.DEBUG)
    prior_print = getattr(controller, 'print', print)

    def quiet(*args, **kwargs):
        if not args or not str(args[0]).startswith('[SONIC][DEBUG]'):
            prior_print(*args, **kwargs)

    controller.print = quiet
    original = ort.InferenceSession
    sessions = []

    def bounded(*args, **kwargs):
        args = list(args)
        options = args[1] if len(args) > 1 else kwargs.get('sess_options')
        if options is None:
            options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        if len(args) > 1:
            args[1] = options
        else:
            kwargs['sess_options'] = options
        instance = original(*args, **kwargs)
        providers = instance.get_providers()
        if providers != ['CPUExecutionProvider']:
            raise RuntimeError(f'Unexpected loaded ONNX providers {providers}')
        model = args[0] if args and isinstance(args[0], (str, Path)) else None
        sessions.append({'model': str(Path(model).resolve()) if model else None,
                         'sha256': sha(model) if model else None,
                         'providers': providers, 'intra_threads': 2, 'inter_threads': 1})
        return instance

    ort.InferenceSession = bounded
    return sessions


def angle(a, b):
    return float(np.arccos(np.clip((np.trace(a.T @ b)-1)/2, -1, 1)))


class Session:
    """Native WBC/default startup, then a fixed prefix and residual control."""
    def __init__(self, task, config, tape, reference, spec, objective, deadline):
        self.started_at = now()
        os.chdir(HUMANO)
        self.native = load_native()
        self.task_name = task
        self.spec = spec
        self.objective = objective
        self.ref = reference
        self.tokens = tape['tokens']
        self.hands = tape['hands']
        self.prefix = spec['rewind_token']
        self.shift = np.r_[spec['scene_shift_xy_m'], 0.]
        self.physics_steps = 0
        self.env = self.native._make_env(f'humano/{task}-v0', 'mujoco', True, 200, None, 'dex3')
        try:
            self._initialize(config, deadline)
        except BaseException:
            self.env.close()
            raise

    def _initialize(self, config, deadline):
        self.native.validate_default_replay_hand(config, MODE)
        self.native._reset_episode(self.env, config)
        self.raw = self.env.unwrapped
        self.sim = self.raw.mujoco
        self.robot = self.raw.task.robot
        self.model = self.sim.mjModel
        self.data = self.sim.mjData
        self.fall = self.native.FallDetector(sample_dt_s=self.native.DT)
        _, self.controller, wbc = self.native.initialize_controller(self.raw, MODE, 'cpu')
        self.obj = self.model.body(self.spec['reward_object_body']).id
        self.kids = [self.model.body(name).id for name in self.spec['landmarks']]
        self.parts = [self.model.body(name).id for name in self.spec['metric_parts']]
        self.object_ids = descendants(self.model, self.obj)
        self.robot_ids = descendants(self.model, self.model.body('pelvis').id)
        self.contact_ids = {self.model.body(n).id for n in self.spec['contact_bodies']}
        self.z0 = float(self.data.xpos[self.obj, 2])
        self.xy0 = self.data.xpos[self.obj, :2].copy()
        self.button_adr = self.model.joint(self.spec['button_joint']).qposadr[0] if 'button_joint' in self.spec else None
        self.button_q0 = float(self.data.qpos[self.button_adr]) if self.button_adr is not None else 0.
        self.index, self.prev = 0, np.zeros(64)
        self.metrics, self.interaction_metrics, self.poses, self.executed = [], [], [], []
        self.trace = []
        self.capture_trace = False
        for step in range(STARTUP+self.prefix*SUBSTEPS):
            if step % 20 == 0:
                enforce_deadline(deadline)
            self.controller.last_tick_trace = None
            if step < 200:
                action = wbc.get_stabilize_action(None)
            else:
                state = self.native.robot_state(self.robot)
                if step in (200, STARTUP):
                    self.native.reset_and_prime_for_recorded_tokens(self.controller, state)
                if step < STARTUP:
                    token, hand = self.native.LATENT_INITIAL_MOTION_TOKEN, np.zeros(14)
                else:
                    k = (step-STARTUP)//SUBSTEPS
                    token, hand = self.tokens[k], self.hands[k]
                action = self.native.sonic_action(self.controller.step(state, token), hand)
            self.advance(action, step >= STARTUP)
        if self.prefix == 0:
            self.native.reset_and_prime_for_recorded_tokens(self.controller, self.native.robot_state(self.robot))
        self.index = self.prefix
        self.prefix_metrics = self.metrics
        self.prefix_poses = np.asarray(self.poses)
        self.prefix_trace = np.asarray(self.trace)
        self.metrics, self.poses, self.trace = [], [], []
        self.native_success = any(r['native_success'] for r in self.prefix_metrics)
        self.checkpoint = self.capture()

    @staticmethod
    def fields(obj, names):
        return {name: copy.deepcopy(getattr(obj, name)) for name in names if hasattr(obj, name)}

    def capture(self):
        state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, state_type))
        mujoco.mj_getState(self.model, self.data, state, state_type)
        task = self.raw.task
        task_fields = [name for name in vars(task) if name.startswith('_init_') or name.endswith('_hold_count')]
        task_fields.extend(('_contact_started', 'reward'))
        env_rng = getattr(self.raw, '_np_random', None)
        return {'state': state,
                'controller': self.fields(self.controller, set(vars(self.controller)) - {'_policy'}),
                'fall': copy.deepcopy(self.fall), 'index': self.index,
                'task': self.fields(task, task_fields),
                'env': self.fields(self.raw, ('_task_evaluation', '_success', '_next_camera_time')),
                'robot': self.fields(self.robot, ('torques', 'command')),
                'engine': self.fields(self.sim, ('render_step', 'last_action')),
                'env_rng': copy.deepcopy(env_rng.bit_generator.state) if env_rng else None,
                'random': random.getstate(), 'numpy_rng': np.random.get_state(),
                'native_success': self.native_success}

    def begin(self, psi=None, capture_trace=False):
        checkpoint = self.checkpoint if psi is None else psi['state']
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_setState(self.model, self.data, checkpoint['state'], spec)
        warm = self.data.qacc_warmstart.copy()
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc_warmstart[:] = warm
        for obj, fields in ((self.controller, 'controller'), (self.raw.task, 'task'),
                            (self.raw, 'env'), (self.robot, 'robot'), (self.sim, 'engine')):
            vars(obj).update(copy.deepcopy(checkpoint[fields]))
        self.fall = copy.deepcopy(checkpoint['fall'])
        self.index = checkpoint['index']
        self.native_success = checkpoint['native_success']
        random.setstate(checkpoint['random'])
        np.random.set_state(checkpoint['numpy_rng'])
        if checkpoint['env_rng'] is not None:
            self.raw._np_random.bit_generator.state = copy.deepcopy(checkpoint['env_rng'])
        self.prev = np.zeros(64) if psi is None else psi['prev'].copy()
        self.capture_trace = capture_trace
        for name in ('metrics', 'interaction_metrics', 'poses', 'trace', 'executed'):
            setattr(self, name, [] if psi is None else copy.deepcopy(psi[name]))
        state = np.empty_like(checkpoint['state'])
        mujoco.mj_getState(self.model, self.data, state, spec)
        if not np.array_equal(state, checkpoint['state']):
            raise RuntimeError('MuJoCo integration state did not restore exactly')

    def start_digest(self):
        state = (self.capture(), self.prev, self.metrics, self.interaction_metrics,
                 self.poses, self.trace, self.executed)
        return hashlib.sha256(pickle.dumps(state, protocol=5)).hexdigest()

    def task_progress(self):
        if 'Pick' in self.task_name:
            return float(self.data.xpos[self.obj, 2]-self.z0), None
        if self.button_adr is not None:
            travel = abs(float(self.data.qpos[self.button_adr])-self.button_q0)
            held = self.raw.task._button_hold_count / max(1, self.raw.task.hold_steps)
            return travel, float(np.clip(held, 0., 1.))
        if 'ChairSit' in self.task_name:
            held = self.raw.task._sit_hold_count / max(1, self.raw.task.hold_steps)
            return float(held)*.15, float(np.clip(held, 0., 1.))
        move = float(np.linalg.norm(self.data.xpos[self.obj, :2]-self.xy0))
        return move, float(np.clip(move/self.raw.task.move_threshold_m, 0., 1.))

    def advance(self, action, task_phase):
        self.sim.apply_action(action)
        self.sim.step(render=False)
        self.physics_steps += 1
        self.fall, success = self.native.evaluate_physics_step(self.raw, self.fall, task_phase)
        hand = support = wrong = 0.
        force = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            a, b = [int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            if (a in self.object_ids) == (b in self.object_ids):
                continue
            other = b if a in self.object_ids else a
            mujoco.mj_contactForce(self.model, self.data, i, force)
            normal = max(0., float(force[0]))
            if other in self.contact_ids:
                hand += normal
            else:
                support += normal
                if other in self.robot_ids:
                    wrong += normal
        progress, held = self.task_progress()
        if self.button_adr is not None:
            held = min(held, 1.)
        row = {'native_success': success, 'fall': self.fall.fall_detected,
               'hand_N': hand, 'support_N': support, 'wrong_contact_N': wrong,
               'lift_m': progress, 'task_fraction': held}
        if 'Pick' in self.task_name:
            row['good'] = bool(success and hand > CONTACT_N and support <= CONTACT_N)
        else:
            row['good'] = bool(success)
        self.metrics.append(row)
        if self.physics_steps % SUBSTEPS == 0:
            self.poses.append(self.data.xpos[self.parts].copy())
        if self.capture_trace:
            self.trace.append(np.r_[self.data.qpos, self.data.qvel, self.data.ctrl, float(success)])
        return row

    def interaction(self):
        k = max(0, min(self.index-1, len(self.tokens)-1))
        rotation = self.data.xmat[self.obj].reshape(3, 3)
        position = self.data.xpos[self.obj]
        err = (self.data.xpos[self.kids]-position) @ rotation - self.ref['near'][k] - self.ref['vec'][k]
        target = self.ref['obj'][k] + self.shift
        handrot = rotation.T @ self.data.xmat[self.kids[0]].reshape(3, 3)
        velocities = np.zeros((2, 6))
        for i, body in enumerate((self.obj, self.kids[0])):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocities[i], 0)
        relvel = velocities[0, 3:] - velocities[1, 3:]
        root = self.data.qpos[:3] - self.ref['root'][k]
        latest = (self.metrics or self.prefix_metrics)[-1]
        values = {**latest, 'geometry_m': float(np.sqrt(np.square(err).sum(axis=-1).mean())),
                  'orientation_rad': angle(handrot, self.ref['handrot'][k]),
                  'object_position_m': float(np.linalg.norm(position-target)),
                  'object_orientation_rad': angle(rotation, self.ref['rot'][k]),
                  'root_error_m': float(np.linalg.norm(root)),
                  'body_error_rad': float(np.sqrt(np.square(self.data.qpos[7:22]-self.ref['body'][k]).mean())),
                  'contact_required': bool(self.ref['contact_required'][k]), 'slip_m_s': float(np.linalg.norm(relvel)),
                  'residual_rms': float(np.sqrt(np.square(self.prev).mean())), 'residual_rate_rms': 0.}
        extra = np.r_[err.ravel()/.1, (handrot-self.ref['handrot'][k]).ravel(),
                      (position-target)/.1, (rotation-self.ref['rot'][k]).ravel(), root/.1,
                      np.clip(relvel, -2., 2.), float(values['contact_required'])]
        return values, extra

    def observation(self):
        state = self.native.robot_state(self.robot)
        k = min(self.index, len(self.tokens)-1)
        position = self.data.xpos[self.obj]
        m, extra = self.interaction()
        base = np.r_[state.body_q, state.body_dq*.1, state.base_quat, state.base_ang_vel*.1,
                     position-self.data.qpos[:3], position-self.data.xpos[self.kids[0]],
                     self.tokens[k], (k-self.prefix)/(len(self.tokens)-self.prefix),
                     m['lift_m']*10, min(m['hand_N'], 50)/50, min(m['support_N'], 50)/50]
        obs = np.r_[base, extra, self.prev/RESIDUAL_LIMIT].astype(np.float32)
        if obs.shape != (243,) or not np.isfinite(obs).all():
            raise ValueError('Nonfinite observation or departure from frozen 243D layout')
        return obs

    def step(self, raw, gain):
        old = self.prev
        end = self.spec["residual_end_token"]
        active = self.index < end
        self.prev = action_target(old, raw, gain) if active else np.zeros_like(old)
        limit = end if active else len(self.tokens)
        for _ in range(min(DECISION_TOKENS, limit-self.index)):
            token = self.tokens[self.index] + self.prev if active else self.tokens[self.index].copy()
            if not self.controller.needs_new_token:
                raise RuntimeError('50 Hz token clock shifted')
            self.executed.append(token.copy())
            for tick in range(SUBSTEPS):
                body = self.native.robot_state(self.robot)
                cmd = self.controller.step(body, token)
                if tick == 0 and not np.array_equal(self.controller._token_data, token):
                    raise RuntimeError('Decoder consumed a different command')
                row = self.advance(self.native.sonic_action(cmd, self.hands[self.index]), True)
                self.native_success |= row['native_success']
            self.index += 1
            if self.fall.fall_detected:
                break
        metric, _ = self.interaction()
        metric['residual_rate_rms'] = float(np.sqrt(np.square(self.prev-old).mean()))
        reward = self.reward(metric)
        done = self.index == len(self.tokens) or self.fall.fall_detected
        if done:
            reward += self.objective.terminal(self.accepted, self.fall.fall_detected)
        self.interaction_metrics.append({'index': self.index, 'reward': reward, **metric})
        return reward, done

    def reward(self, metric):
        if 'Pick' in self.task_name:
            return self.objective.score(metric)
        progress = metric['task_fraction']
        if self.button_adr is not None:
            travel = np.clip(metric['lift_m']/self.spec['button_source_travel_m'], 0., 1.)
            progress += float(travel)
        # Reuse the original geometry/contact gate and residual penalties.
        # The lift/support term only describes pick tasks.
        neutral = {**metric, 'lift_m': 0., 'native_success': False}
        physical = float(metric['contact_required']) * min(metric['hand_N'], 1.) * progress
        return self.objective.score(neutral) + 2*physical

    @property
    def accepted(self):
        return bool(self.native_success and not self.fall.fall_detected and self.index == len(self.tokens))

    def candidate(self):
        if self.index not in self.spec['psi_tokens']:
            return None
        m, _ = self.interaction()
        if m['fall'] or m['geometry_m'] >= .06 or m['object_position_m'] >= .06 or m['object_orientation_rad'] >= .5:
            return None
        return {'state': self.capture(), 'prev': self.prev.copy(), 'quality': self.reward(m),
                **{name: copy.deepcopy(getattr(self, name)) for name in (
                    'metrics', 'interaction_metrics', 'poses', 'executed', 'trace')}}

    def close(self):
        self.env.close()
