"""SONIC release mode0 inputs and bounded XY placement candidates."""
from itertools import product

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation


def reference_windows(body, order):
    """Precompute future pose and 10ms forward-difference windows at 50Hz."""
    indices = np.minimum(np.arange(len(body))[:, None] + 5*np.arange(10), len(body)-1)
    q = body[indices, 7:][:, :, order]
    next_q = body[np.minimum(indices+1, len(body)-1), 7:][:, :, order]
    return q, (next_q-q)/.02, body[indices, 3:7]


class Encoder:
    def __init__(self, model_path, reference, start=0):
        from humano.mt.sonic.policy_parameters import mujoco_to_isaaclab

        self.q, self.dq, self.quats = reference_windows(reference, mujoco_to_isaaclab)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
        assert self.session.get_providers() == ['CPUExecutionProvider']
        self.input = self.session.get_inputs()[0].name
        self.inputs, self.tokens = [], []
        self.start=start

    def __call__(self, index, robot_state):
        if index != self.start + len(self.tokens):
            raise RuntimeError(f'Unexpected live encoder index {index}')
        observation = np.zeros(1762, dtype=np.float32)
        observation[4:294] = self.q[index].reshape(-1)
        observation[294:584] = self.dq[index].reshape(-1)
        relative = Rotation.from_quat(np.roll(robot_state.base_quat, -1)).inv() * Rotation.from_quat(
            np.roll(self.quats[index], -1, axis=-1))
        observation[601:661] = relative.as_matrix()[:, :, :2].reshape(-1)
        token = self.session.run(None, {self.input: observation[None]})[0].reshape(-1)
        if token.shape != (64,) or not np.isfinite(token).all():
            raise RuntimeError('SONIC mode0 returned invalid tokens')
        self.inputs.append(observation)
        self.tokens.append(token.copy())
        return token


