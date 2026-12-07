import unittest

import numpy as np

from protocol import g_sites, metric, rescue_seed, residual_tape, shift_scene


class ProtocolTests(unittest.TestCase):
    def test_two_wrist_measurement_uses_midpoint_before_distance(self):
        original = np.zeros((800, 2, 3))
        executed = original.copy()
        executed[:, 0, 1] = .21
        executed[:, 1, 1] = -.09
        self.assertAlmostEqual(metric(original, executed, (10, 85))["mean_m"], .06)

    def test_unfiltered_g_keeps_exact_center_and_ranks_centimeter_neighbors(self):
        center = [.4536, -.2429]
        points = g_sites(center, [center], [1.])
        self.assertEqual(points[0], center)
        self.assertEqual(len(points), 25)
        for point in points[1:]:
            delta = (np.asarray(point) - center)/.01
            np.testing.assert_allclose(delta, np.rint(delta), atol=1e-10)

    def test_only_the_initial_target_xy_is_changed(self):
        cfg = {"layout": {"actors": {"target": {"uid": "bottle", "pose": {
            "position": [1., 2., .4], "quaternion": [1., 0., 0., 0.]}}}},
            "dr_state_dict": {"spatial": {"bottle": {"position": [1., 2., .4]}, "robot": {"position": [0, 0, 0]}}}}
        got = shift_scene(cfg, [0., .05])
        self.assertEqual(got["layout"]["actors"]["target"]["pose"]["position"], [1., 2.05, .4])
        self.assertEqual(got["layout"]["actors"]["target"]["pose"]["quaternion"], [1., 0., 0., 0.])
        self.assertEqual(got["dr_state_dict"]["spatial"]["robot"], {"position": [0, 0, 0]})
        self.assertEqual(cfg["dr_state_dict"]["spatial"]["bottle"]["position"], [1., 2., .4])

    def test_seed_requires_contact_and_progress_or_native_success(self):
        records = [
            {"id": "no-contact", "progress": 1., "contact": False, "fall": False, "native_success": False, "mean_m": .1},
            {"id": "eligible", "progress": .8, "contact": True, "fall": False, "native_success": False, "mean_m": .1},
            {"id": "native", "progress": .9, "contact": True, "fall": False, "native_success": True, "mean_m": .06},
            {"id": "later", "progress": .9, "contact": True, "fall": False, "native_success": True, "mean_m": .06},
        ]
        self.assertEqual(rescue_seed(records)["id"], "native")
        self.assertEqual(rescue_seed(records[:2])["id"], "eligible")
        self.assertIsNone(rescue_seed(records[:1]))

    def test_residual_deployment_preserves_both_outer_segments(self):
        base = np.ones((100, 64), dtype=np.float64)
        actual = residual_tape(base, (10, 85), np.zeros((75, 64)))
        self.assertEqual(actual.dtype, base.dtype)
        np.testing.assert_array_equal(actual[:10], base[:10])
        np.testing.assert_array_equal(actual[10:85], 0)
        np.testing.assert_array_equal(actual[85:], base[85:])


if __name__ == "__main__":
    unittest.main()


class NativePhaseTests(unittest.TestCase):
    def test_live_hook_encodes_only_the_approach_on_one_controller(self):
        from types import SimpleNamespace
        from rollout import attach

        class Original:
            needs_new_token = True

            def __init__(self):
                self.history = []

            def step(self, state, token):
                self.history.append(token.copy())
                return token

        native = SimpleNamespace(SonicController=Original,
                                 reset_and_prime_for_recorded_tokens=lambda *_: None,
                                 sonic_action=lambda *_: None, evaluate_physics_step=lambda *_: None)

        def run(_dataset, _config, tokens, _hands):
            controller = native.SonicController()
            native.reset_and_prime_for_recorded_tokens(controller, None)
            native.reset_and_prime_for_recorded_tokens(controller, None)
            for tok in tokens:
                controller.step(None, tok)
            return np.array(controller.history), controller.primes

        native.run_mode = run
        receipt = {"modes": []}
        tape = np.zeros((6, 64))
        attach(native, {"approach": [2, 4]}, lambda index, _state: np.full(64, index), receipt)
        got, count = native.run_mode(None, None, tape.copy(), None)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(got[:, 0], [0, 0, 2, 3, 0, 0])
        self.assertEqual(receipt["modes"], ["original_prefix"]*2 + ["live_mode0"]*2 + ["original_suffix"]*2)
