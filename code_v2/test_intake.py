import unittest

import numpy as np

from intake import approach_window, ordered_episodes, verify_tapes


class IntakeTests(unittest.TestCase):
    def test_selection_uses_unique_source_ids_and_is_order_independent(self):
        rows = [
            {"source_id": 20, "episode": 0},
            {"source_id": 1, "episode": 1},
            {"source_id": 20, "episode": 2},
            {"source_id": 9, "episode": 3},
        ]
        self.assertEqual(ordered_episodes(rows), ordered_episodes(list(reversed(rows))))
        self.assertCountEqual([row["episode"] for row in ordered_episodes(rows)], [0, 1, 3])

    def test_contact_defines_exact_50_hz_window(self):
        self.assertEqual(approach_window(126, 230), (41, 116))
        with self.assertRaises(ValueError):
            approach_window(85, 230)

    def test_only_approach_tokens_may_change_at_original_precision(self):
        tokens = np.zeros((100, 64), dtype=np.float64)
        hands = np.zeros((100, 14), dtype=np.float64)
        edited = tokens.copy()
        edited[10:85] = 0.01
        verify_tapes(tokens, hands, edited, hands.copy(), (10, 85))
        edited[85, 0] = 0.01
        with self.assertRaises(ValueError):
            verify_tapes(tokens, hands, edited, hands, (10, 85))


if __name__ == "__main__":
    unittest.main()


class ReplayEntryTests(unittest.TestCase):
    def test_native_worker_uses_registered_task_class(self):
        from gymnasium.envs.registration import registry
        import humano.envs
        from intake import replay_command
        from pathlib import Path

        task = "G1WholebodyTableApplePickTeleop"
        argv = replay_command(task, Path("/scene"), Path("/tape"), Path("/out"))
        self.assertIn(f"humano/{argv[2]}-v0", registry)
