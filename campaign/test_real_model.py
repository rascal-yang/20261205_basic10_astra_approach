from pathlib import Path
import tempfile
import unittest

import numpy as np

import approach
from protocol import shift_scene
from workflow import RUN, read, save


class RealDex3ModelTests(unittest.TestCase):
    def test_encoder_reference_packs_the_native_body_joints_only(self):
        spec = read(RUN/"sample_manifest.json")["G1WholebodyTableApplePickTeleop"][0]
        model, source = approach.body_data(spec)
        right_elbow = model.joint("right_elbow_joint").qposadr[0]
        right_native_index = 15+7+3
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            scene = out/"scene.json"
            save(scene, shift_scene(read(spec["scene"]), [0, .05]))
            evidence = approach.planner_context(spec, scene)
            waypoints = []
            for t, measurement in zip((.375, .75), evidence["measured_phase"][1:3]):
                poses = measurement["link_poses_original_object_frame"]
                waypoints.append({"time_s": t, "torso_xyz_m": None, "operating_links": [
                    {"link": name, **poses[name]} for name in spec["parts"]
                ]})
            reference = approach.reference(spec, scene, {"reason": "Test from measured source poses.",
                                                         "waypoints": waypoints}, out)
            with np.load(reference) as tape:
                body = tape["body"]
        start, end = spec["approach"]
        col = 7+right_native_index
        self.assertGreater(right_elbow, 35)
        np.testing.assert_array_equal(body[:start, col], source[:start, right_elbow])
        np.testing.assert_array_equal(body[end:, col], source[end:, right_elbow])
        if "right_wrist_yaw_link" in spec["parts"]:
            self.assertGreater(np.max(np.abs(body[start:end, col]-source[start:end, right_elbow])), 1e-5)


if __name__ == "__main__":
    unittest.main()
