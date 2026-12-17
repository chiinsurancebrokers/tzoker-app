import unittest
import numpy as np
import pandas as pd
from tzoker_physics_lab import synthetic_airflow, score_records


class PhysicsLabTests(unittest.TestCase):
    def test_simulation_is_bounded_and_reproducible(self):
        a = synthetic_airflow(100, 10, .04, 42)
        b = synthetic_airflow(100, 10, .04, 42)
        pd.testing.assert_frame_equal(a,b)
        np.testing.assert_allclose(a.mass_g,[3.6,4.,4.4])
        self.assertTrue(a.virtual_gate_rate.between(0,1).all())
        self.assertTrue((a.mc_lower_95 <= a.virtual_gate_rate+1e-12).all())
        self.assertTrue((a.mc_upper_95 >= a.virtual_gate_rate-1e-12).all())

    def records(self):
        return pd.DataFrame({"draw_id":"demo", "number":range(1,21),
            "probability":.05, "observed":[1]+[0]*19,
            "recorded_at":"2026-01-01T10:00:00Z",
            "cutoff_at":"2026-01-01T20:00:00Z"})

    def test_baseline_matches(self):
        result=score_records(self.records(),20,1)
        self.assertAlmostEqual(result.improvement.iloc[0],0.)
        self.assertAlmostEqual(result.fair_brier.iloc[0],.0475)

    def test_late_record_rejected(self):
        d=self.records()
        d["recorded_at"]="2026-01-01T21:00:00Z"
        with self.assertRaises(ValueError):
            score_records(d,20,1)

    def test_incomplete_vector_rejected(self):
        with self.assertRaises(ValueError):
            score_records(self.records().iloc[:-1],20,1)

    def test_wrong_probability_sum_rejected(self):
        d=self.records()
        d["probability"]=.1
        with self.assertRaises(ValueError):
            score_records(d,20,1)

    def test_video_motion_and_cleanup(self):
        import cv2, tempfile, os
        from tzoker_physics_lab import analyze_video
        with tempfile.TemporaryDirectory() as tmp:
            p=os.path.join(tmp,"clip.avi")
            writer=cv2.VideoWriter(p,cv2.VideoWriter_fourcc(*"MJPG"),10,(64,64))
            self.assertTrue(writer.isOpened())
            for i in range(20):
                frame=np.zeros((64,64,3),dtype=np.uint8)
                frame[10:30,i:i+10]=255
                writer.write(frame)
            writer.release()
            with open(p,"rb") as f:
                data=f.read()
            rows,frame,fps=analyze_video(data,".avi",2)
            offset_rows,_,_=analyze_video(data,".avi",1,start_seconds=1)
            self.assertGreaterEqual(offset_rows.seconds.min(),1.0)
            self.assertLess(offset_rows.seconds.max(),2.0)
            self.assertGreater(len(rows),0)
            self.assertGreater(rows.moving_pixel_fraction.max(),0)
            self.assertEqual(frame.shape,(64,64,3))
            self.assertAlmostEqual(fps,10.)


if __name__ == "__main__":
    unittest.main()
