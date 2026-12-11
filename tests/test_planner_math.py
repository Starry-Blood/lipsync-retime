"""Unit tests for planner frame arithmetic, director constraints, and FFmpeg filtergraph generation."""

import unittest

from lipsync_retime.planner import build_retiming_plan
from lipsync_retime.renderer import build_filter_complex


def _mock_analysis(
    fps: float = 30.0,
    total_frames: int = 900,
    tgt_audio_dur: float = 29.0,
    shots=None,
    peak_motion_overrides=None,
):
    mean_mads = [0.005] * total_frames
    peak_mads = [0.020] * total_frames
    if peak_motion_overrides:
        for (f0, f1), val in peak_motion_overrides.items():
            for f in range(f0, min(total_frames, f1)):
                peak_mads[f] = val
    return {
        "version": "0.1.0",
        "video": {
            "path": "mock.mov",
            "width": 1080,
            "height": 1920,
            "fps": fps,
            "total_frames": total_frames,
            "duration": total_frames / fps,
            "pix_fmt": "yuv420p",
            "colorspace": "bt709",
            "has_audio": True,
        },
        "audio": {
            "path": "mock.mp3",
            "duration": tgt_audio_dur,
            "sample_rate": 44100,
            "channels": 2,
        },
        "cuts": [s["start_frame"] for s in shots[1:]],
        "shots": shots,
        "motion": {"mean_mads": mean_mads, "peak_mads": peak_mads},
    }


class TestDirectorPlanner(unittest.TestCase):
    def test_expansion_prefers_calm_side_and_keeps_fast_hand_1x(self):
        # Shot 1 ends vocal at f135, silent calm rain tail [135..150) (15f)
        # Shot 2 starts at f150 with fast rising hand [150..160) (10f, high p95=0.18), vocal [160..300)
        # Lag shifts from 0.0s (S1) to -0.60s (S2) -> need +18 frames expansion across boundary!
        shots = [
            {
                "shot_index": 0,
                "start_frame": 0,
                "end_frame": 150,
                "start_s": 0.0,
                "end_s": 5.0,
                "vocal_start_s": 0.0,
                "vocal_end_s": 4.5,
                "vocal_start_frame": 0,
                "vocal_end_frame": 135,
                "mode": "constant",
                "lag_s": 0.0,
                "confidence": 0.95,
                "knots": [[0.0, 0.0], [4.5, 4.5]],
            },
            {
                "shot_index": 1,
                "start_frame": 150,
                "end_frame": 300,
                "start_s": 5.0,
                "end_s": 10.0,
                "vocal_start_s": 5.333,
                "vocal_end_s": 10.0,
                "vocal_start_frame": 160,
                "vocal_end_frame": 300,
                "mode": "constant",
                "lag_s": -0.60,
                "confidence": 0.95,
                "knots": [[5.333, 5.933], [10.0, 10.6]],
            },
        ]
        an = _mock_analysis(
            total_frames=300,
            tgt_audio_dur=10.6,
            shots=shots,
            peak_motion_overrides={(150, 160): 0.18},  # fast rising hand in Shot 2 lead!
        )
        plan = build_retiming_plan(an, tail_mode="strict")
        segs = plan["segments"]

        # Contiguous integer target frames with zero gaps
        for i in range(1, len(segs)):
            self.assertEqual(segs[i]["tgt_start_frame"], segs[i - 1]["tgt_end_frame"])

        # Shot 1 calm tail should absorb the expansion with optical flow ON
        s1_tail = [s for s in segs if s["shot_index"] == 0 and s["optical_flow"]]
        self.assertEqual(len(s1_tail), 1)

        # Shot 2 (fast hand lead + vocal) should stay merged at pure 1.000x with optical flow OFF!
        s2_segs = [s for s in segs if s["shot_index"] == 1]
        self.assertEqual(len(s2_segs), 1)
        self.assertEqual(s2_segs[0]["speed"], 1.0)
        self.assertFalse(s2_segs[0]["optical_flow"])

        # Filtergraph should build cleanly with setpts=N/(30*TB)
        fc = build_filter_complex(plan)
        self.assertIn("setpts=N/(30*TB)", fc)
        self.assertIn("minterpolate=fps=30", fc)

    def test_compression_trims_dead_tail_and_preserves_opening_gesture(self):
        # Shot 1 vocal ends f100, has 30f dead static tail [100..130)
        # Shot 2 starts f130, 12f paw-lift lead [130..142), vocal [142..240)
        # Lag shifts from -0.60s (S1) to +0.20s (S2) -> target gap between vocals is only 18 frames!
        shots = [
            {
                "shot_index": 0,
                "start_frame": 0,
                "end_frame": 130,
                "start_s": 0.0,
                "end_s": 4.333,
                "vocal_start_s": 0.0,
                "vocal_end_s": 3.333,
                "vocal_start_frame": 0,
                "vocal_end_frame": 100,
                "mode": "constant",
                "lag_s": -0.60,
                "confidence": 0.92,
                "knots": [[0.0, 0.60], [3.333, 3.933]],
            },
            {
                "shot_index": 1,
                "start_frame": 130,
                "end_frame": 240,
                "start_s": 4.333,
                "end_s": 8.0,
                "vocal_start_s": 4.733,
                "vocal_end_s": 7.6,
                "vocal_start_frame": 142,
                "vocal_end_frame": 228,
                "mode": "constant",
                "lag_s": 0.20,
                "confidence": 0.92,
                "knots": [[4.733, 4.533], [7.6, 7.4]],
            },
        ]
        an = _mock_analysis(total_frames=240, tgt_audio_dur=7.5, shots=shots)
        plan = build_retiming_plan(an, tail_mode="keep", max_tail_hold_s=0.8)
        segs = plan["segments"]

        # Dead tail of Shot 1 should be trimmed (src_end < 130)
        s1_end = max(s["src_end_frame"] for s in segs if s["shot_index"] == 0)
        self.assertLess(s1_end, 130)

        # Shot 2 lead (paw lift) starts cleanly at exact cut frame 130
        s2_start = min(s["src_start_frame"] for s in segs if s["shot_index"] == 1)
        self.assertEqual(s2_start, 130)

        # Keep-tail mode preserves ending frames past 7.5s with smooth audio fade
        self.assertGreater(plan["summary"]["total_target_duration_s"], 7.5)
        self.assertGreater(plan["options"]["audio_fade_dur_s"], 0.0)

    def test_negative_boundary_gap_trims_outgoing_tail_without_drifting_downstream(self):
        # Shot 1 vocal tail slightly over-detected to f115 (maps to tgt f133)
        # Shot 2 starts at f120 with lead [120..126) and vocal at f126 -> ideal tgt f118 (lag=+0.267s)
        # Planner should trim Shot 1's overlapping tail so Shot 2 vocal STILL hits exact tgt f118!
        shots = [
            {
                "shot_index": 0,
                "start_frame": 0,
                "end_frame": 120,
                "start_s": 0.0,
                "end_s": 4.0,
                "vocal_start_s": 0.0,
                "vocal_end_s": 3.833,
                "vocal_start_frame": 0,
                "vocal_end_frame": 115,
                "mode": "constant",
                "lag_s": -0.60,
                "confidence": 0.9,
                "knots": [[0.0, 0.60], [3.833, 4.433]],
            },
            {
                "shot_index": 1,
                "start_frame": 120,
                "end_frame": 240,
                "start_s": 4.0,
                "end_s": 8.0,
                "vocal_start_s": 4.2,
                "vocal_end_s": 7.5,
                "vocal_start_frame": 126,
                "vocal_end_frame": 225,
                "mode": "constant",
                "lag_s": 0.267,
                "confidence": 0.9,
                "knots": [[4.2, 3.933], [7.5, 7.233]],
            },
        ]
        an = _mock_analysis(total_frames=240, tgt_audio_dur=7.5, shots=shots)
        plan = build_retiming_plan(an, tail_mode="strict")
        s2_vocal = [s for s in plan["segments"] if s["shot_index"] == 1 and s["src_start_frame"] <= 126][-1]
        # Verify Shot 2 vocal (src f126) lands at exact tgt f118 (zero downstream drift!)
        s2_v_tgt = s2_vocal["tgt_start_frame"] + (126 - s2_vocal["src_start_frame"])
        self.assertEqual(s2_v_tgt, 118)

    def test_contiguous_zero_gap_shots_emit_zero_warnings(self):
        # Regression test for already-synced 25fps videos where G == 0, T == 0, L == 0
        shots = [
            {
                "shot_index": 0, "start_frame": 0, "end_frame": 100,
                "start_s": 0.0, "end_s": 4.0,
                "vocal_start_s": 0.0, "vocal_end_s": 4.0,
                "vocal_start_frame": 0, "vocal_end_frame": 100,
                "mode": "constant", "lag_s": 0.0, "confidence": 0.99,
                "knots": [[0.0, 0.0], [4.0, 4.0]],
            },
            {
                "shot_index": 1, "start_frame": 100, "end_frame": 200,
                "start_s": 4.0, "end_s": 8.0,
                "vocal_start_s": 4.0, "vocal_end_s": 8.0,
                "vocal_start_frame": 100, "vocal_end_frame": 200,
                "mode": "constant", "lag_s": 0.0, "confidence": 0.99,
                "knots": [[4.0, 4.0], [8.0, 8.0]],
            },
        ]
        an = _mock_analysis(fps=25.0, total_frames=200, tgt_audio_dur=8.0, shots=shots)
        plan = build_retiming_plan(an, tail_mode="keep")
        self.assertEqual(plan["warnings"], [])
        self.assertEqual(plan["summary"]["expected_cut_frames"], [100])


if __name__ == "__main__":
    unittest.main()
