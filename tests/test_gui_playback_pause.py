from types import SimpleNamespace
import unittest

from app.bvh_to_csv_converter import Viewer


class TestGuiPlaybackPause(unittest.TestCase):
    def test_step_respects_both_playback_and_viewer_pause(self):
        cases = [
            (True, True, 0.5),   # Newton Pause checkbox or Space
            (True, False, 0.6),  # running
            (False, False, 0.5),  # Playback Controls Pause button
        ]
        for is_playing, viewer_paused, expected_time in cases:
            with self.subTest(is_playing=is_playing, viewer_paused=viewer_paused):
                app = Viewer.__new__(Viewer)
                app.viewer = SimpleNamespace(is_paused=lambda: viewer_paused)
                app.is_playing = is_playing
                app.frame_dt = 0.1
                app.time = 0.0
                app.playback_time = 0.5
                app.playback_speed = 1.0
                app.playback_loop = False
                app.playback_total_time = 1.0
                app.animation_buffers = []
                app.robot_offsets = []
                app.animation_offsets = []
                app.update_robot_states = lambda: None

                app.step()

                self.assertAlmostEqual(app.playback_time, expected_time)
