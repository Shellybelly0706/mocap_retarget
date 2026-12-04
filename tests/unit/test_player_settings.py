"""Shared player transport on irregular timestamps, without desktop windows."""
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from utils.recording.player_settings import PlayerSettings
from utils.recording.player import RecordingPlayer
from utils.neon.reconstruction_player import NeonReconstructionPlayer


class PlayerTransportTests(unittest.TestCase):
    def player(self):
        player = PlayerSettings.__new__(PlayerSettings)
        player.times = np.array([0., .013, .041, .102])
        player.index = 0
        player.closed = False
        player.playing = False
        player.seeking = False
        player.anchor_time = 0.
        player.anchor_wall = 10.
        player.speed = Mock()
        player.speed.get.return_value = '1.0'
        player.loop = Mock()
        player.loop.get.return_value = False
        player.root = Mock()
        player.mujoco_window = Mock(should_close=False)
        player.video_window = Mock(should_close=False)
        player.refresh = Mock()
        return player

    def tick(self, player, elapsed):
        with patch('utils.recording.player_settings.glfw.poll_events'), patch(
                'utils.recording.player_settings.time.monotonic', return_value=10. + elapsed):
            player._tick()

    def test_both_players_use_the_same_transport(self):
        for cls in (RecordingPlayer, NeonReconstructionPlayer):
            self.assertIs(cls._tick, PlayerSettings._tick)
            self.assertIs(cls.seek, PlayerSettings.seek)
            self.assertIs(cls.toggle, PlayerSettings.toggle)

    def test_speed_samples_original_irregular_times(self):
        for speed, elapsed, expected in [('0.5', .09, 2), ('2.0', .009, 1)]:
            player = self.player()
            player.playing = True
            player.speed.get.return_value = speed
            self.tick(player, elapsed)
            self.assertEqual(player.index, expected)
            player.refresh.assert_called_once()

    def test_paused_tick_redraws_views_without_advancing_or_refreshing_video(self):
        player = self.player()
        player.index = 2
        self.tick(player, 50.)
        self.assertEqual(player.index, 2)
        player.refresh.assert_not_called()
        player.mujoco_window.draw.assert_called_once()
        player.video_window.draw.assert_called_once()

    def test_seek_pauses_clamps_and_reanchors(self):
        player = self.player()
        player.playing = True
        player.seek(999)
        self.assertFalse(player.playing)
        self.assertEqual(player.index, 3)
        self.assertEqual(player.anchor_time, .102)
        player.seek(-20)
        self.assertEqual(player.index, 0)
        self.assertEqual(player.anchor_time, 0.)

    def test_loop_and_stop_at_end(self):
        for loop, expected_index, expected_playing in [(False, 3, False), (True, 0, True)]:
            player = self.player()
            player.playing = True
            player.loop.get.return_value = loop
            self.tick(player, .2)
            self.assertEqual(player.index, expected_index)
            self.assertEqual(player.playing, expected_playing)

    def test_play_at_end_restarts_and_slider_update_does_not_seek(self):
        player = self.player()
        player.index = 3
        player.toggle()
        self.assertEqual(player.index, 0)
        self.assertTrue(player.playing)
        player.seeking = True
        player._slider_seek('2')
        self.assertEqual(player.index, 0)
        player.seeking = False
        player._slider_seek('2')
        self.assertEqual(player.index, 2)
        self.assertFalse(player.playing)


if __name__ == '__main__':
    unittest.main()
