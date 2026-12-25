"""Tests for Task 5 — Real-Time Replay State Machine."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.replay import ReplayState


def test_play_pause_step_reset_and_end_of_stream():
    rs = ReplayState(step_size=2)
    cycles = list(range(1, 7))  # 6 rows: idx 0..5

    changed = rs.sync_selection("FD001", 1, len(cycles), start_at_end=False)
    assert changed is True
    assert rs.current_cycle(cycles) == 1
    assert rs.status_label == "Paused"

    rs.play()
    assert rs.is_playing is True
    assert rs.status_label == "Playing (Simulated)"

    assert rs.tick() is True
    assert rs.current_cycle(cycles) == 3

    rs.pause()
    assert rs.tick() is False
    assert rs.current_cycle(cycles) == 3

    rs.step_forward()
    assert rs.current_cycle(cycles) == 5

    # Next step hits end-of-stream and auto-pauses.
    rs.play()
    assert rs.tick() is False
    assert rs.current_cycle(cycles) == 6
    assert rs.end_of_stream is True
    assert rs.is_playing is False
    assert rs.status_label == "End of Stream"

    rs.reset()
    assert rs.current_cycle(cycles) == 1
    assert rs.is_playing is False
    assert rs.end_of_stream is False


def test_engine_and_dataset_switching_isolates_history():
    rs = ReplayState()
    rs.sync_selection("FD001", 1, 100, start_at_end=False)
    rs.cursor_idx = 45
    rs.play()

    # Switch engine -> stops playback and resets cleanly (never mixes cursor 45 into 20-row engine).
    changed = rs.sync_selection("FD001", 2, 20, start_at_end=False)
    assert changed is True
    assert rs.cursor_idx == 0
    assert rs.is_playing is False

    # Switch dataset -> resets cleanly too.
    changed = rs.sync_selection("FD002", 2, 55, start_at_end=True)
    assert changed is True
    assert rs.cursor_idx == 54
    assert rs.end_of_stream is True


def test_empty_and_short_engine_histories():
    rs_empty = ReplayState()
    rs_empty.sync_selection("FD001", 99, 0, start_at_end=False)
    assert rs_empty.status_label == "No Data"
    assert rs_empty.current_cycle([]) is None
    assert rs_empty.step_forward() is False
    rs_empty.play()
    assert rs_empty.is_playing is False

    rs_one = ReplayState()
    rs_one.sync_selection("FD001", 100, 1, start_at_end=False)
    assert rs_one.current_cycle([1]) == 1
    assert rs_one.end_of_stream is True
    rs_one.play()
    assert rs_one.is_playing is False
