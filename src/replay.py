"""Task 5 — Simulated Real-Time Engine Monitoring Replay State Machine.

Maintains a deterministic cycle cursor per (dataset, engine_id) with strict
isolation when switching engines or datasets, clean pause/resume/step/reset
semantics, end-of-stream auto-pause, and empty/short engine safety.

NOTE: Drives simulated historical dataset replay — NOT live aircraft telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class ReplayState:
    subset: str = ""
    engine_id: int = -1
    cursor_idx: int = 0          # 0-based index into sorted engine cycles
    total_rows: int = 0
    is_playing: bool = False
    speed_sec: float = 0.5
    step_size: int = 1
    end_of_stream: bool = False

    def sync_selection(
        self,
        subset: str,
        engine_id: int,
        total_rows: int,
        start_at_end: bool = True,
    ) -> bool:
        """Synchronize state with currently selected (subset, engine_id).

        Returns True if the engine/dataset changed and state was reset (guaranteeing
        zero cross-engine history mixing).
        """
        n = max(0, int(total_rows))
        changed = (self.subset != subset) or (self.engine_id != int(engine_id))
        self.total_rows = n

        if changed:
            self.subset = subset
            self.engine_id = int(engine_id)
            self.is_playing = False
            if n == 0:
                self.cursor_idx = 0
                self.end_of_stream = True
            else:
                self.cursor_idx = (n - 1) if start_at_end else 0
                self.end_of_stream = self.cursor_idx >= (n - 1)
            return True

        # Same engine, clamp cursor defensively if row count changed.
        if n == 0:
            self.cursor_idx = 0
            self.is_playing = False
            self.end_of_stream = True
        else:
            self.cursor_idx = max(0, min(self.cursor_idx, n - 1))
            self.end_of_stream = self.cursor_idx >= (n - 1)
            if self.end_of_stream:
                self.is_playing = False
        return False

    def play(self) -> None:
        if self.total_rows <= 1:
            self.is_playing = False
            self.end_of_stream = True
            return
        if self.cursor_idx >= self.total_rows - 1:
            # Restart cleanly from cycle 1 if user clicks Start at end-of-stream.
            self.cursor_idx = 0
        self.end_of_stream = False
        self.is_playing = True

    def pause(self) -> None:
        self.is_playing = False

    def reset(self) -> None:
        self.is_playing = False
        self.cursor_idx = 0
        self.end_of_stream = self.total_rows <= 1

    def step_forward(self, steps: Optional[int] = None) -> bool:
        """Advance cursor by `steps` (defaults to self.step_size). Returns True if moved."""
        if self.total_rows <= 0:
            self.cursor_idx = 0
            self.is_playing = False
            self.end_of_stream = True
            return False
        inc = max(1, int(self.step_size if steps is None else steps))
        prev = self.cursor_idx
        self.cursor_idx = min(self.total_rows - 1, self.cursor_idx + inc)
        self.end_of_stream = self.cursor_idx >= (self.total_rows - 1)
        if self.end_of_stream:
            self.is_playing = False
        return self.cursor_idx != prev

    def seek_cycle(self, sorted_cycles: Sequence[int], target_cycle: int) -> int:
        """Jump cursor to the row matching target_cycle (clamped to valid range)."""
        if not sorted_cycles:
            self.cursor_idx = 0
            self.end_of_stream = True
            self.is_playing = False
            return 0
        self.total_rows = len(sorted_cycles)
        t = int(target_cycle)
        best_idx = 0
        for i, c in enumerate(sorted_cycles):
            if int(c) <= t:
                best_idx = i
            else:
                break
        self.cursor_idx = max(0, min(best_idx, self.total_rows - 1))
        self.end_of_stream = self.cursor_idx >= (self.total_rows - 1)
        if self.end_of_stream:
            self.is_playing = False
        return int(sorted_cycles[self.cursor_idx])

    def current_cycle(self, sorted_cycles: Sequence[int]) -> Optional[int]:
        if not sorted_cycles:
            return None
        idx = max(0, min(self.cursor_idx, len(sorted_cycles) - 1))
        return int(sorted_cycles[idx])

    def tick(self) -> bool:
        """Advance stream by one playback step only while playing. Returns True if caller should rerun."""
        if not self.is_playing:
            return False
        moved = self.step_forward()
        return moved and self.is_playing

    @property
    def status_label(self) -> str:
        if self.total_rows == 0:
            return "No Data"
        if self.is_playing:
            return "Playing (Simulated)"
        if self.end_of_stream:
            return "End of Stream"
        return "Paused"
