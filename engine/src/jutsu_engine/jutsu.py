"""Turn per-frame predictions into confirmed seals, and seal sequences into Jutsu.

Nothing here reads a clock or a camera: the caller passes the time, so everything is testable.
"""

from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from jutsu_engine.config import IDLE_LABEL, SEAL_CLASSES


@dataclass(frozen=True)
class Jutsu:
    id: str
    name: str
    sequence: tuple[str, ...]
    cooldown_s: float  # the same Jutsu cannot fire again this soon
    effect_s: float    # nothing fires while the effect plays


@dataclass(frozen=True)
class Event:
    kind: str  # "seal", "jutsu", "cooldown" (complete, but too soon), "reset" (sequence dropped) or
    # "resume" (sequence restored after one brief wrong seal)
    name: str
    time: float
    confidence: float = 0.0


def load_jutsus(path: str | Path) -> list[Jutsu]:
    jutsus = []
    for entry in json.loads(Path(path).read_text(encoding="utf-8")):
        j = Jutsu(entry["id"], entry["name"], tuple(entry["sequence"]),
                  float(entry["cooldown_s"]), float(entry["effect_s"]))
        unknown = set(j.sequence) - set(SEAL_CLASSES)
        if not j.sequence or unknown:
            raise ValueError(f"{j.id}: sequence must use seals from {SEAL_CLASSES}, got {j.sequence}")
        if j.cooldown_s < 0 or j.effect_s < 0:
            raise ValueError(f"{j.id}: times must not be negative")
        jutsus.append(j)
    if len({j.id for j in jutsus}) != len(jutsus):
        raise ValueError("Jutsu ids must be unique")
    for a in jutsus:
        for b in jutsus:
            n = len(a.sequence)
            starts = [i for i in range(len(b.sequence) - n + 1) if b.sequence[i:i + n] == a.sequence]
            # A shared beginning is fine (the longer one wins); anything else could never be told apart.
            if a is not b and (a.sequence == b.sequence or any(i > 0 for i in starts)):
                raise ValueError(f"{a.id} is hidden inside {b.id}: change one sequence")
    return jutsus


class Stabilizer:
    """Confirm a seal once it wins enough confident frames in a short time window.

    A held seal is confirmed once. It counts again only after it was released.
    """

    def __init__(self, hold_s: float = 0.4, min_share: float = 0.6, min_confidence: float = 0.7,
                 release_share: float = 0.3) -> None:
        self.hold_s, self.min_share = hold_s, min_share
        self.min_confidence, self.release_share = min_confidence, release_share
        self.current: str | None = None
        self._frames: deque[tuple[float, str, float]] = deque()

    def step(self, now: float, label: str, confidence: float) -> tuple[str, float] | None:
        """Returns (seal, mean confidence) on the frame a seal is confirmed."""
        if self._frames and now - self._frames[-1][0] > self.hold_s:
            self._frames.clear()  # camera stall: old frames say nothing about now
        self._frames.append((now, label, confidence))
        # Keep one frame older than the window, so its span is at least hold_s.
        while len(self._frames) > 2 and now - self._frames[1][0] >= self.hold_s:
            self._frames.popleft()
        if now - self._frames[0][0] < self.hold_s:
            return None

        n = len(self._frames)
        if self.current and sum(f[1] == self.current for f in self._frames) < self.release_share * n:
            self.current = None
        votes = Counter(f[1] for f in self._frames if f[2] >= self.min_confidence)
        if not votes:
            return None
        winner, count = votes.most_common(1)[0]
        if winner == self.current or count < self.min_share * n:
            return None
        if winner == IDLE_LABEL:
            self.current = None
            return None
        self.current = winner
        sure = [f[2] for f in self._frames if f[1] == winner and f[2] >= self.min_confidence]
        return winner, sum(sure) / len(sure)


class JutsuEngine:
    def __init__(self, jutsus: list[Jutsu], stabilizer: Stabilizer | None = None,
                 max_gap_s: float = 3.0, forgive_s: float = 0.6) -> None:
        self.jutsus = jutsus
        self.stabilizer = stabilizer or Stabilizer()
        self.max_gap_s = max_gap_s
        self.forgive_s = forgive_s  # one wrong seal is ignored if the right one follows this soon
        self.buffer: tuple[str, ...] = ()
        self._interrupted: tuple[tuple[str, ...], float] | None = None
        self._forgiven = False  # at most one wrong seal per sequence
        self.locked_until = float("-inf")
        self._last_held = 0.0
        self._during_effect: tuple[str, float] | None = None
        self._last_fired: dict[str, float] = {}

    def step(self, now: float, label: str, confidence: float) -> list[Event]:
        events: list[Event] = []
        confirmed = self.stabilizer.step(now, label, confidence)
        if now < self.locked_until:
            self._during_effect = confirmed or self._during_effect
            return events
        # A seal begun during the effect counts once the effect ends, if it is still held.
        waiting, self._during_effect = self._during_effect, None
        if not confirmed and waiting and waiting[0] == self.stabilizer.current:
            confirmed = waiting
        if self.buffer and not confirmed:
            # The gap runs from the end of the previous seal, so holding one long is fine.
            if self.stabilizer.current == self.buffer[-1]:
                self._last_held = now
            elif now - self._last_held > self.max_gap_s:
                events += self._finish(now)
        if confirmed:
            seal, conf = confirmed
            events.append(Event("seal", seal, now, conf))
            events += self._add(now, seal)
        return events

    def preview(self, now: float, jutsu_id: str) -> bool:
        """Play an effect without its seals. Ignored while another effect plays."""
        jutsu = next((j for j in self.jutsus if j.id == jutsu_id), None)
        if jutsu is None or now < self.locked_until:
            return False
        self.buffer, self._interrupted, self._forgiven = (), None, False
        self.locked_until = now + jutsu.effect_s
        return True

    def _add(self, now: float, seal: str) -> list[Event]:
        events: list[Event] = []
        new = self.buffer + (seal,)
        if seal in self.buffer[-1:] and not self._continues(new):
            self._last_held = now  # tracking flickered on a held seal: not a new one
            return events
        interrupted, self._interrupted = self._interrupted, None
        if interrupted and now - interrupted[1] <= self.forgive_s:
            resumed = interrupted[0] + (seal,)
            # On equal progress the newer sequence wins: the older one may be a leftover seal.
            if self._continues(resumed) and (len(resumed) > len(new) or not self._continues(new)):
                events.append(Event("resume", " ".join(interrupted[0]), now))
                new, self._forgiven = resumed, True
        if not self._continues(new) and self._complete(self.buffer):
            events += self._finish(now)  # a short Jutsu was waiting for a longer one
            if now < self.locked_until:
                return events
            new = (seal,)
        elif not self._continues(new) and self.buffer:
            events.append(Event("reset", " ".join(self.buffer), now))
            if not self._forgiven:
                self._interrupted = (self.buffer, now)
            self._forgiven = False
        while new and not self._continues(new):
            new = new[1:]
        self.buffer, self._last_held = new, now
        if self._complete(new) and not self._continues(new, longer=True):
            events += self._finish(now)
        return events

    def _finish(self, now: float) -> list[Event]:
        """Fire the Jutsu in the buffer, or drop the unfinished sequence."""
        jutsu, dropped = self._complete(self.buffer), " ".join(self.buffer)
        self.buffer, self._interrupted, self._forgiven = (), None, False
        if jutsu is None:
            return [Event("reset", dropped, now)]
        if now - self._last_fired.get(jutsu.id, float("-inf")) < jutsu.cooldown_s:
            return [Event("cooldown", jutsu.id, now)]
        self._last_fired[jutsu.id] = now
        self.locked_until = now + jutsu.effect_s
        return [Event("jutsu", jutsu.id, now)]

    def _complete(self, seals: tuple[str, ...]) -> Jutsu | None:
        return next((j for j in self.jutsus if j.sequence == seals), None)

    def _continues(self, seals: tuple[str, ...], longer: bool = False) -> bool:
        return any(j.sequence[:len(seals)] == seals and len(j.sequence) >= len(seals) + longer
                   for j in self.jutsus)
