"""Lightweight real-time chord backing engine (Guitar, Piano, Ukulele) for VocalForge Live.

Generates warm, musical, beat-synced backing chords directly inside the 48 kHz
audio callback with zero external dependencies or MIDI drivers.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

import numpy as np

NOTE_SEMITONES: Dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1,
    "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

INSTRUMENT_MODES: List[str] = ["Guitar", "Piano", "Ukulele", "Full Band"]


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def parse_chord_to_midi(chord: str, base_octave: int = 3) -> List[int]:
    """Convert a chord symbol like 'Am', 'G7', 'C#m', 'Dsus4', 'F/C' into MIDI notes."""
    c = (chord or "").strip()
    if not c:
        return []
    m = re.match(r"^([A-Ga-g][#b]?)(.*?)(?:/([A-Ga-g][#b]?))?$", c)
    if not m:
        return []
    root_name = m.group(1).upper()
    qual = (m.group(2) or "").lower()
    if root_name not in NOTE_SEMITONES:
        return []
    root = 12 * (base_octave + 1) + NOTE_SEMITONES[root_name]

    if qual.startswith("dim"):
        intervals = [0, 3, 6]
    elif qual.startswith("aug"):
        intervals = [0, 4, 8]
    elif qual.startswith("sus2"):
        intervals = [0, 2, 7]
    elif qual.startswith("sus4") or qual == "sus":
        intervals = [0, 5, 7]
    elif qual.startswith("min7") or qual.startswith("m7"):
        intervals = [0, 3, 7, 10]
    elif qual.startswith("maj7"):
        intervals = [0, 4, 7, 11]
    elif qual.startswith("m") and not qual.startswith("maj"):
        intervals = [0, 3, 7]
    elif "7" in qual:
        intervals = [0, 4, 7, 10]
    elif "add9" in qual:
        intervals = [0, 4, 7, 14]
    else:
        intervals = [0, 4, 7]

    notes = [root + iv for iv in intervals]
    # Add rich top octave for fuller guitar/piano voicing
    if len(notes) == 3:
        notes.append(root + 12)
    return notes


class _Voice:
    """Lightweight pre-parameterized plucked/struck harmonic voice."""

    __slots__ = ("freq", "age", "max_age", "gain", "decay", "bright", "delay_samples", "kind")

    def __init__(self, freq: float, max_age: int, gain: float, decay: float, bright: float, delay_samples: int, kind: str):
        self.freq = freq
        self.age = -delay_samples
        self.max_age = max_age
        self.gain = gain
        self.decay = decay
        self.bright = bright
        self.delay_samples = delay_samples
        self.kind = kind


class ChordBackingEngine:
    """Polyphonic real-time chord synthesizer synced to the live beat/taal grid."""

    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = sample_rate
        self.enabled = False
        self.instrument = "Guitar"
        self.volume = 0.28
        self._chords: List[str] = ["C", "G", "Am", "F"]
        self._chord_idx = 0
        self._voices: List[_Voice] = []
        self._max_voices = 28

    def set_chords(self, chords: List[str]) -> None:
        clean = [c.strip() for c in chords if c and c.strip()]
        if clean and clean != self._chords:
            self._chords = clean
            self._chord_idx = 0

    def trigger_beat(self, beat_index: int, total_beats: int) -> None:
        """Called strictly on every beat edge from the audio callback clock."""
        if not self.enabled or not self._chords:
            return
        # Advance chord cleanly every 2 beats (or 4 beats on 1-chord bars)
        if beat_index == 0:
            self._chord_idx = 0
        elif total_beats >= 6 and beat_index % 2 == 0:
            self._chord_idx = (self._chord_idx + 1) % len(self._chords)
        elif total_beats == 4 and beat_index == 2 and len(self._chords) > 1:
            self._chord_idx = (self._chord_idx + 1) % len(self._chords)

        chord = self._chords[self._chord_idx % len(self._chords)]
        is_downbeat = beat_index == 0
        mode = self.instrument

        if mode in ("Guitar", "Full Band"):
            self._strum_guitar(chord, is_downbeat)
        if mode in ("Piano", "Full Band") and (is_downbeat or beat_index % 2 == 0):
            self._play_piano(chord, is_downbeat)
        if mode in ("Ukulele", "Full Band") and (beat_index % 2 == 1 or is_downbeat):
            self._strum_ukulele(chord, is_downbeat)

        # Keep voice count bounded so CPU stays rock-solid inside audio callback
        if len(self._voices) > self._max_voices:
            self._voices = self._voices[-self._max_voices :]

    def _strum_guitar(self, chord: str, accent: bool) -> None:
        notes = parse_chord_to_midi(chord, base_octave=2)
        if not notes:
            return
        # Add lush 6-string voicing spread
        if len(notes) < 5:
            notes = notes + [notes[1] + 12, notes[0] + 24][: 5 - len(notes)]
        strum_step = int(self.sample_rate * 0.015)  # 15 ms natural acoustic strum
        ordered = notes if accent else list(reversed(notes))
        base_gain = 0.14 if accent else 0.10
        max_age = int(self.sample_rate * 1.45)
        for i, m in enumerate(ordered):
            self._voices.append(
                _Voice(
                    freq=midi_to_hz(m),
                    max_age=max_age,
                    gain=base_gain,
                    decay=2.8 if accent else 3.8,
                    bright=0.48,
                    delay_samples=i * strum_step,
                    kind="guitar",
                )
            )

    def _play_piano(self, chord: str, accent: bool) -> None:
        notes = parse_chord_to_midi(chord, base_octave=3)
        if not notes:
            return
        # Add warm bass root octave below
        bass = notes[0] - 12
        all_notes = [bass] + notes[:3]
        base_gain = 0.12 if accent else 0.08
        max_age = int(self.sample_rate * 1.9)
        for i, m in enumerate(all_notes):
            self._voices.append(
                _Voice(
                    freq=midi_to_hz(m),
                    max_age=max_age,
                    gain=base_gain * (1.1 if i == 0 else 0.9),
                    decay=1.9 if i == 0 else 2.4,
                    bright=0.35,
                    delay_samples=i * int(self.sample_rate * 0.004),
                    kind="piano",
                )
            )

    def _strum_ukulele(self, chord: str, accent: bool) -> None:
        notes = parse_chord_to_midi(chord, base_octave=4)
        if not notes:
            return
        # Bright compact ukulele voicing (high-register shimmer)
        strum_step = int(self.sample_rate * 0.010)
        ordered = notes if accent else list(reversed(notes))
        base_gain = 0.10 if accent else 0.08
        max_age = int(self.sample_rate * 0.72)
        for i, m in enumerate(ordered[:4]):
            self._voices.append(
                _Voice(
                    freq=midi_to_hz(m),
                    max_age=max_age,
                    gain=base_gain,
                    decay=5.2,
                    bright=0.58,
                    delay_samples=i * strum_step,
                    kind="ukulele",
                )
            )

    def render_block(self, n: int) -> np.ndarray:
        """Render n samples of mono backing audio (float32)."""
        if not self.enabled or not self._voices or self.volume <= 0.005:
            return np.zeros(n, dtype=np.float32)

        fs = float(self.sample_rate)
        out = np.zeros(n, dtype=np.float32)
        alive: List[_Voice] = []
        t_idx = np.arange(n, dtype=np.float32)

        for v in self._voices:
            start_age = v.age
            end_age = start_age + n
            if end_age <= 0:
                v.age = end_age
                alive.append(v)
                continue
            if start_age >= v.max_age:
                continue

            local_t = (start_age + t_idx) / fs
            active_mask = local_t >= 0.0
            lt = np.maximum(local_t, 0.0)

            w = 2.0 * math.pi * v.freq
            # Smooth attack avoids clicks on every strum/key press
            atk = 0.008 if v.kind == "piano" else 0.004
            env = (1.0 - np.exp(-lt / atk)) * np.exp(-lt * v.decay) * active_mask

            if v.kind == "piano":
                sig = (
                    np.sin(w * lt) * 0.70
                    + np.sin(2.0 * w * lt) * (0.22 * np.exp(-lt * 4.0))
                    + np.sin(3.0 * w * lt) * (0.08 * np.exp(-lt * 6.5))
                )
            elif v.kind == "ukulele":
                sig = (
                    np.sin(w * lt) * 0.65
                    + np.sin(2.0 * w * lt) * (0.28 * np.exp(-lt * 5.0))
                    + np.sin(3.0 * w * lt) * (0.10 * np.exp(-lt * 8.0))
                )
            else:  # acoustic guitar
                sig = (
                    np.sin(w * lt) * 0.56
                    + np.sin(2.0 * w * lt) * (0.28 * np.exp(-lt * 3.5))
                    + np.sin(3.0 * w * lt) * (0.14 * np.exp(-lt * 5.5))
                    + np.sin(4.0 * w * lt) * (0.06 * np.exp(-lt * 8.0))
                )

            out += (sig * env * v.gain).astype(np.float32)
            v.age = end_age
            if v.age < v.max_age:
                alive.append(v)

        self._voices = alive
        return np.tanh(out * (self.volume * 1.45)).astype(np.float32)
