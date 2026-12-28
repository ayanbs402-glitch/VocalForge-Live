"""Musical scales, note utilities, and studio vocal presets for VocalForge Live.

Designed with a portable parameter schema so the same presets can drive both
the PC desktop DSP engine and a future ESP32-S3 I2S firmware build.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List

NOTE_NAMES: List[str] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES: Dict[str, List[int]] = {
    "Major": [0, 2, 4, 5, 7, 9, 11],
    "Minor": [0, 2, 3, 5, 7, 8, 10],
    "Harmonic Minor": [0, 2, 3, 5, 7, 8, 11],
    "Pentatonic Major": [0, 2, 4, 7, 9],
    "Pentatonic Minor": [0, 3, 5, 7, 10],
    "Bhairav (Raga)": [0, 1, 4, 5, 7, 8, 11],
    "Yaman (Raga)": [0, 2, 4, 6, 7, 9, 11],
    "Chromatic": list(range(12)),
    "Bypass Pitch": [],
}

TAAL_PATTERNS: Dict[str, List[str]] = {
    "4/4 Pop": ["1", "2", "3", "4"],
    "3/4 Waltz": ["1", "2", "3"],
    "Keherwa (8)": ["Dha", "Ge", "Na", "Ti", "Na", "Ka", "Dhi", "Na"],
    "Dadra (6)": ["Dha", "Dhi", "Na", "Dha", "Tu", "Na"],
    "Rupak (7)": ["Ti", "Ti", "Na", "Dhi", "Na", "Dhi", "Na"],
}


@dataclass
class VocalParams:
    # Master / monitoring
    bypass: bool = False
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    monitor_mix: float = 1.0  # 0 = dry, 1 = fully processed

    # Auto-Tune / Pitch Correction
    tune_enabled: bool = True
    key_index: int = 0  # 0=C .. 11=B
    scale_name: str = "Major"
    retune_speed_ms: float = 24.0  # 0 = hard snap, 100+ = subtle natural
    tune_strength: float = 0.92  # 0..1 blend of pitch correction
    humanize: float = 0.22  # 0..1 keeps slight vibrato near target note
    pitch_shift_semitones: float = 0.0  # optional creative shift (-12..+12)

    # Phrase Start / End Shaper (Attack & Release Control)
    phrase_attack_ms: float = 38.0  # smooth fade-in on line start
    phrase_release_ms: float = 95.0  # clean fade-out on line end
    reverb_duck: float = 0.55  # 0..1 ducks reverb tail while singing & cleans endings

    # Built-in Metronome / Taal Coach
    metronome_enabled: bool = False
    metronome_bpm: float = 92.0
    metronome_taal: str = "4/4 Pop"
    metronome_volume: float = 0.28

    # Vocal Cleanup & Dynamics
    gate_threshold_db: float = -42.0
    highpass_hz: float = 95.0
    compression: float = 0.50  # 0..1
    deesser: float = 0.36  # 0..1

    # Studio EQ / Tone
    warmth_db: float = 2.2  # low-mid body (~190 Hz)
    denasal_db: float = 3.5  # cuts nasal/honky resonance (~980 Hz), 0..8 dB cut
    presence_db: float = 3.2  # vocal clarity (~3.8 kHz)
    air_db: float = 3.8  # silky top end (~10.2 kHz)

    # Space & Width
    doubler_mix: float = 0.22  # stereo thickener
    reverb_mix: float = 0.28  # lush plate-like tail
    reverb_size: float = 0.64  # decay size 0.1..0.95
    delay_mix: float = 0.12  # subtle echo
    delay_ms: float = 280.0
    delay_feedback: float = 0.32

    def to_dict(self) -> Dict:
        return asdict(self)


PRESETS: Dict[str, VocalParams] = {
    "Arijit Singh Style": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Minor",
        retune_speed_ms=26.0,
        tune_strength=0.88,
        humanize=0.45,
        phrase_attack_ms=24.0,
        phrase_release_ms=95.0,
        gate_threshold_db=-45.0,
        highpass_hz=95.0,
        compression=0.48,
        deesser=0.28,
        reverb_duck=0.35,
        warmth_db=0.8,
        presence_db=3.4,
        air_db=5.4,
        doubler_mix=0.18,
        reverb_mix=0.30,
        reverb_size=0.66,
        delay_mix=0.06,
        delay_ms=300.0,
        delay_feedback=0.22,
        output_gain_db=1.2,
    ),
    "Jubin Nautiyal Style": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Major",
        retune_speed_ms=42.0,
        tune_strength=0.80,
        humanize=0.50,
        phrase_attack_ms=38.0,
        phrase_release_ms=130.0,
        gate_threshold_db=-46.0,
        highpass_hz=90.0,
        compression=0.42,
        deesser=0.30,
        reverb_duck=0.32,
        warmth_db=1.6,
        presence_db=2.6,
        air_db=5.8,
        doubler_mix=0.20,
        reverb_mix=0.40,
        reverb_size=0.78,
        delay_mix=0.08,
        delay_ms=330.0,
        delay_feedback=0.26,
        output_gain_db=1.0,
    ),
    "KK Style": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Minor",
        retune_speed_ms=28.0,
        tune_strength=0.86,
        humanize=0.35,
        phrase_attack_ms=14.0,
        phrase_release_ms=80.0,
        gate_threshold_db=-44.0,
        highpass_hz=105.0,
        compression=0.60,
        deesser=0.32,
        reverb_duck=0.38,
        warmth_db=0.4,
        presence_db=4.0,
        air_db=4.6,
        doubler_mix=0.22,
        reverb_mix=0.28,
        reverb_size=0.64,
        delay_mix=0.08,
        delay_ms=250.0,
        delay_feedback=0.24,
        output_gain_db=1.5,
    ),
    "Kishore Kumar Style": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Major",
        retune_speed_ms=80.0,
        tune_strength=0.58,
        humanize=0.70,
        phrase_attack_ms=26.0,
        phrase_release_ms=115.0,
        gate_threshold_db=-47.0,
        highpass_hz=82.0,
        compression=0.40,
        deesser=0.22,
        reverb_duck=0.26,
        warmth_db=2.6,
        presence_db=2.2,
        air_db=2.0,
        doubler_mix=0.08,
        reverb_mix=0.36,
        reverb_size=0.72,
        delay_mix=0.04,
        delay_ms=210.0,
        delay_feedback=0.18,
        output_gain_db=1.0,
    ),
    "Bollywood / Pop Lead": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Major",
        retune_speed_ms=24.0,
        tune_strength=0.92,
        humanize=0.22,
        phrase_attack_ms=18.0,
        phrase_release_ms=70.0,
        gate_threshold_db=-45.0,
        highpass_hz=95.0,
        compression=0.44,
        deesser=0.25,
        reverb_duck=0.30,
        warmth_db=0.6,
        presence_db=3.4,
        air_db=5.2,
        doubler_mix=0.18,
        reverb_mix=0.22,
        reverb_size=0.56,
        delay_mix=0.0,
        delay_ms=260.0,
        delay_feedback=0.22,
        output_gain_db=1.2,
    ),
    "Hard Auto-Tune": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Minor",
        retune_speed_ms=0.0,
        tune_strength=1.0,
        humanize=0.0,
        phrase_attack_ms=15.0,
        phrase_release_ms=65.0,
        reverb_duck=0.65,
        gate_threshold_db=-46.0,
        highpass_hz=110.0,
        compression=0.65,
        deesser=0.45,
        warmth_db=1.5,
        presence_db=4.2,
        air_db=4.8,
        doubler_mix=0.28,
        reverb_mix=0.24,
        reverb_size=0.52,
        delay_mix=0.18,
        delay_ms=220.0,
        delay_feedback=0.36,
        output_gain_db=1.5,
    ),
    "Warm Acoustic Ballad": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Major",
        retune_speed_ms=52.0,
        tune_strength=0.72,
        humanize=0.45,
        phrase_attack_ms=55.0,
        phrase_release_ms=140.0,
        reverb_duck=0.40,
        gate_threshold_db=-52.0,
        highpass_hz=80.0,
        compression=0.38,
        deesser=0.30,
        warmth_db=3.0,
        presence_db=2.0,
        air_db=3.5,
        doubler_mix=0.16,
        reverb_mix=0.40,
        reverb_size=0.78,
        delay_mix=0.10,
        delay_ms=340.0,
        delay_feedback=0.28,
        output_gain_db=0.5,
    ),
    "Classical / Raga Smooth": VocalParams(
        tune_enabled=True,
        key_index=0,
        scale_name="Yaman (Raga)",
        retune_speed_ms=40.0,
        tune_strength=0.78,
        humanize=0.42,
        phrase_attack_ms=65.0,
        phrase_release_ms=150.0,
        reverb_duck=0.42,
        metronome_taal="Keherwa (8)",
        metronome_bpm=88.0,
        gate_threshold_db=-52.0,
        highpass_hz=85.0,
        compression=0.42,
        deesser=0.30,
        warmth_db=2.8,
        presence_db=2.6,
        air_db=3.2,
        doubler_mix=0.14,
        reverb_mix=0.38,
        reverb_size=0.82,
        delay_mix=0.12,
        delay_ms=360.0,
        delay_feedback=0.30,
        output_gain_db=0.5,
    ),
    "Studio Radio Voice": VocalParams(
        tune_enabled=False,
        key_index=0,
        scale_name="Bypass Pitch",
        retune_speed_ms=50.0,
        tune_strength=0.0,
        humanize=0.5,
        phrase_attack_ms=12.0,
        phrase_release_ms=60.0,
        reverb_duck=0.8,
        gate_threshold_db=-45.0,
        highpass_hz=85.0,
        compression=0.62,
        deesser=0.42,
        warmth_db=3.4,
        presence_db=3.0,
        air_db=2.6,
        doubler_mix=0.0,
        reverb_mix=0.06,
        reverb_size=0.28,
        delay_mix=0.0,
        delay_ms=180.0,
        delay_feedback=0.1,
        output_gain_db=1.5,
    ),
    "Raw Bypass": VocalParams(
        bypass=True,
        tune_enabled=False,
        reverb_mix=0.0,
        delay_mix=0.0,
        doubler_mix=0.0,
    ),
}
