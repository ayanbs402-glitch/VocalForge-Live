"""Ultra-low-latency real-time singing voice DSP engine for VocalForge Live."""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import wave
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
import sounddevice as sd

from backing_engine import ChordBackingEngine
from presets import NOTE_NAMES, SCALES, TAAL_PATTERNS, VocalParams


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _lin_to_db(lin: float) -> float:
    return float(20.0 * math.log10(max(lin, 1e-6)))


def _biquad_peaking_sos(freq: float, gain_db: float, q: float, fs: float) -> np.ndarray:
    if abs(gain_db) < 0.05:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * max(20.0, min(freq, fs * 0.45)) / fs
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_highshelf_sos(freq: float, gain_db: float, slope: float, fs: float) -> np.ndarray:
    if abs(gain_db) < 0.05:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * max(20.0, min(freq, fs * 0.45)) / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def midi_to_note_name(midi_val: float) -> str:
    n = int(round(midi_val))
    octave = (n // 12) - 1
    return f"{NOTE_NAMES[n % 12]}{octave}"


def snap_midi_to_scale(midi_val: float, key_index: int, scale_name: str) -> float:
    intervals = SCALES.get(scale_name, [])
    if not intervals:
        return midi_val
    rel = midi_val - key_index
    octave = math.floor(rel / 12.0)
    in_oct = rel - octave * 12.0
    best_dist = 999.0
    best_target = rel
    for oct_shift in (-1, 0, 1):
        for iv in intervals:
            cand = (octave + oct_shift) * 12.0 + iv
            dist = abs(rel - cand)
            if dist < best_dist:
                best_dist = dist
                best_target = cand
    return best_target + key_index


class FastCombFilter:
    """Vectorized feedback comb filter with low-pass damping for live reverb."""

    def __init__(self, delay_samples: int, damping: float = 0.25):
        self.size = max(delay_samples, 64)
        self.buf = np.zeros(self.size, dtype=np.float32)
        self.pos = 0
        self.damping = damping
        self.lp_state = 0.0

    def process(self, x: np.ndarray, feedback: float) -> np.ndarray:
        n = x.shape[0]
        if n > self.size:
            out = np.zeros(n, dtype=np.float32)
            for start in range(0, n, self.size):
                end = min(start + self.size, n)
                out[start:end] = self.process(x[start:end], feedback)
            return out

        idx = (self.pos + np.arange(n, dtype=np.int32)) % self.size
        delayed = self.buf[idx].copy()
        # Simple one-pole damping across block boundary for silky decay
        damp = self.damping
        damped = delayed * (1.0 - damp) + np.roll(delayed, 1) * damp
        damped[0] = delayed[0] * (1.0 - damp) + self.lp_state * damp
        self.lp_state = float(delayed[-1])
        self.buf[idx] = np.clip(x + damped * feedback, -4.0, 4.0)
        self.pos = (self.pos + n) % self.size
        return delayed


class FastAllpassFilter:
    """Vectorized Schroeder allpass diffuser for stereo plate reverb."""

    def __init__(self, delay_samples: int, gain: float = 0.5):
        self.size = max(delay_samples, 32)
        self.buf = np.zeros(self.size, dtype=np.float32)
        self.pos = 0
        self.gain = gain

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        if n > self.size:
            out = np.zeros(n, dtype=np.float32)
            for start in range(0, n, self.size):
                end = min(start + self.size, n)
                out[start:end] = self.process(x[start:end])
            return out

        idx = (self.pos + np.arange(n, dtype=np.int32)) % self.size
        delayed = self.buf[idx].copy()
        g = self.gain
        buf_in = np.clip(x + delayed * g, -4.0, 4.0)
        y = delayed - buf_in * g
        self.buf[idx] = buf_in
        self.pos = (self.pos + n) % self.size
        return y


@dataclass
class EngineTelemetry:
    running: bool = False
    recording: bool = False
    sample_rate: int = 48000
    block_size: int = 128
    algo_latency_ms: float = 0.0
    stream_latency_ms: float = 0.0
    cpu_percent: float = 0.0
    input_db: float = -60.0
    output_db: float = -60.0
    detected_hz: float = 0.0
    detected_note: str = "--"
    target_note: str = "--"
    cents_off: float = 0.0
    beat_index: int = 0
    total_beat_count: int = 0
    beat_label: str = "1"
    beat_flash: float = 0.0
    timing_status: str = "--"  # Early / On-Beat / Late
    timing_offset_ms: float = 0.0
    status_text: str = "Stopped"
    error_text: str = ""
    recorded_path: str = ""


class VocalAudioEngine:
    """Real-time microphone-to-speaker singing voice processor."""

    def __init__(self, sample_rate: int = 48000, block_size: int = 128):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.params = VocalParams()
        self._param_lock = threading.Lock()
        self._stream: Optional[sd.Stream] = None
        self._running = False

        # Telemetry
        self.telemetry = EngineTelemetry(sample_rate=sample_rate, block_size=block_size)

        # Filters (rebuilt when sample rate or EQ/HPF changes)
        self._cached_filter_key: Tuple = ()
        self._sos_hp = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._zi_hp = signal.sosfilt_zi(self._sos_hp) * 0.0
        self._sos_eq = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._zi_eq = signal.sosfilt_zi(self._sos_eq) * 0.0
        self._sos_sib = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._zi_sib = signal.sosfilt_zi(self._sos_sib) * 0.0

        # Pitch analysis buffer (1024 samples; run FFT every ~5 ms to keep CPU ultra-low)
        self._analysis_len = 1024
        self._analysis_buf = np.zeros(self._analysis_len, dtype=np.float32)
        self._pitch_window = np.hanning(self._analysis_len).astype(np.float32)
        self._fft_size = 1024
        self._min_lag = int(sample_rate / 980.0)
        self._max_lag = int(sample_rate / 78.0)
        self._pitch_decim = 0
        self._cached_det_hz = 0.0
        self._cached_conf = 0.0

        # Dual-tap Hann-windowed granular pitch shifter (clean 16 ms sweet-spot window)
        self._ps_buf_len = 8192
        self._ps_buf = np.zeros(self._ps_buf_len, dtype=np.float32)
        self._ps_write = 0
        self._ps_phase = 0.0
        self._ps_window_ms = 16.0
        self._current_midi = 60.0
        self._smoothed_ratio = 1.0
        self._last_detected_hz = 0.0
        self._last_target_midi = 60.0
        self._voiced_hold = 0

        # Dynamics & Phrase Attack/Release Shaper states
        self._gate_gain = 0.0
        self._comp_gain = 1.0
        self._deess_gain = 1.0
        self._ps_wet = 0.0
        self._phrase_env = 0.0
        self._phrase_active = False
        self._phrase_hang_samples = 0
        self._rev_duck_env = 1.0

        # Sample-accurate Metronome / Taal state
        self._metro_sample_pos = 0
        self._metro_beat_idx = 0
        self._total_beats = 0
        self._metro_click_env = 0.0
        self._metro_click_phase = 0.0
        self._metro_click_freq = 1200.0
        self._last_onset_status = "--"
        self._last_onset_offset_ms = 0.0
        self._onset_hold_blocks = 0

        # Real-time Beat-Synced Backing Band (Guitar / Piano / Ukulele)
        self.backing = ChordBackingEngine(sample_rate=sample_rate)

        # In-engine Stereo Karaoke Track Player
        self._karaoke_buf: Optional[np.ndarray] = None  # shape (N, 2) float32
        self._karaoke_pos: int = 0
        self.karaoke_playing: bool = False
        self.karaoke_volume: float = 0.90

        # Stereo doubler buffer
        self._dbl_len = 4096
        self._dbl_buf = np.zeros(self._dbl_len, dtype=np.float32)
        self._dbl_write = 0
        self._lfo_phase = 0.0

        # Stereo delay buffer (up to 1.0 s)
        self._dly_len = sample_rate
        self._dly_buf_l = np.zeros(self._dly_len, dtype=np.float32)
        self._dly_buf_r = np.zeros(self._dly_len, dtype=np.float32)
        self._dly_write = 0

        # Schroeder/Freeverb-inspired stereo reverb
        scale = sample_rate / 44100.0
        comb_l = [1116, 1188, 1277, 1356]
        comb_r = [1139, 1211, 1300, 1379]
        ap_l = [556, 441]
        ap_r = [579, 464]
        self._combs_l = [FastCombFilter(int(c * scale), 0.24) for c in comb_l]
        self._combs_r = [FastCombFilter(int(c * scale), 0.24) for c in comb_r]
        self._aps_l = [FastAllpassFilter(int(a * scale), 0.5) for a in ap_l]
        self._aps_r = [FastAllpassFilter(int(a * scale), 0.5) for a in ap_r]

        # Recording queue & writer thread
        self._recording = False
        self._rec_queue: queue.Queue = queue.Queue(maxsize=256)
        self._rec_thread: Optional[threading.Thread] = None
        self._rec_stop_event = threading.Event()
        self._rec_path = ""

        # CPU smoothing
        self._cpu_ema = 0.0
        self._rebuild_filters(self.params)

    @staticmethod
    def list_audio_devices() -> Tuple[List[Dict], List[Dict]]:
        """Return (input_devices, output_devices) friendly for GUI dropdowns."""
        inputs: List[Dict] = []
        outputs: List[Dict] = []
        try:
            hostapis = sd.query_hostapis()
            devices = sd.query_devices()
            for idx, dev in enumerate(devices):
                api_name = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else ""
                short_api = (
                    "WASAPI"
                    if "WASAPI" in api_name
                    else ("ASIO" if "ASIO" in api_name else ("WDM-KS" if "WDM-KS" in api_name else api_name))
                )
                label = f"[{idx}] {dev['name']} ({short_api})"
                if dev["max_input_channels"] > 0:
                    inputs.append({"index": idx, "name": dev["name"], "api": short_api, "label": label})
                if dev["max_output_channels"] > 0:
                    outputs.append({"index": idx, "name": dev["name"], "api": short_api, "label": label})
        except Exception:
            pass
        # Sort ASIO & WDM-KS to top for lowest measured latency on Windows (DGM20: WDM-KS 20ms vs WASAPI 45ms)
        priority = {"ASIO": 0, "WDM-KS": 1, "WASAPI": 2}
        inputs.sort(key=lambda d: (priority.get(d["api"], 5), d["index"]))
        outputs.sort(key=lambda d: (priority.get(d["api"], 5), d["index"]))
        return inputs, outputs

    def update_params(self, **kwargs) -> None:
        with self._param_lock:
            new_p = VocalParams(**self.params.to_dict())
            for k, v in kwargs.items():
                if hasattr(new_p, k):
                    setattr(new_p, k, v)
            self.params = new_p

    def set_params(self, params: VocalParams) -> None:
        with self._param_lock:
            self.params = VocalParams(**params.to_dict())

    def _rebuild_filters(self, p: VocalParams) -> None:
        fs = float(self.sample_rate)
        hp_hz = max(30.0, min(p.highpass_hz, 300.0))
        key = (
            self.sample_rate,
            round(hp_hz, 1),
            round(p.warmth_db, 1),
            round(p.denasal_db, 1),
            round(p.presence_db, 1),
            round(p.air_db, 1),
        )
        if key == self._cached_filter_key:
            return
        self._cached_filter_key = key

        sos_hp = signal.butter(2, hp_hz / (fs * 0.5), btype="highpass", output="sos")
        sos_lp = signal.butter(2, min(12500.0 / (fs * 0.5), 0.94), btype="lowpass", output="sos")
        sos_band = np.vstack([sos_hp, sos_lp])
        self._sos_hp = sos_band
        if self._zi_hp.shape[0] != sos_band.shape[0]:
            self._zi_hp = np.zeros((sos_band.shape[0], 2), dtype=np.float64)

        sos_mud = _biquad_peaking_sos(320.0, -2.2, 1.3, fs)  # cut boxy radio muddiness
        sos_warm = _biquad_peaking_sos(175.0, p.warmth_db, 0.85, fs)  # chest fullness
        sos_nasal = _biquad_peaking_sos(980.0, -abs(p.denasal_db), 1.6, fs)  # removes nasal honk
        sos_pres = _biquad_peaking_sos(3800.0, p.presence_db, 0.95, fs)  # open singing clarity
        sos_air = _biquad_highshelf_sos(10200.0, p.air_db, 0.78, fs)  # silky studio air sheen
        sos_eq = np.vstack([sos_mud, sos_warm, sos_nasal, sos_pres, sos_air])
        self._sos_eq = sos_eq
        if self._zi_eq.shape[0] != sos_eq.shape[0]:
            self._zi_eq = np.zeros((sos_eq.shape[0], 2), dtype=np.float64)

        sos_sib = signal.butter(2, [4800.0 / (fs * 0.5), min(10500.0 / (fs * 0.5), 0.95)], btype="bandpass", output="sos")
        self._sos_sib = sos_sib
        if self._zi_sib.shape[0] != sos_sib.shape[0]:
            self._zi_sib = np.zeros((sos_sib.shape[0], 2), dtype=np.float64)

    def _detect_pitch_hz(self, frame: np.ndarray) -> Tuple[float, float]:
        """Fast FFT autocorrelation pitch detector returning (freq_hz, confidence)."""
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if rms < 0.008:
            return 0.0, 0.0
        sig = (frame - np.mean(frame)) * self._pitch_window
        spec = np.fft.rfft(sig, n=self._fft_size)
        ac = np.fft.irfft(spec * np.conj(spec), n=self._fft_size)[: self._max_lag + 2]
        if ac[0] <= 1e-9:
            return 0.0, 0.0
        ac = ac / ac[0]
        search = ac[self._min_lag : self._max_lag]
        if search.size < 4:
            return 0.0, 0.0
        peak_idx = int(np.argmax(search))
        conf = float(search[peak_idx])
        if conf < 0.36:
            return 0.0, conf
        lag = self._min_lag + peak_idx
        # Parabolic interpolation for sub-sample pitch accuracy
        if 1 <= lag < self._max_lag:
            y0, y1, y2 = float(ac[lag - 1]), float(ac[lag]), float(ac[lag + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                lag_interp = lag + 0.5 * (y0 - y2) / denom
            else:
                lag_interp = float(lag)
        else:
            lag_interp = float(lag)
        if lag_interp <= 0.0:
            return 0.0, 0.0
        return float(self.sample_rate / lag_interp), conf

    def _apply_pitch_shift(self, x: np.ndarray, ratio: float) -> np.ndarray:
        """Low-latency dual-tap Hann-windowed granular pitch shifter."""
        n = x.shape[0]
        # Write input chunk into circular buffer
        w_idx = (self._ps_write + np.arange(n, dtype=np.int32)) % self._ps_buf_len
        self._ps_buf[w_idx] = x

        # When ratio is effectively 1.0, stay smoothly on dry signal
        window_samples = max(256.0, self.sample_rate * (self._ps_window_ms * 0.001))
        # Phase advance rate for pitch shifting
        dphase_per_sample = (1.0 - ratio) / window_samples
        phases = (self._ps_phase + np.arange(n, dtype=np.float64) * dphase_per_sample) % 1.0
        self._ps_phase = float((self._ps_phase + n * dphase_per_sample) % 1.0)

        p1 = phases
        p2 = (phases + 0.5) % 1.0
        # Complementary Hann weights sum strictly to 1.0 -> zero amplitude modulation
        w1 = (0.5 * (1.0 - np.cos(2.0 * math.pi * p1))).astype(np.float32)
        w2 = (1.0 - w1)

        d1 = p1 * window_samples + 8.0
        d2 = p2 * window_samples + 8.0

        write_positions = (self._ps_write + np.arange(n, dtype=np.float64)) % self._ps_buf_len

        def _read_interp(delay_arr: np.ndarray) -> np.ndarray:
            pos = (write_positions - delay_arr) % self._ps_buf_len
            i0 = pos.astype(np.int32)
            frac = (pos - i0).astype(np.float32)
            i1 = (i0 + 1) % self._ps_buf_len
            return self._ps_buf[i0] * (1.0 - frac) + self._ps_buf[i1] * frac

        y = _read_interp(d1) * w1 + _read_interp(d2) * w2
        self._ps_write = (self._ps_write + n) % self._ps_buf_len
        return y.astype(np.float32)

    def _process_block(self, indata_mono: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Process one mono block -> return (out_left, out_right)."""
        # Lock-free read of immutable snapshot (avoids dict/dataclass GC spikes in audio callback)
        p = self.params

        n = indata_mono.shape[0]
        fs = float(self.sample_rate)
        x = indata_mono.astype(np.float32, copy=True) * _db_to_lin(p.input_gain_db)

        in_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        in_db = _lin_to_db(in_rms)

        if p.bypass:
            out_l = x * _db_to_lin(p.output_gain_db)
            out_r = out_l.copy()
            if self.karaoke_playing and self._karaoke_buf is not None and self.karaoke_volume > 0.005:
                klen = self._karaoke_buf.shape[0]
                kpos = self._karaoke_pos
                if kpos >= klen:
                    self.karaoke_playing = False
                    self._karaoke_pos = 0
                else:
                    end = min(kpos + n, klen)
                    seg = self._karaoke_buf[kpos:end]
                    m = seg.shape[0]
                    kv = self.karaoke_volume
                    out_l[:m] += seg[:, 0] * kv
                    out_r[:m] += seg[:, 1] * kv
                    self._karaoke_pos = end
            out_l = np.clip(out_l, -0.98, 0.98)
            out_r = np.clip(out_r, -0.98, 0.98)
            self.telemetry.input_db = in_db
            self.telemetry.output_db = _lin_to_db(float(np.sqrt(np.mean(out_l * out_l) + 1e-12)))
            self.telemetry.detected_hz = 0.0
            self.telemetry.detected_note = "--"
            self.telemetry.target_note = "--"
            self.telemetry.cents_off = 0.0
            return out_l, out_r

        self._rebuild_filters(p)

        # 1. Smooth Analog-Style Noise Gate + Phrase Attack/Release (no choppy pumping!)
        gate_thresh = _db_to_lin(p.gate_threshold_db)
        was_active = self._phrase_active
        if in_rms >= gate_thresh:
            self._phrase_active = True
            self._phrase_hang_samples = int(fs * 0.14)  # 140 ms natural bridge between words
        elif self._phrase_hang_samples > 0:
            self._phrase_hang_samples -= n
        else:
            self._phrase_active = False

        # Detect vocal line onset for Early / On-Beat / Late rhythm coach
        if self._phrase_active and not was_active:
            samples_per_beat = max(1.0, fs * 60.0 / max(40.0, min(220.0, p.metronome_bpm)))
            pos_in_beat = self._metro_sample_pos % samples_per_beat
            if pos_in_beat <= samples_per_beat * 0.5:
                offset_ms = (pos_in_beat / fs) * 1000.0
            else:
                offset_ms = -((samples_per_beat - pos_in_beat) / fs) * 1000.0
            self._last_onset_offset_ms = offset_ms
            if abs(offset_ms) <= 45.0:
                self._last_onset_status = "ON BEAT"
            elif offset_ms < 0.0:
                self._last_onset_status = f"EARLY ({abs(offset_ms):.0f}ms)"
            else:
                self._last_onset_status = f"LATE (+{offset_ms:.0f}ms)"
            self._onset_hold_blocks = int(fs / max(n, 1) * 1.4)

        if self._onset_hold_blocks > 0:
            self._onset_hold_blocks -= 1
            self.telemetry.timing_status = self._last_onset_status
            self.telemetry.timing_offset_ms = self._last_onset_offset_ms
        else:
            self.telemetry.timing_status = "--"
            self.telemetry.timing_offset_ms = 0.0

        # Smooth phrase Attack (line start glide/fade) and Release (clean line ending)
        atk_ms = max(4.0, p.phrase_attack_ms)
        rel_ms = max(15.0, p.phrase_release_ms)
        block_ms_env = (n / fs) * 1000.0
        # Soft gate floor (0.04 = -28 dB) prevents choppy noise-reduction artifacts
        target_phrase = 1.0 if self._phrase_active else 0.04
        env_coef = (
            1.0 - math.exp(-block_ms_env / atk_ms)
            if target_phrase > self._phrase_env
            else 1.0 - math.exp(-block_ms_env / rel_ms)
        )
        start_env = self._phrase_env
        end_env = self._phrase_env + (target_phrase - self._phrase_env) * min(1.0, max(0.02, env_coef))
        self._phrase_env = end_env
        self._gate_gain = end_env
        env_ramp = np.linspace(start_env, end_env, n, dtype=np.float32)
        x = x * env_ramp

        # 2. High-Pass Filter (removes mic rumble/plosives)
        x64, self._zi_hp = signal.sosfilt(self._sos_hp, x.astype(np.float64), zi=self._zi_hp)
        x = x64.astype(np.float32)

        # 3. Real-Time Pitch Detection + Auto-Tune / Pitch Correction
        if n >= self._analysis_len:
            self._analysis_buf[:] = x[-self._analysis_len :]
        else:
            self._analysis_buf[:-n] = self._analysis_buf[n:]
            self._analysis_buf[-n:] = x

        det_hz, conf = self._detect_pitch_hz(self._analysis_buf)
        target_ratio = 1.0

        if det_hz > 0.0 and conf >= 0.36:
            midi_in = 69.0 + 12.0 * math.log2(det_hz / 440.0)
            self._last_detected_hz = det_hz
            self._voiced_hold = 6
            if p.tune_enabled and p.scale_name != "Bypass Pitch":
                target_midi = snap_midi_to_scale(midi_in, p.key_index, p.scale_name)
                cents_off = (midi_in - target_midi) * 100.0
                # Humanize: relax pull slightly when already close to target note
                eff_strength = p.tune_strength
                if p.humanize > 0.0 and abs(cents_off) < 35.0:
                    eff_strength *= max(0.2, 1.0 - p.humanize * (1.0 - abs(cents_off) / 35.0))
                corrected_midi = midi_in + (target_midi - midi_in) * eff_strength + p.pitch_shift_semitones
                target_ratio = float(2.0 ** ((corrected_midi - midi_in) / 12.0))
                self._last_target_midi = target_midi
                self.telemetry.detected_hz = det_hz
                self.telemetry.detected_note = midi_to_note_name(midi_in)
                self.telemetry.target_note = midi_to_note_name(target_midi)
                self.telemetry.cents_off = cents_off
            else:
                target_ratio = float(2.0 ** (p.pitch_shift_semitones / 12.0))
                self._last_target_midi = midi_in
                self.telemetry.detected_hz = det_hz
                self.telemetry.detected_note = midi_to_note_name(midi_in)
                self.telemetry.target_note = midi_to_note_name(midi_in)
                self.telemetry.cents_off = 0.0
        else:
            if self._voiced_hold > 0:
                self._voiced_hold -= 1
            else:
                target_ratio = float(2.0 ** (p.pitch_shift_semitones / 12.0))
                self.telemetry.detected_hz = 0.0
                self.telemetry.detected_note = "--"
                self.telemetry.target_note = "--"
                self.telemetry.cents_off = 0.0

        # Smooth ratio according to retune speed (0 ms = instant hard snap)
        block_ms = (n / fs) * 1000.0
        if p.retune_speed_ms <= 1.0:
            alpha = 1.0
        else:
            alpha = min(1.0, 1.0 - math.exp(-block_ms / max(p.retune_speed_ms, 1.5)))
        self._smoothed_ratio += (target_ratio - self._smoothed_ratio) * alpha
        self._smoothed_ratio = max(0.5, min(2.0, self._smoothed_ratio))

        # Always feed pitch-shift buffer so wet/dry crossfade never clicks or pops
        shifted = self._apply_pitch_shift(x, self._smoothed_ratio)
        want_ps = 1.0 if (
            (p.tune_enabled or abs(p.pitch_shift_semitones) > 0.01)
            and self._phrase_active
            and (det_hz > 0.0 or self._voiced_hold > 0)
            and abs(self._smoothed_ratio - 1.0) >= 0.003
        ) else 0.0
        ps_start = self._ps_wet
        ps_coef = 0.25 if want_ps > self._ps_wet else 0.10
        ps_end = self._ps_wet + (want_ps - self._ps_wet) * ps_coef
        self._ps_wet = ps_end
        if ps_start > 0.001 or ps_end > 0.001:
            wet_ramp = np.linspace(ps_start, ps_end, n, dtype=np.float32)
            x = x * (1.0 - wet_ramp) + shifted * wet_ramp

        # 4. Gentle De-Esser (smooth envelope, no watery lispy artifacts)
        if p.deesser > 0.01:
            sib64, self._zi_sib = signal.sosfilt(self._sos_sib, x.astype(np.float64), zi=self._zi_sib)
            sib = sib64.astype(np.float32)
            sib_rms = float(np.sqrt(np.mean(sib * sib) + 1e-12))
            full_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            ratio_sib = sib_rms / max(full_rms, 1e-5)
            target_ds = 1.0
            if ratio_sib > 0.34 and sib_rms > 0.025:
                over = min(1.0, (ratio_sib - 0.34) * 1.8)
                target_ds = 1.0 - over * p.deesser * 0.50
            self._deess_gain += (target_ds - self._deess_gain) * 0.15
            x = x - sib * (1.0 - self._deess_gain)

        # 5. Studio Vocal EQ (Warmth / Presence / Air)
        eq64, self._zi_eq = signal.sosfilt(self._sos_eq, x.astype(np.float64), zi=self._zi_eq)
        x = eq64.astype(np.float32)

        # 6. Vocal Compressor / Leveler
        if p.compression > 0.01:
            rms_now = float(np.sqrt(np.mean(x * x) + 1e-12))
            db_now = _lin_to_db(rms_now)
            thresh_db = -12.0 - p.compression * 18.0  # -12 dB .. -30 dB
            ratio_c = 1.5 + p.compression * 5.0  # 1.5:1 .. 6.5:1
            if db_now > thresh_db:
                gain_red_db = (db_now - thresh_db) * (1.0 - 1.0 / ratio_c)
            else:
                gain_red_db = 0.0
            # Avoid pumping up room hiss/silence during pauses
            makeup_db = p.compression * (5.5 if self._phrase_active else 0.0)
            target_cg = _db_to_lin(-gain_red_db + makeup_db)
            c_coef = 0.32 if target_cg < self._comp_gain else 0.08
            self._comp_gain += (target_cg - self._comp_gain) * c_coef
            x = x * self._comp_gain

        # Gentle analog warmth saturation (gives that polished studio vocal density)
        x = np.tanh(x * 1.12) / 1.06

        # 7. Stereo Doubler / Chorus
        idx_w = (self._dbl_write + np.arange(n, dtype=np.int32)) % self._dbl_len
        self._dbl_buf[idx_w] = x
        if p.doubler_mix > 0.005:
            lfo_rate = 0.85
            lfo_angles = 2.0 * math.pi * (self._lfo_phase + np.arange(n, dtype=np.float64) * (lfo_rate / fs))
            self._lfo_phase = (self._lfo_phase + n * (lfo_rate / fs)) % 1.0
            d_l = fs * (0.012 + 0.003 * np.sin(lfo_angles))
            d_r = fs * (0.019 + 0.003 * np.cos(lfo_angles))
            wp = (self._dbl_write + np.arange(n, dtype=np.float64)) % self._dbl_len
            pos_l = (wp - d_l) % self._dbl_len
            pos_r = (wp - d_r) % self._dbl_len
            i0l = pos_l.astype(np.int32)
            i0r = pos_r.astype(np.int32)
            fl = (pos_l - i0l).astype(np.float32)
            fr = (pos_r - i0r).astype(np.float32)
            dbl_l = self._dbl_buf[i0l] * (1.0 - fl) + self._dbl_buf[(i0l + 1) % self._dbl_len] * fl
            dbl_r = self._dbl_buf[i0r] * (1.0 - fr) + self._dbl_buf[(i0r + 1) % self._dbl_len] * fr
            dry_l = x * (1.0 - 0.25 * p.doubler_mix) + dbl_l * (p.doubler_mix * 0.72)
            dry_r = x * (1.0 - 0.25 * p.doubler_mix) + dbl_r * (p.doubler_mix * 0.72)
        else:
            dry_l = x
            dry_r = x
        self._dbl_write = (self._dbl_write + n) % self._dbl_len

        # 8. Stereo Plate Reverb (with Phrase Auto-Duck & clean tail release)
        if p.reverb_mix > 0.005:
            fb = 0.50 + 0.41 * min(max(p.reverb_size, 0.05), 0.95)
            # While singing, slightly duck reverb so words stay crisp;
            # on silence after phrase end, gently trim hanging mud if reverb_duck > 0
            duck_target = (1.0 - p.reverb_duck * 0.48) if self._phrase_active else (1.0 - p.reverb_duck * 0.72)
            self._rev_duck_env += (duck_target - self._rev_duck_env) * (0.18 if self._phrase_active else 0.08)
            rev_in = x * (0.35 * (1.0 if self._phrase_active else (1.0 - p.reverb_duck * 0.65)))
            acc_l = np.zeros(n, dtype=np.float32)
            acc_r = np.zeros(n, dtype=np.float32)
            for c in self._combs_l:
                acc_l += c.process(rev_in, fb)
            for c in self._combs_r:
                acc_r += c.process(rev_in, fb)
            for ap in self._aps_l:
                acc_l = ap.process(acc_l)
            for ap in self._aps_r:
                acc_r = ap.process(acc_r)
            wet_rev_l = acc_l * (0.25 * self._rev_duck_env)
            wet_rev_r = acc_r * (0.25 * self._rev_duck_env)
        else:
            wet_rev_l = 0.0
            wet_rev_r = 0.0

        # 9. Stereo Delay / Echo (ping-pong feel)
        dly_samples = int(max(n + 64, min(self._dly_len - 1, fs * p.delay_ms * 0.001)))
        dly_r_samples = int(max(n + 64, min(self._dly_len - 1, dly_samples * 1.25)))
        r_idx_l = (self._dly_write - dly_samples + np.arange(n, dtype=np.int32)) % self._dly_len
        r_idx_r = (self._dly_write - dly_r_samples + np.arange(n, dtype=np.int32)) % self._dly_len
        d_out_l = self._dly_buf_l[r_idx_l].copy()
        d_out_r = self._dly_buf_r[r_idx_r].copy()
        w_dly = (self._dly_write + np.arange(n, dtype=np.int32)) % self._dly_len
        fb_d = min(max(p.delay_feedback, 0.0), 0.78)
        self._dly_buf_l[w_dly] = np.clip(x * 0.8 + d_out_r * fb_d, -2.0, 2.0)
        self._dly_buf_r[w_dly] = np.clip(x * 0.8 + d_out_l * fb_d, -2.0, 2.0)
        self._dly_write = (self._dly_write + n) % self._dly_len

        # 10. Combine Dry + Reverb + Delay + Output Gain + Soft Limiter
        out_l = dry_l + wet_rev_l * p.reverb_mix + d_out_l * p.delay_mix
        out_r = dry_r + wet_rev_r * p.reverb_mix + d_out_r * p.delay_mix

        # Monitor wet/dry blend
        mm = min(max(p.monitor_mix, 0.0), 1.0)
        if mm < 0.999:
            out_l = x * (1.0 - mm) + out_l * mm
            out_r = x * (1.0 - mm) + out_r * mm

        gain_out = _db_to_lin(p.output_gain_db)
        out_l = np.tanh(out_l * gain_out) * 0.96
        out_r = np.tanh(out_r * gain_out) * 0.96

        # 11. Sample-accurate Metronome / Taal Click + Backing Band clock
        taal_beats = TAAL_PATTERNS.get(p.metronome_taal, TAAL_PATTERNS["4/4 Pop"])
        spb = max(1, int(fs * 60.0 / max(40.0, min(220.0, p.metronome_bpm))))
        prev_pos = self._metro_sample_pos
        next_pos = prev_pos + n
        if (prev_pos % spb) > (next_pos % spb) or prev_pos == 0:
            if prev_pos != 0:
                self._metro_beat_idx = (self._metro_beat_idx + 1) % len(taal_beats)
                self._total_beats += 1
            self._metro_click_env = 1.0
            self._metro_click_phase = 0.0
            # Higher bright pitch on Sam / Beat 1, warm woodblock on other beats
            self._metro_click_freq = 1480.0 if self._metro_beat_idx == 0 else 920.0
            self.backing.trigger_beat(self._metro_beat_idx, len(taal_beats))
        self._metro_sample_pos = next_pos % (spb * len(taal_beats))

        if self.backing.enabled:
            bg = self.backing.render_block(n)
            out_l = np.clip(out_l + bg, -0.98, 0.98)
            out_r = np.clip(out_r + bg, -0.98, 0.98)

        # Mix stereo Karaoke track directly inside the live audio stream
        if self.karaoke_playing and self._karaoke_buf is not None and self.karaoke_volume > 0.005:
            klen = self._karaoke_buf.shape[0]
            kpos = self._karaoke_pos
            if kpos >= klen:
                self.karaoke_playing = False
                self._karaoke_pos = 0
            else:
                end = min(kpos + n, klen)
                seg = self._karaoke_buf[kpos:end]
                m = seg.shape[0]
                kv = self.karaoke_volume
                out_l[:m] = np.clip(out_l[:m] + seg[:, 0] * kv, -0.98, 0.98)
                out_r[:m] = np.clip(out_r[:m] + seg[:, 1] * kv, -0.98, 0.98)
                self._karaoke_pos = end

        beat_phase = (self._metro_sample_pos % spb) / float(spb)
        self.telemetry.beat_index = self._metro_beat_idx
        self.telemetry.total_beat_count = self._total_beats
        self.telemetry.beat_label = taal_beats[self._metro_beat_idx]
        self.telemetry.beat_flash = max(0.0, 1.0 - beat_phase * 4.0)

        if p.metronome_enabled and p.metronome_volume > 0.01 and self._metro_click_env > 0.002:
            t_arr = np.arange(n, dtype=np.float32) / float(fs)
            decay = np.exp(-t_arr * 58.0) * self._metro_click_env
            freqs = self._metro_click_freq
            click = np.sin(2.0 * math.pi * (self._metro_click_phase + t_arr * freqs)) * decay * (p.metronome_volume * 0.45)
            self._metro_click_phase = float((self._metro_click_phase + (n / float(fs)) * freqs) % 1.0)
            self._metro_click_env *= float(math.exp(-(n / float(fs)) * 58.0))
            out_l = np.clip(out_l + click, -0.98, 0.98)
            out_r = np.clip(out_r + click, -0.98, 0.98)

        out_rms = float(np.sqrt(0.5 * (np.mean(out_l * out_l) + np.mean(out_r * out_r)) + 1e-12))
        self.telemetry.input_db = in_db
        self.telemetry.output_db = _lin_to_db(out_rms)
        return out_l.astype(np.float32), out_r.astype(np.float32)

    def _callback(self, indata, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        mono = indata[:, 0] if indata.ndim > 1 else indata
        out_l, out_r = self._process_block(mono)
        if outdata.shape[1] >= 2:
            outdata[:, 0] = out_l
            outdata[:, 1] = out_r
        else:
            outdata[:, 0] = 0.5 * (out_l + out_r)

        if self._recording:
            stereo = np.column_stack((out_l, out_r))
            pcm16 = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
            try:
                self._rec_queue.put_nowait(pcm16.tobytes())
            except queue.Full:
                pass

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        budget_ms = (frames / self.sample_rate) * 1000.0
        cpu = min(100.0, (elapsed_ms / max(budget_ms, 0.1)) * 100.0)
        self._cpu_ema = self._cpu_ema * 0.85 + cpu * 0.15
        self.telemetry.cpu_percent = self._cpu_ema

    def start(
        self,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
        block_size: int = 64,
        sample_rate: int = 48000,
    ) -> Tuple[bool, str]:
        self.stop()
        self.block_size = int(block_size)
        self.sample_rate = int(sample_rate)
        self.telemetry.block_size = self.block_size
        self.telemetry.sample_rate = self.sample_rate
        self.telemetry.algo_latency_ms = (self.block_size / self.sample_rate) * 1000.0
        self.telemetry.error_text = ""

        # Build candidate device pairs: selected first, then same device on WASAPI fallback
        candidate_pairs: List[Tuple[Optional[int], Optional[int], str]] = []
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            in_valid = input_device is not None and 0 <= input_device < len(devices)
            out_valid = output_device is not None and 0 <= output_device < len(devices)
            if in_valid and out_valid:
                candidate_pairs.append((input_device, output_device, "SELECTED"))
            in_name = devices[input_device]["name"].lower() if in_valid else "dgm20"
            out_name = devices[output_device]["name"].lower() if out_valid else "dgm20"
            in_key = in_name[:20] if in_name else "dgm20"
            out_key = out_name[:20] if out_name else "dgm20"
            for api_target in ("WASAPI", "DirectSound", "MME"):
                fb_in = None
                fb_out = None
                for idx, d in enumerate(devices):
                    aname = hostapis[d["hostapi"]]["name"] if d["hostapi"] < len(hostapis) else ""
                    if api_target not in aname:
                        continue
                    dn = d["name"].lower()
                    if fb_in is None and d["max_input_channels"] > 0 and in_key in dn:
                        fb_in = idx
                    if fb_out is None and d["max_output_channels"] > 0 and out_key in dn:
                        fb_out = idx
                if fb_in is not None and fb_out is not None and (fb_in, fb_out) != (input_device, output_device):
                    candidate_pairs.append((fb_in, fb_out, api_target))
        except Exception:
            if input_device is not None and output_device is not None:
                candidate_pairs.append((input_device, output_device, "SELECTED"))
        if not candidate_pairs:
            candidate_pairs.append((None, None, "DEFAULT"))

        last_err = None
        for dev_in, dev_out, api_lbl in candidate_pairs:
            attempts = [
                ((2, 2), 0.003),
                ((1, 2), 0.003),
                ((1, 2), "low"),
                ((1, 1), "low"),
            ]
            for ch_pair, lat_req in attempts:
                try:
                    self._stream = sd.Stream(
                        samplerate=self.sample_rate,
                        blocksize=self.block_size,
                        device=(dev_in, dev_out),
                        channels=ch_pair,
                        dtype="float32",
                        latency=lat_req,
                        callback=self._callback,
                    )
                    self._stream.start()
                    self._running = True
                    self.telemetry.running = True
                    lat = self._stream.latency
                    if isinstance(lat, (tuple, list)):
                        self.telemetry.stream_latency_ms = float(sum(lat)) * 1000.0
                    else:
                        self.telemetry.stream_latency_ms = float(lat) * 1000.0
                    tag = "WDM-KS" if api_lbl == "SELECTED" else api_lbl
                    if ch_pair[1] == 1:
                        tag += " Mono"
                    try:
                        if api_lbl == "SELECTED" and dev_in is not None:
                            an = sd.query_hostapis()[sd.query_devices()[dev_in]["hostapi"]]["name"]
                            tag = "WDM-KS" if "WDM-KS" in an else ("WASAPI" if "WASAPI" in an else ("ASIO" if "ASIO" in an else tag))
                    except Exception:
                        pass
                    self.telemetry.status_text = f"LIVE ({tag})"
                    return True, f"Live started ({tag}, {self.telemetry.stream_latency_ms:.1f} ms driver latency)"
                except Exception as exc:
                    last_err = exc
                    continue

        self._running = False
        self.telemetry.running = False
        self.telemetry.status_text = "Error"
        self.telemetry.error_text = f"{last_err}"
        return False, f"Failed to open audio stream: {last_err}"

    def stop(self) -> None:
        self.stop_recording()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._running = False
        self.telemetry.running = False
        self.telemetry.status_text = "Stopped"
        self.telemetry.cpu_percent = 0.0
        self.telemetry.input_db = -60.0
        self.telemetry.output_db = -60.0

    def load_karaoke_buffer(self, stereo_f32: np.ndarray) -> None:
        self._karaoke_buf = stereo_f32
        self._karaoke_pos = 0
        self.karaoke_playing = False

    def stop_karaoke(self) -> None:
        self.karaoke_playing = False
        self._karaoke_pos = 0

    def start_recording(self, output_dir: str) -> str:
        if self._recording:
            return self._rec_path
        os.makedirs(output_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(output_dir, f"vocalforge_{stamp}.wav")
        self._rec_path = path
        self._rec_stop_event.clear()
        while not self._rec_queue.empty():
            try:
                self._rec_queue.get_nowait()
            except queue.Empty:
                break

        def _writer():
            with wave.open(path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                while not self._rec_stop_event.is_set() or not self._rec_queue.empty():
                    try:
                        chunk = self._rec_queue.get(timeout=0.1)
                        wf.writeframes(chunk)
                    except queue.Empty:
                        continue

        self._recording = True
        self.telemetry.recording = True
        self.telemetry.recorded_path = path
        self._rec_thread = threading.Thread(target=_writer, daemon=True)
        self._rec_thread.start()
        return path

    def stop_recording(self) -> Optional[str]:
        if not self._recording:
            return None
        self._recording = False
        self.telemetry.recording = False
        self._rec_stop_event.set()
        if self._rec_thread is not None:
            self._rec_thread.join(timeout=2.0)
            self._rec_thread = None
        return self._rec_path
