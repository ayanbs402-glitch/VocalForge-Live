"""yt-dlp Karaoke search & download manager for VocalForge Live."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np


def _python_exe() -> str:
    return sys.executable


def _ffmpeg_path() -> Optional[str]:
    return shutil.which("ffmpeg")


def search_karaoke(query: str, max_results: int = 5) -> Tuple[List[Dict], str]:
    """Search YouTube via yt-dlp for karaoke tracks. Returns (results, error_msg)."""
    q = (query or "").strip()
    if not q:
        return [], "Search query empty"
    if "karaoke" not in q.lower():
        q = f"{q} karaoke"

    cmd = [
        _python_exe(), "-m", "yt_dlp",
        f"ytsearch{max_results}:{q}",
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
    except FileNotFoundError:
        return [], "yt-dlp not installed in .venv"
    except subprocess.TimeoutExpired:
        return [], "Search timed out"

    results: List[Dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except Exception:
            continue
        vid = item.get("id") or ""
        title = item.get("title") or "Untitled"
        dur = item.get("duration")
        dur_str = f"{int(dur // 60)}:{int(dur % 60):02d}" if isinstance(dur, (int, float)) else "--:--"
        url = item.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
        if url:
            if not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={url}"
            results.append({
                "title": title,
                "duration": dur_str,
                "url": url,
                "label": f"[{dur_str}] {title[:58]}",
            })
    if not results:
        err = (proc.stderr or "").strip().splitlines()
        return [], (err[-1] if err else "No karaoke results found")
    return results, ""


def _parse_vtt_lines(vtt_path: str) -> List[str]:
    """Extract clean, deduplicated lyric lines from a YouTube .vtt subtitle file."""
    import re
    try:
        with open(vtt_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    except Exception:
        return []
    lines: List[str] = []
    seen_last = ""
    for ln in raw.splitlines():
        t = ln.strip()
        if not t or t.startswith("WEBVTT") or t.startswith("NOTE") or t.startswith("Kind:") or t.startswith("Language:"):
            continue
        if "-->" in t or t.isdigit():
            continue
        # Strip inline VTT tags like <00:00:01.200><c>
        t = re.sub(r"<[^>]+>", "", t).strip()
        t = re.sub(r"\s+", " ", t)
        if t and t != seen_last and t.lower() not in ("[music]", "[applause]"):
            lines.append(t)
            seen_last = t
    return lines


def download_karaoke_media(url: str, karaoke_dir: str, target_sr: int = 48000) -> Tuple[Optional[str], Optional[str], str]:
    """Download compact 360p karaoke .mp4 and extract 48 kHz stereo .wav via ffmpeg.

    Returns (wav_path, mp4_path, error_msg).
    """
    os.makedirs(karaoke_dir, exist_ok=True)
    out_tmpl = os.path.join(karaoke_dir, "%(id)s.%(ext)s")
    ffmpeg = _ffmpeg_path()

    # Flexible format selector so modern YouTube SABR/HLS streams always resolve cleanly
    cmd = [
        _python_exe(), "-m", "yt_dlp",
        "-f", "bv*[height<=480]+ba/bv*[height<=720]+ba/b/best",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "-o", out_tmpl,
        "--print", "after_move:filepath",
        "--no-warnings",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return None, None, "Download timed out"
    except Exception as exc:
        return None, None, str(exc)

    if proc.returncode != 0:
        err_lines = (proc.stderr or "").strip().splitlines()
        return None, None, (err_lines[-1] if err_lines else "Download failed")

    printed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and os.path.isfile(ln.strip())]
    if not printed:
        return None, None, "Video file not found"
    video_path = printed[-1]

    wav_path = os.path.splitext(video_path)[0] + ".wav"
    if not os.path.isfile(wav_path):
        if not ffmpeg:
            return None, video_path, "ffmpeg not found for audio extraction"
        fcmd = [
            ffmpeg, "-y", "-i", video_path,
            "-vn", "-ar", str(target_sr), "-ac", "2", "-f", "wav", wav_path,
        ]
        fproc = subprocess.run(fcmd, capture_output=True, text=True, timeout=120)
        if fproc.returncode != 0 or not os.path.isfile(wav_path):
            return None, video_path, "Audio extraction failed"

    return wav_path, video_path, ""


def load_wav_stereo_float32(path: str, target_sr: int = 48000) -> Tuple[Optional[np.ndarray], str]:
    """Load a PCM WAV file as (N, 2) float32 array resampled to target_sr."""
    if not path.lower().endswith(".wav"):
        return None, "Only .wav files can play directly without ffmpeg installed."
    try:
        with wave.open(path, "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception as exc:
        return None, f"Failed to read WAV: {exc}"

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return None, f"Unsupported WAV bit depth ({sw * 8}-bit)"

    if nch == 1:
        stereo = np.column_stack((data, data))
    else:
        data = data.reshape(-1, nch)
        stereo = data[:, :2]

    if sr != target_sr and stereo.shape[0] > 1:
        # Fast linear resample to engine sample rate
        new_len = int(round(stereo.shape[0] * (target_sr / float(sr))))
        x_old = np.linspace(0.0, 1.0, stereo.shape[0], dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        l = np.interp(x_new, x_old, stereo[:, 0]).astype(np.float32)
        r = np.interp(x_new, x_old, stereo[:, 1]).astype(np.float32)
        stereo = np.column_stack((l, r))

    return stereo.astype(np.float32, copy=False), ""
