# VocalForge Live

Real-time, low-latency singing voice studio for Windows — with Auto-Tune, Studio Vocal EQ (including De-Nasal), Artist-Style Presets, Beat-Synced Backing Chords (Guitar / Piano / Ukulele), Lyrics & Chords Prompter, Embedded Karaoke Video Player, and portable ESP32-S3 parameter export.

## Features
- **Scale-Locked Auto-Tune (`Sur`)**: Real-time FFT pitch detection + smooth dual-tap Hann granular pitch correction across Major, Minor, Harmonic Minor, Pentatonic, **Bhairav (Raga)**, **Yaman (Raga)**, and Chromatic scales with Retune Speed, Strength, and Humanize (vibrato).
- **Phrase Start/End Shaper**: Smooth fade-in attack, clean fade-out release, and gentle reverb auto-ducking so line starts and endings stay clean.
- **5-Band Studio Vocal EQ & De-Nasal**: Cuts boxy mud (`320 Hz`), adds chest warmth (`175 Hz`), removes nasal honk (`980 Hz` live **De-Nasal Cut** slider), opens singing clarity (`3.8 kHz`), and adds silky studio air (`10.2 kHz`).
- **Singer-Style Studio Presets**: One-click DSP vocal chains inspired by **Arijit Singh Style**, **Jubin Nautiyal Style**, **KK Style**, **Kishore Kumar Style**, **Bollywood / Pop Lead**, **Hard Auto-Tune**, **Warm Acoustic Ballad**, **Classical / Raga Smooth**, **Studio Radio Voice**, and **Raw Bypass**.
- **Sample-Accurate Metronome / Taal Coach**: Built-in `4/4 Pop`, `3/4 Waltz`, `Keherwa (8)`, `Dadra (6)`, and `Rupak (7)` with visual Sam beat flash, headphone click, and live **EARLY / ON BEAT / LATE** onset indicator.
- **Real-Time Backing Band (`backing_engine.py`)**: Synthesizes beat-synced **Guitar**, **Piano**, **Ukulele**, or **Full Band** directly from your song's auto-detected chords — zero external MIDI drivers needed.
- **Separate `Lyrics`, `Chords`, and `Karaoke` Tabs**:
  - **`Lyrics` tab**: Pure, clean lyrics prompter (`Space` = Next Line, or `Auto Taal` advances on Beat 1 / Sam).
  - **`Chords` tab**: Auto-detected `BPM`, `Key`, `Scale`, `Taal`, and line-by-line chords (supports both ChordPro `[G]` tags and Ultimate Guitar chord-over-lyric format).
  - **`Karaoke` tab**: Search YouTube via `yt-dlp`, pick a song to auto-download compact `.mp4` + extract **48 kHz stereo `.wav`** (via `ffmpeg`), and watch the **embedded 16:9 karaoke video player** synced directly to live audio playback.
- **USB Mic Auto-Routing & ESP32-S3 Ready**: Prioritizes lowest-latency Windows drivers (`ASIO → WDM-KS → WASAPI`) with automatic fallback, auto-selects **DGM20** / USB mics for unified input & monitoring, records processed takes to WAV, and exports `esp32_preset.h` via **`ESP32 .H`**.

## Installation Guide (Windows)
1. **Install Python 3.12** and **FFmpeg** (e.g. `winget install Gyan.FFmpeg`).
2. Clone or download this repository, then open PowerShell inside the folder:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Plug in your microphone & headphones (**use headphones** to prevent feedback; turn off hardware direct monitoring if you hear double audio).
4. Double-click **`run.bat`** (or run `.\.venv\Scripts\python.exe app.py`).

## Quick Usage
1. Select your **Mic** and **Output** (defaults to `DGM20` / USB Audio Device if connected).
2. Choose **Buffer** (`256` recommended for glitch-free audio on Python; `128` for tighter latency on fast CPUs).
3. Click **`START LIVE`**.
4. Pick a preset (e.g., **`Arijit Singh Style`**), set **Key / Scale**, and adjust **`De-Nasal Cut (980 Hz)`** to taste.
5. **Lyrics / Chords**: Drop any `.txt` or `.lrc` file into the `lyrics/` folder and click **`Reload`**. Example format:
   ```text
   BPM: 112
   Key: G
   Scale: Major
   Taal: Keherwa (8)

   [G] First lyric line [Em] here
   [C] Second lyric line [D] here
   ```
6. **Karaoke**: Open the **`Karaoke`** tab, search a song, pick a result from the dropdown to auto-load video + 48 kHz audio, and press **`Play`**.

## Project Structure
- `app.py` — Dark-mode CustomTkinter GUI, prompter, separate tabs, embedded OpenCV video player
- `audio_engine.py` — Real-time 48 kHz DSP engine, auto-fallback driver manager, WAV recorder, karaoke mixer
- `backing_engine.py` — Polyphonic Guitar / Piano / Ukulele chord backing synthesizer
- `karaoke_manager.py` — `yt-dlp` + `ffmpeg` karaoke search, video download, and 48 kHz WAV extraction
- `presets.py` — Musical scales, Taal patterns, and studio vocal presets
- `dsp_protocol.py` — Portable JSON serial schema and ESP32-S3 C header exporter
- `lyrics/` — Drop your `.txt` / `.lrc` song files here
- `run.bat` — One-click Windows launcher

## Latency Notes
True `0.0 ms` digital audio latency is physically impossible due to USB buffering and conversion. On Windows:
- **WASAPI Shared/Exclusive**: ~45 ms driver latency (works alongside voice chat/browsers).
- **WDM-KS**: ~20 ms driver latency (exclusive; close other mic apps first).
- **ASIO** (e.g., FlexASIO / ASIO4ALL): ~8–14 ms.
- **ESP32-S3 + I2S** (future hardware target): ~3–5 ms.

## Disclaimer
This project is for personal practice and educational use. Respect YouTube Terms of Service and copyright when using `yt-dlp` and lyrics files.
