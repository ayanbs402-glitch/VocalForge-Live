"""VocalForge Live — Ultra-Low-Latency Real-Time Singing Voice Studio (PC + ESP32 Ready)."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Dict, List

import customtkinter as ctk
import cv2
from PIL import Image

from audio_engine import VocalAudioEngine
from backing_engine import INSTRUMENT_MODES
from dsp_protocol import export_esp32_preset_header
from karaoke_manager import download_karaoke_media, load_wav_stereo_float32, search_karaoke
from presets import NOTE_NAMES, PRESETS, SCALES, TAAL_PATTERNS, VocalParams

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

BG_DARK = "#0f1117"
CARD_BG = "#181c26"
CARD_ALT = "#1f2533"
ACCENT = "#4f8cff"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
TEXT_MUTED = "#94a3b8"


class VocalForgeApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("VocalForge Live — Real-Time Singing Voice Studio (PC + ESP32-S3 Ready)")
        self.geometry("1220x820")
        self.minsize(1060, 720)
        self.configure(fg_color=BG_DARK)

        self.engine = VocalAudioEngine(sample_rate=48000, block_size=256)
        self.params = VocalParams(**PRESETS["Bollywood / Pop Lead"].to_dict())
        self.engine.set_params(self.params)

        self._inputs: List[Dict] = []
        self._outputs: List[Dict] = []
        self._slider_refs: Dict[str, ctk.CTkSlider] = {}
        self._val_labels: Dict[str, ctk.CTkLabel] = {}

        # Lyrics prompter state
        self._lyric_lines: List[str] = [
            "Tum hi ho, ab tum hi ho...",
            "Zindagi ab tum hi ho...",
            "Chain bhi, mera dard bhi...",
            "Meri aashiqui ab tum hi ho...",
        ]
        self._lyric_chords: List[str] = ["", "", "", ""]
        self._lyric_idx = 0
        self._last_beat_idx = -1
        self._last_total_beats = -1
        self._beat_counter_for_lyrics = 0

        # Embedded Karaoke Video Player state (OpenCV synced to audio clock)
        self._video_cap = None
        self._video_fps = 25.0
        self._video_frame_img = None
        self._video_last_idx = -1
        self._karaoke_results: List[Dict] = []
        self._kar_busy = False

        self._build_ui()
        self._refresh_devices()
        self._refresh_lyrics_folder()
        self._sync_ui_from_params()
        self._update_lyrics_display()

        self.bind("<space>", lambda _e: self._next_lyric_line())
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(45, self._poll_telemetry)

    # ------------------------------------------------------------------ UI BUILD
    def _build_ui(self) -> None:
        # Top Header / Device Bar
        top = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=12)
        top.pack(fill="x", padx=14, pady=(12, 8))

        title_col = ctk.CTkFrame(top, fg_color="transparent")
        title_col.pack(side="left", padx=14, pady=10)
        ctk.CTkLabel(
            title_col, text="VOCALFORGE LIVE", font=ctk.CTkFont(size=20, weight="bold"), text_color="#f8fafc"
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="Ultra-Low-Latency Singing DSP  •  PC + ESP32-S3 Portable Core",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
        ).pack(anchor="w")

        dev_col = ctk.CTkFrame(top, fg_color="transparent")
        dev_col.pack(side="left", padx=10, pady=8, fill="x", expand=True)

        row1 = ctk.CTkFrame(dev_col, fg_color="transparent")
        row1.pack(fill="x", pady=2)
        ctk.CTkLabel(row1, text="Mic:", width=52, anchor="w", font=ctk.CTkFont(size=12)).pack(side="left")
        self.in_menu = ctk.CTkOptionMenu(row1, values=["Loading..."], width=300, dynamic_resizing=False)
        self.in_menu.pack(side="left", padx=(0, 10))
        ctk.CTkLabel(row1, text="Buffer:", width=46, anchor="w", font=ctk.CTkFont(size=12)).pack(side="left")
        self.buf_menu = ctk.CTkOptionMenu(row1, values=["128", "256", "512"], width=86)
        self.buf_menu.set("256")
        self.buf_menu.pack(side="left")

        row2 = ctk.CTkFrame(dev_col, fg_color="transparent")
        row2.pack(fill="x", pady=2)
        ctk.CTkLabel(row2, text="Out:", width=52, anchor="w", font=ctk.CTkFont(size=12)).pack(side="left")
        self.out_menu = ctk.CTkOptionMenu(row2, values=["Loading..."], width=300, dynamic_resizing=False)
        self.out_menu.pack(side="left", padx=(0, 10))
        ctk.CTkButton(row2, text="Refresh", width=86, fg_color=CARD_ALT, command=self._refresh_devices).pack(side="left")

        btn_col = ctk.CTkFrame(top, fg_color="transparent")
        btn_col.pack(side="right", padx=12, pady=8)
        self.start_btn = ctk.CTkButton(
            btn_col,
            text="START LIVE",
            width=124,
            height=38,
            fg_color=ACCENT_GREEN,
            hover_color="#16a34a",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._toggle_live,
        )
        self.start_btn.pack(side="left", padx=4)

        self.rec_btn = ctk.CTkButton(
            btn_col,
            text="REC WAV",
            width=96,
            height=38,
            fg_color=CARD_ALT,
            hover_color="#b91c1c",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._toggle_record,
        )
        self.rec_btn.pack(side="left", padx=4)

        self.bypass_btn = ctk.CTkButton(
            btn_col,
            text="BYPASS",
            width=82,
            height=38,
            fg_color=CARD_ALT,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._toggle_bypass,
        )
        self.bypass_btn.pack(side="left", padx=4)

        ctk.CTkButton(
            btn_col,
            text="ESP32 .H",
            width=86,
            height=38,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._export_esp32,
        ).pack(side="left", padx=4)

        # Telemetry & Live Coach Bar
        meter = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=12)
        meter.pack(fill="x", padx=14, pady=(0, 8))

        # Pitch box
        pbox = ctk.CTkFrame(meter, fg_color=CARD_ALT, corner_radius=10)
        pbox.pack(side="left", padx=10, pady=8)
        self.note_lbl = ctk.CTkLabel(
            pbox, text="-- → --", width=130, font=ctk.CTkFont(size=20, weight="bold"), text_color="#38bdf8"
        )
        self.note_lbl.pack(padx=12, pady=(6, 0))
        self.cents_lbl = ctk.CTkLabel(pbox, text="0 cents  •  0 Hz", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED)
        self.cents_lbl.pack(padx=12, pady=(0, 6))

        # Beat / Taal Coach box
        bbox = ctk.CTkFrame(meter, fg_color=CARD_ALT, corner_radius=10)
        bbox.pack(side="left", padx=6, pady=8)
        self.beat_dot = ctk.CTkLabel(
            bbox, text="1", width=56, height=40, corner_radius=8, fg_color="#334155",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.beat_dot.pack(side="left", padx=(10, 8), pady=8)
        btext = ctk.CTkFrame(bbox, fg_color="transparent")
        btext.pack(side="left", padx=(0, 12), pady=6)
        self.timing_lbl = ctk.CTkLabel(
            btext, text="TIMING: --", width=128, anchor="w", font=ctk.CTkFont(size=13, weight="bold"), text_color="#e2e8f0"
        )
        self.timing_lbl.pack(anchor="w")
        self.taal_lbl = ctk.CTkLabel(
            btext, text="92 BPM • 4/4 Pop", anchor="w", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED
        )
        self.taal_lbl.pack(anchor="w")

        # Level Meters & Stats
        lbox = ctk.CTkFrame(meter, fg_color="transparent")
        lbox.pack(side="left", fill="x", expand=True, padx=12, pady=8)
        r_in = ctk.CTkFrame(lbox, fg_color="transparent")
        r_in.pack(fill="x", pady=2)
        ctk.CTkLabel(r_in, text="IN", width=34, anchor="w", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self.in_bar = ctk.CTkProgressBar(r_in, height=11, progress_color=ACCENT_GREEN)
        self.in_bar.pack(side="left", fill="x", expand=True, padx=6)
        self.in_db_lbl = ctk.CTkLabel(r_in, text="-60 dB", width=54, anchor="e", font=ctk.CTkFont(size=11))
        self.in_db_lbl.pack(side="left")

        r_out = ctk.CTkFrame(lbox, fg_color="transparent")
        r_out.pack(fill="x", pady=2)
        ctk.CTkLabel(r_out, text="OUT", width=34, anchor="w", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self.out_bar = ctk.CTkProgressBar(r_out, height=11, progress_color=ACCENT)
        self.out_bar.pack(side="left", fill="x", expand=True, padx=6)
        self.out_db_lbl = ctk.CTkLabel(r_out, text="-60 dB", width=54, anchor="e", font=ctk.CTkFont(size=11))
        self.out_db_lbl.pack(side="left")

        stat_box = ctk.CTkFrame(meter, fg_color=CARD_ALT, corner_radius=10)
        stat_box.pack(side="right", padx=10, pady=8)
        self.status_lbl = ctk.CTkLabel(
            stat_box, text="STOPPED", width=116, font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_MUTED
        )
        self.status_lbl.pack(padx=10, pady=(6, 0))
        self.lat_lbl = ctk.CTkLabel(
            stat_box, text="DSP 2.7ms  •  CPU 0%", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED
        )
        self.lat_lbl.pack(padx=10, pady=(0, 6))

        # Preset Bar (2 clean rows so all singer presets fit without clipping)
        pbar = ctk.CTkFrame(self, fg_color="transparent")
        pbar.pack(fill="x", padx=14, pady=(0, 6))
        p_names = list(PRESETS.keys())
        r1 = ctk.CTkFrame(pbar, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 3))
        ctk.CTkLabel(r1, text="Singers:", width=62, anchor="w", font=ctk.CTkFont(size=11, weight="bold"), text_color="#93c5fd").pack(
            side="left"
        )
        for name in p_names[:5]:
            ctk.CTkButton(
                r1,
                text=name,
                height=26,
                fg_color=CARD_BG,
                hover_color=ACCENT,
                font=ctk.CTkFont(size=11),
                command=lambda n=name: self._apply_preset(n),
            ).pack(side="left", padx=3)

        r2 = ctk.CTkFrame(pbar, fg_color="transparent")
        r2.pack(fill="x")
        ctk.CTkLabel(r2, text="Studio:", width=62, anchor="w", font=ctk.CTkFont(size=11, weight="bold"), text_color=TEXT_MUTED).pack(
            side="left"
        )
        for name in p_names[5:]:
            ctk.CTkButton(
                r2,
                text=name,
                height=26,
                fg_color=CARD_BG,
                hover_color=ACCENT,
                font=ctk.CTkFont(size=11),
                command=lambda n=name: self._apply_preset(n),
            ).pack(side="left", padx=3)

        # Main 4-Column Area (3 DSP Columns + 1 Lyrics Prompter)
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        main.grid_columnconfigure((0, 1, 2), weight=1)
        main.grid_columnconfigure(3, weight=1)
        main.grid_rowconfigure(0, weight=1)

        # Column 1: Auto-Tune / Sur
        c1 = self._card(main, 0, "1. AUTO-TUNE / SUR")
        self.tune_sw = ctk.CTkSwitch(
            c1, text="Enable Scale Lock", command=lambda: self._set_param("tune_enabled", bool(self.tune_sw.get()))
        )
        self.tune_sw.pack(anchor="w", padx=12, pady=(4, 8))

        ks_row = ctk.CTkFrame(c1, fg_color="transparent")
        ks_row.pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(ks_row, text="Key:", width=34, anchor="w", font=ctk.CTkFont(size=12)).pack(side="left")
        self.key_menu = ctk.CTkOptionMenu(
            ks_row, values=NOTE_NAMES, width=74, command=lambda v: self._set_param("key_index", NOTE_NAMES.index(v))
        )
        self.key_menu.pack(side="left", padx=(0, 8))
        self.scale_menu = ctk.CTkOptionMenu(
            ks_row, values=list(SCALES.keys()), width=148, command=lambda v: self._set_param("scale_name", v)
        )
        self.scale_menu.pack(side="left", fill="x", expand=True)

        self._add_slider(c1, "retune_speed_ms", "Retune Speed", 0, 120, "{:.0f} ms")
        self._add_slider(c1, "tune_strength", "Correction Strength", 0.0, 1.0, "{:.0%}")
        self._add_slider(c1, "humanize", "Humanize (Vibrato)", 0.0, 1.0, "{:.0%}")
        self._add_slider(c1, "pitch_shift_semitones", "Pitch Shift", -12, 12, "{:+.0f} st")
        self._add_slider(c1, "monitor_mix", "Wet / Dry Mix", 0.0, 1.0, "{:.0%}")

        # Column 2: Phrase Start/End Shaper + Vocal Tone
        c2 = self._card(main, 1, "2. LINE START / END & TONE")
        self._add_slider(c2, "phrase_attack_ms", "Start Smooth (Attack)", 5, 160, "{:.0f} ms")
        self._add_slider(c2, "phrase_release_ms", "End Clean (Release)", 20, 320, "{:.0f} ms")
        self._add_slider(c2, "reverb_duck", "End Tail Duck", 0.0, 1.0, "{:.0%}")
        self._add_slider(c2, "gate_threshold_db", "Noise Gate", -65, -24, "{:.0f} dB")
        self._add_slider(c2, "compression", "Compressor", 0.0, 1.0, "{:.0%}")
        self._add_slider(c2, "deesser", "De-Esser", 0.0, 1.0, "{:.0%}")
        self._add_slider(c2, "warmth_db", "Warmth (175 Hz)", -6, 8, "{:+.1f} dB")
        self._add_slider(c2, "denasal_db", "De-Nasal Cut (980 Hz)", 0, 8, "-{:.1f} dB")
        self._add_slider(c2, "presence_db", "Presence (3.8 kHz)", -6, 8, "{:+.1f} dB")
        self._add_slider(c2, "air_db", "Air / Silk (10.2 kHz)", -6, 8, "{:+.1f} dB")

        # Column 3: Space FX & Metronome / Taal
        c3 = self._card(main, 2, "3. SPACE FX & TAAL METRONOME")
        self._add_slider(c3, "doubler_mix", "Stereo Doubler", 0.0, 0.85, "{:.0%}")
        self._add_slider(c3, "reverb_mix", "Reverb Mix", 0.0, 0.85, "{:.0%}")
        self._add_slider(c3, "reverb_size", "Reverb Size", 0.1, 0.95, "{:.0%}")
        self._add_slider(c3, "delay_mix", "Echo / Delay Mix", 0.0, 0.65, "{:.0%}")
        self._add_slider(c3, "delay_ms", "Delay Time", 100, 600, "{:.0f} ms")
        self._add_slider(c3, "output_gain_db", "Output Volume", -12, 12, "{:+.1f} dB")

        sep = ctk.CTkFrame(c3, height=2, fg_color="#2a3142")
        sep.pack(fill="x", padx=12, pady=8)

        m_row = ctk.CTkFrame(c3, fg_color="transparent")
        m_row.pack(fill="x", padx=12, pady=(0, 6))
        self.metro_sw = ctk.CTkSwitch(
            m_row, text="Metronome Click", command=lambda: self._set_param("metronome_enabled", bool(self.metro_sw.get()))
        )
        self.metro_sw.pack(side="left")
        self.taal_menu = ctk.CTkOptionMenu(
            m_row,
            values=list(TAAL_PATTERNS.keys()),
            width=126,
            command=lambda v: self._set_param("metronome_taal", v),
        )
        self.taal_menu.pack(side="right")

        self._add_slider(c3, "metronome_bpm", "Tempo (BPM)", 50, 180, "{:.0f}")
        self._add_slider(c3, "metronome_volume", "Click Volume", 0.0, 1.0, "{:.0%}")

        # Real-time Chord Backing Band (Guitar / Piano / Ukulele)
        b_row = ctk.CTkFrame(c3, fg_color="transparent")
        b_row.pack(fill="x", padx=12, pady=(8, 4))
        self.backing_sw = ctk.CTkSwitch(
            b_row, text="Backing Chords", command=self._toggle_backing
        )
        self.backing_sw.pack(side="left")
        self.inst_menu = ctk.CTkOptionMenu(
            b_row,
            values=INSTRUMENT_MODES,
            width=112,
            command=self._set_backing_instrument,
        )
        self.inst_menu.set("Full Band")
        self.inst_menu.pack(side="right")

        bw = ctk.CTkFrame(c3, fg_color="transparent")
        bw.pack(fill="x", padx=12, pady=(2, 4))
        bh = ctk.CTkFrame(bw, fg_color="transparent")
        bh.pack(fill="x")
        ctk.CTkLabel(bh, text="Band Volume", font=ctk.CTkFont(size=11), text_color="#e2e8f0").pack(side="left")
        self.band_vol_lbl = ctk.CTkLabel(bh, text="28%", font=ctk.CTkFont(size=11), text_color="#93c5fd")
        self.band_vol_lbl.pack(side="right")
        self.band_vol_sl = ctk.CTkSlider(bw, from_=0.0, to=0.8, height=14, command=self._set_backing_volume)
        self.band_vol_sl.set(0.28)
        self.band_vol_sl.pack(fill="x", pady=(1, 2))

        # Column 4: Synced Lyrics Prompter
        c4 = self._card(main, 3, "4. LYRICS PROMPTER (SPACE = NEXT)")
        # Dedicated lyrics/ folder selector + Reload button
        folder_row = ctk.CTkFrame(c4, fg_color="transparent")
        folder_row.pack(fill="x", padx=12, pady=(0, 6))
        self.lyrics_menu = ctk.CTkOptionMenu(
            folder_row, values=["(lyrics folder empty)"], width=160, dynamic_resizing=False,
            command=self._load_lyric_from_dropdown,
        )
        self.lyrics_menu.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(
            folder_row, text="Reload", width=62, fg_color=CARD_ALT, command=self._refresh_lyrics_folder
        ).pack(side="right")

        # Top Display Slot: switches between Big Lyrics Prompter <-> Embedded Video Player
        self.top_slot = ctk.CTkFrame(c4, fg_color="transparent")
        self.top_slot.pack(fill="x", padx=12, pady=(2, 6))

        self.lyrics_view = ctk.CTkFrame(self.top_slot, fg_color="transparent")
        self.lyrics_view.pack(fill="x")

        self.cur_lyric_lbl = ctk.CTkLabel(
            self.lyrics_view,
            text="",
            wraplength=245,
            justify="center",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#f8fafc",
            fg_color=CARD_ALT,
            corner_radius=10,
            height=96,
        )
        self.cur_lyric_lbl.pack(fill="x", pady=(0, 6))

        self.next_lyric_lbl = ctk.CTkLabel(
            self.lyrics_view,
            text="",
            wraplength=245,
            justify="center",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_MUTED,
            height=42,
        )
        self.next_lyric_lbl.pack(fill="x", pady=(0, 6))

        l_nav = ctk.CTkFrame(self.lyrics_view, fg_color="transparent")
        l_nav.pack(fill="x", pady=(0, 2))
        ctk.CTkButton(l_nav, text="◀ Prev", width=70, fg_color=CARD_ALT, command=self._prev_lyric_line).pack(side="left")
        self.auto_lyric_sw = ctk.CTkSwitch(l_nav, text="Auto Taal", width=84)
        self.auto_lyric_sw.pack(side="left", padx=8)
        ctk.CTkButton(l_nav, text="Next ▶", width=70, fg_color=ACCENT, command=self._next_lyric_line).pack(side="right")

        # Embedded 16:9 Karaoke Video Player (shown automatically when Karaoke tab is active!)
        self.video_view = ctk.CTkFrame(self.top_slot, fg_color="#05070b", corner_radius=10, height=168)
        self.video_view.pack_propagate(False)
        self.video_lbl = ctk.CTkLabel(
            self.video_view,
            text="Select a karaoke song below\nto play video here",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED,
        )
        self.video_lbl.pack(fill="both", expand=True)

        # Separate Lyrics, Chords, and Karaoke tabs
        self.song_tabs = ctk.CTkTabview(
            c4, fg_color="#11151f", segmented_button_selected_color=ACCENT, command=self._on_song_tab_changed
        )
        self.song_tabs.pack(fill="both", expand=True, padx=10, pady=(2, 6))
        tab_lyr = self.song_tabs.add("Lyrics")
        tab_chd = self.song_tabs.add("Chords")
        tab_kar = self.song_tabs.add("Karaoke")

        ctk.CTkLabel(
            tab_lyr, text="Pure lyrics only (paste or edit):", anchor="w", font=ctk.CTkFont(size=10), text_color=TEXT_MUTED
        ).pack(anchor="w", padx=4, pady=(0, 2))
        self.lyrics_box = ctk.CTkTextbox(tab_lyr, height=160, fg_color="#0b0e14", font=ctk.CTkFont(size=12))
        self.lyrics_box.pack(fill="both", expand=True, padx=2, pady=(0, 2))
        self.lyrics_box.insert("1.0", "\n".join(self._lyric_lines))

        self.song_meta_lbl = ctk.CTkLabel(
            tab_chd, text="BPM: --  •  Key: --  •  Taal: --", anchor="w",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#fbbf24"
        )
        self.song_meta_lbl.pack(anchor="w", padx=6, pady=(2, 4))
        self.chords_box = ctk.CTkTextbox(tab_chd, height=160, fg_color="#0b0e14", font=ctk.CTkFont(size=12), text_color="#fcd34d")
        self.chords_box.pack(fill="both", expand=True, padx=2, pady=(0, 2))
        self.chords_box.insert("1.0", "Chords auto-detected from song file will appear here.")

        # Minimal Karaoke Search: Search -> Select from list -> Auto-load -> Play / Stop
        ks_row = ctk.CTkFrame(tab_kar, fg_color="transparent")
        ks_row.pack(fill="x", padx=2, pady=(4, 6))
        self.kar_query = ctk.CTkEntry(ks_row, placeholder_text="Search karaoke song...", height=30)
        self.kar_query.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.kar_query.bind("<Return>", lambda _e: self._kar_search())
        ctk.CTkButton(ks_row, text="Search", width=66, height=30, fg_color=ACCENT, command=self._kar_search).pack(side="right")

        self.kar_menu = ctk.CTkOptionMenu(
            tab_kar,
            values=["Search a song first..."],
            dynamic_resizing=False,
            command=self._kar_select_and_load,
        )
        self.kar_menu.pack(fill="x", padx=2, pady=(0, 8))

        kp_row = ctk.CTkFrame(tab_kar, fg_color="transparent")
        kp_row.pack(fill="x", padx=2, pady=(2, 6))
        self.kar_play_btn = ctk.CTkButton(
            kp_row, text="Play", width=76, height=32, fg_color=ACCENT_GREEN, command=self._kar_toggle_play
        )
        self.kar_play_btn.pack(side="left", padx=(0, 6))
        ctk.CTkButton(kp_row, text="Stop", width=68, height=32, fg_color=CARD_ALT, command=self._kar_stop).pack(side="left")
        self.kar_vol_sl = ctk.CTkSlider(
            kp_row, from_=0.0, to=1.5, height=14, command=lambda v: setattr(self.engine, "karaoke_volume", float(v))
        )
        self.kar_vol_sl.set(0.90)
        self.kar_vol_sl.pack(side="right", fill="x", expand=True, padx=(8, 0))

        self.kar_status_lbl = ctk.CTkLabel(
            tab_kar, text="Search a song & select to auto-load", anchor="w", font=ctk.CTkFont(size=10), text_color=TEXT_MUTED
        )
        self.kar_status_lbl.pack(anchor="w", padx=4, pady=(2, 0))

        l_btns = ctk.CTkFrame(c4, fg_color="transparent")
        l_btns.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkButton(l_btns, text="Load Lyrics", height=30, fg_color=CARD_ALT, command=self._load_lyrics_from_box).pack(
            side="left", fill="x", expand=True, padx=(0, 4)
        )
        ctk.CTkButton(l_btns, text="Open .TXT/.LRC", height=30, fg_color="#334155", command=self._open_lyrics_file).pack(
            side="right", fill="x", expand=True, padx=(4, 0)
        )

    def _card(self, parent, col: int, title: str) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(parent, fg_color=CARD_BG, corner_radius=12)
        frame.grid(row=0, column=col, sticky="nsew", padx=5, pady=2)
        ctk.CTkLabel(
            frame, text=title, font=ctk.CTkFont(size=12, weight="bold"), text_color="#93c5fd"
        ).pack(anchor="w", padx=12, pady=(10, 6))
        return frame

    def _add_slider(self, parent, key: str, label: str, vmin: float, vmax: float, fmt: str) -> None:
        wrap = ctk.CTkFrame(parent, fg_color="transparent")
        wrap.pack(fill="x", padx=12, pady=3)
        head = ctk.CTkFrame(wrap, fg_color="transparent")
        head.pack(fill="x")
        ctk.CTkLabel(head, text=label, font=ctk.CTkFont(size=11), text_color="#e2e8f0").pack(side="left")
        vlbl = ctk.CTkLabel(head, text="--", font=ctk.CTkFont(size=11), text_color="#93c5fd")
        vlbl.pack(side="right")

        def _on_change(val: float, k=key, f=fmt, lbl=vlbl):
            v = float(val)
            self._set_param(k, v)
            lbl.configure(text=f.format(v))

        sl = ctk.CTkSlider(wrap, from_=vmin, to=vmax, height=14, command=_on_change)
        sl.pack(fill="x", pady=(1, 2))
        self._slider_refs[key] = sl
        self._val_labels[key] = vlbl
        sl.set(getattr(self.params, key))
        vlbl.configure(text=fmt.format(getattr(self.params, key)))
        sl._fmt = fmt  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ ACTIONS
    def _refresh_devices(self) -> None:
        self._inputs, self._outputs = VocalAudioEngine.list_audio_devices()
        in_labels = [d["label"] for d in self._inputs] or ["No input device"]
        out_labels = [d["label"] for d in self._outputs] or ["No output device"]
        self.in_menu.configure(values=in_labels)
        self.out_menu.configure(values=out_labels)

        # Auto-select DGM20 (or USB Audio Device) for unified input & monitoring
        def _pick_preferred(labels: List[str]) -> str:
            for key in ("dgm20", "usb audio"):
                for lbl in labels:
                    if key in lbl.lower():
                        return lbl
            return labels[0]

        self.in_menu.set(_pick_preferred(in_labels))
        self.out_menu.set(_pick_preferred(out_labels))

    def _selected_device_index(self, menu: ctk.CTkOptionMenu, items: List[Dict]):
        val = menu.get()
        for d in items:
            if d["label"] == val:
                return d["index"]
        return None

    def _set_param(self, key: str, value) -> None:
        setattr(self.params, key, value)
        self.engine.update_params(**{key: value})

    def _sync_ui_from_params(self) -> None:
        if self.params.tune_enabled:
            self.tune_sw.select()
        else:
            self.tune_sw.deselect()
        if self.params.metronome_enabled:
            self.metro_sw.select()
        else:
            self.metro_sw.deselect()
        self.key_menu.set(NOTE_NAMES[int(self.params.key_index) % 12])
        self.scale_menu.set(self.params.scale_name)
        self.taal_menu.set(self.params.metronome_taal)
        for k, sl in self._slider_refs.items():
            v = getattr(self.params, k)
            sl.set(v)
            fmt = getattr(sl, "_fmt", "{:.2f}")
            self._val_labels[k].configure(text=fmt.format(v))
        self.bypass_btn.configure(fg_color=ACCENT_AMBER if self.params.bypass else CARD_ALT)

    def _apply_preset(self, name: str) -> None:
        preset = PRESETS[name]
        # Preserve user's metronome toggle & BPM while switching vocal chain
        keep_metro = self.params.metronome_enabled
        keep_bpm = self.params.metronome_bpm
        self.params = VocalParams(**preset.to_dict())
        self.params.metronome_enabled = keep_metro
        if name != "Classical / Raga Smooth":
            self.params.metronome_bpm = keep_bpm
        self.engine.set_params(self.params)
        self._sync_ui_from_params()

    def _toggle_live(self) -> None:
        if self.engine.telemetry.running:
            self.engine.stop()
            self.start_btn.configure(text="START LIVE", fg_color=ACCENT_GREEN, hover_color="#16a34a")
            self.rec_btn.configure(text="REC WAV", fg_color=CARD_ALT)
        else:
            in_idx = self._selected_device_index(self.in_menu, self._inputs)
            out_idx = self._selected_device_index(self.out_menu, self._outputs)
            buf = int(self.buf_menu.get())
            ok, msg = self.engine.start(input_device=in_idx, output_device=out_idx, block_size=buf, sample_rate=48000)
            if ok:
                self.start_btn.configure(text="STOP LIVE", fg_color=ACCENT_RED, hover_color="#dc2626")
            else:
                messagebox.showerror("Audio Device Error", msg)

    def _toggle_bypass(self) -> None:
        self._set_param("bypass", not self.params.bypass)
        self.bypass_btn.configure(fg_color=ACCENT_AMBER if self.params.bypass else CARD_ALT)

    def _toggle_record(self) -> None:
        if not self.engine.telemetry.running:
            messagebox.showinfo("Start Live First", "Click START LIVE before recording.")
            return
        if self.engine.telemetry.recording:
            path = self.engine.stop_recording()
            self.rec_btn.configure(text="REC WAV", fg_color=CARD_ALT)
            if path:
                messagebox.showinfo("Saved Recording", f"Saved processed vocal take to:\n{path}")
        else:
            rec_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
            self.engine.start_recording(rec_dir)
            self.rec_btn.configure(text="STOP REC", fg_color=ACCENT_RED)

    def _export_esp32(self) -> None:
        default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esp32_preset.h")
        path = filedialog.asksaveasfilename(
            title="Export Preset Header for ESP32-S3 Firmware",
            initialfile=os.path.basename(default_path),
            defaultextension=".h",
            filetypes=[("C Header", "*.h")],
        )
        if not path:
            return
        export_esp32_preset_header(self.params, path)
        messagebox.showinfo("ESP32 Header Exported", f"Preset header saved to:\n{path}")

    # ------------------------------------------------------------------ LYRICS
    def _lyrics_dir(self) -> str:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lyrics")
        os.makedirs(path, exist_ok=True)
        return path

    def _refresh_lyrics_folder(self) -> None:
        ldir = self._lyrics_dir()
        files = sorted(
            f for f in os.listdir(ldir)
            if f.lower().endswith((".txt", ".lrc")) and os.path.isfile(os.path.join(ldir, f))
        )
        if not files:
            self.lyrics_menu.configure(values=["(lyrics folder empty)"])
            self.lyrics_menu.set("(lyrics folder empty)")
            return
        self.lyrics_menu.configure(values=files)
        selected = self.lyrics_menu.get()
        if selected not in files:
            selected = files[0]
            self.lyrics_menu.set(selected)
        self._load_lyric_from_dropdown(selected)

    def _load_lyric_from_dropdown(self, filename: str) -> None:
        if not filename or filename.startswith("("):
            return
        full_path = os.path.join(self._lyrics_dir(), filename)
        if os.path.isfile(full_path):
            self._load_lyrics_path(full_path)

    def _parse_and_apply_song_text(self, raw: str) -> None:
        """Parse BPM, Key/Scale, Taal headers and inline [Chord] tags from song text."""
        import re

        found_bpm = None
        found_key = None
        found_scale = None
        found_taal = None
        lines: List[str] = []
        chords_per_line: List[str] = []

        # Map flat notes to sharp equivalents used in NOTE_NAMES
        flat_map = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
        pending_chords: List[str] = []
        chord_token_re = re.compile(r"^[A-G][#b]?(?:m|maj|min|sus|dim|aug|add)?\d*(?:/[A-G][#b]?)?$")

        for raw_ln in raw.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue

            # Strip LRC timestamps like [00:12.34]
            ln = re.sub(r"\[\d+:\d+(?:\.\d+)?\]", "", ln).strip()
            if not ln:
                continue

            # Check metadata headers: BPM: 112 / {tempo: 112} / Key: Dm / Scale: Minor / Taal: Keherwa (8)
            meta_clean = ln.strip("{} ")
            m_bpm = re.match(r"^(?:bpm|tempo)\s*[:=]\s*(\d+(?:\.\d+)?)$", meta_clean, re.I)
            if m_bpm:
                found_bpm = max(50.0, min(180.0, float(m_bpm.group(1))))
                continue

            m_key = re.match(r"^key\s*[:=]\s*([A-Ga-g][#b]?)(?:\s*(m|min|minor|maj|major))?$", meta_clean, re.I)
            if m_key:
                note = m_key.group(1).upper()
                note = flat_map.get(note, note)
                if note in NOTE_NAMES:
                    found_key = NOTE_NAMES.index(note)
                qual = (m_key.group(2) or "").lower()
                if qual in ("m", "min", "minor"):
                    found_scale = "Minor"
                elif qual in ("maj", "major"):
                    found_scale = "Major"
                continue

            m_scl = re.match(r"^scale\s*[:=]\s*(.+)$", meta_clean, re.I)
            if m_scl:
                s_val = m_scl.group(1).strip().lower()
                for s_name in SCALES:
                    if s_name.lower() == s_val or s_val in s_name.lower():
                        found_scale = s_name
                        break
                continue

            m_taal = re.match(r"^taal\s*[:=]\s*(.+)$", meta_clean, re.I)
            if m_taal:
                t_val = m_taal.group(1).strip().lower()
                for t_name in TAAL_PATTERNS:
                    if t_name.lower() == t_val or t_val in t_name.lower():
                        found_taal = t_name
                        break
                continue

            # Extract inline ChordPro chords like [G], [Em], [C#m7], [D/F#]
            chord_tags = re.findall(r"\[([A-G][#b]?(?:m|maj|min|sus|dim|aug|add)?\d*(?:/[A-G][#b]?)?)\]", ln)
            clean_text = re.sub(r"\[([A-G][#b]?(?:m|maj|min|sus|dim|aug|add)?\d*(?:/[A-G][#b]?)?)\]", "", ln)
            clean_text = re.sub(r"\s+", " ", clean_text).strip()

            # Also detect Ultimate Guitar chord-only lines like: "G   Em   C   D"
            tokens = [tok.strip("(),|") for tok in clean_text.split() if tok.strip("(),|")]
            is_chord_only_line = bool(tokens) and all(chord_token_re.match(tok) for tok in tokens)

            if is_chord_only_line:
                pending_chords = tokens
                continue

            if clean_text and not (clean_text.startswith("[") and clean_text.endswith("]")):
                lines.append(clean_text)
                line_chords = chord_tags if chord_tags else pending_chords
                chords_per_line.append("  •  ".join(line_chords) if line_chords else "")
                pending_chords = []
            elif chord_tags:
                pending_chords = chord_tags

        # Apply detected metadata automatically to Auto-Tune & Metronome!
        changed = False
        if found_bpm is not None:
            self._set_param("metronome_bpm", found_bpm)
            changed = True
        if found_key is not None:
            self._set_param("key_index", found_key)
            changed = True
        if found_scale is not None:
            self._set_param("scale_name", found_scale)
            changed = True
        if found_taal is not None:
            self._set_param("metronome_taal", found_taal)
            changed = True
        if changed:
            self._sync_ui_from_params()

        if lines:
            self._lyric_lines = lines
            self._lyric_chords = chords_per_line
            self._lyric_idx = 0
            # Show ONLY clean lyrics in the Lyrics tab
            self.lyrics_box.delete("1.0", "end")
            self.lyrics_box.insert("1.0", "\n".join(lines))
            # Show detected BPM/Key/Scale/Taal and chords ONLY in the Chords tab
            meta_parts = [
                f"BPM: {found_bpm:.0f}" if found_bpm is not None else f"BPM: {self.params.metronome_bpm:.0f}",
                f"Key: {NOTE_NAMES[found_key]}" if found_key is not None else f"Key: {NOTE_NAMES[int(self.params.key_index) % 12]}",
                f"Scale: {found_scale}" if found_scale is not None else f"Scale: {self.params.scale_name}",
                f"Taal: {found_taal}" if found_taal is not None else f"Taal: {self.params.metronome_taal}",
            ]
            self.song_meta_lbl.configure(text="  •  ".join(meta_parts))
            chord_rows = []
            for idx_ln, ch_str in enumerate(chords_per_line, start=1):
                if ch_str:
                    chord_rows.append(f"Line {idx_ln}:  {ch_str}")
            self.chords_box.delete("1.0", "end")
            self.chords_box.insert(
                "1.0",
                "\n".join(chord_rows) if chord_rows else "No chords detected in this file yet.",
            )
            self._update_lyrics_display()

    def _load_lyrics_path(self, path: str) -> None:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        self._parse_and_apply_song_text(raw)

    def _load_lyrics_from_box(self) -> None:
        raw = self.lyrics_box.get("1.0", "end").strip()
        if raw:
            self._parse_and_apply_song_text(raw)

    def _open_lyrics_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Lyrics File (.txt or .lrc)",
            initialdir=self._lyrics_dir(),
            filetypes=[("Lyrics Files", "*.txt *.lrc"), ("All Files", "*.*")],
        )
        if path:
            self._load_lyrics_path(path)

    def _next_lyric_line(self) -> None:
        if not self._lyric_lines:
            return
        self._lyric_idx = (self._lyric_idx + 1) % len(self._lyric_lines)
        self._update_lyrics_display()

    def _prev_lyric_line(self) -> None:
        if not self._lyric_lines:
            return
        self._lyric_idx = (self._lyric_idx - 1) % len(self._lyric_lines)
        self._update_lyrics_display()

    def _kar_dir(self) -> str:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "karaoke")
        os.makedirs(path, exist_ok=True)
        return path

    def _on_song_tab_changed(self) -> None:
        tab = self.song_tabs.get()
        if tab == "Karaoke":
            self.lyrics_view.pack_forget()
            self.video_view.pack(fill="x")
        else:
            self.video_view.pack_forget()
            self.lyrics_view.pack(fill="x")

    def _open_video_file(self, video_path: str) -> None:
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
            self._video_cap = None
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        self._video_cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._video_fps = float(fps) if fps and fps > 1.0 else 25.0
        self._video_last_idx = -1
        # Show first frame immediately
        self._render_video_frame(0)

    def _render_video_frame(self, frame_idx: int) -> None:
        if self._video_cap is None:
            return
        if frame_idx == self._video_last_idx:
            return
        self._video_last_idx = frame_idx
        self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self._video_cap.read()
        if not ok or frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(296, 166))
        # Swap image BEFORE dropping reference to previous CTkImage so Tk never frees an active pyimage
        prev_img = self._video_frame_img
        self._video_frame_img = ctk_img
        try:
            self.video_lbl.configure(image=ctk_img, text="")
        except Exception:
            self._video_lbl_reset_image()
            self.video_lbl.configure(image=ctk_img, text="")
        del prev_img

    def _video_lbl_reset_image(self) -> None:
        try:
            self.video_lbl._label.configure(image="")
        except Exception:
            pass
        self._video_frame_img = None

    def _kar_select_and_load(self, sel: str) -> None:
        if self._kar_busy:
            return
        match = next((r for r in self._karaoke_results if r["label"] == sel), None)
        if not match:
            return
        self._kar_busy = True
        self.kar_status_lbl.configure(text="Loading video & audio...", text_color="#fbbf24")
        self._video_lbl_reset_image()
        self.video_lbl.configure(text="Loading karaoke video...")

        def _worker():
            wav_path, vid_path, err = download_karaoke_media(match["url"], self._kar_dir(), target_sr=self.engine.sample_rate)
            def _done():
                self._kar_busy = False
                if err or not wav_path:
                    self.kar_status_lbl.configure(text=f"Error: {str(err)[:46]}", text_color=ACCENT_RED)
                    return
                buf, lerr = load_wav_stereo_float32(wav_path, target_sr=self.engine.sample_rate)
                if lerr or buf is None:
                    self.kar_status_lbl.configure(text=f"Error: {str(lerr)[:46]}", text_color=ACCENT_RED)
                    return
                self.engine.load_karaoke_buffer(buf)
                if vid_path and os.path.isfile(vid_path):
                    self._open_video_file(vid_path)
                if self.engine.telemetry.running:
                    self.engine.karaoke_playing = True
                    self.kar_play_btn.configure(text="Pause")
                    self.kar_status_lbl.configure(text=f"Playing: {match['title'][:32]}", text_color=ACCENT_GREEN)
                else:
                    self._kar_play_btn_reset()
                    self.kar_status_lbl.configure(text=f"Ready: {match['title'][:26]} (Click START LIVE)", text_color=ACCENT_GREEN)
            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _kar_play_btn_reset(self) -> None:
        self.kar_play_btn.configure(text="Play")

    def _kar_search(self) -> None:
        q = self.kar_query.get().strip()
        if not q:
            return
        self.kar_status_lbl.configure(text="Searching...", text_color="#fbbf24")

        def _worker():
            res, err = search_karaoke(q, max_results=6)
            def _done():
                if err:
                    self.kar_status_lbl.configure(text=f"Error: {err[:52]}", text_color=ACCENT_RED)
                    return
                self._karaoke_results = res
                labels = [r["label"] for r in res]
                self.kar_menu.configure(values=labels)
                self.kar_menu.set(labels[0])
                self.kar_status_lbl.configure(text=f"Found {len(res)} — pick one to load!", text_color=ACCENT_GREEN)
            self.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _kar_toggle_play(self) -> None:
        if self.engine._karaoke_buf is None:
            self.kar_status_lbl.configure(text="Select a karaoke song first.", text_color=ACCENT_AMBER)
            return
        if not self.engine.telemetry.running:
            self.kar_status_lbl.configure(text="Click START LIVE first!", text_color=ACCENT_AMBER)
            return
        self.engine.karaoke_playing = not self.engine.karaoke_playing
        self.kar_play_btn.configure(text="Pause" if self.engine.karaoke_playing else "Play")

    def _kar_stop(self) -> None:
        self.engine.stop_karaoke()
        self.kar_play_btn.configure(text="Play")
        self._render_video_frame(0)

    def _toggle_backing(self) -> None:
        self.engine.backing.enabled = bool(self.backing_sw.get())
        self.engine.backing.instrument = self.inst_menu.get()

    def _set_backing_instrument(self, mode: str) -> None:
        self.engine.backing.instrument = mode

    def _set_backing_volume(self, val: float) -> None:
        v = float(val)
        self.engine.backing.volume = v
        self.band_vol_lbl.configure(text=f"{v:.0%}")

    def _update_lyrics_display(self) -> None:
        if not self._lyric_lines:
            self.cur_lyric_lbl.configure(text="Paste lyrics below")
            self.next_lyric_lbl.configure(text="")
            return
        cur = self._lyric_lines[self._lyric_idx]
        nxt = self._lyric_lines[(self._lyric_idx + 1) % len(self._lyric_lines)]
        ch = self._lyric_chords[self._lyric_idx] if self._lyric_idx < len(self._lyric_chords) else ""
        if ch:
            chord_list = [c.strip() for c in ch.split("•") if c.strip()]
            self.engine.backing.set_chords(chord_list)
        self.cur_lyric_lbl.configure(text=cur)
        self.next_lyric_lbl.configure(text=f"Next: {nxt}")

    # ------------------------------------------------------------------ POLL
    def _poll_telemetry(self) -> None:
        t = self.engine.telemetry
        self.note_lbl.configure(text=f"{t.detected_note} → {t.target_note}")
        self.cents_lbl.configure(text=f"{t.cents_off:+.0f} cents  •  {t.detected_hz:.0f} Hz")

        # Input/output meters (-60..0 dB mapped to 0..1)
        self.in_bar.set(max(0.0, min(1.0, (t.input_db + 60.0) / 60.0)))
        self.out_bar.set(max(0.0, min(1.0, (t.output_db + 60.0) / 60.0)))
        self.in_db_lbl.configure(text=f"{t.input_db:.0f} dB")
        self.out_db_lbl.configure(text=f"{t.output_db:.0f} dB")

        # Beat pulse & Taal Coach
        if t.running:
            flash = t.beat_flash
            dot_color = (
                ACCENT_AMBER if (t.beat_index == 0 and flash > 0.25)
                else (ACCENT if flash > 0.25 else "#334155")
            )
            self.beat_dot.configure(text=t.beat_label, fg_color=dot_color)
            if t.total_beat_count != self._last_total_beats:
                prev_b = self._last_beat_idx
                self._last_total_beats = t.total_beat_count
                self._last_beat_idx = t.beat_index
                # Advance strictly on Beat 1 (Sam) of the active Metronome / Taal cycle
                if self.auto_lyric_sw.get() and prev_b >= 0 and t.beat_index == 0:
                    self._next_lyric_line()
        else:
            self.beat_dot.configure(text="1", fg_color="#334155")

        tcol = (
            ACCENT_GREEN if t.timing_status == "ON BEAT"
            else (ACCENT_AMBER if t.timing_status != "--" else "#e2e8f0")
        )
        self.timing_lbl.configure(text=f"TIMING: {t.timing_status}", text_color=tcol)
        self.taal_lbl.configure(text=f"{self.params.metronome_bpm:.0f} BPM • {self.params.metronome_taal}")

        scol = ACCENT_GREEN if t.running else (ACCENT_RED if t.error_text else TEXT_MUTED)
        self.status_lbl.configure(text=t.status_text.upper(), text_color=scol)
        if t.running:
            self.lat_lbl.configure(text=f"DSP {t.algo_latency_ms:.1f}ms • Drv {t.stream_latency_ms:.0f}ms • CPU {t.cpu_percent:.0f}%")
        else:
            self.lat_lbl.configure(text="Ready • 48 kHz")

        # Keep embedded Karaoke video strictly synced to audio clock while playing
        if self.song_tabs.get() == "Karaoke" and self._video_cap is not None and self.engine.karaoke_playing:
            sec = self.engine._karaoke_pos / float(self.engine.sample_rate)
            f_idx = int(sec * self._video_fps)
            self._render_video_frame(f_idx)

        self.after(45, self._poll_telemetry)

    def _on_close(self) -> None:
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
        self.engine.stop()
        self.destroy()


if __name__ == "__main__":
    app = VocalForgeApp()
    app.mainloop()
