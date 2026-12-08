"""Settings dialog: camera, hands, sensitivity, features, speech."""
from __future__ import annotations

import threading
import tkinter as tk
from dataclasses import replace
from tkinter import ttk

from ..capture import list_cameras
from ..config import Settings
from . import theme


class SettingsDialog:
    def __init__(self, parent: tk.Misc, settings: Settings, fonts: dict, on_save, current_camera: int = 0):
        self.s = replace(settings)
        self.on_save = on_save
        self.current_camera = current_camera
        w = self.win = tk.Toplevel(parent)
        w.title("Settings")
        w.configure(bg=theme.BG)
        w.transient(parent)
        w.resizable(False, False)
        body = theme.card(w, padding=16)
        body.pack(fill="both", expand=True, padx=12, pady=12)
        r = 0

        def section(text):
            nonlocal r
            ttk.Label(body, text=text, style="H2.TLabel").grid(row=r, column=0, columnspan=3, sticky="w", pady=(10 if r else 0, 4))
            r += 1

        def row(label, widget, note=""):
            nonlocal r
            ttk.Label(body, text=label, style="Card.TLabel").grid(row=r, column=0, sticky="w", padx=(0, 12), pady=3)
            widget.grid(row=r, column=1, sticky="ew", pady=3)
            if note:
                ttk.Label(body, text=note, style="Muted.TLabel").grid(row=r, column=2, sticky="w", padx=(8, 0))
            r += 1

        section("Camera")
        self.cam_var = tk.StringVar(value=str(self.s.camera_index))
        cam_row = ttk.Frame(body, style="Card.TFrame")
        self.cam_box = ttk.Combobox(cam_row, textvariable=self.cam_var, width=26, values=[str(self.s.camera_index)])
        self.cam_box.pack(side="left")
        self.scan_btn = ttk.Button(cam_row, text="Find cameras", command=self._scan)
        self.scan_btn.pack(side="left", padx=6)
        row("Camera", cam_row)
        self.res_var = tk.StringVar(value=f"{self.s.camera_width}x{self.s.camera_height}")
        row("Resolution", ttk.Combobox(body, textvariable=self.res_var, width=12, state="readonly",
                                       values=["640x480", "960x540", "1280x720"]), "640x480 is fastest")
        self.mirror_var = tk.BooleanVar(value=self.s.mirror)
        row("Mirror image", ttk.Checkbutton(body, variable=self.mirror_var), "keep on (selfie view)")

        section("Recognition")
        self.hand_var = tk.StringVar(value=self.s.dominant_hand)
        hand_row = ttk.Frame(body, style="Card.TFrame")
        for v in ("right", "left"):
            ttk.Radiobutton(hand_row, text=v.title(), value=v, variable=self.hand_var).pack(side="left", padx=(0, 10))
        row("Dominant hand", hand_row, "letters work with either hand")
        self.sens_var = tk.DoubleVar(value=self.s.sensitivity)
        self.sens_note = ttk.Label(body, style="Muted.TLabel")
        row("Sensitivity", ttk.Scale(body, from_=0, to=1, variable=self.sens_var, command=lambda *_: self._notes()))
        self.sens_note.grid(row=r - 1, column=2, sticky="w", padx=(8, 0))
        self.hold_var = tk.DoubleVar(value=self.s.hold_seconds)
        self.hold_note = ttk.Label(body, style="Muted.TLabel")
        row("Hold time", ttk.Scale(body, from_=0.3, to=1.5, variable=self.hold_var, command=lambda *_: self._notes()))
        self.hold_note.grid(row=r - 1, column=2, sticky="w", padx=(8, 0))
        self.motion_var = tk.BooleanVar(value=self.s.enable_motion)
        row("Motion signs", ttk.Checkbutton(body, variable=self.motion_var), "words, J, Z")
        self.pose_var = tk.BooleanVar(value=self.s.enable_pose)
        row("Body/face tracking", ttk.Checkbutton(body, variable=self.pose_var), "needed for word signs; off = faster")
        self.cx_var = tk.BooleanVar(value=self.s.model_complexity == 0)
        row("Fast hand tracking", ttk.Checkbutton(body, variable=self.cx_var), "for slow laptops (less precise, worse with two hands)")
        self.gest_var = tk.BooleanVar(value=self.s.gesture_commands)
        row("SPACE/DEL/ENTER gestures", ttk.Checkbutton(body, variable=self.gest_var), "original custom gestures")
        self.lm_var = tk.BooleanVar(value=self.s.show_landmarks)
        row("Show landmarks", ttk.Checkbutton(body, variable=self.lm_var))

        section("Output")
        self.speak_var = tk.BooleanVar(value=self.s.speak_on_enter)
        row("Speak on Enter", ttk.Checkbutton(body, variable=self.speak_var))
        self.rate_var = tk.IntVar(value=self.s.tts_rate)
        row("Speech rate", ttk.Scale(body, from_=100, to=240, variable=self.rate_var))
        self.web_var = tk.BooleanVar(value=self.s.web_shortcuts)
        row("Web shortcuts", ttk.Checkbutton(body, variable=self.web_var), "ENTER on 'youtube' etc. opens the site")

        btns = ttk.Frame(body, style="Card.TFrame")
        btns.grid(row=r, column=0, columnspan=3, sticky="e", pady=(14, 0))
        ttk.Button(btns, text="Cancel", command=w.destroy).pack(side="right")
        ttk.Button(btns, text="Save", style="Accent.TButton", command=self._save).pack(side="right", padx=6)
        body.columnconfigure(1, weight=1)
        self._notes()
        w.grab_set()

    def _notes(self):
        s = self.sens_var.get()
        self.sens_note.configure(text="strict - fewer mistakes" if s < 0.35 else "eager - may guess" if s > 0.7 else "balanced")
        self.hold_note.configure(text=f"{self.hold_var.get():.1f} s")

    def _scan(self):
        self.scan_btn.configure(state="disabled", text="Searching...")

        def work():
            cams = list_cameras(5)
            vals = [f"{c['index']}  ({c['width']}x{c['height']})" for c in cams]
            if not any(v.startswith(f"{self.current_camera} ") for v in vals):
                vals.insert(0, f"{self.current_camera}  (in use)")
            self.win.after(0, lambda: self._scan_done(vals))
        threading.Thread(target=work, daemon=True).start()

    def _scan_done(self, vals):
        if not self.win.winfo_exists():
            return
        self.cam_box.configure(values=vals)
        self.scan_btn.configure(state="normal", text="Find cameras")

    def _save(self):
        s = self.s
        try:
            s.camera_index = int(self.cam_var.get().split()[0])
        except (ValueError, IndexError):
            pass
        w, _, h = self.res_var.get().partition("x")
        s.camera_width, s.camera_height = int(w), int(h)
        s.mirror = self.mirror_var.get()
        s.dominant_hand = self.hand_var.get()
        s.sensitivity = round(float(self.sens_var.get()), 2)
        s.hold_seconds = round(float(self.hold_var.get()), 2)
        s.enable_motion = self.motion_var.get()
        s.enable_pose = self.pose_var.get()
        s.model_complexity = 0 if self.cx_var.get() else 1
        s.gesture_commands = self.gest_var.get()
        s.show_landmarks = self.lm_var.get()
        s.speak_on_enter = self.speak_var.get()
        s.tts_rate = int(self.rate_var.get())
        s.web_shortcuts = self.web_var.get()
        self.on_save(s.validate())
        self.win.destroy()
