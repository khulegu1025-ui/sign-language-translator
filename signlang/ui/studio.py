"""Data Studio: record, review (replay) and delete training samples, and retrain models.

Recording uses the same camera/MediaPipe pipeline as the translator. Motion clips are cut by the
same MotionSegmenter the live recogniser uses, so training clips start and end exactly like live
ones. Every recording stores raw landmarks + session id, so evaluation can be split by session.
"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from .. import config
from .. import data_store as ds
from ..config import Settings
from ..detection import draw_hand, draw_pose
from ..pipeline import Pipeline
from ..recognition.segmenter import MotionSegmenter, frame_from_observation
from . import theme

log = logging.getLogger(__name__)
PREVIEW = (560, 420)
STATIC_LABELS = config.LETTERS + config.COMMAND_GESTURES
STATIC_TIP = ("Hold the letter, and while recording slowly vary it a little: tilt left/right, turn, move "
              "closer and further. Record 2-3 takes per letter, ideally on different days, lighting and "
              "with your other hand too. Different people = much better accuracy.")
MOTION_TIP = ("Start with your hand still, sign ONCE at a natural speed, then hold still. The clip is cut "
              "automatically when you stop moving. Aim for 15+ clips per sign over several sessions, and "
              "30+ '_none_' clips (ordinary movements that are not signs).")


class DataStudio:
    def __init__(self, parent: tk.Misc, pipeline: Pipeline, settings: Settings, fonts: dict):
        self.pipeline, self.settings, self.fonts = pipeline, settings, fonts
        self.session = ds.new_session_id()
        self.alive = True
        self._lock = threading.Lock()
        self._rec: dict | None = None            # active recording state (shared with worker thread)
        self._saved: queue.Queue = queue.Queue()  # finished recordings -> UI thread
        self._replay: list | None = None
        self._photo = None
        self._train_log: queue.Queue[str] = queue.Queue()
        self._training = False

        w = self.win = tk.Toplevel(parent)
        w.title("Data Studio - record, review, train")
        w.configure(bg=theme.BG)
        w.geometry("1180x720")
        w.protocol("WM_DELETE_WINDOW", self.close)
        ds.ensure_legacy_imported()
        self._build()
        pipeline.add_observer(self._on_observation)
        self.refresh_samples()
        w.after(40, self._tick)

    # ---- layout --------------------------------------------------------------------------------
    def _build(self) -> None:
        f = self.fonts
        left = ttk.Frame(self.win, padding=12)
        left.pack(side="left", fill="y")
        self.preview = tk.Label(left, bg="#0d0f12", width=PREVIEW[0], height=PREVIEW[1])
        self.preview.pack()
        self.rec_status = tk.Label(left, text="Ready", font=f["h2"], bg=theme.BG, fg=theme.TEXT, anchor="w")
        self.rec_status.pack(fill="x", pady=(8, 0))
        self.rec_bar = ttk.Progressbar(left, style="Info.Horizontal.TProgressbar", maximum=100)
        self.rec_bar.pack(fill="x", pady=(4, 0))
        meta = theme.card(left, padding=10)
        meta.pack(fill="x", pady=(10, 0))
        ttk.Label(meta, text="Signer name", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.signer = tk.StringVar(value=os.environ.get("USERNAME", "signer"))
        ttk.Entry(meta, textvariable=self.signer, width=18).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(meta, text="Session", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Label(meta, text=self.session, style="Muted.TLabel").grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0))
        ttk.Label(meta, text="Use a new session (reopen Data Studio) for each day / place / person.",
                  style="Muted.TLabel", wraplength=520).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        nb = ttk.Notebook(self.win)
        nb.pack(side="left", fill="both", expand=True, padx=(0, 12), pady=12)
        nb.add(self._static_tab(nb), text="Letters (static)")
        nb.add(self._motion_tab(nb), text="Motion signs")
        nb.add(self._samples_tab(nb), text="Review / delete")
        nb.add(self._train_tab(nb), text="Train")

    def _static_tab(self, nb) -> ttk.Frame:
        t = theme.card(nb, padding=14)
        ttk.Label(t, text="Record a letter", style="H2.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(t, text="Label", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=6)
        self.s_label = tk.StringVar(value="A")
        cb = ttk.Combobox(t, textvariable=self.s_label, values=STATIC_LABELS, width=12)
        cb.grid(row=1, column=1, sticky="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self._update_counts())
        ttk.Label(t, text="Frames per take", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=6)
        self.s_frames = tk.IntVar(value=60)
        ttk.Spinbox(t, from_=20, to=300, increment=10, textvariable=self.s_frames, width=8).grid(row=2, column=1, sticky="w")
        ttk.Label(t, text="Capture rate (frames/s)", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=6)
        self.s_rate = tk.IntVar(value=10)
        ttk.Spinbox(t, from_=2, to=30, textvariable=self.s_rate, width=8).grid(row=3, column=1, sticky="w")
        ttk.Label(t, text="(lower = more varied frames, less near-duplicates)", style="Muted.TLabel").grid(row=3, column=2, sticky="w")
        ttk.Button(t, text="Record take  (3 s countdown)", style="Accent.TButton",
                   command=self.start_static).grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 4))
        ttk.Button(t, text="Stop", command=self.stop_recording).grid(row=4, column=2, sticky="w", pady=(10, 4))
        self.s_counts = ttk.Label(t, text="", style="Muted.TLabel")
        self.s_counts.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(t, text=STATIC_TIP, style="Muted.TLabel", wraplength=480).grid(row=6, column=0, columnspan=3, sticky="w", pady=(14, 0))
        return t

    def _motion_tab(self, nb) -> ttk.Frame:
        t = theme.card(nb, padding=14)
        ttk.Label(t, text="Record a motion sign", style="H2.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(t, text="Sign", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=6)
        self.m_label = tk.StringVar(value="HELLO")
        cb = ttk.Combobox(t, textvariable=self.m_label, values=list(config.DEFAULT_MOTION_SIGNS), width=14)
        cb.grid(row=1, column=1, sticky="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self._update_counts())
        ttk.Label(t, text="Clips in a row", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=6)
        self.m_repeat = tk.IntVar(value=5)
        ttk.Spinbox(t, from_=1, to=30, textvariable=self.m_repeat, width=8).grid(row=2, column=1, sticky="w")
        ttk.Button(t, text="Record  (2 s countdown)", style="Accent.TButton",
                   command=self.start_motion).grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 4))
        ttk.Button(t, text="Stop", command=self.stop_recording).grid(row=3, column=2, sticky="w", pady=(10, 4))
        self.m_desc = ttk.Label(t, text="", style="Card.TLabel", wraplength=480)
        self.m_desc.grid(row=4, column=0, columnspan=3, sticky="w", pady=(10, 0))
        self.m_counts = ttk.Label(t, text="", style="Muted.TLabel")
        self.m_counts.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(t, text=MOTION_TIP, style="Muted.TLabel", wraplength=480).grid(row=6, column=0, columnspan=3, sticky="w", pady=(14, 0))
        ttk.Label(t, text="Descriptions are short reminders of the standard ASL forms; check them against a "
                          "trusted ASL dictionary or a fluent signer.", style="Muted.TLabel",
                  wraplength=480).grid(row=7, column=0, columnspan=3, sticky="w", pady=(8, 0))
        return t

    def _samples_tab(self, nb) -> ttk.Frame:
        t = theme.card(nb, padding=10)
        top = ttk.Frame(t, style="Card.TFrame")
        top.pack(fill="x")
        self.kind = tk.StringVar(value="static")
        for v, txt in (("static", "Letters"), ("motion", "Motion signs")):
            ttk.Radiobutton(top, text=txt, value=v, variable=self.kind, command=self.refresh_samples).pack(side="left", padx=(0, 10))
        ttk.Button(top, text="Refresh", command=self.refresh_samples).pack(side="right")
        ttk.Button(top, text="Open folder", command=self.open_folder).pack(side="right", padx=4)
        cols = ("label", "frames", "session", "signer", "created")
        self.tree = ttk.Treeview(t, columns=cols, show="headings", selectmode="extended", height=16)
        for c, wdt in zip(cols, (80, 60, 130, 90, 140)):
            self.tree.heading(c, text=c.title())
            self.tree.column(c, width=wdt, anchor="w")
        self.tree.pack(fill="both", expand=True, pady=8)
        self.tree.bind("<Double-1>", lambda e: self.play_selected())
        bot = ttk.Frame(t, style="Card.TFrame")
        bot.pack(fill="x")
        ttk.Button(bot, text="Play", command=self.play_selected).pack(side="left")
        ttk.Button(bot, text="Delete selected", style="Danger.TButton", command=self.delete_selected).pack(side="left", padx=6)
        self.summary = ttk.Label(t, text="", style="Muted.TLabel", wraplength=560)
        self.summary.pack(fill="x", pady=(8, 0))
        self._paths: dict[str, str] = {}
        return t

    def _train_tab(self, nb) -> ttk.Frame:
        t = theme.card(nb, padding=10)
        row = ttk.Frame(t, style="Card.TFrame")
        row.pack(fill="x")
        self.btn_static = ttk.Button(row, text="Train letters", style="Accent.TButton", command=lambda: self.train("static"))
        self.btn_static.pack(side="left")
        self.btn_motion = ttk.Button(row, text="Train motion signs", style="Accent.TButton", command=lambda: self.train("motion"))
        self.btn_motion.pack(side="left", padx=6)
        self.quick = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Quick (skip evaluation)", variable=self.quick).pack(side="left", padx=10)
        self.log_txt = tk.Text(t, bg=theme.PANEL_2, fg=theme.TEXT, font=self.fonts["mono"], bd=0, height=24,
                               insertbackground=theme.TEXT)
        self.log_txt.pack(fill="both", expand=True, pady=(8, 0))
        self.log_txt.insert("end", "Training runs in the background; the translator keeps working and loads the new "
                                   "model automatically when training finishes.\nReports (per-sign precision/recall, "
                                   f"confusion matrix) are saved in {config.REPORTS_DIR}\n\n")
        return t

    # ---- recording (observer runs in the pipeline worker thread) -----------------------------
    def _on_observation(self, obs, frame) -> None:
        with self._lock:
            rec = self._rec
            if rec is None:
                return
            now = obs.timestamp
            if rec["state"] == "countdown":
                if now >= rec["start"]:
                    rec["state"] = "recording" if rec["kind"] == "static" else "armed"
                    rec["armed_at"] = now
                return
            if rec["kind"] == "static":
                self._static_frame(rec, obs, now)
            else:
                self._motion_frame(rec, obs, now)

    def _static_frame(self, rec, obs, now) -> None:
        if not obs.hands or now - rec["last"] < 1.0 / rec["rate"]:
            if now - rec["armed_at"] > 30:
                rec["state"], rec["msg"] = "done", "Stopped: no hand seen for a long time"
            return
        want_left = self.settings.dominant_hand == "left"
        hand = obs.hand(want_left) or obs.hands[0]
        rec["frames"].append(hand.landmarks.copy())
        rec["left"].append(hand.is_left)
        rec["last"] = now
        rec["size"] = (obs.width, obs.height)
        if len(rec["frames"]) >= rec["n"]:
            self._saved.put(("static", dict(rec)))
            rec["state"] = "done"

    def _motion_frame(self, rec, obs, now) -> None:
        if rec["state"] == "pause":
            if now >= rec["resume"]:
                rec["state"], rec["armed_at"] = "armed", now
                rec["seg"].reset()
            return
        seg = rec["seg"].update(frame_from_observation(obs), obs.width, obs.height)
        if seg is not None:
            self._saved.put(("motion", {"label": rec["label"], "seg": seg}))
            rec["done"] += 1
            if rec["done"] >= rec["n"]:
                rec["state"] = "done"
            else:
                rec["state"], rec["resume"] = "pause", now + 1.0
        elif not rec["seg"].active and now - rec["armed_at"] > 8.0:
            rec["state"], rec["msg"] = "done", "Stopped: no movement detected for 8 s"

    def start_static(self) -> None:
        label = self.s_label.get().strip().upper()
        if not ds.valid_label(label):
            messagebox.showerror("Label", "Use letters, digits, '-' or '_' (max 32 characters).", parent=self.win)
            return
        self._replay = None
        with self._lock:
            self._rec = {"kind": "static", "label": label, "state": "countdown", "start": time.perf_counter() + 3.0,
                         "n": int(self.s_frames.get()), "rate": max(1, int(self.s_rate.get())), "frames": [],
                         "left": [], "last": 0.0, "armed_at": 0.0, "size": (640, 480), "msg": ""}

    def start_motion(self) -> None:
        label = self.m_label.get().strip().upper() if self.m_label.get() != config.NONE_LABEL else config.NONE_LABEL
        if not ds.valid_label(label):
            messagebox.showerror("Label", "Use letters, digits, '-' or '_' (max 32 characters).", parent=self.win)
            return
        self._replay = None
        with self._lock:
            self._rec = {"kind": "motion", "label": label, "state": "countdown", "start": time.perf_counter() + 2.0,
                         "n": int(self.m_repeat.get()), "done": 0, "armed_at": 0.0, "msg": "",
                         "seg": MotionSegmenter(start_thr=self.settings.motion_start_threshold)}

    def stop_recording(self) -> None:
        with self._lock:
            rec = self._rec
            if rec and rec["kind"] == "static" and rec["state"] == "recording" and len(rec["frames"]) >= 10:
                self._saved.put(("static", dict(rec)))
            self._rec = None
        self.rec_status.configure(text="Stopped", fg=theme.MUTED)

    def _store_finished(self) -> None:
        while not self._saved.empty():
            kind, rec = self._saved.get_nowait()
            meta = {"session": self.session, "signer": self.signer.get().strip() or "signer",
                    "dominant_hand": self.settings.dominant_hand, "source": "data-studio"}
            try:
                if kind == "static":
                    w, h = rec["size"]
                    take = ds.StaticTake(rec["label"], np.stack(rec["frames"]), np.array(rec["left"]),
                                         {**meta, "width": w, "height": h, "rate": rec["rate"]})
                    ds.save_static_take(take)
                    self.rec_status.configure(text=f"Saved {rec['label']}: {len(rec['frames'])} frames", fg=theme.ACCENT)
                else:
                    seg = rec["seg"]
                    s = ds.MotionSample(rec["label"], seg.hands, seg.pose, seg.t - seg.t[0],
                                        {**meta, "width": seg.width, "height": seg.height,
                                         "duration": round(seg.duration, 3)})
                    ds.save_motion_sample(s)
                    self.rec_status.configure(text=f"Saved {rec['label']} clip ({seg.duration:.1f} s)", fg=theme.ACCENT)
            except Exception as exc:
                messagebox.showerror("Could not save", str(exc), parent=self.win)
            self.refresh_samples()

    # ---- periodic update -------------------------------------------------------------------------
    def _tick(self) -> None:
        if not self.alive:
            return
        try:
            self._store_finished()
            self._update_status()
            self._update_preview()
            self._drain_train_log()
        except Exception:
            log.exception("studio update failed")
        self.win.after(40, self._tick)

    def _update_status(self) -> None:
        with self._lock:
            rec = self._rec
            if rec is None:
                return
            state, now = rec["state"], time.perf_counter()
            if state == "countdown":
                self.rec_status.configure(text=f"Get ready: {rec['label']}  in {max(0.0, rec['start'] - now):.1f} s", fg=theme.HOLD)
                self.rec_bar["value"] = 0
            elif state == "recording":
                n = len(rec["frames"])
                self.rec_status.configure(text=f"Recording {rec['label']}  {n}/{rec['n']} - vary angle & distance",
                                          fg=theme.DANGER)
                self.rec_bar["value"] = 100 * n / rec["n"]
            elif state in ("armed", "pause"):
                active = rec["seg"].active
                txt = (f"{rec['label']}: signing... " if active else
                       f"{rec['label']}: sign now ({rec['done'] + 1}/{rec['n']})" if state == "armed" else "Saved - rest...")
                self.rec_status.configure(text=txt, fg=theme.DANGER if active else theme.HOLD)
                self.rec_bar["value"] = 100 * rec["done"] / rec["n"]
            elif state == "done":
                if rec.get("msg"):
                    self.rec_status.configure(text=rec["msg"], fg=theme.HOLD)
                self.rec_bar["value"] = 100
                self._rec = None

    def _update_preview(self) -> None:
        if self._replay:
            img = self._replay_frame()
        else:
            snap = self.pipeline.latest()
            if snap is None:
                return
            img = Image.fromarray(snap.image_rgb)
        img = img.copy()
        img.thumbnail(PREVIEW)
        self._photo = ImageTk.PhotoImage(img)
        self.preview.configure(image=self._photo, width=PREVIEW[0], height=PREVIEW[1])

    # ---- review -----------------------------------------------------------------------------------
    def refresh_samples(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._paths.clear()
        static_items, static_problems = ds.load_static_dataset()
        motion_items, motion_problems = ds.load_motion_dataset()
        self._counts = {"static": ds.summarize(static_items), "motion": ds.summarize(motion_items)}
        is_static = self.kind.get() == "static"
        items = static_items if is_static else motion_items
        problems = static_problems if is_static else motion_problems
        for it in sorted(items, key=lambda x: (x.label, x.meta.get("created", ""))):
            iid = self.tree.insert("", "end", values=(it.label, len(it), it.session, it.meta.get("signer", ""),
                                                      it.meta.get("created", "")))
            self._paths[iid] = str(it.path)
        summ = self._counts["static" if is_static else "motion"]
        txt = "  ".join(f"{k}:{v['takes']}" for k, v in sorted(summ.items()))
        if problems:
            txt += f"\n{len(problems)} unreadable file(s) skipped: " + "; ".join(problems[:3])
        self.summary.configure(text=(f"Recordings per label - {txt}" if txt else "No recordings yet."))
        self._update_counts()

    def _update_counts(self) -> None:
        c = getattr(self, "_counts", {"static": {}, "motion": {}})
        s = c["static"].get(self.s_label.get().strip().upper())
        self.s_counts.configure(text=f"{self.s_label.get()}: {s['takes']} takes, {s['frames']} frames, "
                                     f"{len(s['sessions'])} session(s)" if s else "No recordings for this label yet.")
        lab = self.m_label.get()
        m = c["motion"].get(lab if lab == config.NONE_LABEL else lab.upper())
        self.m_counts.configure(text=f"{lab}: {m['takes']} clips, {len(m['sessions'])} session(s)" if m else "No clips yet.")
        self.m_desc.configure(text=config.DEFAULT_MOTION_SIGNS.get(lab, "Custom sign: describe it to yourself and sign it consistently."))

    def play_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        path = self._paths[sel[0]]
        try:
            if self.kind.get() == "static":
                t = ds.load_static_take(Path(path))
                lms = _fit_for_display(t.landmarks)
                empty = np.full((21, 3), np.nan)
                frames = [(np.stack([empty, lm]) if left else np.stack([lm, empty]), None)
                          for lm, left in zip(lms, t.is_left)]
                times = np.arange(len(frames)) / 10.0
            else:
                s = ds.load_motion_sample(Path(path))
                frames = [(s.hands[i], s.pose[i]) for i in range(len(s))]
                times = s.t - s.t[0]
        except Exception as exc:
            messagebox.showerror("Cannot play", str(exc), parent=self.win)
            return
        self._replay = [frames, times, time.perf_counter()]

    def _replay_frame(self) -> Image.Image:
        frames, times, start = self._replay
        el = time.perf_counter() - start
        i = int(np.searchsorted(times, el, side="right")) - 1
        if i >= len(frames) - 1 and el > times[-1] + 0.8:
            self._replay = None
            i = len(frames) - 1
        hands, pose = frames[max(0, i)]
        img = np.full((PREVIEW[1], PREVIEW[0], 3), 18, np.uint8)
        if pose is not None and np.isfinite(pose).any():
            draw_pose(img, np.nan_to_num(pose, nan=0.0))
        for k in range(2):
            if np.all(np.isfinite(hands[k])):
                draw_hand(img, hands[k], color=(240, 170, 60) if k == 1 else (80, 220, 120))
        return Image.fromarray(img)

    def delete_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        if not messagebox.askyesno("Delete recordings",
                                   f"Permanently delete {len(sel)} recording(s)? This cannot be undone.\n"
                                   "(The original dataset.pkl is never modified.)", parent=self.win):
            return
        for iid in sel:
            try:
                ds.delete_sample(self._paths[iid])
            except Exception as exc:
                messagebox.showerror("Delete failed", str(exc), parent=self.win)
        self.refresh_samples()

    def open_folder(self) -> None:
        folder = config.STATIC_SAMPLES_DIR if self.kind.get() == "static" else config.MOTION_SAMPLES_DIR
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(folder)  # noqa: S606 - opens Explorer on our own data folder
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])

    # ---- training -----------------------------------------------------------------------------------
    def train(self, what: str) -> None:
        if self._training:
            return
        self._training = True
        for b in (self.btn_static, self.btn_motion):
            b.configure(state="disabled")
        self.log_txt.insert("end", f"\n=== Training {what} ({time.strftime('%H:%M:%S')}) ===\n")
        quick = self.quick.get()

        def work():
            logf = self._train_log.put
            try:
                if what == "static":
                    from ..training.train_static import auto_exclude, train_static
                    r = train_static(exclude=auto_exclude(), evaluate=not quick, log=logf)
                    acc = r.get("stress", {}).get("realistic mix", {}).get("accuracy")
                else:
                    from ..training.train_motion import train_motion
                    r = train_motion(evaluate=not quick, log=logf)
                    acc = r.get("metrics", {}).get("accuracy")
                logf(f"\nDone. Held-out accuracy: {acc * 100:.1f}% ({r.get('protocol', 'not evaluated')})"
                     if acc is not None else "\nDone (evaluation skipped).")
                self.pipeline.request_model_reload()
                logf("The translator is now using the new model.")
            except Exception as exc:
                logf(f"\n[ERROR] {exc}")
            finally:
                logf("__DONE__")
        threading.Thread(target=work, daemon=True).start()

    def _drain_train_log(self) -> None:
        while not self._train_log.empty():
            line = self._train_log.get_nowait()
            if line == "__DONE__":
                self._training = False
                for b in (self.btn_static, self.btn_motion):
                    b.configure(state="normal")
                continue
            self.log_txt.insert("end", line + "\n")
            self.log_txt.see("end")

    def close(self) -> None:
        self.alive = False
        with self._lock:
            self._rec = None
        self.pipeline.remove_observer(self._on_observation)
        self.win.destroy()


def _fit_for_display(landmarks: np.ndarray) -> np.ndarray:
    """Scale/centre a take into the preview (legacy takes are wrist-relative, not image coordinates)."""
    xy = landmarks[..., :2]
    lo, hi = np.nanmin(xy, axis=(0, 1)), np.nanmax(xy, axis=(0, 1))
    if np.all(lo >= 0) and np.all(hi <= 1):
        return landmarks
    scale = 0.8 / max(float(np.max(hi - lo)), 1e-6)
    out = landmarks.copy()
    out[..., :2] = (xy - lo) * scale + (1 - (hi - lo) * scale) / 2
    return out
