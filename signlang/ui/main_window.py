"""Main translator window: live camera, current sign + confidence, sentence builder, history."""
from __future__ import annotations

import logging
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from .. import config
from ..config import Settings
from ..pipeline import Pipeline
from ..recognition.engine import Event
from ..sentence import SentenceBuilder
from ..tts import Speaker
from . import theme
from .settings_dialog import SettingsDialog

log = logging.getLogger(__name__)

STATE_TEXT = {
    "no_hand": "No hand detected",
    "unknown": "Not a known sign - no guess",
    "moving": "Moving...",
    "holding": "Hold steady...",
    "wait_release": "Typed - change sign or lower hand to repeat",
}
HELP_TEXT = """How to sign
- Letters: show one hand, palm toward the camera, and hold the letter still until the ring
  fills (about {hold:.1f} s). Either hand works.
- Double letters (e.g. the LL in HELLO): bounce your hand slightly, or lower it briefly,
  between the two letters.
- Words / J / Z: just sign them. Movement is detected automatically, no mode switch.
  Word signs need a trained motion model (Data Studio > Motion signs).
- Original gestures: SPACE, DEL and ENTER hand signs still work (can be turned off).

Keyboard
  Space = space   Backspace = delete letter   Ctrl+Backspace = delete word
  Enter = speak sentence and save to history   Esc = clear   Ctrl+C = copy

Tips: even light on your face and hands, plain background, hand 40-80 cm from the camera.
"""


class MainWindow:
    def __init__(self, root: tk.Tk, settings: Settings, source=None, open_studio: bool = False):
        self.root, self.settings = root, settings
        self.fonts = theme.apply(root)
        root.title("Sign Language Translator - ASL")
        root.geometry("1280x780")
        root.minsize(980, 640)
        self.sentence = SentenceBuilder()
        self._load_history()
        self.speaker = Speaker(settings.tts_rate)
        self.pipeline = Pipeline(settings, source)
        self._photo = None
        self._last_snap = None
        self._last_word = ("", 0.0)
        self._flash_until = 0.0
        self._studio = None
        self._build()
        self._bind_keys()
        self.pipeline.start()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(30, self._tick)
        if open_studio:
            root.after(300, self.open_studio)

    # ---- layout --------------------------------------------------------------------------------
    def _build(self) -> None:
        f = self.fonts
        top = ttk.Frame(self.root, padding=(14, 10, 14, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Sign Language Translator", font=f["h2"]).pack(side="left")
        ttk.Label(top, text="  American Sign Language", style="MutedBg.TLabel").pack(side="left")
        ttk.Button(top, text="Help", command=self.show_help).pack(side="right", padx=(6, 0))
        ttk.Button(top, text="Settings", command=self.open_settings).pack(side="right", padx=(6, 0))
        ttk.Button(top, text="Data Studio", command=self.open_studio).pack(side="right", padx=(6, 0))

        body = ttk.Frame(self.root, padding=(14, 6, 14, 6))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        # video
        vid = theme.card(body, padding=0)
        vid.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.video = tk.Label(vid, bg="#0d0f12", bd=0)
        self.video.pack(fill="both", expand=True)
        self.video.bind("<Configure>", self._on_video_resize)
        self.hint = tk.Label(vid, text="", bg=theme.PANEL, fg=theme.HOLD, font=f["bold"], anchor="w", padx=12, pady=6)
        self.hint.pack(fill="x")

        # side panel
        side = ttk.Frame(body, width=400)
        side.grid(row=0, column=1, sticky="ns")
        side.grid_propagate(False)

        sign = theme.card(side)
        sign.pack(fill="x")
        head = ttk.Frame(sign, style="Card.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="CURRENT SIGN", style="Muted.TLabel").pack(side="left")
        self.conf_pct = ttk.Label(head, text="", style="Muted.TLabel")
        self.conf_pct.pack(side="right")
        self.sign_lbl = tk.Label(sign, text="-", font=f["sign"], bg=theme.PANEL, fg=theme.TEXT, anchor="w", height=1)
        self.sign_lbl.pack(fill="x")
        self.state_lbl = ttk.Label(sign, text="Starting...", style="Card.TLabel", wraplength=360)
        self.state_lbl.pack(anchor="w", pady=(0, 6))
        bars = ttk.Frame(sign, style="Card.TFrame")
        bars.pack(fill="x")
        ttk.Label(bars, text="Confidence", style="Muted.TLabel", width=11).grid(row=0, column=0, sticky="w")
        self.conf_bar = ttk.Progressbar(bars, style="Conf.Horizontal.TProgressbar", maximum=100)
        self.conf_bar.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(bars, text="Hold", style="Muted.TLabel", width=11).grid(row=1, column=0, sticky="w")
        self.hold_bar = ttk.Progressbar(bars, style="Hold.Horizontal.TProgressbar", maximum=100)
        self.hold_bar.grid(row=1, column=1, sticky="ew", pady=2)
        bars.columnconfigure(1, weight=1)
        self.top3_lbl = ttk.Label(sign, text="", style="Muted.TLabel")
        self.top3_lbl.pack(anchor="w", pady=(6, 0))
        self.motion_lbl = ttk.Label(sign, text="", style="Muted.TLabel")
        self.motion_lbl.pack(anchor="w")

        sent = theme.card(side)
        sent.pack(fill="x", pady=(12, 0))
        ttk.Label(sent, text="SENTENCE", style="Muted.TLabel").pack(anchor="w")
        self.sent_lbl = tk.Label(sent, text="", font=f["sentence"], bg=theme.PANEL_2, fg=theme.TEXT, anchor="nw",
                                 justify="left", wraplength=360, height=3, padx=10, pady=8)
        self.sent_lbl.pack(fill="x", pady=(4, 8))
        grid = ttk.Frame(sent, style="Card.TFrame")
        grid.pack(fill="x")
        buttons = [("Space", self.cmd_space, "TButton"), ("Delete", self.cmd_delete, "TButton"),
                   ("Del word", self.cmd_delete_word, "TButton"), ("Clear", self.cmd_clear, "Danger.TButton"),
                   ("Copy", self.cmd_copy, "TButton"), ("Speak", self.cmd_enter, "Accent.TButton")]
        for i, (txt, fn, style) in enumerate(buttons):
            ttk.Button(grid, text=txt, command=fn, style=style).grid(row=i // 3, column=i % 3, sticky="ew", padx=2, pady=2)
        for c in range(3):
            grid.columnconfigure(c, weight=1)

        hist = theme.card(side)
        hist.pack(fill="both", expand=True, pady=(12, 0))
        hrow = ttk.Frame(hist, style="Card.TFrame")
        hrow.pack(fill="x")
        ttk.Label(hrow, text="HISTORY", style="Muted.TLabel").pack(side="left")
        ttk.Button(hrow, text="Clear", command=self.clear_history).pack(side="right")
        ttk.Button(hrow, text="Speak", command=self.speak_history).pack(side="right", padx=4)
        ttk.Button(hrow, text="Copy", command=self.copy_history).pack(side="right")
        self.hist_list = tk.Listbox(hist, bg=theme.PANEL_2, fg=theme.TEXT, bd=0, highlightthickness=0,
                                    selectbackground="#2f5d8a", font=f["body"], activestyle="none")
        self.hist_list.pack(fill="both", expand=True, pady=(6, 0))
        for ts, text in self.sentence.history:
            self.hist_list.insert("end", f"{ts}  {text}")

        self.status = ttk.Label(self.root, text="", style="MutedBg.TLabel", padding=(14, 2, 14, 8))
        self.status.pack(fill="x")
        self._no_button_focus(self.root)

    def _no_button_focus(self, widget) -> None:
        """Buttons must not grab keyboard focus, otherwise Space would press them as well."""
        for child in widget.winfo_children():
            if isinstance(child, ttk.Button):
                child.configure(takefocus=False)
            self._no_button_focus(child)

    def _bind_keys(self) -> None:
        r = self.root
        r.bind("<space>", lambda e: self._key(self.cmd_space))
        r.bind("<BackSpace>", lambda e: self._key(self.cmd_delete))
        r.bind("<Control-BackSpace>", lambda e: self._key(self.cmd_delete_word))
        r.bind("<Return>", lambda e: self._key(self.cmd_enter))
        r.bind("<Escape>", lambda e: self._key(self.cmd_clear))
        r.bind("<Control-c>", lambda e: self._key(self.cmd_copy))
        r.bind("<F1>", lambda e: self.show_help())

    def _key(self, fn):
        if isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry, tk.Text)):
            return None
        fn()
        return "break"

    def _on_video_resize(self, event) -> None:
        self.pipeline.display_size = (max(160, event.width), max(120, event.height))

    # ---- periodic UI update ----------------------------------------------------------------------
    def _tick(self) -> None:
        try:
            self._update_view()
            self._drain_events()
        except Exception:
            log.exception("UI update failed")
        self.root.after(25, self._tick)

    def _update_view(self) -> None:
        snap = self.pipeline.latest()
        if snap is None or snap is self._last_snap:
            return
        self._last_snap = snap
        self._photo = ImageTk.PhotoImage(Image.fromarray(snap.image_rgb))
        self.video.configure(image=self._photo)
        out = snap.output
        now = time.time()

        if snap.camera_status in ("error", "reconnecting"):
            self.hint.configure(text=snap.camera_message, fg=theme.DANGER)
        elif out is not None:
            self.hint.configure(text="   |   ".join(out.hints[:2]), fg=theme.HOLD)
        if self.pipeline.error:
            self.hint.configure(text=self.pipeline.error, fg=theme.DANGER)

        if out is not None:
            word, t = self._last_word
            self.conf_pct.configure(text=f"{out.confidence * 100:.0f}%" if out.state != "no_hand" else "")
            if now - t < 1.5:
                shown = word.replace("-", " ")
                self.sign_lbl.configure(text=shown, fg=theme.ACCENT, font=self._sign_font(shown))
            elif out.label:
                self.sign_lbl.configure(text=out.label, font=self._sign_font(out.label),
                                        fg=theme.ACCENT if out.state == "wait_release" else theme.TEXT)
            elif out.state == "unknown":
                self.sign_lbl.configure(text="?", fg=theme.MUTED, font=self.fonts["sign"])
            else:
                self.sign_lbl.configure(text="-", fg=theme.MUTED, font=self.fonts["sign"])
            self.state_lbl.configure(text=STATE_TEXT.get(out.state, out.state) +
                                     (f"  (maybe {out.top_label})" if out.state == "unknown" and out.top_label else ""))
            self.conf_bar["value"] = out.confidence * 100 if out.state != "no_hand" else 0
            self.hold_bar["value"] = out.progress * 100
            self.top3_lbl.configure(text="   ".join(f"{c} {p * 100:.0f}%" for c, p in out.top3))
            if out.last_motion:
                lab, conf, ok = out.last_motion
                shown = "no sign" if lab == config.NONE_LABEL else lab
                self.motion_lbl.configure(text=f"Last movement: {shown} {conf * 100:.0f}%" + ("" if ok else " (not typed)"))
        flash = now < self._flash_until
        self.sent_lbl.configure(text=(self.sentence.text or "Start signing...") + ("|" if int(now * 2) % 2 else ""),
                                fg=theme.ACCENT if flash else (theme.TEXT if self.sentence.text else theme.MUTED))
        st = [self.pipeline.static_msg, self.pipeline.motion_msg, f"{snap.fps:4.1f} fps"]
        if out is not None:
            st.append(f"{out.compute_ms:.1f} ms recognition")
        self.status.configure(text="   |   ".join(st))

    def _sign_font(self, text: str):
        fam, size, *rest = self.fonts["sign"]
        return (fam, size if len(text) <= 2 else 44 if len(text) <= 6 else 30, *rest)

    def _drain_events(self) -> None:
        while not self.pipeline.events.empty():
            ev: Event = self.pipeline.events.get_nowait()
            self._apply_event(ev)

    def _apply_event(self, ev: Event) -> None:
        if ev.kind == "letter":
            self.sentence.add_letter(ev.text)
        elif ev.kind == "word":
            self.sentence.add_word(ev.text)
            self._last_word = (ev.text, time.time())
        elif ev.kind == "retract":
            if self.sentence.text and self.sentence.text[-1].lower() == ev.text.lower():
                self.sentence.delete()
        elif ev.kind == "command":
            {"SPACE": self.cmd_space, "DEL": self.cmd_delete, "ENTER": self.cmd_enter}.get(ev.text, lambda: None)()
        if ev.kind == "letter" and ev.source == "motion":
            self._last_word = (ev.text, time.time())
        self._flash_until = time.time() + 0.25

    # ---- sentence commands ------------------------------------------------------------------------
    def cmd_space(self):
        self.sentence.space()

    def cmd_delete(self):
        self.sentence.delete()

    def cmd_delete_word(self):
        self.sentence.delete_word()

    def cmd_clear(self):
        self.sentence.clear()

    def cmd_copy(self):
        text = self.sentence.text.strip() or (self.sentence.history[-1][1] if self.sentence.history else "")
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status.configure(text=f"Copied: {text}")

    def cmd_enter(self):
        url = self.sentence.web_command() if self.settings.web_shortcuts else None
        text = self.sentence.commit()
        if not text:
            return
        if url:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            text = f"{text}  [opened {url}]"
        elif self.settings.speak_on_enter:
            self.speaker.say(text)
        self._add_history(self.sentence.history[-1][0], text)

    # ---- history -----------------------------------------------------------------------------------
    def _load_history(self) -> None:
        try:
            if config.HISTORY_PATH.exists():
                for line in config.HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-200:]:
                    ts, _, text = line.partition("\t")
                    if text:
                        self.sentence.history.append((ts, text))
        except OSError as exc:
            log.warning("Could not read history: %s", exc)

    def _add_history(self, ts: str, text: str) -> None:
        self.hist_list.insert("end", f"{ts}  {text}")
        self.hist_list.see("end")
        try:
            with open(config.HISTORY_PATH, "a", encoding="utf-8") as fh:
                fh.write(f"{ts}\t{text}\n")
        except OSError as exc:
            log.warning("Could not save history: %s", exc)

    def _selected_history(self) -> str:
        sel = self.hist_list.curselection()
        idx = sel[0] if sel else self.hist_list.size() - 1
        if idx < 0:
            return ""
        return self.hist_list.get(idx).split("  ", 1)[-1]

    def copy_history(self):
        text = self._selected_history()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)

    def speak_history(self):
        self.speaker.say(self._selected_history().split("  [opened")[0])

    def clear_history(self):
        if messagebox.askyesno("Clear history", "Delete all sentences from the history?", parent=self.root):
            self.hist_list.delete(0, "end")
            self.sentence.history.clear()
            try:
                config.HISTORY_PATH.unlink(missing_ok=True)
            except OSError:
                pass

    # ---- dialogs -------------------------------------------------------------------------------------
    def show_help(self):
        messagebox.showinfo("How to use", HELP_TEXT.format(hold=self.settings.hold_seconds), parent=self.root)

    def open_settings(self):
        SettingsDialog(self.root, self.settings, self.fonts, self._apply_settings,
                       current_camera=self.settings.camera_index)

    def _apply_settings(self, s: Settings) -> None:
        self.settings = s
        s.save()
        self.pipeline.update_settings(s)
        self.speaker.rate_wpm = s.tts_rate

    def open_studio(self):
        from .studio import DataStudio
        if self._studio is not None and self._studio.alive:
            self._studio.win.lift()
            return
        self._studio = DataStudio(self.root, self.pipeline, self.settings, self.fonts)

    def close(self):
        try:
            self.pipeline.stop()
            self.speaker.close()
        finally:
            self.root.destroy()
