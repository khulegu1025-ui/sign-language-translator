"""Dark, calm Tk/ttk theme shared by the main window and Data Studio."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

BG = "#14161a"
PANEL = "#1d2026"
PANEL_2 = "#252931"
BORDER = "#2f343d"
TEXT = "#e8eaed"
MUTED = "#9aa0a6"
ACCENT = "#4cc38a"        # confirmed / typed
HOLD = "#f2b84b"          # holding / warning
DANGER = "#ef6b6b"
INFO = "#6aa9ff"


def pick_family(root: tk.Misc) -> str:
    fams = set(tkfont.families(root))
    for f in ("Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if f in fams:
            return f
    return "TkDefaultFont"


def apply(root: tk.Tk) -> dict[str, tuple]:
    fam = pick_family(root)
    fonts = {
        "body": (fam, 10), "small": (fam, 9), "bold": (fam, 10, "bold"), "h2": (fam, 12, "bold"),
        "sign": (fam, 64, "bold"), "sentence": (fam, 20), "mono": ("Consolas", 9),
    }
    root.configure(bg=BG)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL_2, bordercolor=BORDER,
                 font=fonts["body"], troughcolor=PANEL_2, lightcolor=PANEL, darkcolor=PANEL)
    st.configure("TFrame", background=BG)
    st.configure("Card.TFrame", background=PANEL)
    st.configure("TLabel", background=BG, foreground=TEXT)
    st.configure("Card.TLabel", background=PANEL, foreground=TEXT)
    st.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=fonts["small"])
    st.configure("MutedBg.TLabel", background=BG, foreground=MUTED, font=fonts["small"])
    st.configure("H2.TLabel", background=PANEL, foreground=TEXT, font=fonts["h2"])
    st.configure("TButton", background=PANEL_2, foreground=TEXT, borderwidth=1, focusthickness=0,
                 padding=(10, 6))
    st.map("TButton", background=[("active", BORDER), ("disabled", PANEL)],
           foreground=[("disabled", MUTED)])
    st.configure("Accent.TButton", background="#2f7d58", foreground="white")
    st.map("Accent.TButton", background=[("active", "#3a9a6c")])
    st.configure("Danger.TButton", background="#7a3434", foreground="white")
    st.map("Danger.TButton", background=[("active", "#994040")])
    st.configure("TCheckbutton", background=PANEL, foreground=TEXT)
    st.map("TCheckbutton", background=[("active", PANEL)])
    st.configure("TRadiobutton", background=PANEL, foreground=TEXT)
    st.map("TRadiobutton", background=[("active", PANEL)])
    st.configure("TNotebook", background=BG, borderwidth=0)
    st.configure("TNotebook.Tab", background=PANEL_2, foreground=MUTED, padding=(14, 6))
    st.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", TEXT)])
    st.configure("Treeview", background=PANEL_2, fieldbackground=PANEL_2, foreground=TEXT, rowheight=22,
                 borderwidth=0)
    st.map("Treeview", background=[("selected", "#2f5d8a")])
    st.configure("Treeview.Heading", background=PANEL, foreground=MUTED, relief="flat")
    for name, color in (("Conf", ACCENT), ("Hold", HOLD), ("Info", INFO)):
        st.configure(f"{name}.Horizontal.TProgressbar", background=color, troughcolor=PANEL_2,
                     bordercolor=PANEL_2, lightcolor=color, darkcolor=color, thickness=8)
    st.configure("TScale", background=PANEL, troughcolor=PANEL_2)
    st.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2, foreground=TEXT, arrowcolor=TEXT,
                 selectbackground=PANEL_2, selectforeground=TEXT)
    st.map("TCombobox", fieldbackground=[("readonly", PANEL_2)], foreground=[("readonly", TEXT)],
           selectbackground=[("readonly", PANEL_2)], selectforeground=[("readonly", TEXT)])
    root.option_add("*TCombobox*Listbox.background", PANEL_2)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    st.configure("TSpinbox", fieldbackground=PANEL_2, foreground=TEXT, arrowcolor=TEXT)
    st.configure("TEntry", fieldbackground=PANEL_2, foreground=TEXT, insertcolor=TEXT)
    return fonts


def card(parent, padding=12) -> ttk.Frame:
    return ttk.Frame(parent, style="Card.TFrame", padding=padding)
