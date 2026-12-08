"""Text-to-speech in a background thread.

On Windows the SAPI voice is driven directly through COM (pywin32): a fresh, reliable call per
sentence. The original reused one pyttsx3 engine with ``runAndWait`` in a thread, which on some
Windows setups only speaks the first sentence. pyttsx3 (a fresh engine per sentence) is the fallback.
"""
from __future__ import annotations

import logging
import queue
import sys
import threading

log = logging.getLogger(__name__)


class Speaker:
    def __init__(self, rate_wpm: int = 165):
        self.rate_wpm = rate_wpm
        self.available = True
        self.error: str | None = None
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="tts", daemon=True)
        self._thread.start()

    def say(self, text: str) -> None:
        if text and text.strip():
            self._q.put(text.strip())

    def close(self) -> None:
        self._q.put(None)

    # -------------------------------------------------------------------------------------------
    def _run(self) -> None:
        speak = self._sapi() if sys.platform.startswith("win") else None
        if speak is None:
            speak = self._pyttsx3()
        if speak is None:
            self.available = False
            return
        while True:
            text = self._q.get()
            if text is None:
                return
            try:
                speak(text)
            except Exception as exc:  # pragma: no cover - audio device problems
                self.error = str(exc)
                log.warning("Speech failed: %s", exc)

    def _sapi(self):
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            # SAPI rate is -10..10; ~165 wpm is about 0
            voice.Rate = max(-10, min(10, round((self.rate_wpm - 165) / 15)))
            return lambda text: voice.Speak(text)
        except Exception as exc:
            log.info("SAPI not available (%s); trying pyttsx3", exc)
            return None

    def _pyttsx3(self):
        try:
            import pyttsx3
        except Exception as exc:
            self.error = f"No text-to-speech engine available: {exc}"
            log.warning(self.error)
            return None

        def speak(text: str) -> None:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate_wpm)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        return speak
