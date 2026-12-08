"""Sentence builder: letters, words, space, delete, clear, history and the original commands."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

# Original app feature: ENTER on one of these sentences opens the website instead of speaking it.
WEB_COMMANDS = {
    "play music": "https://music.youtube.com",
    "facebook": "https://www.facebook.com",
    "instagram": "https://www.instagram.com",
    "youtube": "https://www.youtube.com",
    "twitter": "https://www.x.com",
    "x": "https://www.x.com",
    "tiktok": "https://www.tiktok.com",
    "linkedin": "https://www.linkedin.com",
}


@dataclass
class SentenceBuilder:
    text: str = ""
    history: list[tuple[str, str]] = field(default_factory=list)   # (time, sentence)
    max_history: int = 200

    def add_letter(self, letter: str) -> None:
        """First letter of a word upper-case, the rest lower-case (as in the original app)."""
        if not letter:
            return
        self.text += letter.upper() if (not self.text or self.text.endswith(" ")) else letter.lower()

    def add_word(self, word: str) -> None:
        word = word.replace("-", " ").replace("_", " ").strip().lower()
        if not word:
            return
        if self.text and not self.text.endswith(" "):
            self.text += " "
        self.text += (word[0].upper() + word[1:]) if not self.text.strip() else word
        self.text += " "

    def space(self) -> None:
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def delete(self) -> None:
        self.text = self.text[:-1]

    def delete_word(self) -> None:
        self.text = self.text.rstrip()
        cut = self.text.rfind(" ")
        self.text = self.text[:cut + 1] if cut >= 0 else ""

    def clear(self) -> None:
        self.text = ""

    def web_command(self) -> str | None:
        """URL if the current sentence is one of the original web shortcuts."""
        return WEB_COMMANDS.get(self.text.strip().lower())

    def commit(self) -> str:
        """Move the sentence to history and start a new one. Returns the committed text."""
        done = self.text.strip()
        if done:
            self.history.append((time.strftime("%Y-%m-%d %H:%M:%S"), done))
            del self.history[:-self.max_history]
        self.text = ""
        return done
