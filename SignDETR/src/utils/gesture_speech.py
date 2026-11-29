"""Dynamic gesture-to-text formatting, temporal stabilization, transition detection, and sequential TTS."""

from collections import Counter, deque
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


def is_valid_hand_box(
    frame_bgr: np.ndarray,
    box_xyxy: Tuple[float, float, float, float],
    norm_cxcywh: Tuple[float, float, float, float],
    min_skin_ratio: float = 0.06,
) -> bool:
    """Filter out background false positives using box geometry and YCrCb skin presence."""
    _, _, nw, nh = norm_cxcywh
    area = nw * nh
    if nw < 0.06 or nh < 0.06 or area < 0.01 or area > 0.95:
        return False

    if min_skin_ratio <= 0.0:
        return True

    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, int(box_xyxy[0]))
    y1 = max(0, int(box_xyxy[1]))
    x2 = min(w_img, int(box_xyxy[2]))
    y2 = min(h_img, int(box_xyxy[3]))
    if x2 - x1 < 10 or y2 - y1 < 10:
        return False

    roi = frame_bgr[y1:y2, x1:x2]
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(
        ycrcb,
        np.array([40, 130, 75], dtype=np.uint8),
        np.array([255, 180, 135], dtype=np.uint8),
    )
    skin_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return skin_ratio >= min_skin_ratio

DEFAULT_PHRASE_MAP: Dict[str, str] = {
    "iloveyou": "I love you",
    "thankyou": "Thank you",
    "goodmorning": "Good morning",
}


def format_gesture_text(label: str, phrase_map: Optional[Dict[str, str]] = None) -> str:
    """Dynamically convert any model class label into readable, natural text.

    1. Checks optional user-provided phrase_map (e.g. from config.json "phrases").
    2. Checks common compound defaults (e.g. "iloveyou" -> "I love you").
    3. Otherwise dynamically splits snake_case, kebab-case, and camelCase/PascalCase
       into space-separated words so any future class works automatically.
    """
    raw = label.strip()
    if not raw:
        return ""

    if phrase_map and raw in phrase_map:
        return phrase_map[raw]

    lowered = raw.lower()
    if phrase_map:
        for k, v in phrase_map.items():
            if k.lower() == lowered:
                return v

    if lowered in DEFAULT_PHRASE_MAP:
        return DEFAULT_PHRASE_MAP[lowered]

    # Split snake_case / kebab-case and camelCase / PascalCase dynamically
    spaced = raw.replace("_", " ").replace("-", " ")
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    spaced = re.sub(r"\s+", " ", spaced).strip()
    return spaced.capitalize()


class GestureSequenceRecognizer:
    """Stabilizes per-frame gesture predictions and emits each new gesture once.

    - Temporal stabilization: requires `min_consistent_frames` within `window_size`.
    - Duplicate prevention: holding the same gesture (or brief 1-2 frame flickers)
      does not re-trigger speech or duplicate words.
    - Transition & neutral reset: allows the same gesture to be spoken again only
      after switching to a different gesture or holding neutral (no detection) for
      `reset_empty_frames` consecutive frames.
    """

    def __init__(
        self,
        window_size: int = 5,
        min_consistent_frames: int = 3,
        reset_empty_frames: int = 15,
        cooldown_seconds: float = 1.5,
        phrase_map: Optional[Dict[str, str]] = None,
    ) -> None:
        if min_consistent_frames < 1 or min_consistent_frames > window_size:
            raise ValueError("min_consistent_frames must be between 1 and window_size")
        self.window_size = window_size
        self.min_consistent_frames = min_consistent_frames
        self.reset_empty_frames = reset_empty_frames
        self.cooldown_seconds = cooldown_seconds
        self.phrase_map = phrase_map or {}

        self.history: Deque[Optional[str]] = deque(maxlen=window_size)
        self.active_gesture: Optional[str] = None
        self.latest_gesture_text: Optional[str] = None
        self.empty_streak: int = 0
        self.last_emit_time: float = 0.0
        self.sentence_tokens: List[str] = []

    def update(self, frame_gesture: Optional[str]) -> Optional[str]:
        """Process one frame's top gesture class label.

        Returns the readable phrase if a new stabilized gesture transition occurred,
        otherwise None.
        """
        if frame_gesture is None:
            self.empty_streak += 1
            if self.empty_streak >= self.reset_empty_frames:
                self.active_gesture = None
                self.history.clear()
                return None
        else:
            self.empty_streak = 0

        self.history.append(frame_gesture)

        non_empty = [g for g in self.history if g is not None]
        if len(non_empty) < self.min_consistent_frames:
            return None

        top_gesture, count = Counter(non_empty).most_common(1)[0]
        if count < self.min_consistent_frames:
            return None

        # Still holding the same stabilized gesture -> prevent duplicate output
        if top_gesture == self.active_gesture:
            return None

        # Enforce a cooldown gap between consecutive predictions
        now = time.monotonic()
        if self.cooldown_seconds > 0 and (now - self.last_emit_time) < self.cooldown_seconds:
            return None

        # New stabilized gesture (either from another gesture or after neutral reset)
        self.active_gesture = top_gesture
        self.last_emit_time = now
        phrase = format_gesture_text(top_gesture, self.phrase_map)
        self.latest_gesture_text = phrase
        self.sentence_tokens.append(phrase)
        return phrase

    def get_sentence(self) -> str:
        """Return the continuously accumulated sentence."""
        return " ".join(self.sentence_tokens)

    def clear(self) -> None:
        """Reset state and clear the accumulated sentence."""
        self.history.clear()
        self.active_gesture = None
        self.latest_gesture_text = None
        self.empty_streak = 0
        self.last_emit_time = 0.0
        self.sentence_tokens.clear()


class SequentialSpeechEngine:
    """Non-blocking FIFO text-to-speech worker that speaks phrases sequentially."""

    def __init__(self, rate: int = 165, volume: float = 1.0) -> None:
        self.rate = rate
        self.volume = volume
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._status: str = "Initializing..."
        self._available: bool = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _set_status(self, status: str) -> None:
        with self._status_lock:
            self._status = status

    def get_status(self) -> str:
        """Return current thread-safe speech status string for UI display."""
        with self._status_lock:
            status = self._status
        pending = self._queue.qsize()
        if pending > 0 and self._available:
            return f"{status} ({pending} queued)"
        return status

    def speak(self, text: str) -> None:
        """Enqueue a phrase to be spoken sequentially without interrupting prior speech."""
        cleaned = text.strip()
        if cleaned and not self._stop_event.is_set() and self._available:
            self._queue.put(cleaned)

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the speech worker to exit cleanly."""
        self._stop_event.set()
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _start_powershell_tts(self) -> Optional[subprocess.Popen]:
        """Start a persistent Windows PowerShell System.Speech synthesizer process."""
        if sys.platform != "win32":
            return None
        sapi_rate = max(-10, min(10, int((self.rate - 165) / 15)))
        sapi_vol = max(0, min(100, int(self.volume * 100)))
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$synth.Rate = {sapi_rate}; "
            f"$synth.Volume = {sapi_vol}; "
            "while ($null -ne ($line = [Console]::In.ReadLine())) { "
            "if ($line -eq '__EXIT__') { break }; "
            "if ($line.Trim().Length -gt 0) { "
            "$synth.Speak($line); "
            "[Console]::Out.WriteLine('OK'); "
            "[Console]::Out.Flush() "
            "} }"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            return proc
        except Exception:
            return None

    def _worker(self) -> None:
        com_initialized = False
        ps_proc = self._start_powershell_tts()
        sapi_voice = None
        pyttsx_engine = None

        if ps_proc is not None:
            self._set_status("Idle")
        else:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

            try:
                import win32com.client  # type: ignore

                candidate = win32com.client.Dispatch("SAPI.SpVoice")
                if candidate.GetVoices().Count > 0:
                    sapi_rate = max(-10, min(10, int((self.rate - 165) / 15)))
                    candidate.Rate = sapi_rate
                    candidate.Volume = max(0, min(100, int(self.volume * 100)))
                    sapi_voice = candidate
                    self._set_status("Idle")
            except Exception:
                sapi_voice = None

            if sapi_voice is None:
                try:
                    import pyttsx3

                    pyttsx_engine = pyttsx3.init()
                    pyttsx_engine.setProperty("rate", self.rate)
                    pyttsx_engine.setProperty("volume", self.volume)
                    self._set_status("Idle")
                except Exception:
                    pyttsx_engine = None
                    self._available = False
                    self._set_status("TTS Unavailable")

        try:
            while not self._stop_event.is_set():
                try:
                    text = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if text is None:
                    self._queue.task_done()
                    break

                self._set_status(f'Speaking "{text}"')
                try:
                    if ps_proc is not None and ps_proc.poll() is None and ps_proc.stdin and ps_proc.stdout:
                        safe_text = text.replace("\r", " ").replace("\n", " ")
                        ps_proc.stdin.write(safe_text + "\n")
                        ps_proc.stdin.flush()
                        ack = ps_proc.stdout.readline()
                        if not ack:
                            raise RuntimeError("PowerShell TTS process closed unexpectedly")
                    elif sapi_voice is not None:
                        sapi_voice.Speak(text)
                    elif pyttsx_engine is not None:
                        pyttsx_engine.say(text)
                        pyttsx_engine.runAndWait()
                except Exception:
                    self._set_status("Audio Error")
                else:
                    self._set_status("Idle")

                self._queue.task_done()
        finally:
            if ps_proc is not None:
                try:
                    if ps_proc.poll() is None and ps_proc.stdin:
                        ps_proc.stdin.write("__EXIT__\n")
                        ps_proc.stdin.flush()
                    ps_proc.wait(timeout=2.0)
                except Exception:
                    try:
                        ps_proc.kill()
                    except Exception:
                        pass
                ps_proc = None
            sapi_voice = None
            if pyttsx_engine is not None:
                try:
                    pyttsx_engine.stop()
                except Exception:
                    pass
                pyttsx_engine = None
            if com_initialized:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass
