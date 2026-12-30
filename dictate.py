# -*- coding: utf-8 -*-
"""
Ukrainian Voice Typing for Windows - live dictation in uk / ru / en / de.

Double-tap Ctrl (or Num Lock / Scroll Lock / Pause) toggles dictation ON/OFF.
While ON the script listens continuously, cuts speech into phrases at natural
pauses, transcribes each one and pastes it into whatever field has focus - so
text appears while you keep talking. A small always-on-top badge shows state.

https://github.com/alex80674097219/ukrainian-voice-typing
"""

import atexit
import base64
import ctypes
import gc
import io
import os
import platform
import queue
import re
import sys
import threading
import time
import wave
import winsound
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# OpenBLAS (bundled with numpy) reserves ~480 MB of committed memory and extra
# idle threads by default. sherpa-onnx/onnxruntime uses its own C++ thread pool,
# so pinning BLAS to 1 thread saves memory with zero impact on ASR latency.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import requests
import sounddevice as sd
import keyboard
import pyperclip
import tkinter as tk

BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR / "dictate.log"
KEY_FILE = BASE_DIR / "api_key.txt"
SETTINGS_FILE = BASE_DIR / "settings.txt"
LAST_WAV = BASE_DIR / "last_phrase.wav"
REPL_FILE = BASE_DIR / "replacements.txt"

_settings = {}
if SETTINGS_FILE.exists():
    for _raw in SETTINGS_FILE.read_text(encoding="utf-8").splitlines():
        _line = _raw.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            _settings[_k.strip().upper()] = _v.strip()


def cfg(name, default):
    return _settings.get(name, os.environ.get("GD_" + name, default))


# ENGINE: "local" = Parakeet on this PC, no network (primary since 13.09.2026),
#         "stt"   = dedicated cloud speech-to-text via OpenRouter (reserve),
#         "chat"  = Gemini via chat completions (old fallback).
ENGINE = cfg("ENGINE", "local").lower()
STT_MODEL = cfg("STT_MODEL", "openai/whisper-large-v3-turbo")
# Друга хмарна модель: дубль-запит після HEDGE_AFTER іде саме до неї
# (інший постачальник - незалежна черга). Порожнє = дубль тієї ж моделі.
STT_RESERVE = cfg("STT_RESERVE", "").strip()
CHAT_MODEL = cfg("CHAT_MODEL", "google/gemini-2.5-flash")
# Локальна модель. Заміряно 13.09.2026 на 40 архівних фразах, i9-12900F:
#   8 потоків: медіана 0.16 с, p95 0.34 с, найгірша (11 с мови) 0.48 с,
#   RAM +730 МБ. 14 потоків ПОВІЛЬНІШЕ (0.34 с) - E-ядра гальмують.
# LOCAL_BACKEND: "onnx-asr" (за замовчуванням, базова багатомовна модель)
#                "sherpa"   (sherpa-onnx, наприклад fine-tune uk+en)
LOCAL_BACKEND = cfg("LOCAL_BACKEND", "onnx-asr").strip().lower()
LOCAL_MODEL = cfg("LOCAL_MODEL", "nemo-parakeet-tdt-0.6b-v3")
LOCAL_QUANT = cfg("LOCAL_QUANT", "int8").strip().lower()
LOCAL_THREADS = int(cfg("LOCAL_THREADS", "8"))
# Якщо локальна модель впала або ще вантажиться - фраза йде у хмару.
LOCAL_FALLBACK = cfg("LOCAL_FALLBACK", "1").strip().lower() not in ("0", "no", "")
# Режим економії RAM (для тестування): 1 = вантажити модель лише під час диктування
# і вивантажувати через LOCAL_UNLOAD_DELAY сек після вимкнення. 0 = завжди в пам'яті.
LOCAL_ON_DEMAND = cfg("LOCAL_ON_DEMAND", "0").strip().lower() not in ("0", "no", "")
LOCAL_UNLOAD_DELAY = float(cfg("LOCAL_UNLOAD_DELAY", "60"))
# Через скільки секунд після запуску тихо прогріти файловий кеш ОС (0 = вимкнути).
# Читає файли моделі один раз (без зносу SSD і без росту RAM процесу).
LOCAL_PRECACHE_DELAY = float(cfg("LOCAL_PRECACHE_DELAY", "180"))
# Періодичний тихий прогрів локальної моделі у простої (сек), щоб Windows
# рідше стискала/витісняла її сторінки з фізичної RAM. 0 = вимкнути.
KEEP_WARM_SEC = float(cfg("KEEP_WARM_SEC", "300"))
# Автоматичне відновлення після сну / Modern Standby (перереєстрація хука
# клавіатури + прогрів моделі). 0 = вимкнути.
SLEEP_RECOVERY = cfg("SLEEP_RECOVERY", "1").strip().lower() not in ("0", "no", "")
# Аудіопристрій входу (порожнє = системний за замовчуванням).
INPUT_DEVICE = cfg("INPUT_DEVICE", "").strip()
# VAD (визначення мови): "silero" (через sherpa-onnx) або "rms" (простий поріг).
VAD_MODE = cfg("VAD_MODE", "silero").strip().lower()
VAD_MODEL = cfg("VAD_MODEL", r"models\silero_vad.onnx").strip()
VAD_THRESHOLD = float(cfg("VAD_THRESHOLD", "0.5"))
VAD_MIN_SPEECH = float(cfg("VAD_MIN_SPEECH", "0.25"))
# Автоприглушення системного звуку під час диктування (Audio Ducking).
DUCK_ENABLED = cfg("DUCK_ENABLED", "1").strip().lower() not in ("0", "no", "")
DUCK_DIVISOR = max(1.1, float(cfg("DUCK_DIVISOR", "2.5")))
DUCK_FADE_MS = max(0, int(float(cfg("DUCK_FADE_MS", "180"))))
# Логування та приватність:
# LOG_TEXT=0 приховує розпізнаний текст у dictate.log (пише лише довжину).
LOG_TEXT = cfg("LOG_TEXT", "0").strip().lower() not in ("0", "no", "")
LOG_MAX_MB = float(cfg("LOG_MAX_MB", "5"))
LOG_BACKUPS = max(1, int(cfg("LOG_BACKUPS", "2")))
ARCHIVE_PHRASES = cfg("ARCHIVE_PHRASES", "1").strip().lower() not in ("0", "no", "")
MODELS_DIR = BASE_DIR / "models"
# Числівники словами -> цифри ("сім тисяч п'ятсот" -> 7500). Локальна модель
# пише числа словами; правила і винятки - у numwords.py. 0 = вимкнути.
NUMBERS = cfg("NUMBERS", "1").strip().lower() not in ("0", "no", "")
try:
    import numwords as _numwords
except Exception:
    _numwords = None
# Empty LANGUAGE = auto-detect per phrase. ALLOWED_LANGS is the guard: if
# the model reports a language Alex does not dictate in, the phrase is
# transcribed again as FALLBACK_LANG instead of producing e.g. Belarusian.
LANGUAGE = cfg("LANGUAGE", "").strip()
ALLOWED_LANGS = {x.strip().lower()
                 for x in cfg("ALLOWED_LANGS", "uk,en").split(",")
                 if x.strip()}
FALLBACK_LANG = cfg("FALLBACK_LANG", "uk").strip()
LANG_MAP = {
    "ukrainian": "uk", "russian": "ru", "english": "en", "german": "de",
    "belarusian": "be", "polish": "pl", "bulgarian": "bg",
    "serbian": "sr", "macedonian": "mk", "czech": "cs", "slovak": "sk",
    "croatian": "hr", "dutch": "nl", "kazakh": "kk", "romanian": "ro",
    # ElevenLabs Scribe повертає ISO 639-3. Без цих рядків кожна російська
    # фраза ("rus") вважалася б чужою мовою і перероблялася як українська.
    "ukr": "uk", "rus": "ru", "eng": "en", "deu": "de", "ger": "de",
    "bel": "be", "pol": "pl", "bul": "bg",
}
HOTKEY = cfg("HOTKEY", "num lock, scroll lock, pause")
# Keys listed here are swallowed so the focused app never sees them.
SUPPRESS = cfg("SUPPRESS", "num lock, scroll lock")
# Double-tap of this modifier toggles dictation. Empty = disabled.
DOUBLE_TAP = cfg("DOUBLE_TAP", "ctrl").strip().lower()
TAP_GAP = float(cfg("TAP_GAP", "0.45"))
TAP_MAX_HOLD = float(cfg("TAP_MAX_HOLD", "0.40"))
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
STT_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
# Provider preference. The 12-22 s outliers in the log came from routing to a
# cold provider; Groq serves whisper fastest, DeepInfra stays as fallback.
PROVIDER_ORDER = [p.strip() for p in cfg("PROVIDER_ORDER", "Groq,DeepInfra")
                  .split(",") if p.strip()]
# If a request has not answered within this many seconds, fire a duplicate in
# parallel and use whichever comes back first. Kills the long tail.
HEDGE_AFTER = float(cfg("HEDGE_AFTER", "2.5"))
LANG_HOTKEY = cfg("LANG_HOTKEY", "ctrl+alt+l")
LANG_CYCLE = [x.strip() for x in
              cfg("LANG_CYCLE", ",uk,en").split(",")]

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK = 512
BLOCK_SEC = BLOCK / float(SAMPLE_RATE)

SILENCE_TAIL = float(cfg("SILENCE_TAIL", "0.45"))
# Пауза на подумати - не кінець речення. Фраза йде на розпізнавання
# одразу після SILENCE_TAIL, але крапку ставимо лише якщо мовчання
# протривало довше за JOIN_WINDOW. Розпізнавання встигає за цей час,
# тому затримка не зростає.
JOIN_WINDOW = float(cfg("JOIN_WINDOW", "1.1"))
# Автовимкнення після тиші: щоб увімкнений мікрофон не ловив чужу
# розмову і не вставляв її у відкритий чат. 0 = вимкнути.
IDLE_OFF = float(cfg("IDLE_OFF", "120"))
IDLE_WARN = float(cfg("IDLE_WARN", "10"))
# How many phrases may be transcribed at the same time. Output order is
# always preserved - this only overlaps the network waits.
MAX_PARALLEL = int(cfg("MAX_PARALLEL", "3"))
PASTE_DELAY = float(cfg("PASTE_DELAY", "0.05"))
MIN_PHRASE = float(cfg("MIN_PHRASE", "0.7"))
SHORT_PAD_SEC = float(cfg("SHORT_PAD_SEC", "0.4"))
SHORT_MERGE_SEC = float(cfg("SHORT_MERGE_SEC", "1.5"))
SHORT_HOLD_SEC = float(cfg("SHORT_HOLD_SEC", "0.5"))
DEVICE_REFRESH_SEC = float(cfg("DEVICE_REFRESH_SEC", "300"))
MAX_PHRASE = 25.0
PRE_ROLL_SEC = 0.30
# Поріг тиші раніше був абсолютним (0.030). Це працювало, поки мікрофон
# давав пік 0.10-0.18. Коли рівень входу впав утричі (сесія 13.09: медіана
# піку 0.036, підсилення вперлося в стелю x12 у 72% фраз), той самий поріг
# почав з'їдати справжні слова: 24 відкидання з піками 0.013-0.028 при
# шумі в кімнаті 0.0006 - тобто у 20-45 разів гучніше за шум.
# Тепер поріг рахується від виміряного шуму: у тихій кімнаті пропускає
# тиху мову, у гучній - навпаки суворіший за старі 0.030.
MIN_PEAK = float(cfg("MIN_PEAK", "0.010"))       # жорстка нижня межа
PEAK_SNR = float(cfg("PEAK_SNR", "8.0"))         # пік фрази / рівень шуму
MIN_VOICED = float(cfg("MIN_VOICED", "0.45"))
ABS_FLOOR = float(cfg("ABS_FLOOR", "0.004"))
SNR_FACTOR = float(cfg("SNR_FACTOR", "3.5"))
TARGET_PEAK = 0.5
MAX_GAIN = float(cfg("MAX_GAIN", "25.0"))

# Whisper-family models emit these on silence/noise instead of nothing.
FILLERS = {
    "дякую", "дякую!", "дякую.", "дякуємо", "спасибо", "спасибо.",
    "спасибо!", "спасибо за просмотр", "спасибо за внимание",
    "thank you", "thank you.", "thanks", "thanks for watching",
    "so", "so.", "you", "bye", "bye.", "продовження далі", "субтитри",
    "субтитры", "редактор субтитров", "так", "так.", "да", "да.",
    "ага", "угу", "the end", "аминь", "amen",
}

TRANSCRIBE_PROMPT = (
    "Transcribe the audio verbatim, in the same language it is spoken. "
    "Never translate. Never continue, complete, summarise or answer what "
    "the speaker says. Output only words that are actually audible in the "
    "recording - if you are unsure, output nothing. Add natural punctuation. "
    "No labels, no comments, no quotation marks."
)

_active = False
_starting = False
_stream = None
_cb_stats = {"frames": 0, "flags": 0, "t_on": 0.0}
_pasting = threading.Event()
_state_lock = threading.RLock()
_audio_q = queue.Queue()
_tx_q = queue.Queue()
_out_q = queue.Queue()
_last_lang = ["?"]
_forced_lang = [LANGUAGE]
_cont = {}          # seq -> True, якщо мова поновилася швидко
_cont_lock = threading.Lock()
_seq = [0]
_last_voice = [0.0]  # коли востаннє прийняли справжню фразу
_quiet_run = [0]     # скільки фраз поспіль прийшли з тихого мікрофона
_peak_ref = [0.12]   # типовий пік справжньої мови на цьому мікрофоні
_stats = {"ok": 0, "drop": 0, "took": [], "peak": []}  # зведення за сесію
_ui = None
_log_lock = threading.Lock()
_start_ts = time.time()


def _mem_info():
    """Return (working_set_mb, private_mb) for the current process, or (None, None)."""
    try:
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None, None
        return pmc.WorkingSetSize / (1024.0 * 1024.0), pmc.PrivateUsage / (1024.0 * 1024.0)
    except Exception:
        return None, None


def _fmt_mem(ws_mb=None, pm_mb=None):
    if ws_mb is None and pm_mb is None:
        ws_mb, pm_mb = _mem_info()
    if ws_mb is None:
        return "mem=?"
    return "WS=%.1fMB PM=%.1fMB" % (ws_mb, pm_mb)


def _disable_power_throttling():
    """Ask Windows not to put this background process into EcoQoS / Efficiency Mode."""
    try:
        from ctypes import wintypes

        class _PPTS(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.DWORD),
                ("ControlMask", wintypes.DWORD),
                ("StateMask", wintypes.DWORD),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
        ]
        k32.SetProcessInformation.restype = wintypes.BOOL
        hproc = k32.GetCurrentProcess()
        # ProcessPowerThrottling = 4; EXECUTION_SPEED = 0x1; IGNORE_TIMER_RESOLUTION = 0x4
        for mask in (0x1 | 0x4, 0x1):
            state = _PPTS(Version=1, ControlMask=mask, StateMask=0)
            if k32.SetProcessInformation(hproc, 4, ctypes.byref(state), ctypes.sizeof(state)):
                log("power: EcoQoS/power throttling disabled (mask=0x%x)" % mask)
                return True
        err = ctypes.get_last_error()
        log("WARNING power: SetProcessInformation failed (err=%d)" % err)
    except Exception as exc:
        log("WARNING power: disable throttling failed: %s" % exc)
    return False


def _rotate_log_if_needed():
    if LOG_MAX_MB <= 0:
        return
    try:
        if not LOG_FILE.exists():
            return
        limit = int(LOG_MAX_MB * 1024 * 1024)
        if LOG_FILE.stat().st_size < limit:
            return
        for idx in range(LOG_BACKUPS, 0, -1):
            src = LOG_FILE if idx == 1 else BASE_DIR / ("%s.%d" % (LOG_FILE.name, idx - 1))
            dst = BASE_DIR / ("%s.%d" % (LOG_FILE.name, idx))
            if src.exists():
                if dst.exists():
                    dst.unlink(missing_ok=True)
                src.replace(dst)
    except Exception:
        pass


def _log_text_preview(text):
    if not text:
        return "(empty)"
    if LOG_TEXT:
        return text
    return "[hidden, %d chars, %d words]" % (len(text), len(text.split()))


def log(msg):
    line = "[%s] %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    with _log_lock:
        try:
            print(line)
        except Exception:
            pass
        try:
            _rotate_log_if_needed()
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass


def _install_crash_loggers():
    def _sys_hook(exc_type, exc_value, exc_tb):
        txt = "".join(traceback.format_exception(exc_type, exc_value, exc_tb)).rstrip()
        log("FATAL unhandled exception:\n%s" % txt)

    def _thread_hook(args):
        if issubclass(args.exc_type, SystemExit):
            return
        name = args.thread.name if args.thread else "?"
        txt = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)).rstrip()
        log("ERROR unhandled exception in thread %s:\n%s" % (name, txt))

    sys.excepthook = _sys_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook
    atexit.register(
        lambda: (
            _restore_volume_sync(),
            log("process exiting (pid=%d, uptime=%.0fs, %s)"
                % (os.getpid(), time.time() - _start_ts, _fmt_mem())),
        )
    )


def beep(kind):
    try:
        if kind == "on":
            winsound.Beep(1000, 90)
            winsound.Beep(1400, 90)
        elif kind == "off":
            winsound.Beep(700, 90)
            winsound.Beep(450, 90)
        elif kind == "error":
            winsound.Beep(300, 400)
    except Exception:
        pass


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("rcMonitor", ctypes.c_long * 4),
        ("rcWork", ctypes.c_long * 4),
        ("dwFlags", ctypes.c_uint32),
    ]


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("hwndActive", ctypes.c_void_p),
        ("hwndFocus", ctypes.c_void_p),
        ("hwndCapture", ctypes.c_void_p),
        ("hwndMenuOwner", ctypes.c_void_p),
        ("hwndMoveSize", ctypes.c_void_p),
        ("hwndCaret", ctypes.c_void_p),
        ("rcCaret", ctypes.c_long * 4),
    ]


def _win32_user32():
    """Return user32 with explicit 64-bit-safe argtypes/restypes (once)."""
    from ctypes import wintypes
    u32 = getattr(_win32_user32, "_u32", None)
    if u32 is not None:
        return u32
    u32 = ctypes.windll.user32
    u32.GetParent.argtypes = [wintypes.HWND]
    u32.GetParent.restype = wintypes.HWND
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    u32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(_GUITHREADINFO)]
    u32.GetGUIThreadInfo.restype = wintypes.BOOL
    u32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    u32.ClientToScreen.restype = wintypes.BOOL
    u32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    u32.GetCursorPos.restype = wintypes.BOOL
    u32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    u32.MonitorFromWindow.restype = wintypes.HMONITOR
    u32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    u32.MonitorFromPoint.restype = wintypes.HMONITOR
    u32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    u32.GetMonitorInfoW.restype = wintypes.BOOL
    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL
    u32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint,
    ]
    u32.SetWindowPos.restype = wintypes.BOOL
    _win32_user32._u32 = u32
    return u32


def _enable_dpi_awareness():
    """Per-Monitor DPI v2 so Win32 monitor/window rects share physical pixels."""
    try:
        u32 = ctypes.windll.user32
        u32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _target_monitor_work_area(exclude_hwnd=0):
    """Return (left, top, right, bottom) work area of the active window's
    monitor (preferring a valid text caret if present, falling back to cursor)."""
    from ctypes import wintypes

    u32 = _win32_user32()
    MONITOR_DEFAULTTONEAREST = 2
    hmon = None
    fg = u32.GetForegroundWindow()
    if fg and fg != exclude_hwnd:
        pid = wintypes.DWORD()
        tid = u32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
        if tid:
            gui = _GUITHREADINFO()
            gui.cbSize = ctypes.sizeof(_GUITHREADINFO)
            if u32.GetGUIThreadInfo(tid, ctypes.byref(gui)) and gui.hwndCaret:
                cl, ct, cr, cb = gui.rcCaret
                if cr > cl or cb > ct:
                    pt = wintypes.POINT((cl + cr) // 2, (ct + cb) // 2)
                    if u32.ClientToScreen(gui.hwndCaret, ctypes.byref(pt)):
                        hmon = u32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
        if not hmon:
            hmon = u32.MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST)
    if not hmon:
        pt = wintypes.POINT()
        if u32.GetCursorPos(ctypes.byref(pt)):
            hmon = u32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
    if not hmon:
        return None
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(_MONITORINFO)
    if not u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        return None
    return tuple(mi.rcWork)


class Badge:
    """Small always-on-top status window that never takes focus."""

    COLORS = {
        "off": ("#3a3a3a", "#bdbdbd"),
        "idle": ("#1f5130", "#9ae6b4"),
        "speech": ("#7a1f1f", "#ffd0d0"),
        "work": ("#7a5a1f", "#ffe9b0"),
        "error": ("#7a1f1f", "#ffd0d0"),
        "fade": ("#2e3138", "#8b93a7"),
    }

    def __init__(self):
        _enable_dpi_awareness()
        self.root = tk.Tk()
        self.root.withdraw()
        self.win = tk.Toplevel(self.root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.92)
        self.label = tk.Label(
            self.win, text="", font=("Segoe UI", 11, "bold"),
            padx=14, pady=7, bg="#3a3a3a", fg="#bdbdbd",
        )
        self.label.pack()
        self.win.update_idletasks()
        self._no_activate()
        self.win.withdraw()

    def _hwnd(self):
        hwnd = self.win.winfo_id()
        parent = _win32_user32().GetParent(hwnd)
        return parent if parent else hwnd

    def _no_activate(self):
        """WS_EX_NOACTIVATE - the badge must never steal keyboard focus."""
        try:
            hwnd = self._hwnd()
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOOLWINDOW = 0x00000080
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE,
                style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        except Exception as exc:
            log("WARNING no_activate: %s" % exc)

    def _place(self):
        self.win.update_idletasks()
        try:
            from ctypes import wintypes
            hwnd = self._hwnd()
            area = _target_monitor_work_area(exclude_hwnd=hwnd)
            if area is not None:
                left, top, right, bottom = area
                u32 = _win32_user32()
                wr = wintypes.RECT()
                if u32.GetWindowRect(hwnd, ctypes.byref(wr)):
                    w = wr.right - wr.left
                    h = wr.bottom - wr.top
                else:
                    w = self.win.winfo_width()
                    h = self.win.winfo_height()
                x = max(left, right - w - 24)
                y = max(top, bottom - h - 24)
                HWND_TOPMOST = ctypes.c_void_p(-1)
                SWP_NOSIZE = 0x0001
                SWP_NOACTIVATE = 0x0010
                SWP_SHOWWINDOW = 0x0040
                u32.SetWindowPos(hwnd, HWND_TOPMOST, x, y, 0, 0,
                                 SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW)
                return
        except Exception as exc:
            log("WARNING badge placement: %s" % exc)
        sw = self.win.winfo_screenwidth()
        sh = self.win.winfo_screenheight()
        w = self.win.winfo_width()
        h = self.win.winfo_height()
        self.win.geometry("+%d+%d" % (sw - w - 24, sh - h - 90))

    def _apply(self, state, text, visible, alpha=None):
        try:
            bg, fg = self.COLORS.get(state, self.COLORS["idle"])
            self.label.configure(text=text, bg=bg, fg=fg)
            self.win.configure(bg=bg)
            self.win.attributes("-alpha", 0.92 if alpha is None
                                else max(0.15, min(0.92, alpha)))
            if visible:
                self.win.deiconify()
                self.win.attributes("-topmost", True)
                self._place()
            else:
                self.win.withdraw()
        except Exception:
            pass

    def set(self, state, text, visible=True, alpha=None):
        try:
            self.root.after(0, self._apply, state, text, visible, alpha)
        except Exception:
            pass

    def hide(self):
        self.set("off", "", False)

    def run(self):
        self.root.mainloop()


def ui(state, text, visible=True, alpha=None):
    if _ui is not None:
        _ui.set(state, text, visible, alpha)
    if state in ("idle", "speech", "work", "error", "fade", "off"):
        _tray_set_state(state if visible else "off")


def get_api_key():
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if key and not key.startswith("PASTE"):
        return key
    if KEY_FILE.exists():
        for raw in KEY_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                return line
    return ""


def wav_bytes(audio):
    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


def _headers():
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("no OpenRouter API key")
    return {"Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "X-Title": "Ukrainian Voice Typing"}


def _make_session():
    """One reused connection instead of a fresh TLS handshake per phrase.
    Measured on 6 real phrases: 1.34s -> 0.55s median. The single largest
    speed win in this whole program."""
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=4,
                                            pool_maxsize=8, max_retries=0)
    s.mount("https://", adapter)
    return s


_session = _make_session()


def _post(url, payload):
    resp = _session.post(url, headers=_headers(), json=payload, timeout=90)
    if resp.status_code >= 400:
        raise RuntimeError("HTTP %s: %s" % (resp.status_code, resp.text[:300]))
    return resp.json()


def _post_hedged(url, payload, alt_payload=None):
    """Send the request; if it is still silent after HEDGE_AFTER seconds,
    send a second one in parallel - routed to the OTHER provider - and use
    whichever answers first. A duplicate costs a fraction of a cent; a 20
    second stall costs the whole point of dictating."""
    if HEDGE_AFTER <= 0:
        return _post(url, payload)
    done = threading.Event()
    box = {}
    state = {"launched": 1, "failed": 0}
    lock = threading.Lock()

    def attempt(tag):
        try:
            body = alt_payload if (tag == "hedge" and alt_payload) else payload
            data = _post(url, body)
            with lock:
                if "data" not in box:
                    box["data"] = data
                    box["tag"] = tag
            done.set()
        except Exception as exc:
            with lock:
                box.setdefault("exc", exc)
                state["failed"] += 1
                if state["failed"] >= state["launched"]:
                    done.set()

    threading.Thread(target=attempt, args=("first",), daemon=True).start()
    if not done.wait(HEDGE_AFTER):
        with lock:
            state["launched"] += 1
        log("slow provider (>%.1fs) - sending a parallel duplicate" % HEDGE_AFTER)
        threading.Thread(target=attempt, args=("hedge",), daemon=True).start()
    if not done.wait(95):
        raise RuntimeError("no answer from the API")
    if "data" in box:
        return box["data"]
    raise box.get("exc") or RuntimeError("request failed")


def _norm_lang(value):
    v = (value or "").strip().lower()
    return LANG_MAP.get(v, v)


def transcribe_stt(data):
    """Dedicated ASR model - structurally unable to invent or translate.

    With LANGUAGE empty the model detects the language of each phrase on its
    own, so Russian stays Russian and Ukrainian stays Ukrainian. If it lands
    on a language Alex never dictates in, the phrase is redone once as
    FALLBACK_LANG."""
    forced = _forced_lang[0]
    payload = {
        "model": STT_MODEL,
        "input_audio": {"data": base64.b64encode(data).decode("utf-8"),
                        "format": "wav"},
        "temperature": 0,
        "response_format": "verbose_json",
    }
    # Порядок DeepInfra/Groq має сенс лише для whisper - інші моделі
    # обслуговує один постачальник.
    if PROVIDER_ORDER and "whisper" in STT_MODEL:
        payload["provider"] = {"order": PROVIDER_ORDER,
                               "allow_fallbacks": True}
    if forced:
        payload["language"] = forced
    alt = None
    if STT_RESERVE and STT_RESERVE != STT_MODEL:
        alt = dict(payload)
        alt["model"] = STT_RESERVE
        alt.pop("provider", None)
    elif len(PROVIDER_ORDER) > 1 and "whisper" in STT_MODEL:
        alt = dict(payload)
        alt["provider"] = {"order": list(reversed(PROVIDER_ORDER)),
                           "allow_fallbacks": True}
    result = _post_hedged(STT_URL, payload, alt)
    text = (result.get("text") or "").strip()
    detected = _norm_lang(result.get("language"))
    if not forced and ALLOWED_LANGS and detected \
            and detected not in ALLOWED_LANGS:
        log("language %r is outside %s - redoing as %s"
            % (detected, sorted(ALLOWED_LANGS), FALLBACK_LANG))
        payload["language"] = FALLBACK_LANG
        result = _post_hedged(STT_URL, payload, alt)
        text = (result.get("text") or "").strip()
        detected = FALLBACK_LANG
    _last_lang[0] = detected or "?"
    return text


def transcribe_chat(data):
    payload = {
        "model": CHAT_MODEL,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": TRANSCRIBE_PROMPT},
                {"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(data).decode("utf-8"),
                    "format": "wav"}},
            ],
        }],
    }
    return (_post(CHAT_URL, payload)["choices"][0]["message"]["content"]
            or "").strip()


# ---------------------------------------------------------------- local ---
# Parakeet TDT 0.6B v3 через onnxruntime, лише CPU (відеокарта AMD, CUDA
# немає). Модель вантажиться один раз у фоні при старті (~2 с); поки її
# нема - фрази йдуть у хмару. Розпізнавання серіалізоване через lock: при
# 0.16 с на фразу паралелити нема сенсу, а два прогони одночасно лише
# б'ються за ті самі ядра.
_local = {"model": None, "backend": None, "error": None, "lock": threading.Lock()}
_last_engine = ["cloud"]


def _sherpa_pick_file(model_dir, stem):
    if LOCAL_QUANT == "int8":
        cand = model_dir / ("%s.int8.onnx" % stem)
        if cand.exists():
            return str(cand)
    cand = model_dir / ("%s.onnx" % stem)
    if cand.exists():
        return str(cand)
    cand = model_dir / ("%s.int8.onnx" % stem)
    if cand.exists():
        return str(cand)
    raise FileNotFoundError("Missing %s(.int8).onnx in %s" % (stem, model_dir))


_local_load_lock = threading.Lock()
_local_unload_timer = [None]
_local_gen = [0]


def _cancel_local_unload():
    t = _local_unload_timer[0]
    _local_unload_timer[0] = None
    if t is not None:
        try:
            t.cancel()
        except Exception:
            pass


def _ensure_local_loaded():
    if _local["model"] is not None:
        return True
    with _local_load_lock:
        if _local["model"] is not None:
            return True
        _local["error"] = None
        _load_local_model()
        return _local["model"] is not None


def _unload_local_model(expected_gen):
    with _local_load_lock:
        if _active or _local_gen[0] != expected_gen:
            return
        if _local["model"] is None:
            return
        before = _fmt_mem()
        with _local["lock"]:
            _local["model"] = None
            _local["error"] = None
        gc.collect()
        log("local model unloaded (on-demand): %s -> %s" % (before, _fmt_mem()))


def _precache_local_model_files():
    """Read local model files once into the OS standby file cache."""
    if _local["model"] is not None or _active or LOCAL_BACKEND != "sherpa":
        return
    t0 = time.time()
    total_bytes = 0
    try:
        model_dir = Path(LOCAL_MODEL)
        if not model_dir.is_absolute():
            model_dir = BASE_DIR / model_dir
        files = [
            Path(_sherpa_pick_file(model_dir, "encoder")),
            Path(_sherpa_pick_file(model_dir, "decoder")),
            Path(_sherpa_pick_file(model_dir, "joiner")),
            model_dir / "tokens.txt",
        ]
        buf = bytearray(4 * 1024 * 1024)
        mv = memoryview(buf)
        for p in files:
            if not p.exists():
                continue
            with open(p, "rb") as fh:
                while True:
                    if _active or _local["model"] is not None:
                        return
                    n = fh.readinto(buf)
                    if not n:
                        break
                    total_bytes += n
        del mv, buf
        log("local model precached (os cache): %.0f MB in %.2f s (%s)"
            % (total_bytes / (1024.0 * 1024.0), time.time() - t0, _fmt_mem()))
    except Exception as exc:
        log("WARNING local model precache failed: %s" % exc)


def _schedule_local_unload():
    if not LOCAL_ON_DEMAND:
        return
    _cancel_local_unload()
    gen = _local_gen[0]
    delay = max(0.0, float(LOCAL_UNLOAD_DELAY))
    if delay <= 0.0:
        threading.Thread(target=_unload_local_model, args=(gen,), daemon=True).start()
        return
    t = threading.Timer(delay, _unload_local_model, args=(gen,))
    t.daemon = True
    _local_unload_timer[0] = t
    t.start()


def _load_local_model():
    t0 = time.time()
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        if LOCAL_BACKEND == "sherpa":
            import sherpa_onnx
            model_dir = Path(LOCAL_MODEL)
            if not model_dir.is_absolute():
                model_dir = BASE_DIR / model_dir
            tokens_path = model_dir / "tokens.txt"
            if not tokens_path.exists():
                raise FileNotFoundError("Missing tokens.txt in %s" % model_dir)
            model = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=_sherpa_pick_file(model_dir, "encoder"),
                decoder=_sherpa_pick_file(model_dir, "decoder"),
                joiner=_sherpa_pick_file(model_dir, "joiner"),
                tokens=str(tokens_path),
                num_threads=LOCAL_THREADS,
                sample_rate=SAMPLE_RATE,
                decoding_method="greedy_search",
                model_type="nemo_transducer",
                provider="cpu",
            )
            # Прогрів: перший виклик завжди довший, хай він буде не на живій фразі.
            stream = model.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.zeros(SAMPLE_RATE, dtype=np.float32))
            model.decode_stream(stream)
            _local["backend"] = "sherpa"
            _local["model"] = model
            log("local model ready (sherpa): %s (%s, %d threads) in %.1f s (%s)"
                % (LOCAL_MODEL, LOCAL_QUANT, LOCAL_THREADS, time.time() - t0, _fmt_mem()))
            return
        if LOCAL_BACKEND != "onnx-asr":
            raise ValueError("Unknown LOCAL_BACKEND=%r (expected 'onnx-asr' or 'sherpa')"
                             % LOCAL_BACKEND)
        os.environ.setdefault("HF_HOME", str(MODELS_DIR))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        import onnxruntime as ort
        import onnx_asr
        so = ort.SessionOptions()
        so.intra_op_num_threads = LOCAL_THREADS
        so.inter_op_num_threads = 1
        model = onnx_asr.load_model(LOCAL_MODEL, quantization=LOCAL_QUANT,
                                    sess_options=so)
        # Прогрів: перший виклик завжди довший, хай він буде не на живій фразі.
        model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32),
                        sample_rate=SAMPLE_RATE)
        _local["backend"] = "onnx-asr"
        _local["model"] = model
        log("local model ready: %s (%s, %d threads) in %.1f s (%s)"
            % (LOCAL_MODEL, LOCAL_QUANT, LOCAL_THREADS, time.time() - t0, _fmt_mem()))
    except Exception as exc:
        _local["error"] = exc
        log("ERROR local model failed to load: %s" % exc)
        log(traceback.format_exc().rstrip())
        if LOCAL_FALLBACK:
            log("all phrases will go to the cloud (%s)" % STT_MODEL)
            ui("show", "локальна модель не завантажилась - працюю через хмару",
               True)
            threading.Timer(4.0, lambda: _ui and _ui.hide()).start()


def _warmup_local_model(reason, quiet_if_healthy=False):
    """Run a tiny silent inference to touch model pages and pull them back into RAM."""
    model = _local["model"]
    if model is None:
        return False
    if not _local["lock"].acquire(blocking=False):
        log("warmup[%s]: skipped (model busy)" % reason)
        return False
    ws_before, pm_before = _mem_info()
    t0 = time.time()
    try:
        zeros = np.zeros(SAMPLE_RATE, dtype=np.float32)
        if _local["backend"] == "sherpa":
            stream = model.create_stream()
            stream.accept_waveform(SAMPLE_RATE, zeros)
            model.decode_stream(stream)
        else:
            model.recognize(zeros, sample_rate=SAMPLE_RATE)
        took = time.time() - t0
        ws_after, pm_after = _mem_info()
        if quiet_if_healthy and ws_before is not None and ws_after is not None \
                and ws_before >= 400.0 and abs(ws_after - ws_before) < 100.0:
            return True
        if ws_before is not None and ws_after is not None:
            log("warmup[%s]: done in %.2fs (WS %.1fMB -> %.1fMB, PM %.1fMB)"
                % (reason, took, ws_before, ws_after, pm_after))
        else:
            log("warmup[%s]: done in %.2fs" % (reason, took))
        return True
    except Exception as exc:
        log("WARNING warmup[%s]: failed: %s" % (reason, exc))
        return False
    finally:
        _local["lock"].release()


def _guess_lang(text):
    """Parakeet не повідомляє мову. Для плашки і для lower_first достатньо
    грубої оцінки за літерами."""
    if re.search(r"[іїєґІЇЄҐ]", text):
        return "uk"
    if re.search(r"[ыэъёЫЭЪЁ]", text):
        return "ru"
    if re.search(r"[А-Яа-я]", text):
        # Українське речення майже завжди має і/ї/є; кирилиця з "и" без них
        # на 4+ словах - це російська.
        if re.search(r"[иИ]", text) and len(text.split()) >= 4:
            return "ru"
        return "uk/ru"
    low = text.lower()
    if re.search(r"[äöüß]", low) or re.search(
            r"\b(und|ich|nicht|ist|das|die|der|wir|mit|für)\b", low):
        return "de"
    if re.search(r"[A-Za-z]", text):
        return "en"
    return "?"


def clean_local(text):
    if not text:
        return text
    t = _FILLER_RX.sub("", text)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,")
    if t and t != text.strip():
        # Після вирізаного "Е-е" на початку речення - велика літера.
        t = t[0].upper() + t[1:]
        t = re.sub(r"([.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), t)
    return t


def transcribe_local(data):
    model = _local["model"]
    if model is None and LOCAL_ON_DEMAND:
        _ensure_local_loaded()
        model = _local["model"]
    if model is None:
        raise RuntimeError(_local["error"] or "model still loading")
    with wave.open(io.BytesIO(data)) as wf:
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if SHORT_PAD_SEC > 0 and (len(audio) / float(sr)) < 1.8:
        pad = np.zeros(int(SHORT_PAD_SEC * sr), dtype=np.float32)
        audio = np.concatenate([pad, audio, pad])
    with _local["lock"]:
        if _local["backend"] == "sherpa":
            stream = model.create_stream()
            stream.accept_waveform(sr, audio)
            model.decode_stream(stream)
            text = (stream.result.text or "").strip()
        else:
            text = (model.recognize(audio, sample_rate=sr) or "").strip()
    text = clean_local(text)
    _last_lang[0] = _guess_lang(text)
    return text


def transcribe(data):
    try:
        LAST_WAV.write_bytes(data)
    except Exception:
        pass
    if ENGINE == "chat":
        _last_engine[0] = "chat"
        return transcribe_chat(data)
    if ENGINE == "local":
        # Примусова мова (Ctrl+Alt+L) локальній моделі недоступна -
        # такі фрази свідомо йдуть у хмару. Це і є шлях для німецької.
        if not _forced_lang[0]:
            try:
                text = transcribe_local(data)
                _last_engine[0] = "local"
                return text
            except Exception as exc:
                if not LOCAL_FALLBACK:
                    raise
                log("local engine failed (%s) - cloud fallback" % exc)
        _last_engine[0] = "cloud"
        return clean_cloud(transcribe_stt(data))
    # ENGINE=stt: хмара основна (якість), локальна - страховка без інтернету.
    try:
        _last_engine[0] = "cloud"
        return clean_cloud(transcribe_stt(data))
    except Exception as exc:
        if not (LOCAL_FALLBACK and _local["model"] is not None):
            raise
        log("cloud failed (%s) - local fallback" % exc)
        _last_engine[0] = "local"
        return transcribe_local(data)


# Scribe вставляє теги подій і "э-э"/"е-е". Модель не вимикає це через
# OpenRouter, тож чистимо тут. Обірвані слова ("нужда--") не чіпаємо.
_TAG_RX = re.compile(r"[\[\(\*][^\]\)\*]{1,40}[\]\)\*]")
_FILLER_RX = re.compile(
    # Видаляємо: "э", "ээ", "э-э-э", "а-а", "ааа", "у-у", "ууу", "е-е",
    # "о-о", "м-м", "мм", "эм", "ем", uh/um/hmm.
    # НЕ чіпаємо одиночні "а", "у", "о", "е", "є" - це справжні слова
    # ("а потім", "у нас", "о п'ятій").
    r"(?<![\w-])(?:[Ээ]+(?:-[Ээ]+)*"
    r"|([АаУуОоМмЫы])(?:-?\1)+"
    # "е" лише через дефіс: "ее" без дефіса - це російське "её".
    r"|[Ее](?:-[Ее])+"
    r"|[Ээ]м+|[Uu]h+|[Uu]m+|[Hh]mm+)(?![\w-])[,.…!?]*\s*",
    re.IGNORECASE)


def clean_cloud(text):
    if not text:
        return text
    t = _TAG_RX.sub("", text)
    t = _FILLER_RX.sub("", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,")
    if t.count('"') % 2:
        t = t.replace('"', "")
    t = t.strip("«»").strip()
    if t and t != text.strip():
        # Після вирізаного "Э-э," речення має починатися з великої.
        t = t[0].upper() + t[1:]
        t = re.sub(r"([.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), t)
    # Scribe не ставить крапку в кінці - ставимо, як інші моделі.
    if t and t[-1].isalnum():
        t += "."
    return t


def _clipboard_owner():
    """Яка програма зараз тримає буфер обміну - для діагностики в лозі."""
    try:
        import ctypes
        from ctypes import wintypes
        u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
        hwnd = u32.GetOpenClipboardWindow() or u32.GetClipboardOwner()
        if not hwnd:
            return "unknown"
        pid = wintypes.DWORD()
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        h = k32.OpenProcess(0x1000, False, pid.value)
        buf = ctypes.create_unicode_buffer(260)
        size = wintypes.DWORD(260)
        name = "pid %d" % pid.value
        if h:
            if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                name = buf.value.rsplit("\\", 1)[-1]
            k32.CloseHandle(h)
        return name
    except Exception as exc:
        return "? (%s)" % exc


def paste(text):
    _pasting.set()
    try:
        # Відновлюємо старий буфер лише якщо там був ТЕКСТ. pyperclip бачить
        # тільки текст: якщо в буфері скріншот (Snipping Tool), paste() дасть
        # порожньо, і copy(old) затре картинку. 09.11 через це губилися скріншоти.
        try:
            old = pyperclip.paste()
            if not old:
                old = None
        except Exception:
            old = None
        # Знімаємо лише ті модифікатори, які справді натиснуті: сліпий
        # release("alt") шле синтетичний Alt key-up і вмикає KeyTips
        # (підказки з літерами) на стрічці Outlook/Office, перехоплюючи фокус.
        _u32 = ctypes.windll.user32
        _mod_vks = (
            ("ctrl", (0xA2, 0xA3)),
            ("alt", (0xA4, 0xA5)),
            ("shift", (0xA0, 0xA1)),
            ("windows", (0x5B, 0x5C)),
        )
        for mod, vks in _mod_vks:
            if any(_u32.GetAsyncKeyState(vk) & 0x8000 for vk in vks):
                try:
                    keyboard.release(mod)
                except Exception:
                    pass
        # Буфер обміну в Windows - спільний ресурс: поки інша програма
        # (скріншот, Telegram, браузер) його тримає, OpenClipboard падає.
        # 13.09 так втратилося 5 фраз поспіль. 09.11: 8 спроб за 0.4 с - це
        # шторм OpenClipboard, який сам конфліктує зі Snipping Tool; тепер
        # 3 спроби з паузою 0.15 с (той самий ~0.45 с вікно, у 3 рази менше ударів).
        last_exc = None
        for attempt in range(3):
            try:
                pyperclip.copy(text)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(0.15)
        if last_exc is not None:
            # 19.11: при активному копіюванні буфер зайнятий іншою програмою,
            # фрази губилися (8 за день). Тепер друкуємо текст напряму
            # (Unicode SendInput) - буфер не потрібен, фраза не губиться.
            log("clipboard busy (held by %s) - typing directly"
                % _clipboard_owner())
            keyboard.write(text, delay=0.002)
            old = None
            return
        time.sleep(PASTE_DELAY)
        keyboard.send("ctrl+v")
        time.sleep(PASTE_DELAY * 2)
        if old is not None:
            try:
                pyperclip.copy(old)
            except Exception:
                pass
    finally:
        time.sleep(PASTE_DELAY)
        _pasting.clear()


def _load_replacements():
    """Словник власних назв: моделі нестабільні на брендах, а локальна
    заміна коштує нуль мілісекунд і нуль центів."""
    pairs = []
    if not REPL_FILE.exists():
        return pairs
    try:
        for raw in REPL_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            pat, rep = line.split("=", 1)
            pat, rep = pat.strip(), rep.strip()
            if not pat:
                continue
            # Між словами правила модель може поставити будь-що:
            # "Конфиг-эксперт. Точка Энерджи." - тому пробіл у правилі
            # означає "пробіли, крапки, коми або дефіси".
            words = [re.escape(w) for w in re.split(r"[\s\-]+", pat) if w]
            body = r"[\s.,\-–]+".join(words)
            rx = re.compile(r"(?<!\w)" + body + r"(?!\w)",
                            re.IGNORECASE | re.UNICODE)
            pairs.append((rx, rep))
    except Exception as exc:
        log("WARNING replacements.txt: %s" % exc)
    # Довші правила застосовуються першими: інакше "пайлон" спрацює
    # раніше за "пайлон тех" і залишить хвіст "тех".
    pairs.sort(key=lambda p: -len(p[0].pattern))
    return pairs


REPLACEMENTS = _load_replacements()


def fix_terms(text):
    for rx, rep in REPLACEMENTS:
        text = rx.sub(rep, text)
    return text


def is_filler(text, dur, peak):
    """A lone stock phrase on a short/quiet segment is a hallucination,
    not speech. Real deliberate 'Дякую' is louder and rarely alone."""
    clean = text.strip().strip('"«»').lower()
    # Whisper позначає немовні звуки як *breath*, *ahem*, [music], (кашель).
    # Це не текст, а ремарка субтитрів - ніколи не вставляти.
    if re.fullmatch(r"[\*\[\(][^\*\]\)]{1,40}[\*\]\)][\.\s]*", clean):
        return True
    if clean.rstrip(".!…") in ("продолжение следует", "продовження далі",
                               "to be continued", "fortsetzung folgt"):
        return True
    if clean not in FILLERS:
        return False
    # Поріг гучності теж відносний: при тихому мікрофоні фіксовані 0.07
    # вбивали справжні короткі слова ("Так", "Да").
    return dur < 2.0 or peak < 0.55 * _peak_ref[0]


_audio_lock = threading.Lock()
_active_input_name = [""]
_vad = {"obj": None, "mode": "rms", "error": None, "lock": threading.Lock()}


def _refresh_portaudio():
    """Re-initialize PortAudio while idle so newly connected USB/BT mics appear."""
    with _state_lock:
        if _active:
            return False
    try:
        sd._terminate()
        sd._initialize()
        return True
    except Exception as exc:
        log("WARNING audio refresh failed: %s" % exc)
        return False


def _default_hostapi_index():
    try:
        default_in = sd.default.device[0]
        if default_in is not None and default_in >= 0:
            return sd.query_devices(default_in)["hostapi"]
    except Exception:
        pass
    try:
        return sd.default.hostapi
    except Exception:
        return 0


def _list_input_devices(refresh=False):
    """Return deduplicated list of (index, name, is_default) input devices."""
    if refresh and not _active:
        _refresh_portaudio()
    result = []
    try:
        default_in = sd.default.device[0]
        host_idx = _default_hostapi_index()
        devices = sd.query_devices()
        seen = set()
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) <= 0:
                continue
            if d.get("hostapi") != host_idx:
                continue
            name = (d.get("name") or "").strip()
            if not name or name.lower().startswith("microsoft sound mapper"):
                continue
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            result.append((i, name, i == default_in))
    except Exception as exc:
        log("WARNING list_input_devices failed: %s" % exc)
    return result


def _resolve_input_device(refresh=False):
    """Return (device_index_or_None, display_name, fell_back_to_default)."""
    if refresh and not _active:
        _refresh_portaudio()
    try:
        default_info = sd.query_devices(kind="input")
        default_name = (default_info.get("name") or "default").strip()
    except Exception as exc:
        return None, "unknown (%s)" % exc, False
    want = INPUT_DEVICE.strip()
    if not want:
        return None, default_name, False
    devices = _list_input_devices(refresh=False)
    want_low = want.lower()
    for idx, name, _ in devices:
        if name.lower() == want_low:
            return idx, name, False
    for idx, name, _ in devices:
        if want_low in name.lower():
            return idx, name, False
    # Fallback search across all host APIs if the preferred one didn't match.
    try:
        for idx, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0:
                name = (d.get("name") or "").strip()
                if want_low == name.lower() or want_low in name.lower():
                    return idx, name, False
    except Exception:
        pass
    log("WARNING input device %r not found - falling back to system default (%s)"
        % (want, default_name))
    return None, default_name, True


def _load_silero_vad():
    """Load Silero VAD through sherpa-onnx. Falls back cleanly to RMS on error."""
    with _vad["lock"]:
        if VAD_MODE != "silero":
            _vad["obj"] = None
            _vad["mode"] = "rms"
            _vad["error"] = None
            log("VAD mode: rms")
            return False
        try:
            import sherpa_onnx as so
            model_path = Path(VAD_MODEL)
            if not model_path.is_absolute():
                model_path = BASE_DIR / model_path
            if not model_path.exists():
                raise FileNotFoundError("Missing VAD model: %s" % model_path)
            cfg_v = so.VadModelConfig()
            cfg_v.silero_vad.model = str(model_path)
            cfg_v.silero_vad.threshold = max(0.05, min(0.95, float(VAD_THRESHOLD)))
            cfg_v.silero_vad.min_speech_duration = max(0.05, float(VAD_MIN_SPEECH))
            cfg_v.silero_vad.min_silence_duration = max(0.15, float(SILENCE_TAIL))
            cfg_v.silero_vad.max_speech_duration = float(MAX_PHRASE)
            cfg_v.silero_vad.window_size = BLOCK
            cfg_v.sample_rate = SAMPLE_RATE
            cfg_v.num_threads = 1
            cfg_v.provider = "cpu"
            if not cfg_v.validate():
                raise ValueError("Invalid Silero VAD config")
            detector = so.VoiceActivityDetector(cfg_v, buffer_size_in_seconds=35)
            _vad["obj"] = detector
            _vad["mode"] = "silero"
            _vad["error"] = None
            log("VAD ready (silero): %s (thr=%.2f, min_speech=%.2fs, min_silence=%.2fs)"
                % (VAD_MODEL, cfg_v.silero_vad.threshold,
                   cfg_v.silero_vad.min_speech_duration,
                   cfg_v.silero_vad.min_silence_duration))
            return True
        except Exception as exc:
            _vad["obj"] = None
            _vad["mode"] = "rms"
            _vad["error"] = str(exc)
            log("WARNING Silero VAD failed (%s) - falling back to rms" % exc)
            return False


def archive(data, text):
    """Keep the last phrases as WAV so models can be compared on real voice."""
    if not ARCHIVE_PHRASES:
        return
    try:
        d = BASE_DIR / "phrases"
        d.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        (d / ("%s.wav" % stamp)).write_bytes(data)
        with open(d / "index.txt", "a", encoding="utf-8") as fh:
            fh.write("%s.wav\t%s\n" % (stamp, text))
        old = sorted(d.glob("*.wav"), key=lambda p: p.stat().st_mtime)[:-40]
        for f in old:
            f.unlink(missing_ok=True)
    except Exception:
        pass


def audio_callback(indata, frames, time_info, status):
    if status:
        _cb_stats["flags"] += 1
    if _active or _starting:
        _cb_stats["frames"] += frames
        _audio_q.put(indata[:, 0].copy())


def join_previous(text):
    """Прибираємо крапку в кінці і робимо наступне слово малою літерою -
    бо це продовження думки, а не нове речення. Крапка з комою, знаки
    питання й оклику лишаються: вони змістовні."""
    text = text.rstrip()
    if text.endswith((".", "…")) and not text.endswith(("...", "!.", "?.")):
        text = text[:-1].rstrip()
    return text


def lower_first(text):
    """'Ми можемо' -> 'ми можемо', але 'Victron' і 'MPPT' не чіпаємо."""
    m = re.match(r"^(\w+)", text, re.UNICODE)
    if not m:
        return text
    word = m.group(1)
    if not word[0].isupper() or not word[1:].islower():
        return text
    if not re.match(r"^[А-Яа-яІіЇїЄєҐґЁё]", word):
        return text
    return word[0].lower() + text[1:]


def _do_transcribe(item):
    audio, dur, peak, voiced_sec, seq, cut_at = item
    gain = min(TARGET_PEAK / peak, MAX_GAIN) if peak > 0 else 1.0
    loud = np.clip(audio * gain, -1.0, 1.0)
    data = wav_bytes(loud)
    t0 = time.time()
    text = transcribe(data)
    took = time.time() - t0
    log("phrase %.1fs peak=%.4f gain=x%.1f %s=%.2fs lang=%s -> %s"
        % (dur, peak, gain, _last_engine[0], took, _last_lang[0],
           _log_text_preview(text)))
    _stats["ok"] += 1
    _stats["took"].append(took)
    _stats["peak"].append(peak)
    _peak_ref[0] = 0.9 * _peak_ref[0] + 0.1 * peak
    # Мікрофон став тихим - попередити вголос, а не мовчки гризти слова.
    # Один раз за сесію: 13.09 з порогом 0.05 попередження сипалося щохвилини,
    # хоча розпізнавання йшло нормально. Нормальний пік цього мікрофона на
    # 100% рівня входу - 0.03-0.08; справжня біда починається нижче 0.03.
    if peak < 0.03:
        _quiet_run[0] += 1
        if _quiet_run[0] == 3:
            log("WARNING: mic level is low (peak %.4f) - check Windows "
                "input volume for the microphone" % peak)
            ui("show", "тихий мікрофон - перевірте рівень входу", True)
    elif _quiet_run[0] < 3:
        _quiet_run[0] = 0
    if text and _last_engine[0] != "local" and is_filler(text, dur, peak):
        log("drop: filler hallucination %s (%.1fs peak=%.4f)"
            % (repr(text) if LOG_TEXT else _log_text_preview(text), dur, peak))
        return None, None, seq, cut_at
    if text:
        fixed = fix_terms(text)
        if fixed != text:
            if LOG_TEXT:
                log("terms: %r -> %r" % (text, fixed))
            else:
                log("terms: replaced (%d -> %d chars)" % (len(text), len(fixed)))
            text = fixed
        if NUMBERS and _numwords is not None:
            try:
                digits = _numwords.convert(text)
            except Exception as exc:
                log("numbers: error %s" % exc)
                digits = text
            if digits != text:
                if LOG_TEXT:
                    log("numbers: %r -> %r" % (text, digits))
                else:
                    log("numbers: converted (%d -> %d chars)" % (len(text), len(digits)))
                text = digits
                # Другий прохід словника - для назв із цифрами, які з'являються
                # лише після перетворення: "Avante 99" -> "Avante99".
                again = fix_terms(text)
                if again != text:
                    if LOG_TEXT:
                        log("terms: %r -> %r" % (text, again))
                    else:
                        log("terms: replaced (%d -> %d chars)" % (len(text), len(again)))
                    text = again
    return text, data, seq, cut_at


def dispatcher_worker():
    """Sends phrases to the API in parallel - network waits overlap.
    Optionally holds very short phrases briefly to merge with the next one
    before recognition so the model has more context."""
    pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL,
                              thread_name_prefix="stt")
    pending = None

    def _submit(item):
        ui("work", "... розпізнаю")
        _out_q.put(pool.submit(_do_transcribe, item))

    def _merge(a, b):
        a_aud, a_dur, a_peak, a_vs, a_seq, a_cut = a
        b_aud, b_dur, b_peak, b_vs, b_seq, b_cut = b
        gap = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
        merged = np.concatenate([a_aud.astype(np.float32, copy=False), gap,
                                 b_aud.astype(np.float32, copy=False)])
        m_dur = len(merged) / float(SAMPLE_RATE)
        log("merge: %.2fs + %.2fs -> %.2fs" % (a_dur, b_dur, m_dur))
        return (merged, m_dur, max(a_peak, b_peak), a_vs + b_vs, b_seq, b_cut)

    while True:
        if pending is not None:
            try:
                nxt = _tx_q.get(timeout=max(0.05, SHORT_HOLD_SEC))
            except queue.Empty:
                _submit(pending)
                pending = None
                continue
            if nxt is None:
                _submit(pending)
                pending = None
                _out_q.put(None)
                continue
            combined = _merge(pending, nxt)
            pending = None
            _submit(combined)
            continue

        item = _tx_q.get()
        if item is None:
            _out_q.put(None)
            continue
        dur = item[1]
        if SHORT_MERGE_SEC > 0 and SHORT_HOLD_SEC > 0 and dur < SHORT_MERGE_SEC:
            pending = item
            continue
        _submit(item)


def paster_worker():
    """Pastes results strictly in the order the phrases were spoken."""
    first = True
    joining = [False]   # попередню фразу лишили без крапки
    last_paste_ts = 0.0
    last_paste_end = ""
    session_gap_sec = 15.0
    while True:
        fut = _out_q.get()
        if fut is None:
            first = True
            joining[0] = False
            continue
        try:
            text, data, seq, cut_at = fut.result()
            # Чекаємо, поки стане ясно: пауза на подумати чи кінець речення.
            # Розпізнавання вже відбулося, тож зазвичай чекати нема чого.
            wait = cut_at + JOIN_WINDOW - time.time()
            if wait > 0:
                time.sleep(min(wait, JOIN_WINDOW))
            with _cont_lock:
                continues = _cont.pop(seq, False)
            if text:
                if joining[0]:
                    text = lower_first(text)
                if continues:
                    text = join_previous(text)
                archive(data, text)
                # "P" + пауза + "дробь 16" -> "P/16", а не "P /16".
                # Між двома швидкими сесіями диктування ставимо пробіл,
                # щоб не склеювалося "працює.Щойно".
                recently_pasted = (
                    last_paste_ts > 0.0
                    and (time.time() - last_paste_ts) < session_gap_sec
                    and bool(last_paste_end)
                    and not last_paste_end.isspace()
                )
                glue = (first and not recently_pasted) or (joining[0] and text.startswith("/"))
                try:
                    paste(text if glue else " " + text)
                except Exception as exc:
                    # Текст уже розпізнано - не губити його мовчки.
                    log("ERROR paste failed (%s), text: %s" % (exc, _log_text_preview(text)))
                    ui("error", "не вдалося вставити - буфер зайнятий")
                    beep("error")
                    time.sleep(0.5)
                    continue
                first = False
                joining[0] = continues
                last_paste_ts = time.time()
                last_paste_end = text[-1]
        except Exception as exc:
            log("ERROR transcribe: %s" % exc)
            ui("error", "помилка розпізнавання")
            beep("error")
            time.sleep(1.0)
        finally:
            if _active and _out_q.empty():
                ui("idle", "* диктування")


def segmenter_worker():
    """Cuts the incoming stream into phrases using Silero VAD (preferred)
    or adaptive RMS gating as fallback."""
    floor = [None]
    last = [None]   # (seq, коли фразу відрізали) - для склейки після паузи
    preroll = deque(maxlen=max(1, int(PRE_ROLL_SEC / BLOCK_SEC)))
    preroll_samples = max(BLOCK, int(PRE_ROLL_SEC * SAMPLE_RATE))
    silero_min_pad = int(0.15 * SAMPLE_RATE)
    silero_hist_keep = int((MAX_PHRASE + 5.0) * SAMPLE_RATE)
    silero_hist = deque()   # (start_sample_idx, float32_block)
    silero_total = [0]
    silero_last_end = [0]
    phrase = []
    voiced = 0
    voiced_sec = 0.0
    silence = 0.0
    speaking = False
    silero_speaking = False

    def _silero_slice(start_idx, end_idx):
        if end_idx <= start_idx or not silero_hist:
            return np.empty(0, dtype=np.float32)
        parts = []
        for b_start, b_arr in silero_hist:
            b_end = b_start + len(b_arr)
            if b_end <= start_idx:
                continue
            if b_start >= end_idx:
                break
            lo = max(0, start_idx - b_start)
            hi = min(len(b_arr), end_idx - b_start)
            if hi > lo:
                parts.append(b_arr[lo:hi])
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)

    def _prepend_silero_preroll(seg_start, samples):
        want_start = max(silero_last_end[0], seg_start - preroll_samples)
        pre = _silero_slice(want_start, seg_start)
        if len(pre) < silero_min_pad:
            pad = np.zeros(silero_min_pad - len(pre), dtype=np.float32)
            pre = np.concatenate([pad, pre]) if len(pre) else pad
        silero_last_end[0] = max(silero_last_end[0], seg_start + len(samples))
        return np.concatenate([pre, samples]) if len(pre) else samples

    def _emit_phrase(audio, voiced_s, via_silero=False, raw_dur=None):
        dur = len(audio) / float(SAMPLE_RATE)
        check_dur = raw_dur if raw_dur is not None else dur
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if via_silero:
            if check_dur < MIN_PHRASE:
                _stats["drop"] += 1
                log("drop[silero]: too short %.2fs peak=%.4f" % (check_dur, peak))
                return
            if peak < MIN_PEAK * 0.5:
                _stats["drop"] += 1
                log("drop[silero]: too quiet %.2fs peak=%.4f" % (check_dur, peak))
                return
        else:
            noise = floor[0] if floor[0] else 0.0
            gate = max(MIN_PEAK, noise * PEAK_SNR)
            if check_dur < MIN_PHRASE:
                _stats["drop"] += 1
                log("drop: too short %.2fs peak=%.4f" % (check_dur, peak))
                return
            if peak < gate:
                _stats["drop"] += 1
                log("drop: too quiet %.2fs peak=%.4f gate=%.4f noise=%.4f"
                    % (check_dur, peak, gate, noise))
                return
            if voiced_s < MIN_VOICED:
                _stats["drop"] += 1
                log("drop: only %.2fs voiced in %.2fs peak=%.4f"
                    % (voiced_s, check_dur, peak))
                return
        _seq[0] += 1
        now = time.time()
        _last_voice[0] = now
        last[0] = (_seq[0], now)
        _tx_q.put((audio, dur, peak, voiced_s, _seq[0], now))

    def flush():
        nonlocal phrase, speaking, silence, voiced, voiced_sec
        if phrase:
            audio = np.concatenate(phrase)
            _emit_phrase(audio, voiced_sec, via_silero=False)
        phrase = []
        speaking = False
        silence = 0.0
        voiced = 0
        voiced_sec = 0.0

    def _drain_silero(vad_obj):
        emitted = False
        while not vad_obj.empty():
            seg = vad_obj.front
            seg_start = int(seg.start)
            samples = np.asarray(seg.samples, dtype=np.float32)
            vad_obj.pop()
            if samples.size:
                raw_dur = len(samples) / float(SAMPLE_RATE)
                padded = _prepend_silero_preroll(seg_start, samples)
                _emit_phrase(padded, raw_dur, via_silero=True, raw_dur=raw_dur)
                emitted = True
        return emitted

    while True:
        block = _audio_q.get()
        vad_obj = _vad["obj"] if _vad["mode"] == "silero" else None

        if block is None:
            if vad_obj is not None:
                with _vad["lock"]:
                    try:
                        vad_obj.flush()
                        _drain_silero(vad_obj)
                    except Exception as exc:
                        log("WARNING silero flush failed: %s" % exc)
                    try:
                        vad_obj.reset()
                    except Exception:
                        pass
                silero_speaking = False
            flush()
            floor[0] = None
            preroll.clear()
            silero_hist.clear()
            silero_total[0] = 0
            silero_last_end[0] = 0
            continue

        if vad_obj is not None:
            try:
                fblock = block.astype(np.float32, copy=False)
                silero_hist.append((silero_total[0], fblock))
                silero_total[0] += len(fblock)
                cutoff = silero_total[0] - silero_hist_keep
                while silero_hist and silero_hist[0][0] + len(silero_hist[0][1]) < cutoff:
                    silero_hist.popleft()
                with _vad["lock"]:
                    if _vad["obj"] is vad_obj:
                        vad_obj.accept_waveform(fblock)
                        detected = bool(vad_obj.is_speech_detected())
                        if detected and not silero_speaking:
                            silero_speaking = True
                            if last[0] and time.time() - last[0][1] < JOIN_WINDOW:
                                with _cont_lock:
                                    _cont[last[0][0]] = True
                            last[0] = None
                            ui("speech", "* говорите")
                        elif not detected and silero_speaking:
                            silero_speaking = False
                        if _drain_silero(vad_obj) and _active:
                            ui("work", "... розпізнаю")
                        continue
            except Exception as exc:
                log("WARNING silero error (%s) - switching to rms fallback" % exc)
                with _vad["lock"]:
                    _vad["obj"] = None
                    _vad["mode"] = "rms"
                silero_speaking = False
                silero_hist.clear()
                silero_total[0] = 0
                silero_last_end[0] = 0

        rms = float(np.sqrt(np.mean(block ** 2)))
        # Рівень шуму має падати швидко і зростати майже ніколи. Інакше
        # довга гучна мова сама задирає поріг, і короткі слова після неї
        # відкидаються як тиша - у логах це були втрачені сегменти
        # з піком 0.12 і навіть 0.30.
        if floor[0] is None:
            floor[0] = rms
        elif rms < floor[0]:
            floor[0] = 0.85 * floor[0] + 0.15 * rms
        else:
            floor[0] = 0.9995 * floor[0] + 0.0005 * rms
        thr = max(ABS_FLOOR, floor[0] * SNR_FACTOR)
        if not speaking:
            preroll.append(block)
            if rms > thr:
                voiced += 1
                if voiced >= 2:
                    speaking = True
                    # Мова поновилася швидко після попередньої фрази -
                    # значить то була пауза на подумати, а не крапка.
                    if last[0] and time.time() - last[0][1] < JOIN_WINDOW:
                        with _cont_lock:
                            _cont[last[0][0]] = True
                    last[0] = None
                    phrase = list(preroll)
                    preroll.clear()
                    silence = 0.0
                    ui("speech", "* говорите")
            else:
                voiced = 0
        else:
            phrase.append(block)
            if rms > thr:
                silence = 0.0
                voiced_sec += BLOCK_SEC
            else:
                silence += BLOCK_SEC
            dur = len(phrase) * BLOCK_SEC
            if silence >= SILENCE_TAIL or dur >= MAX_PHRASE:
                flush()
                if _active:
                    ui("work", "... розпізнаю")


def idle_watchdog():
    """Вимикає диктування після тиші або при відключенні мікрофона."""
    warned = [False]
    while True:
        time.sleep(0.5)
        if not _active:
            warned[0] = False
            continue
        try:
            if _stream is None or not _stream.active:
                log("WARNING audio stream lost mid-dictation - stopping")
                warned[0] = False
                stop_dictation()
                ui("error", "мікрофон відключено")
                beep("error")
                continue
        except Exception as exc:
            log("WARNING audio stream check failed: %s" % exc)
            warned[0] = False
            stop_dictation()
            continue
        if IDLE_OFF <= 0:
            warned[0] = False
            continue
        idle = time.time() - _last_voice[0]
        left = IDLE_OFF - idle
        if left <= 0:
            log("auto-off: %.0f s of silence" % IDLE_OFF)
            warned[0] = False
            stop_dictation()
        elif left <= IDLE_WARN:
            warned[0] = True
            # Плавно гасне: від 0.92 до 0.2 за останні секунди.
            k = max(0.0, min(1.0, left / IDLE_WARN))
            ui("fade", "вимикаюсь через %d с - скажіть щось" % int(left + 0.9),
               True, 0.2 + 0.72 * k)
        elif warned[0]:
            warned[0] = False
            ui("idle", "* диктування")


_duck_lock = threading.Lock()
_duck_state = {"ducked": False, "saved_vol": None, "target_vol": None, "gen": 0, "warned": False}


def _with_endpoint_volume(fn):
    """Run fn(endpoint_volume) on a COM-initialized thread using pycaw."""
    import comtypes
    from pycaw.pycaw import AudioUtilities

    did_init = False
    try:
        comtypes.CoInitialize()
        did_init = True
    except Exception:
        pass
    try:
        speakers = AudioUtilities.GetSpeakers()
        if speakers is None:
            return None
        return fn(speakers.EndpointVolume)
    finally:
        if did_init:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


def _fade_volume(vol_iface, target, gen):
    target = max(0.0, min(1.0, float(target)))
    cur = float(vol_iface.GetMasterVolumeLevelScalar())
    steps = 8 if DUCK_FADE_MS > 0 else 1
    step_sleep = (DUCK_FADE_MS / 1000.0) / steps if steps > 1 else 0.0
    for i in range(1, steps + 1):
        if _duck_state["gen"] != gen:
            return False
        nxt = cur + (target - cur) * (i / float(steps))
        vol_iface.SetMasterVolumeLevelScalar(max(0.0, min(1.0, nxt)), None)
        if step_sleep > 0 and i < steps:
            time.sleep(step_sleep)
    return True


def _duck_volume(delay=0.22):
    """Smoothly lower system master volume while dictating."""
    if not DUCK_ENABLED:
        return
    with _duck_lock:
        _duck_state["gen"] += 1
        gen = _duck_state["gen"]

    def _run():
        if delay > 0:
            time.sleep(delay)
        if not _active or not DUCK_ENABLED or _duck_state["gen"] != gen:
            return
        try:
            def _do(ev):
                if ev.GetMute():
                    return None
                cur = float(ev.GetMasterVolumeLevelScalar())
                with _duck_lock:
                    if _duck_state["gen"] != gen or not _active:
                        return None
                    if not _duck_state["ducked"]:
                        if cur <= 0.02:
                            return None
                        target = max(0.01, cur / DUCK_DIVISOR)
                        _duck_state["saved_vol"] = cur
                        _duck_state["target_vol"] = target
                        _duck_state["ducked"] = True
                    else:
                        target = _duck_state["target_vol"]
                        if target is None:
                            return None
                ok = _fade_volume(ev, target, gen)
                return (cur, target) if ok else None

            res = _with_endpoint_volume(_do)
            if res is not None:
                log("duck: %.0f%% -> %.0f%%" % (res[0] * 100, res[1] * 100))
        except Exception as exc:
            if not _duck_state["warned"]:
                _duck_state["warned"] = True
                log("WARNING duck failed: %s" % exc)

    threading.Thread(target=_run, name="audio-duck", daemon=True).start()


def _restore_volume(sync=False):
    """Smoothly restore system master volume after dictation stops."""
    with _duck_lock:
        if not _duck_state["ducked"] or _duck_state["saved_vol"] is None:
            _duck_state["gen"] += 1
            return
        _duck_state["gen"] += 1
        gen = _duck_state["gen"]
        saved = _duck_state["saved_vol"]
        ducked_target = _duck_state["target_vol"] if _duck_state["target_vol"] is not None else 0.0

    def _run():
        try:
            def _do(ev):
                cur = float(ev.GetMasterVolumeLevelScalar())
                # Якщо користувач сам крутив гучність (підняв помітно вище рівня
                # приглушення або замутив), не перезаписуємо його вибір.
                if ev.GetMute() or cur > ducked_target + 0.12:
                    return ("skipped", cur, saved)
                if sync:
                    ev.SetMasterVolumeLevelScalar(max(0.0, min(1.0, saved)), None)
                    return ("restored", cur, saved)
                ok = _fade_volume(ev, saved, gen)
                return ("restored", cur, saved) if ok else None

            res = _with_endpoint_volume(_do)
            with _duck_lock:
                if _duck_state["gen"] == gen:
                    _duck_state["ducked"] = False
                    _duck_state["saved_vol"] = None
                    _duck_state["target_vol"] = None
            if res is not None:
                if res[0] == "restored":
                    log("duck: restored %.0f%% -> %.0f%%" % (res[1] * 100, res[2] * 100))
                else:
                    log("duck: restore skipped (volume changed manually to %.0f%%)" % (res[1] * 100))
        except Exception as exc:
            with _duck_lock:
                if _duck_state["gen"] == gen:
                    _duck_state["ducked"] = False
                    _duck_state["saved_vol"] = None
                    _duck_state["target_vol"] = None
            if not _duck_state["warned"]:
                _duck_state["warned"] = True
                log("WARNING duck restore failed: %s" % exc)

    if sync:
        _run()
    else:
        threading.Thread(target=_run, name="audio-unduck", daemon=True).start()


def _restore_volume_sync():
    _restore_volume(sync=True)


_refresh_timer = [None]


def _cancel_idle_refresh():
    t = _refresh_timer[0]
    _refresh_timer[0] = None
    if t is not None:
        try:
            t.cancel()
        except Exception:
            pass


def _schedule_idle_refresh(delay=None):
    _cancel_idle_refresh()
    if delay is None:
        delay = max(0.0, float(LOCAL_UNLOAD_DELAY))
    t = threading.Timer(delay, _bg_refresh_devices, args=("idle-after-stop",))
    t.daemon = True
    _refresh_timer[0] = t
    t.start()


def _bg_refresh_devices(reason):
    """Safely refresh PortAudio device list while idle without blocking start_dictation().
    Lock order matches start_dictation(): _state_lock -> _audio_lock."""
    if not _state_lock.acquire(blocking=False):
        return
    try:
        if _active or _starting:
            return
        if not _audio_lock.acquire(blocking=False):
            return
        try:
            if _active or _starting:
                return
            t0 = time.perf_counter()
            _refresh_portaudio()
            ms = (time.perf_counter() - t0) * 1000.0
            if ms >= 50.0 or reason != "periodic":
                log("audio devices refreshed (%s) in %.0f ms" % (reason, ms))
        finally:
            _audio_lock.release()
    finally:
        _state_lock.release()


def start_dictation():
    global _active, _starting, _stream
    with _state_lock:
        if _active:
            return
        with _audio_lock:
            t0 = time.perf_counter()
            dev_idx, dev_name, fell_back = _resolve_input_device(refresh=False)
            t1 = time.perf_counter()
            try:
                _starting = True
                _stream = sd.InputStream(device=dev_idx, samplerate=SAMPLE_RATE,
                                         channels=CHANNELS, blocksize=BLOCK,
                                         callback=audio_callback)
                _stream.start()
            except Exception as exc:
                _starting = False
                log("WARNING mic %r failed (%s) - retrying default device" % (dev_name, exc))
                try:
                    sd._terminate()
                    sd._initialize()
                    dev_name = sd.query_devices(kind="input")["name"].strip()
                    _starting = True
                    _stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                                             blocksize=BLOCK, callback=audio_callback)
                    _stream.start()
                    fell_back = True
                except Exception as exc2:
                    _starting = False
                    log("ERROR microphone: %s" % exc2)
                    ui("error", "немає мікрофона")
                    beep("error")
                    _stream = None
                    return
            t2 = time.perf_counter()
            _cb_stats.update(frames=0, flags=0, t_on=t2)
            prev_dev = _active_input_name[0]
            _active_input_name[0] = dev_name
            if prev_dev and prev_dev != dev_name:
                log("audio input switched: %r -> %r" % (prev_dev, dev_name))
        _active = True
        _starting = False
    _last_voice[0] = time.time()
    _quiet_run[0] = 0
    _cancel_idle_refresh()
    if LOCAL_ON_DEMAND and ENGINE == "local":
        _local_gen[0] += 1
        _cancel_local_unload()
        if _local["model"] is None:
            threading.Thread(target=_ensure_local_loaded, name="local-on-demand", daemon=True).start()
    extra = " (fallback)" if fell_back else ""
    log("dictation ON (mic=%s%s, vad=%s, duck=%s)"
        % (_active_input_name[0], extra, _vad["mode"],
           ("÷%g" % DUCK_DIVISOR) if DUCK_ENABLED else "off"))
    log("start timing: device refresh %.0f ms, stream open %.0f ms"
        % ((t1 - t0) * 1000, (t2 - t1) * 1000))
    beep("on")
    _duck_volume(delay=0.22)
    ui("idle", "* диктування увімкнено")
    _tray_refresh()


def _log_session_summary():
    """Один рядок на сесію: сьогоднішню проблему з тихим мікрофоном було
    видно лише мені і лише після ручного розбору лога. Тепер - одразу."""
    s = _stats
    try:
        if s["ok"] or s["drop"]:
            took = sorted(s["took"]) or [0.0]
            peak = sorted(s["peak"]) or [0.0]
            drop_pct = 100.0 * s["drop"] / max(1, s["ok"] + s["drop"])
            log("session: %d phrases, %d dropped (%.0f%%), %s median %.2fs "
                "p95 %.2fs max %.2fs, voice peak median %.3f"
                % (s["ok"], s["drop"], drop_pct, _last_engine[0],
                   took[len(took) // 2], took[int(len(took) * 0.95)],
                   took[-1], peak[len(peak) // 2]))
            if peak[len(peak) // 2] < 0.03:
                log("session: voice is quiet - check the Windows input level")
    except Exception:
        pass
    s["ok"] = 0
    s["drop"] = 0
    s["took"] = []
    s["peak"] = []


def stop_dictation():
    global _active, _stream
    with _state_lock:
        if not _active:
            return
        _active = False
        try:
            _stream.stop()
            _stream.close()
        except Exception:
            pass
        _stream = None
    _audio_q.put(None)
    _tx_q.put(None)
    if LOCAL_ON_DEMAND and ENGINE == "local":
        _schedule_local_unload()
    _restore_volume(sync=False)
    wall = time.perf_counter() - _cb_stats["t_on"]
    got = _cb_stats["frames"] / float(SAMPLE_RATE)
    log("audio: captured %.2fs of %.2fs wall, lost ~%.2fs, status flags=%d"
        % (got, wall, max(0.0, wall - got), _cb_stats["flags"]))
    log("dictation OFF")
    _log_session_summary()
    beep("off")
    ui("off", "диктування вимкнено")
    _tray_set_state("off")
    _tray_refresh()
    threading.Timer(1.6, lambda: _ui and _ui.hide()).start()
    _schedule_idle_refresh()


# Num Lock / Scroll Lock also flip a Windows state we do not want to change.
# Blocking them with suppress=True breaks the whole keyboard listener, so
# instead we let the flip happen and immediately flip it back.
LOCK_KEYS = {"num lock": 0x90, "scroll lock": 0x91, "caps lock": 0x14}
_lock_guard = [0.0]


def _flip_lock(vk):
    try:
        user32 = ctypes.windll.user32
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, 2, 0)
    except Exception as exc:
        log("WARNING restore lock state: %s" % exc)


def make_toggle(combo):
    vk = LOCK_KEYS.get(combo.strip().lower())
    if vk is None:
        return toggle

    def cb():
        now = time.time()
        if now < _lock_guard[0]:
            return
        _lock_guard[0] = now + 0.8
        threading.Timer(0.05, _flip_lock, args=(vk,)).start()
        toggle()

    return cb


def cycle_language():
    """Force one language for a while - useful for German, which is hard to
    auto-detect inside short Ukrainian/Russian sentences."""
    try:
        cur = _forced_lang[0]
        idx = LANG_CYCLE.index(cur) if cur in LANG_CYCLE else 0
        nxt = LANG_CYCLE[(idx + 1) % len(LANG_CYCLE)]
        _forced_lang[0] = nxt
        label = nxt.upper() if nxt else "АВТО"
        log("forced language -> %s" % (nxt or "auto"))
        ui("work", "мова: %s" % label)
        _tray_refresh()
        threading.Timer(
            1.8, lambda: ui("idle", "* диктування") if _active
            else (_ui and _ui.hide())).start()
        beep("ok")
    except Exception as exc:
        log("WARNING cycle_language: %s" % exc)


_tap = {"last": 0.0, "down": 0.0, "clean": False}


def install_double_tap(key):
    """Toggle on a double tap of a modifier (default Ctrl).

    A tap counts only when the key went down and up alone: if any other key
    was pressed while it was held, it was a shortcut (Ctrl+C, Ctrl+V) and is
    ignored. Our own synthetic Ctrl+V during pasting is ignored too."""
    names = {"ctrl": ("ctrl", "left ctrl", "right ctrl"),
             "shift": ("shift", "left shift", "right shift"),
             "alt": ("alt", "left alt", "right alt", "alt gr")}
    watched = names.get(key, (key,))

    def handler(event):
        try:
            _handle(event)
        except Exception as exc:
            log("WARNING double-tap handler: %s" % exc)

    def _handle(event):
        if _pasting.is_set():
            return
        name = (event.name or "").lower()
        hit = name in watched
        if event.event_type == "down":
            if hit:
                if _tap["down"] == 0.0:
                    _tap["down"] = time.time()
                    _tap["clean"] = True
            else:
                _tap["clean"] = False
                _tap["last"] = 0.0
        elif event.event_type == "up" and hit:
            held = time.time() - _tap["down"] if _tap["down"] else 99.0
            clean = _tap["clean"]
            _tap["down"] = 0.0
            _tap["clean"] = False
            if not clean or held > TAP_MAX_HOLD:
                _tap["last"] = 0.0
                return
            now = time.time()
            if 0.0 < now - _tap["last"] < TAP_GAP:
                _tap["last"] = 0.0
                toggle()
            else:
                _tap["last"] = now

    keyboard.hook(handler)


def toggle():
    if _active:
        threading.Thread(target=stop_dictation, daemon=True).start()
    else:
        threading.Thread(target=start_dictation, daemon=True).start()


_mutex = []
_kb_hook_lock = threading.Lock()
_kb_hook_state = {
    "hhook": None,
    "tid": None,
    "thread": None,
    "cb_ref": None,
    "orig_direct_cb": None,
    "last_key_ts": 0.0,
    "key_count": 0,
}
_recovery_lock = threading.Lock()
_recovery_state = {
    "last_run_mono": 0.0,
    "pending_timer": None,
    "display_state": None,
    "display_off_mono": None,
    "suspend_mono": None,
    "last_health_log_mono": 0.0,
    "last_ws_mb": None,
}


def _fmt_key_age():
    ts = _kb_hook_state["last_key_ts"]
    if not ts:
        return "never"
    return "%.1fs" % max(0.0, time.time() - ts)


def _start_managed_kb_hook():
    """Install keyboard's Windows WH_KEYBOARD_LL hook on a managed thread so we
    can cleanly unhook it and reinstall after Modern Standby / sleep."""
    import keyboard._winkeyboard as wk
    from ctypes import wintypes

    listener = keyboard._listener
    if _kb_hook_state["orig_direct_cb"] is None:
        orig_cb = listener.direct_callback
        _kb_hook_state["orig_direct_cb"] = orig_cb

        def _tracked_direct_cb(event):
            _kb_hook_state["last_key_ts"] = time.time()
            _kb_hook_state["key_count"] += 1
            return orig_cb(event)

        listener.direct_callback = _tracked_direct_cb

    listener.lock.acquire()
    try:
        if not listener.listening:
            listener.init()
            listener.listening = True
            listener.processing_thread = threading.Thread(target=listener.process, daemon=True)
            listener.processing_thread.start()
    finally:
        listener.lock.release()

    ready = threading.Event()
    box = {}

    def _hook_loop():
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentThreadId.restype = wintypes.DWORD
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        u32.GetMessageW.restype = ctypes.c_int
        u32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        u32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]

        tid = k32.GetCurrentThreadId()
        orig_set_hook = wk.SetWindowsHookEx
        orig_atexit_reg = wk.atexit.register

        def _capture_set_hook(idHook, lpfn, hMod, dwThreadId):
            hhook = orig_set_hook(idHook, lpfn, hMod, dwThreadId)
            box["hhook"] = hhook
            box["cb_ref"] = lpfn
            if not hhook:
                box["err"] = ctypes.get_last_error()
            return hhook

        def _skip_atexit(*args, **kwargs):
            return None

        try:
            wk.SetWindowsHookEx = _capture_set_hook
            wk.atexit.register = _skip_atexit
            wk.prepare_intercept(listener.direct_callback)
        except Exception as exc:
            box["exc"] = exc
            ready.set()
            return
        finally:
            wk.SetWindowsHookEx = orig_set_hook
            wk.atexit.register = orig_atexit_reg

        box["tid"] = tid
        ready.set()
        if not box.get("hhook"):
            return

        msg = wintypes.MSG()
        while True:
            ret = u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret <= 0:
                break
            u32.TranslateMessage(ctypes.byref(msg))
            u32.DispatchMessageW(ctypes.byref(msg))

    t = threading.Thread(target=_hook_loop, name="kb-ll-hook", daemon=True)
    t.start()
    ready.wait(timeout=3.0)
    if "exc" in box:
        raise box["exc"]
    _kb_hook_state["hhook"] = box.get("hhook")
    _kb_hook_state["tid"] = box.get("tid")
    _kb_hook_state["thread"] = t
    _kb_hook_state["cb_ref"] = box.get("cb_ref")
    if not _kb_hook_state["hhook"]:
        log("ERROR keyboard hook: SetWindowsHookExW failed (err=%s)" % box.get("err"))
        return False
    return True


def _stop_managed_kb_hook():
    import keyboard._winkeyboard as wk
    from ctypes import wintypes

    old_hhook = _kb_hook_state.get("hhook")
    old_tid = _kb_hook_state.get("tid")
    old_thread = _kb_hook_state.get("thread")
    unhook_ok = None
    unhook_err = 0

    if old_hhook:
        try:
            unhook_ok = bool(wk.UnhookWindowsHookEx(old_hhook))
            if not unhook_ok:
                unhook_err = ctypes.get_last_error()
        except Exception:
            unhook_ok = False
    if old_tid:
        try:
            WM_QUIT = 0x0012
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            u32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
            u32.PostThreadMessageW(old_tid, WM_QUIT, 0, 0)
        except Exception:
            pass
    if old_thread and old_thread.is_alive() and old_thread is not threading.current_thread():
        old_thread.join(timeout=1.5)
    _kb_hook_state["hhook"] = None
    _kb_hook_state["tid"] = None
    _kb_hook_state["thread"] = None
    _kb_hook_state["cb_ref"] = None
    return old_hhook, unhook_ok, unhook_err


def _reset_keyboard_state():
    try:
        import keyboard._winkeyboard as wk
        wk.shift_is_pressed = False
        wk.altgr_is_pressed = False
        wk.ignore_next_right_alt = False
    except Exception:
        pass
    try:
        with keyboard._pressed_events_lock:
            keyboard._pressed_events.clear()
            keyboard._logically_pressed_keys.clear()
            keyboard._listener.active_modifiers.clear()
            keyboard._listener.modifier_states.clear()
    except Exception:
        pass
    _tap["last"] = 0.0
    _tap["down"] = 0.0
    _tap["clean"] = False


def _register_all_hotkeys(log_details=True):
    suppressed = {k.strip().lower() for k in SUPPRESS.split(",") if k.strip()}
    registered = []
    # HOTKEY=none - жодних окремих клавіш, лише подвійний Ctrl (19.11.2026:
    # Num Lock / Scroll Lock / Pause заважали PrintScreen і роботі).
    for combo in [c.strip() for c in HOTKEY.split(",") if c.strip()]:
        if combo.lower() in ("none", "off", "-"):
            continue
        try:
            keyboard.add_hotkey(combo, make_toggle(combo),
                                suppress=combo.lower() in suppressed)
            registered.append(combo)
        except Exception as exc:
            log("WARNING hotkey %r not registered: %s" % (combo, exc))
    if not registered and not DOUBLE_TAP:
        return registered
    if log_details:
        log("hotkeys: %s" % (", ".join(registered) or "none (double tap only)"))
    if LANG_HOTKEY:
        try:
            keyboard.add_hotkey(LANG_HOTKEY, cycle_language)
            if log_details:
                log("language switch: %s (cycle: %s)"
                    % (LANG_HOTKEY, " -> ".join(x or "auto" for x in LANG_CYCLE)))
        except Exception as exc:
            log("WARNING language hotkey: %s" % exc)
    if DOUBLE_TAP:
        try:
            install_double_tap(DOUBLE_TAP)
            if log_details:
                log("double tap: %s" % DOUBLE_TAP)
        except Exception as exc:
            log("WARNING double tap %r failed: %s" % (DOUBLE_TAP, exc))
    return registered


def _reinstall_kb_hooks(reason):
    with _kb_hook_lock:
        old_hhook, unhook_ok, unhook_err = _stop_managed_kb_hook()
        _reset_keyboard_state()
        try:
            keyboard.unhook_all()
        except Exception as exc:
            log("WARNING recovery[%s]: unhook_all failed: %s" % (reason, exc))
        _register_all_hotkeys(log_details=False)
        ok = _start_managed_kb_hook()
        new_hhook = _kb_hook_state.get("hhook")
        old_s = ("0x%x" % old_hhook) if old_hhook else "none"
        new_s = ("0x%x" % new_hhook) if new_hhook else "none"
        extra = "" if unhook_ok is None else (" unhook_ok=%s" % unhook_ok + (" err=%d" % unhook_err if not unhook_ok else ""))
        log("recovery[%s]: kb hook reinstalled (%s -> %s, ok=%s%s)" % (reason, old_s, new_s, ok, extra))
        return ok


def _run_recovery(reason):
    with _recovery_lock:
        _recovery_state["pending_timer"] = None
        now_mono = time.monotonic()
        if now_mono - _recovery_state["last_run_mono"] < 8.0:
            return
        _recovery_state["last_run_mono"] = now_mono

    ws_before, pm_before = _mem_info()
    log("recovery[%s]: start (active=%s, keys=%d, last_key_age=%s, %s)"
        % (reason, _active, _kb_hook_state["key_count"], _fmt_key_age(),
           _fmt_mem(ws_before, pm_before)))

    _disable_power_throttling()
    _reinstall_kb_hooks(reason)

    if _active:
        try:
            stream_alive = _stream is not None and bool(_stream.active)
        except Exception:
            stream_alive = False
        log("recovery[%s]: dictation was active across sleep (stream_alive=%s)"
            % (reason, stream_alive))
        if not stream_alive:
            stop_dictation()

    if _local["model"] is not None:
        _warmup_local_model("recovery:" + reason)


def _schedule_recovery(reason, delay=2.0):
    with _recovery_lock:
        if time.monotonic() - _recovery_state["last_run_mono"] < 8.0:
            return
        prev = _recovery_state["pending_timer"]
        if prev is not None:
            return
        t = threading.Timer(delay, _run_recovery, args=(reason,))
        t.daemon = True
        _recovery_state["pending_timer"] = t
        t.start()


def _power_monitor_worker():
    """Hidden Win32 top-level window listening for classic sleep/resume,
    Modern Standby display power transitions, and session lock/unlock."""
    from ctypes import wintypes

    WM_POWERBROADCAST = 0x0218
    PBT_APMSUSPEND = 0x0004
    PBT_APMRESUMESUSPEND = 0x0007
    PBT_APMRESUMEAUTOMATIC = 0x0012
    PBT_POWERSETTINGCHANGE = 0x8013
    WM_WTSSESSION_CHANGE = 0x02B1
    WTS_SESSION_LOCK = 0x7
    WTS_SESSION_UNLOCK = 0x8
    WM_DESTROY = 0x0002

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    # {6fe69556-704a-47a0-8f24-c28d936fda47}
    GUID_CONSOLE_DISPLAY_STATE = _GUID(
        0x6FE69556, 0x704A, 0x47A0,
        (ctypes.c_ubyte * 8)(0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F, 0xDA, 0x47),
    )

    class _PBS(ctypes.Structure):
        _fields_ = [
            ("PowerSetting", _GUID),
            ("DataLength", wintypes.DWORD),
            ("Data", ctypes.c_ubyte * 4),
        ]

    WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t
    )

    class _WNDCLASSW(ctypes.Structure):
        _fields_ = [
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
        ]

    u32 = ctypes.WinDLL("user32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    wts = ctypes.WinDLL("wtsapi32", use_last_error=True)

    k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    k32.GetModuleHandleW.restype = wintypes.HINSTANCE
    u32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
    u32.DefWindowProcW.restype = ctypes.c_ssize_t
    u32.RegisterClassW.argtypes = [ctypes.POINTER(_WNDCLASSW)]
    u32.RegisterClassW.restype = wintypes.ATOM
    u32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p,
    ]
    u32.CreateWindowExW.restype = wintypes.HWND
    u32.RegisterPowerSettingNotification.argtypes = [wintypes.HANDLE, ctypes.POINTER(_GUID), wintypes.DWORD]
    u32.RegisterPowerSettingNotification.restype = ctypes.c_void_p
    u32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    u32.GetMessageW.restype = ctypes.c_int
    u32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    u32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    wts.WTSRegisterSessionNotification.argtypes = [wintypes.HWND, wintypes.DWORD]
    wts.WTSRegisterSessionNotification.restype = wintypes.BOOL

    def _wndproc(hwnd, msg, wparam, lparam):
        try:
            if msg == WM_POWERBROADCAST:
                if wparam == PBT_APMSUSPEND:
                    _recovery_state["suspend_mono"] = time.monotonic()
                    log("power: suspending (PBT_APMSUSPEND, %s, last_key_age=%s)"
                        % (_fmt_mem(), _fmt_key_age()))
                elif wparam in (PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND):
                    kind = "PBT_APMRESUMEAUTOMATIC" if wparam == PBT_APMRESUMEAUTOMATIC else "PBT_APMRESUMESUSPEND"
                    susp = _recovery_state["suspend_mono"]
                    dur = (" after %.1fs" % (time.monotonic() - susp)) if susp else ""
                    _recovery_state["suspend_mono"] = None
                    log("power: resuming (%s%s, %s)" % (kind, dur, _fmt_mem()))
                    _schedule_recovery(kind, delay=2.0)
                elif wparam == PBT_POWERSETTINGCHANGE and lparam:
                    pbs = ctypes.cast(lparam, ctypes.POINTER(_PBS)).contents
                    if pbs.PowerSetting.Data1 == GUID_CONSOLE_DISPLAY_STATE.Data1 and pbs.DataLength >= 4:
                        val = int.from_bytes(bytes(pbs.Data[:4]), "little")
                        prev = _recovery_state["display_state"]
                        _recovery_state["display_state"] = val
                        if val == 0 and prev != 0:
                            _recovery_state["display_off_mono"] = time.monotonic()
                            log("power: display OFF (Modern Standby / screen off, %s)" % _fmt_mem())
                        elif val == 2 and prev != 2:
                            log("power: display DIMMED")
                        elif val == 1 and prev == 0:
                            off_ts = _recovery_state["display_off_mono"]
                            off_dur = (time.monotonic() - off_ts) if off_ts else 0.0
                            _recovery_state["display_off_mono"] = None
                            log("power: display ON (was off %.1fs, %s)" % (off_dur, _fmt_mem()))
                            if off_dur >= 3.0:
                                _schedule_recovery("display-on-%.0fs" % off_dur, delay=2.0)
                return 1
            elif msg == WM_WTSSESSION_CHANGE:
                if wparam == WTS_SESSION_LOCK:
                    log("power: session LOCK (%s)" % _fmt_mem())
                elif wparam == WTS_SESSION_UNLOCK:
                    log("power: session UNLOCK (%s, last_key_age=%s)" % (_fmt_mem(), _fmt_key_age()))
                    _schedule_recovery("session-unlock", delay=1.5)
            elif msg == WM_DESTROY:
                return 0
        except Exception as exc:
            log("WARNING power wndproc: %s" % exc)
        return u32.DefWindowProcW(hwnd, msg, wparam, lparam)

    wndproc_cb = WNDPROC(_wndproc)
    hinst = k32.GetModuleHandleW(None)
    cls_name = "OfflineVoiceTypingPowerMon_%d" % os.getpid()
    wc = _WNDCLASSW()
    wc.lpfnWndProc = wndproc_cb
    wc.hInstance = hinst
    wc.lpszClassName = cls_name
    atom = u32.RegisterClassW(ctypes.byref(wc))
    if not atom:
        log("WARNING power: RegisterClassW failed (err=%d)" % ctypes.get_last_error())
        return
    hwnd = u32.CreateWindowExW(
        0, cls_name, cls_name, 0, 0, 0, 0, 0, None, None, hinst, None
    )
    if not hwnd:
        log("WARNING power: CreateWindowExW failed (err=%d)" % ctypes.get_last_error())
        return
    hnotify = u32.RegisterPowerSettingNotification(hwnd, ctypes.byref(GUID_CONSOLE_DISPLAY_STATE), 0)
    wts_ok = bool(wts.WTSRegisterSessionNotification(hwnd, 0))
    log("power: monitor active (display_notify=%s, wts_notify=%s, keep_warm=%.0fs)"
        % (bool(hnotify), wts_ok, KEEP_WARM_SEC))

    msg = wintypes.MSG()
    while True:
        ret = u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
        if ret <= 0:
            break
        u32.TranslateMessage(ctypes.byref(msg))
        u32.DispatchMessageW(ctypes.byref(msg))


def _health_watchdog_worker():
    """Detects wall-clock gaps (sleep/freeze), logs memory trimming, and keeps
    the local model warm in physical RAM while idle."""
    prev_wall = time.time()
    last_warm_mono = time.monotonic()
    last_dev_refresh_mono = time.monotonic()
    _recovery_state["last_health_log_mono"] = time.monotonic()
    while True:
        time.sleep(5.0)
        now_wall = time.time()
        now_mono = time.monotonic()
        gap = now_wall - prev_wall
        prev_wall = now_wall

        if SLEEP_RECOVERY and gap > 20.0:
            log("power: wall-clock gap %.1fs detected (sleep/standby/freeze, %s)"
                % (gap, _fmt_mem()))
            _schedule_recovery("time-gap-%.0fs" % gap, delay=2.0)
            last_warm_mono = now_mono
            continue

        ws_mb, pm_mb = _mem_info()
        display_off = (_recovery_state["display_state"] == 0)

        # Log memory health every 30 min, or early if Windows heavily trims WS.
        if ws_mb is not None and pm_mb is not None:
            prev_ws = _recovery_state["last_ws_mb"]
            _recovery_state["last_ws_mb"] = ws_mb
            since_log = now_mono - _recovery_state["last_health_log_mono"]
            trimmed_hard = (pm_mb > 700.0 and ws_mb < 250.0 and since_log > 600.0)
            dropped_big = (prev_ws is not None and prev_ws - ws_mb > 250.0 and since_log > 120.0)
            periodic = since_log >= 1800.0
            if trimmed_hard or dropped_big or periodic:
                tag = "trimmed" if trimmed_hard else ("drop" if dropped_big else "periodic")
                log("health[%s]: %s active=%s display=%s keys=%d last_key_age=%s"
                    % (tag, _fmt_mem(ws_mb, pm_mb), _active,
                       _recovery_state["display_state"], _kb_hook_state["key_count"],
                       _fmt_key_age()))
                _recovery_state["last_health_log_mono"] = now_mono

        # Keep local model pages hot in physical RAM while idle and screen is on.
        if KEEP_WARM_SEC > 0 and _local["model"] is not None and not _active and not display_off:
            if now_mono - last_warm_mono >= KEEP_WARM_SEC:
                _warmup_local_model("keep-warm", quiet_if_healthy=True)
                last_warm_mono = time.monotonic()

        # Periodically refresh PortAudio device list in background so start_dictation()
        # does not pay ~445 ms on every session start.
        if DEVICE_REFRESH_SEC > 0 and not _active and not display_off:
            if now_mono - last_dev_refresh_mono >= DEVICE_REFRESH_SEC:
                _bg_refresh_devices("periodic")
                last_dev_refresh_mono = time.monotonic()


# ----------------------------------------------------- tray & settings UI ---
_tray = {"icon": None, "state": "off", "icons": {}, "devices_cache": []}
_settings_win = [None]
_shutting_down = [False]


def _make_tray_icon_image(state):
    """Draw a crisp 64x64 microphone icon colored by current state."""
    from PIL import Image, ImageDraw
    palette = {
        "off": ("#4b5563", "#e5e7eb"),
        "idle": ("#15803d", "#dcfce7"),
        "speech": ("#dc2626", "#fee2e2"),
        "work": ("#d97706", "#fef3c7"),
        "error": ("#991b1b", "#fecaca"),
        "fade": ("#475569", "#cbd5e1"),
    }
    bg, fg = palette.get(state, palette["off"])
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Rounded square / circle background
    draw.ellipse((2, 2, 62, 62), fill=bg)
    # Microphone capsule
    draw.rounded_rectangle((22, 11, 42, 37), radius=10, fill=fg)
    # Stand cradle
    draw.arc((16, 20, 48, 44), start=0, end=180, fill=fg, width=4)
    # Stem & base
    draw.line((32, 44, 32, 53), fill=fg, width=4)
    draw.line((22, 53, 42, 53), fill=fg, width=4)
    return img


def _tray_tooltip():
    state_labels = {
        "off": "Очікування",
        "idle": "Слухає",
        "speech": "Мовлення",
        "work": "Розпізнавання",
        "error": "Помилка",
        "fade": "Автовимкнення",
    }
    st = state_labels.get(_tray["state"], _tray["state"])
    lang = (_forced_lang[0] or "АВТО").upper()
    mic = _active_input_name[0] or INPUT_DEVICE or "за замовчуванням"
    if len(mic) > 36:
        mic = mic[:33] + "..."
    return "Offline Voice Typing — %s | %s | %s" % (st, lang, mic)


def _tray_set_state(state):
    _tray["state"] = state
    icon = _tray.get("icon")
    if icon is None:
        return
    try:
        img = _tray["icons"].get(state)
        if img is not None:
            icon.icon = img
        icon.title = _tray_tooltip()
    except Exception:
        pass


def _tray_refresh():
    icon = _tray.get("icon")
    if icon is None:
        return
    try:
        icon.title = _tray_tooltip()
        icon.update_menu()
    except Exception:
        pass


def _open_path(path):
    try:
        p = Path(path)
        if not p.exists():
            if p.suffix:
                p.write_text("", encoding="utf-8")
            else:
                p.mkdir(parents=True, exist_ok=True)
        os.startfile(str(p))
    except Exception as exc:
        log("WARNING open path %s failed: %s" % (path, exc))


def _set_language_direct(code):
    _forced_lang[0] = code
    label = code.upper() if code else "АВТО"
    log("forced language -> %s (tray)" % (code or "auto"))
    ui("work", "мова: %s" % label)
    threading.Timer(
        1.5, lambda: ui("idle", "* диктування") if _active
        else (_ui and _ui.hide())).start()
    _tray_refresh()


def _select_input_device(device_name):
    global INPUT_DEVICE
    INPUT_DEVICE = device_name
    _settings["INPUT_DEVICE"] = device_name
    save_settings_file({"INPUT_DEVICE": device_name})
    log("input device selected -> %r" % (device_name or "system default"))
    if _active:
        def _restart_mic():
            stop_dictation()
            time.sleep(0.25)
            start_dictation()
        threading.Thread(target=_restart_mic, daemon=True).start()
    else:
        _, resolved, _ = _resolve_input_device(refresh=True)
        _active_input_name[0] = resolved
    _tray_refresh()


def reload_replacements():
    global REPLACEMENTS
    REPLACEMENTS = _load_replacements()
    log("replacements reloaded: %d rules" % len(REPLACEMENTS))
    ui("work", "словник: %d правил" % len(REPLACEMENTS))
    threading.Timer(
        1.6, lambda: ui("idle", "* диктування") if _active
        else (_ui and _ui.hide())).start()


def save_settings_file(updates):
    """Update settings.txt in place while preserving comments and layout."""
    normalized = {k.strip().upper(): str(v).strip() for k, v in updates.items()}
    lines = SETTINGS_FILE.read_text(encoding="utf-8").splitlines() if SETTINGS_FILE.exists() else []
    seen = set()
    out = []
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip().upper()
            if key in normalized:
                out.append("%s=%s" % (key, normalized[key]))
                seen.add(key)
                continue
        out.append(raw)
    missing = [k for k in normalized if k not in seen]
    if missing:
        if out and out[-1].strip():
            out.append("")
        out.append("# --- Оновлено через графічне меню ---")
        for k in missing:
            out.append("%s=%s" % (k, normalized[k]))
    SETTINGS_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")
    _settings.update(normalized)


def _apply_runtime_settings(updates):
    """Apply hot-reloadable settings immediately without restart.
    Returns list of keys that still require a full restart."""
    global INPUT_DEVICE, VAD_MODE, VAD_MODEL, VAD_THRESHOLD, VAD_MIN_SPEECH
    global SILENCE_TAIL, JOIN_WINDOW, MIN_PHRASE, IDLE_OFF, IDLE_WARN
    global NUMBERS, LOG_TEXT, LOG_MAX_MB, LOG_BACKUPS, ARCHIVE_PHRASES
    global KEEP_WARM_SEC, SLEEP_RECOVERY, TAP_GAP, TAP_MAX_HOLD
    global DUCK_ENABLED, DUCK_DIVISOR, DUCK_FADE_MS
    global MIN_PEAK, PEAK_SNR, MIN_VOICED, ABS_FLOOR, SNR_FACTOR, MAX_GAIN
    global LANGUAGE, LANG_CYCLE

    restart_keys = {
        "ENGINE", "LOCAL_BACKEND", "LOCAL_MODEL", "LOCAL_QUANT", "LOCAL_THREADS",
        "LOCAL_FALLBACK", "STT_MODEL", "STT_RESERVE", "HOTKEY", "DOUBLE_TAP",
        "LANG_HOTKEY", "SUPPRESS", "MAX_PARALLEL",
    }
    needs_restart = []
    vad_changed = False

    for k, v in updates.items():
        ku = k.upper()
        vs = str(v).strip()
        if ku in restart_keys:
            if vs != _prev_or_default(ku):
                needs_restart.append(ku)
        if ku == "INPUT_DEVICE":
            INPUT_DEVICE = vs
        elif ku == "VAD_MODE":
            if vs.lower() != VAD_MODE:
                vad_changed = True
            VAD_MODE = vs.lower()
        elif ku == "VAD_MODEL":
            if vs != VAD_MODEL:
                vad_changed = True
            VAD_MODEL = vs
        elif ku == "VAD_THRESHOLD":
            val = float(vs)
            if val != VAD_THRESHOLD:
                vad_changed = True
            VAD_THRESHOLD = val
        elif ku == "VAD_MIN_SPEECH":
            val = float(vs)
            if val != VAD_MIN_SPEECH:
                vad_changed = True
            VAD_MIN_SPEECH = val
        elif ku == "SILENCE_TAIL":
            val = float(vs)
            if val != SILENCE_TAIL:
                vad_changed = True
            SILENCE_TAIL = val
        elif ku == "JOIN_WINDOW":
            JOIN_WINDOW = float(vs)
        elif ku == "MIN_PHRASE":
            MIN_PHRASE = float(vs)
        elif ku == "IDLE_OFF":
            IDLE_OFF = float(vs)
        elif ku == "IDLE_WARN":
            IDLE_WARN = float(vs)
        elif ku == "NUMBERS":
            NUMBERS = vs.lower() not in ("0", "no", "", "false")
        elif ku == "LOG_TEXT":
            LOG_TEXT = vs.lower() not in ("0", "no", "", "false")
        elif ku == "LOG_MAX_MB":
            LOG_MAX_MB = float(vs)
        elif ku == "LOG_BACKUPS":
            LOG_BACKUPS = max(1, int(float(vs)))
        elif ku == "ARCHIVE_PHRASES":
            ARCHIVE_PHRASES = vs.lower() not in ("0", "no", "", "false")
        elif ku == "KEEP_WARM_SEC":
            KEEP_WARM_SEC = float(vs)
        elif ku == "SLEEP_RECOVERY":
            SLEEP_RECOVERY = vs.lower() not in ("0", "no", "", "false")
        elif ku == "DUCK_ENABLED":
            DUCK_ENABLED = vs.lower() not in ("0", "no", "", "false")
            if not DUCK_ENABLED:
                _restore_volume(sync=False)
        elif ku == "DUCK_DIVISOR":
            DUCK_DIVISOR = max(1.1, float(vs))
        elif ku == "DUCK_FADE_MS":
            DUCK_FADE_MS = max(0, int(float(vs)))
        elif ku == "TAP_GAP":
            TAP_GAP = float(vs)
        elif ku == "TAP_MAX_HOLD":
            TAP_MAX_HOLD = float(vs)
        elif ku == "MIN_PEAK":
            MIN_PEAK = float(vs)
        elif ku == "PEAK_SNR":
            PEAK_SNR = float(vs)
        elif ku == "MIN_VOICED":
            MIN_VOICED = float(vs)
        elif ku == "ABS_FLOOR":
            ABS_FLOOR = float(vs)
        elif ku == "SNR_FACTOR":
            SNR_FACTOR = float(vs)
        elif ku == "MAX_GAIN":
            MAX_GAIN = float(vs)
        elif ku == "LANGUAGE":
            LANGUAGE = vs
            _forced_lang[0] = vs
        elif ku == "LANG_CYCLE":
            LANG_CYCLE = [x.strip() for x in vs.split(",")]

    if vad_changed:
        threading.Thread(target=_load_silero_vad, daemon=True).start()
    _tray_refresh()
    return needs_restart


_initial_settings = dict(_settings)


def _prev_or_default(key):
    return _initial_settings.get(key, "")


def _open_settings_dialog():
    """Schedule Tkinter Settings window on the main UI thread."""
    if _ui is None:
        return
    _ui.root.after(0, _show_settings_dialog)


def _show_settings_dialog():
    from tkinter import ttk, messagebox, filedialog

    existing = _settings_win[0]
    if existing is not None:
        try:
            if existing.winfo_exists():
                existing.deiconify()
                existing.lift()
                existing.focus_force()
                return
        except Exception:
            pass

    win = tk.Toplevel(_ui.root)
    win.title("Налаштування — Offline Voice Typing")
    win.attributes("-topmost", False)
    _settings_win[0] = win

    style = ttk.Style(win)
    try:
        style.theme_use("vista")
    except Exception:
        pass

    # Pack the bottom action bar FIRST so Tk always reserves its height
    # and never clips the Save / Cancel buttons on smaller or scaled screens.
    bar = ttk.Frame(win, padding=(10, 6, 10, 10))
    bar.pack(side="bottom", fill="x")
    ttk.Separator(win, orient="horizontal").pack(side="bottom", fill="x", padx=10)

    nb = ttk.Notebook(win)
    nb.pack(side="top", fill="both", expand=True, padx=10, pady=(10, 4))

    tab_main = ttk.Frame(nb, padding=12)
    tab_ctrl = ttk.Frame(nb, padding=12)
    tab_audio = ttk.Frame(nb, padding=12)
    tab_sys = ttk.Frame(nb, padding=12)
    nb.add(tab_main, text="Основне")
    nb.add(tab_ctrl, text="Керування")
    nb.add(tab_audio, text="Аудіо та VAD")
    nb.add(tab_sys, text="Система та логи")

    vars_map = {}

    def _var_str(key, default):
        v = tk.StringVar(value=str(_settings.get(key, default)))
        vars_map[key] = v
        return v

    def _var_bool(key, default):
        raw = str(_settings.get(key, "1" if default else "0")).strip().lower()
        v = tk.BooleanVar(value=raw not in ("0", "no", "", "false"))
        vars_map[key] = v
        return v

    def _row(parent, r, label, widget):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=(0, 12), pady=5)
        widget.grid(row=r, column=1, sticky="ew", pady=5)

    for tab in (tab_main, tab_ctrl, tab_audio, tab_sys):
        tab.columnconfigure(1, weight=1)

    # --- Tab 1: Основне ---
    _row(tab_main, 0, "Рушій (ENGINE):",
         ttk.Combobox(tab_main, textvariable=_var_str("ENGINE", ENGINE),
                      values=("local", "stt", "chat"), state="readonly"))
    _row(tab_main, 1, "Локальний бекенд:",
         ttk.Combobox(tab_main, textvariable=_var_str("LOCAL_BACKEND", LOCAL_BACKEND),
                      values=("sherpa", "onnx-asr"), state="readonly"))

    model_frame = ttk.Frame(tab_main)
    model_var = _var_str("LOCAL_MODEL", LOCAL_MODEL)
    ttk.Entry(model_frame, textvariable=model_var).pack(side="left", fill="x", expand=True)

    def _browse_model():
        chosen = filedialog.askdirectory(initialdir=str(MODELS_DIR), title="Оберіть папку моделі")
        if chosen:
            try:
                rel = Path(chosen).resolve().relative_to(BASE_DIR.resolve())
                model_var.set(str(rel))
            except Exception:
                model_var.set(chosen)

    ttk.Button(model_frame, text="Огляд...", width=9, command=_browse_model).pack(side="left", padx=(6, 0))
    _row(tab_main, 2, "Локальна модель:", model_frame)

    _row(tab_main, 3, "Квантування:",
         ttk.Combobox(tab_main, textvariable=_var_str("LOCAL_QUANT", LOCAL_QUANT),
                      values=("int8", "fp32"), state="readonly"))
    _row(tab_main, 4, "Потоки CPU (LOCAL_THREADS):",
         ttk.Spinbox(tab_main, from_=1, to=24, textvariable=_var_str("LOCAL_THREADS", LOCAL_THREADS)))
    _row(tab_main, 5, "Мова за замовчуванням:",
         ttk.Combobox(tab_main, textvariable=_var_str("LANGUAGE", LANGUAGE),
                      values=("", "uk", "en"), state="normal"))
    _row(tab_main, 6, "Цикл мов (LANG_CYCLE):",
         ttk.Entry(tab_main, textvariable=_var_str("LANG_CYCLE", ",".join(LANG_CYCLE))))
    _row(tab_main, 7, "Клавіша зміни мови:",
         ttk.Entry(tab_main, textvariable=_var_str("LANG_HOTKEY", LANG_HOTKEY)))
    ttk.Checkbutton(tab_main, text="Переводити числівники в цифри (NUMBERS)",
                    variable=_var_bool("NUMBERS", NUMBERS)).grid(
        row=8, column=0, columnspan=2, sticky="w", pady=(8, 3))
    ttk.Checkbutton(tab_main, text="Резерв у хмару при помилці локальної моделі (LOCAL_FALLBACK)",
                    variable=_var_bool("LOCAL_FALLBACK", LOCAL_FALLBACK)).grid(
        row=9, column=0, columnspan=2, sticky="w", pady=3)
    ttk.Label(tab_main, text="Примітка: зміна рушія, моделі, потоків або клавіш потребує перезапуску.",
              foreground="#555555").grid(row=10, column=0, columnspan=2, sticky="w", pady=(10, 0))

    # --- Tab 2: Керування ---
    _row(tab_ctrl, 0, "Гаряча клавіша (HOTKEY):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("HOTKEY", HOTKEY)))
    _row(tab_ctrl, 1, "Подвійний тап (DOUBLE_TAP):",
         ttk.Combobox(tab_ctrl, textvariable=_var_str("DOUBLE_TAP", DOUBLE_TAP),
                      values=("ctrl", "shift", "alt", ""), state="readonly"))
    _row(tab_ctrl, 2, "Пауза між тапами, с (TAP_GAP):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("TAP_GAP", TAP_GAP)))
    _row(tab_ctrl, 3, "Макс. утримання, с (TAP_MAX_HOLD):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("TAP_MAX_HOLD", TAP_MAX_HOLD)))
    _row(tab_ctrl, 4, "Автовимкнення тиші, с (IDLE_OFF):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("IDLE_OFF", IDLE_OFF)))
    _row(tab_ctrl, 5, "Попередження до вимк., с (IDLE_WARN):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("IDLE_WARN", IDLE_WARN)))
    _row(tab_ctrl, 6, "Пауза кінця фрази, с (SILENCE_TAIL):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("SILENCE_TAIL", SILENCE_TAIL)))
    _row(tab_ctrl, 7, "Вікно склейки речень, с (JOIN_WINDOW):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("JOIN_WINDOW", JOIN_WINDOW)))
    _row(tab_ctrl, 8, "Мін. довжина фрази, с (MIN_PHRASE):",
         ttk.Entry(tab_ctrl, textvariable=_var_str("MIN_PHRASE", MIN_PHRASE)))

    # --- Tab 3: Аудіо та VAD ---
    mic_frame = ttk.Frame(tab_audio)
    mic_var = _var_str("INPUT_DEVICE", INPUT_DEVICE)
    mic_combo = ttk.Combobox(mic_frame, textvariable=mic_var, state="normal")
    mic_combo.pack(side="left", fill="x", expand=True)

    def _reload_mics(refresh=False):
        devs = _list_input_devices(refresh=refresh)
        mic_combo["values"] = [""] + [name for _, name, _ in devs]

    ttk.Button(mic_frame, text="Оновити", width=9,
               command=lambda: _reload_mics(refresh=True)).pack(side="left", padx=(6, 0))
    _reload_mics(refresh=False)
    _row(tab_audio, 0, "Мікрофон (порожньо = системний):", mic_frame)
    _row(tab_audio, 1, "Режим VAD (VAD_MODE):",
         ttk.Combobox(tab_audio, textvariable=_var_str("VAD_MODE", VAD_MODE),
                      values=("silero", "rms"), state="readonly"))
    _row(tab_audio, 2, "Модель Silero VAD:",
         ttk.Entry(tab_audio, textvariable=_var_str("VAD_MODEL", VAD_MODEL)))
    _row(tab_audio, 3, "Поріг Silero (0.1–0.9):",
         ttk.Entry(tab_audio, textvariable=_var_str("VAD_THRESHOLD", VAD_THRESHOLD)))
    _row(tab_audio, 4, "Мін. мова Silero, с:",
         ttk.Entry(tab_audio, textvariable=_var_str("VAD_MIN_SPEECH", VAD_MIN_SPEECH)))
    ttk.Checkbutton(tab_audio, text="Автоприглушення системного звуку під час диктування (DUCK_ENABLED)",
                    variable=_var_bool("DUCK_ENABLED", DUCK_ENABLED)).grid(
        row=5, column=0, columnspan=2, sticky="w", pady=(8, 2))
    _row(tab_audio, 6, "У скільки разів тихіше / Фейд, мс:",
         _pair_entry(tab_audio, _var_str("DUCK_DIVISOR", DUCK_DIVISOR), _var_str("DUCK_FADE_MS", DUCK_FADE_MS)))
    ttk.Separator(tab_audio, orient="horizontal").grid(
        row=7, column=0, columnspan=2, sticky="ew", pady=8)
    ttk.Label(tab_audio, text="Резервний RMS-фільтр (використовується при VAD_MODE=rms):",
              foreground="#555555").grid(row=8, column=0, columnspan=2, sticky="w", pady=(0, 4))
    _row(tab_audio, 9, "MIN_PEAK / PEAK_SNR:",
         _pair_entry(tab_audio, _var_str("MIN_PEAK", MIN_PEAK), _var_str("PEAK_SNR", PEAK_SNR)))
    _row(tab_audio, 10, "MIN_VOICED / ABS_FLOOR:",
         _pair_entry(tab_audio, _var_str("MIN_VOICED", MIN_VOICED), _var_str("ABS_FLOOR", ABS_FLOOR)))
    _row(tab_audio, 11, "SNR_FACTOR / MAX_GAIN:",
         _pair_entry(tab_audio, _var_str("SNR_FACTOR", SNR_FACTOR), _var_str("MAX_GAIN", MAX_GAIN)))

    # --- Tab 4: Система та логи ---
    ttk.Checkbutton(tab_sys, text="Автовідновлення після сну / Modern Standby (SLEEP_RECOVERY)",
                    variable=_var_bool("SLEEP_RECOVERY", SLEEP_RECOVERY)).grid(
        row=0, column=0, columnspan=2, sticky="w", pady=3)
    _row(tab_sys, 1, "Тихий прогрів RAM, с (0 = вимк.):",
         ttk.Entry(tab_sys, textvariable=_var_str("KEEP_WARM_SEC", KEEP_WARM_SEC)))
    ttk.Checkbutton(tab_sys, text="Записувати розпізнаний текст у dictate.log (LOG_TEXT)",
                    variable=_var_bool("LOG_TEXT", LOG_TEXT)).grid(
        row=2, column=0, columnspan=2, sticky="w", pady=(8, 3))
    ttk.Checkbutton(tab_sys, text="Архівувати WAV/текст останніх фраз у phrases\\ (ARCHIVE_PHRASES)",
                    variable=_var_bool("ARCHIVE_PHRASES", ARCHIVE_PHRASES)).grid(
        row=3, column=0, columnspan=2, sticky="w", pady=3)
    _row(tab_sys, 4, "Макс. розмір логу, МБ (LOG_MAX_MB):",
         ttk.Entry(tab_sys, textvariable=_var_str("LOG_MAX_MB", LOG_MAX_MB)))
    _row(tab_sys, 5, "Архівних логів (LOG_BACKUPS):",
         ttk.Spinbox(tab_sys, from_=1, to=10, textvariable=_var_str("LOG_BACKUPS", LOG_BACKUPS)))

    ttk.Separator(tab_sys, orient="horizontal").grid(
        row=6, column=0, columnspan=2, sticky="ew", pady=10)
    hhook = _kb_hook_state.get("hhook")
    status_txt = (
        "PID: %d  |  %s\n"
        "Хук клавіатури: %s (подій: %d, останнє: %s)\n"
        "Активний VAD: %s%s\n"
        "Модель: %s (%s)\n"
        "Мікрофон: %s"
    ) % (
        os.getpid(), _fmt_mem(),
        ("0x%x" % hhook) if hhook else "не встановлено",
        _kb_hook_state["key_count"], _fmt_key_age(),
        _vad["mode"], (" (err: %s)" % _vad["error"]) if _vad["error"] else "",
        LOCAL_MODEL, "готова" if _local["model"] is not None else "не завантажена",
        _active_input_name[0] or "системний",
    )
    ttk.Label(tab_sys, text=status_txt, justify="left", foreground="#333333").grid(
        row=7, column=0, columnspan=2, sticky="w", pady=(0, 8))

    quick = ttk.Frame(tab_sys)
    quick.grid(row=8, column=0, columnspan=2, sticky="w")
    ttk.Button(quick, text="Перевстановити хук",
               command=lambda: threading.Thread(target=_reinstall_kb_hooks, args=("gui",), daemon=True).start()).pack(side="left", padx=(0, 6))
    ttk.Button(quick, text="Відкрити лог", command=lambda: _open_path(LOG_FILE)).pack(side="left", padx=(0, 6))
    ttk.Button(quick, text="Словник", command=lambda: _open_path(REPL_FILE)).pack(side="left", padx=(0, 6))
    ttk.Button(quick, text="Папка проєкту", command=lambda: _open_path(BASE_DIR)).pack(side="left")

    # --- Bottom action bar callbacks & buttons (already packed at bottom) ---
    def _collect_and_save(do_restart=False):
        float_keys = {
            "TAP_GAP", "TAP_MAX_HOLD", "IDLE_OFF", "IDLE_WARN", "SILENCE_TAIL",
            "JOIN_WINDOW", "MIN_PHRASE", "VAD_THRESHOLD", "VAD_MIN_SPEECH",
            "MIN_PEAK", "PEAK_SNR", "MIN_VOICED", "ABS_FLOOR", "SNR_FACTOR",
            "MAX_GAIN", "KEEP_WARM_SEC", "LOG_MAX_MB", "DUCK_DIVISOR",
        }
        int_keys = {"LOCAL_THREADS", "LOG_BACKUPS", "DUCK_FADE_MS"}
        updates = {}
        try:
            for k, v in vars_map.items():
                if isinstance(v, tk.BooleanVar):
                    updates[k] = "1" if v.get() else "0"
                else:
                    s = v.get().strip()
                    if k in float_keys:
                        float(s.replace(",", "."))
                        s = s.replace(",", ".")
                    elif k in int_keys:
                        int(s)
                    updates[k] = s
        except ValueError as exc:
            messagebox.showerror("Помилка вводу", "Перевірте числові поля:\n%s" % exc, parent=win)
            return

        try:
            save_settings_file(updates)
        except Exception as exc:
            messagebox.showerror("Помилка збереження", str(exc), parent=win)
            return

        needs_restart = _apply_runtime_settings(updates)
        log("settings saved via GUI (%d keys, restart_needed=%s)" % (len(updates), needs_restart))
        if do_restart:
            win.destroy()
            _settings_win[0] = None
            restart_app()
            return
        if needs_restart:
            if messagebox.askyesno(
                "Потрібен перезапуск",
                "Збережено! Щоб застосувати ці параметри, потрібен перезапуск:\n%s\n\nПерезапустити зараз?"
                % ", ".join(needs_restart),
                parent=win,
            ):
                win.destroy()
                _settings_win[0] = None
                restart_app()
                return
        win.destroy()
        _settings_win[0] = None

    ttk.Button(bar, text="Скасувати", command=win.destroy).pack(side="right", padx=(6, 0))
    ttk.Button(bar, text="Зберегти і перезапустити",
               command=lambda: _collect_and_save(do_restart=True)).pack(side="right", padx=(6, 0))
    ttk.Button(bar, text="Зберегти",
               command=lambda: _collect_and_save(do_restart=False)).pack(side="right")

    win.update_idletasks()
    sw = win.winfo_screenwidth()
    sh = win.winfo_screenheight()
    w = min(max(win.winfo_reqwidth() + 24, 650), max(600, sw - 80))
    h = min(max(win.winfo_reqheight() + 20, 600), max(540, sh - 100))
    win.geometry("%dx%d" % (w, h))
    win.minsize(min(600, w), min(520, h))
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    win.lift()
    win.focus_force()


def _pair_entry(parent, v1, v2):
    from tkinter import ttk
    f = ttk.Frame(parent)
    ttk.Entry(f, textvariable=v1, width=12).pack(side="left", fill="x", expand=True)
    ttk.Label(f, text=" / ").pack(side="left")
    ttk.Entry(f, textvariable=v2, width=12).pack(side="left", fill="x", expand=True)
    return f


def _build_tray_menu():
    import pystray
    from pystray import MenuItem as Item

    def _lang_item(label, code):
        def _act(icon, item):
            _set_language_direct(code)

        def _chk(item):
            return (_forced_lang[0] or "") == code

        return Item(label, _act, checked=_chk, radio=True)

    def _make_mic_items():
        items = [
            Item(
                "За замовчуванням (система)",
                lambda icon, item: _select_input_device(""),
                checked=lambda item: not INPUT_DEVICE,
                radio=True,
            )
        ]
        devs = _tray.get("devices_cache") or _list_input_devices(refresh=False)
        for _, name, is_def in devs:
            label = name + (" (система)" if is_def else "")

            def _make_act(n):
                return lambda icon, item: _select_input_device(n)

            def _make_chk(n):
                return lambda item: INPUT_DEVICE.lower() == n.lower()

            items.append(Item(label, _make_act(name), checked=_make_chk(name), radio=True))
        items.append(pystray.Menu.SEPARATOR)
        items.append(Item("Оновити список мікрофонів", lambda icon, item: _refresh_tray_mics()))
        return items

    def _status_text(item):
        mode = "АКТИВНЕ" if _active else "Очікування"
        lang = (_forced_lang[0] or "АВТО").upper()
        return "%s | %s | %s | VAD: %s" % (mode, lang, ENGINE, _vad["mode"])

    def _toggle_text(item):
        return "Зупинити диктування" if _active else "Почати диктування"

    def _make_lang_items():
        labels = {
            "": "АВТО",
            "uk": "Українська (UK)",
            "en": "Англійська (EN)",
            "ru": "Російська (RU)",
            "de": "Німецька (DE)",
        }
        codes = []
        for c in (LANG_CYCLE or ["", "uk", "en"]):
            cl = c.strip().lower()
            if cl not in codes:
                codes.append(cl)
        if "" not in codes:
            codes.insert(0, "")
        return [_lang_item(labels.get(c, c.upper()), c) for c in codes]

    def _toggle_duck(icon, item):
        global DUCK_ENABLED
        DUCK_ENABLED = not DUCK_ENABLED
        save_settings_file({"DUCK_ENABLED": "1" if DUCK_ENABLED else "0"})
        log("ducking toggled -> %s (tray)" % ("ON" if DUCK_ENABLED else "OFF"))
        if not DUCK_ENABLED:
            _restore_volume(sync=False)
        elif _active:
            _duck_volume(delay=0.05)
        _tray_refresh()

    return pystray.Menu(
        Item(_status_text, None, enabled=False),
        Item(_toggle_text, lambda icon, item: toggle(), default=True),
        Item("Мова", pystray.Menu(_make_lang_items)),
        Item("Мікрофон", pystray.Menu(_make_mic_items)),
        Item("Автоприглушення звуку", _toggle_duck, checked=lambda item: DUCK_ENABLED),
        pystray.Menu.SEPARATOR,
        Item("Налаштування...", lambda icon, item: _open_settings_dialog()),
        Item("Перезавантажити словник", lambda icon, item: reload_replacements()),
        Item("Перевстановити хук клавіатури",
             lambda icon, item: threading.Thread(target=_reinstall_kb_hooks, args=("tray",), daemon=True).start()),
        Item("Файли", pystray.Menu(
            Item("Відкрити dictate.log", lambda icon, item: _open_path(LOG_FILE)),
            Item("Відкрити settings.txt", lambda icon, item: _open_path(SETTINGS_FILE)),
            Item("Відкрити replacements.txt", lambda icon, item: _open_path(REPL_FILE)),
            Item("Відкрити папку проєкту", lambda icon, item: _open_path(BASE_DIR)),
        )),
        pystray.Menu.SEPARATOR,
        Item("Перезапустити", lambda icon, item: restart_app()),
        Item("Вихід", lambda icon, item: quit_app()),
    )


def _refresh_tray_mics():
    _tray["devices_cache"] = _list_input_devices(refresh=True)
    _tray_refresh()


def _start_tray():
    try:
        import pystray
        _tray["devices_cache"] = _list_input_devices(refresh=False)
        for st in ("off", "idle", "speech", "work", "error", "fade"):
            _tray["icons"][st] = _make_tray_icon_image(st)
        icon = pystray.Icon(
            "OfflineVoiceTyping",
            _tray["icons"]["off"],
            _tray_tooltip(),
            _build_tray_menu(),
        )
        _tray["icon"] = icon

        def _run():
            try:
                icon.run()
            except Exception as exc:
                log("WARNING tray exited: %s" % exc)

        threading.Thread(target=_run, name="tray-icon", daemon=True).start()
        log("tray icon started")
    except Exception as exc:
        log("WARNING tray unavailable: %s" % exc)


def _stop_tray():
    icon = _tray.get("icon")
    if icon is not None:
        try:
            icon.stop()
        except Exception:
            pass
        _tray["icon"] = None


def restart_app():
    if _shutting_down[0]:
        return
    _shutting_down[0] = True
    log("restarting application...")
    try:
        import subprocess
        python_exe = sys.executable
        args = [python_exe, str(BASE_DIR / "dictate.py"), "--wait-mutex"]
        subprocess.Popen(args, cwd=str(BASE_DIR), close_fds=True)
    except Exception as exc:
        log("ERROR restart spawn failed: %s" % exc)
        _shutting_down[0] = False
        return
    quit_app(from_restart=True)


def quit_app(from_restart=False):
    if not from_restart and _shutting_down[0]:
        return
    _shutting_down[0] = True
    if not from_restart:
        log("quit requested")
    try:
        if _active:
            stop_dictation()
    except Exception:
        pass
    try:
        _restore_volume_sync()
    except Exception:
        pass
    _stop_tray()
    try:
        _stop_managed_kb_hook()
    except Exception:
        pass
    try:
        if _ui is not None:
            _ui.root.after(0, _ui.root.quit)
    except Exception:
        pass


def _single_instance(wait_sec=0.0):
    """Два екземпляри = кожна фраза вставляється двічі. Іменований м'ютекс
    Windows живе, поки живий процес, тож після краху нічого чистити не треба."""
    try:
        # ctypes.windll.kernel32.GetLastError() ненадійний: ctypes сам робить
        # WinAPI-виклики між CreateMutexW і GetLastError і затирає код помилки.
        # Потрібен WinDLL(use_last_error=True) + ctypes.get_last_error().
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        deadline = time.time() + max(0.0, wait_sec)
        while True:
            handle = k32.CreateMutexW(None, False, "Local\\UkrainianVoiceTyping")
            if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
                _mutex.append(handle)
                return True
            if handle:
                k32.CloseHandle(handle)
            if time.time() >= deadline:
                return False
            time.sleep(0.2)
    except Exception as exc:
        log("WARNING single-instance check failed: %s" % exc)
    return True


def main():
    global _ui
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    _install_crash_loggers()
    log("=" * 50)
    wait_mutex = "--wait-mutex" in sys.argv
    if not _single_instance(wait_sec=8.0 if wait_mutex else 0.0):
        log("another instance is already running - exiting (pid=%d)" % os.getpid())
        sys.exit(0)
    model_name = {"local": LOCAL_MODEL, "chat": CHAT_MODEL}.get(ENGINE, STT_MODEL)
    log("Dictation starting, pid=%d py=%s os=%s engine=%s model=%s lang=%s vad=%s log_text=%s (%s)"
        % (os.getpid(), sys.version.split()[0], platform.platform(),
           ENGINE, model_name, LANGUAGE or "auto", VAD_MODE, LOG_TEXT, _fmt_mem()))
    _disable_power_throttling()
    threading.Thread(target=_load_silero_vad, name="vad-loader", daemon=True).start()
    if ENGINE == "local":
        log("cloud reserve: %s (used while the model loads, on failure, "
            "and for a forced language via %s)" % (STT_MODEL, LANG_HOTKEY))
        if LOCAL_ON_DEMAND:
            log("local model mode: on-demand (loads on dictation ON, unloads %.0fs after OFF)"
                % LOCAL_UNLOAD_DELAY)
            if LOCAL_PRECACHE_DELAY > 0:
                log("local model precache scheduled in %.0fs" % LOCAL_PRECACHE_DELAY)
                pt = threading.Timer(LOCAL_PRECACHE_DELAY, _precache_local_model_files)
                pt.daemon = True
                pt.start()
        else:
            threading.Thread(target=_load_local_model, daemon=True).start()
    elif ENGINE == "stt":
        log("cloud reserve (hedge): %s" % (STT_RESERVE or "same model"))
        if LOCAL_FALLBACK:
            log("offline fallback: local %s" % LOCAL_MODEL)
            threading.Thread(target=_load_local_model, daemon=True).start()
    if not get_api_key():
        if ENGINE == "local":
            log("WARNING: no API key in %s - no cloud reserve" % KEY_FILE)
        else:
            log("ERROR: no API key in %s" % KEY_FILE)
            beep("error")
            sys.exit(1)
    try:
        _, dev_name, _ = _resolve_input_device(refresh=False)
        _active_input_name[0] = dev_name
        log("input device: %s" % dev_name)
    except Exception as exc:
        log("WARNING input device: %s" % exc)

    threading.Thread(target=segmenter_worker, daemon=True).start()
    threading.Thread(target=dispatcher_worker, daemon=True).start()
    threading.Thread(target=paster_worker, daemon=True).start()
    threading.Thread(target=idle_watchdog, daemon=True).start()

    # Register hotkeys & install a managed WH_KEYBOARD_LL hook so sleep recovery
    # can cleanly unhook and reinstall it after Modern Standby.
    with _kb_hook_lock:
        hook_ok = _start_managed_kb_hook()
        registered = _register_all_hotkeys(log_details=True)
        if not registered and not DOUBLE_TAP:
            log("ERROR: no hotkey could be registered")
            beep("error")
            sys.exit(1)
        hhook = _kb_hook_state.get("hhook")
        log("kb hook installed: ok=%s hhook=%s"
            % (hook_ok, ("0x%x" % hhook) if hhook else "none"))
    atexit.register(_stop_managed_kb_hook)

    if SLEEP_RECOVERY:
        threading.Thread(target=_power_monitor_worker, name="power-monitor", daemon=True).start()
    if SLEEP_RECOVERY or KEEP_WARM_SEC > 0:
        threading.Thread(target=_health_watchdog_worker, name="health-watchdog", daemon=True).start()

    _ui = Badge()
    _start_tray()
    log("ready (%s)" % _fmt_mem())
    # 19.11: при HOTKEY=none список порожній - падали з IndexError одразу
    # після "ready", програма тихо зникала.
    start_key = registered[0] if registered else "2× %s" % (DOUBLE_TAP or "?")
    ui("off", "Диктування: %s" % start_key)
    threading.Timer(3.0, lambda: _ui and _ui.hide()).start()
    _ui.run()


if __name__ == "__main__":
    main()
