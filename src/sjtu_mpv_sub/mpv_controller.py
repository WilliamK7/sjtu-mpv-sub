"""mpv EDL playlist builder, launcher, and Windows Named Pipe JSON IPC client."""

from __future__ import annotations

import ctypes
import json
import logging
import subprocess
import sys
import time
from ctypes import wintypes
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sjtu_mpv_sub.models import SubtitleDisplayMode

logger = logging.getLogger(__name__)


class EdlSegment(BaseModel):
    """One virtual segment inside an mpv EDL timeline."""

    url: str
    duration_sec: float
    title: str = ""


def quote_edl_url(url: str) -> str:
    """Length-prefix quote URLs so query strings (?key=...) and commas never break EDL parsing."""
    raw = url.encode("utf-8")
    return f"%{len(raw)}%{url}"


def sanitize_edl_title(title: str) -> str:
    """Remove characters that act as EDL record/field delimiters."""
    cleaned = " ".join(title.replace("\r", " ").replace("\n", " ").split())
    cleaned = cleaned.replace(",", " ").replace(";", " ").replace("%", "")
    return " ".join(cleaned.split()) or "Section"


def build_edl(segments: list[EdlSegment], *, include_chapters: bool = True) -> str:
    """Generate an LF-delimited mpv EDL v0 document."""
    if not segments:
        raise ValueError("Cannot build EDL with zero segments")

    lines = ["# mpv EDL v0"]
    if not include_chapters:
        lines.append("!no_chapters")

    for seg in segments:
        dur = max(0.1, float(seg.duration_sec))
        entry = f"{quote_edl_url(seg.url)},0,{dur:.3f}"
        if include_chapters and seg.title.strip():
            entry += f",title={sanitize_edl_title(seg.title)}"
        lines.append(entry)

    return "\n".join(lines) + "\n"


def write_edl(path: Path, content: str) -> None:
    """Write EDL with strict LF line endings (mpv rejects CRLF on the header line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))


class MpvIpcClient:
    """Minimal synchronous client for mpv Windows Named Pipe JSON IPC."""

    def __init__(self, pipe_path: str) -> None:
        self.pipe_path = pipe_path

    def send_command(self, command: list[Any]) -> dict[str, Any]:
        """Send one JSON IPC command and return the matching response packet."""
        payload = (json.dumps({"command": command}, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with open(self.pipe_path, "r+b", buffering=0) as pipe:
                pipe.write(payload)
                while True:
                    line = pipe.readline()
                    if not line:
                        return {"error": "eof"}
                    text = line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        obj = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and "error" in obj:
                        return obj
        except OSError as exc:
            return {"error": f"pipe_unavailable: {exc}"}

    def wait_ready(self, timeout: float = 12.0) -> bool:
        """Wait until mpv pipe is accepting commands and tracks have loaded."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            resp = self.send_command(["get_property", "track-list"])
            if resp.get("error") == "success" and isinstance(resp.get("data"), list) and len(resp["data"]) > 0:
                return True
            time.sleep(0.15)
        return False

    def reload_subtitles(self) -> bool:
        """Ask mpv to reload its external subtitle file."""
        resp = self.send_command(["sub-reload"])
        if resp.get("error") == "success":
            return True
        if resp.get("error") == "error running command":
            time.sleep(0.25)
            resp = self.send_command(["sub-reload"])
            return resp.get("error") == "success"
        logger.debug("mpv sub-reload response: %s", resp)
        return False

    def show_osd(self, text: str, duration_ms: int = 3000) -> bool:
        """Display a brief OSD toast inside mpv."""
        resp = self.send_command(["show-text", text, duration_ms])
        return resp.get("error") == "success"

    def get_property(self, name: str) -> Any:
        """Read a single mpv property via JSON IPC, returning None if unavailable."""
        resp = self.send_command(["get_property", name])
        if resp.get("error") == "success":
            return resp.get("data")
        return None

    def get_time_pos(self) -> float | None:
        """Return current mpv playback timestamp in seconds, or None if unavailable."""
        val = self.get_property("time-pos")
        if val is None:
            return None
        try:
            return max(0.0, float(val))
        except (TypeError, ValueError):
            return None

    def seek_absolute(self, seconds: float) -> bool:
        """Seek mpv immediately to an absolute timestamp in seconds."""
        target = max(0.0, float(seconds))
        resp = self.send_command(["seek", target, "absolute+exact"])
        return resp.get("error") == "success"

    def send_hud_state(self, payload: dict[str, Any]) -> bool:
        """Push structured subtitle progress state to the bundled Lua HUD script."""
        encoded = json.dumps(payload, ensure_ascii=False)
        resp = self.send_command(["script-message-to", "sjtu_sub_hud", "update", encoded])
        return resp.get("error") == "success"

    def clear_hud(self) -> bool:
        """Hide/clear the bundled Lua HUD overlay."""
        resp = self.send_command(["script-message-to", "sjtu_sub_hud", "clear"])
        return resp.get("error") == "success"

    def consume_user_cancel_flag(self) -> bool:
        """Return True if the user triggered background cancellation from inside mpv."""
        return bool(self.get_property("user-data/sjtu-sub/cancel"))


_GW_OWNER = 4
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_TOPMOST = 0x00000008
_SW_RESTORE = 9
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_SHOWWINDOW = 0x0040
_INPUT_KEYBOARD = 1
_VK_MENU = 0x12
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002

if sys.platform == "win32":
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
else:  # pragma: no cover
    _WNDENUMPROC = Any


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


@lru_cache(maxsize=1)
def _get_win32_apis() -> tuple[Any, Any]:
    """Load and type-annotate user32 and kernel32 DLL handles for 64-bit-safe calls."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL

    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL

    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL

    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND

    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = wintypes.LONG

    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int

    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND

    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL

    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL

    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL

    user32.SetActiveWindow.argtypes = [wintypes.HWND]
    user32.SetActiveWindow.restype = wintypes.HWND

    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL

    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL

    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT

    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short

    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    return user32, kernel32


def find_process_window(pid: int) -> int | None:
    """Return the main visible top-level HWND owned by pid, prioritizing mpv windows."""
    if sys.platform != "win32" or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None

    user32, _ = _get_win32_apis()
    mpv_matches: list[int] = []
    fallback_matches: list[int] = []

    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        proc_id = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
        if int(proc_id.value) != pid:
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        if user32.GetWindow(hwnd, _GW_OWNER):
            return True
        if user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW:
            return True

        is_iconic = bool(user32.IsIconic(hwnd))
        if not is_iconic:
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            if (rect.right - rect.left) <= 0 or (rect.bottom - rect.top) <= 0:
                return True

        buf = ctypes.create_unicode_buffer(128)
        length = user32.GetClassNameW(hwnd, buf, len(buf))
        class_name = buf.value[:length] if length > 0 else ""
        if class_name.lower() == "mpv":
            mpv_matches.append(int(hwnd))
        else:
            fallback_matches.append(int(hwnd))
        return True

    cb = _WNDENUMPROC(_enum_cb)
    user32.EnumWindows(cb, 0)
    if mpv_matches:
        return mpv_matches[0]
    if fallback_matches:
        return fallback_matches[0]
    return None


def bring_window_to_foreground(hwnd: int) -> bool:
    """Bring an existing Windows HWND to the foreground with keyboard focus without pinning ontop."""
    if sys.platform != "win32" or not hwnd:
        return False

    user32, kernel32 = _get_win32_apis()
    if not user32.IsWindow(hwnd):
        return False
    if user32.GetForegroundWindow() == hwnd:
        return True

    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, _SW_RESTORE)

    def _attach_and_activate() -> None:
        cur_tid = int(kernel32.GetCurrentThreadId())
        fg_hwnd = user32.GetForegroundWindow()
        fg_tid = int(user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        target_tid = int(user32.GetWindowThreadProcessId(hwnd, None))

        attached_fg = False
        attached_target = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            if target_tid and target_tid != cur_tid and target_tid != fg_tid:
                attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.SetActiveWindow(hwnd)
        finally:
            if attached_target:
                user32.AttachThreadInput(cur_tid, target_tid, False)
            if attached_fg:
                user32.AttachThreadInput(cur_tid, fg_tid, False)

    def _send_vk_menu(key_up: bool) -> bool:
        flags = _KEYEVENTF_EXTENDEDKEY | (_KEYEVENTF_KEYUP if key_up else 0)
        inp = _INPUT(
            type=_INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=_KEYBDINPUT(
                    wVk=_VK_MENU,
                    wScan=0,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        return int(user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))) == 1

    # Step A: Direct activation.
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    if user32.GetForegroundWindow() == hwnd:
        return True

    # Step B: Thread input queue attachment.
    _attach_and_activate()
    if user32.GetForegroundWindow() == hwnd:
        return True

    # Step C: Synthetic Alt key unlock (skip if user already holds Alt).
    if (user32.GetAsyncKeyState(_VK_MENU) & 0x8000) == 0:
        alt_down = _send_vk_menu(False)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            if user32.GetForegroundWindow() != hwnd:
                _attach_and_activate()
        finally:
            if alt_down:
                _send_vk_menu(True)
        if user32.GetForegroundWindow() == hwnd:
            return True

    # Step D: Last-resort Z-order topmost pulse (immediately cleared unless already topmost).
    was_topmost = bool(user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & _WS_EX_TOPMOST)
    swp_flags = _SWP_NOMOVE | _SWP_NOSIZE | _SWP_SHOWWINDOW
    user32.SetWindowPos(hwnd, wintypes.HWND(_HWND_TOPMOST), 0, 0, 0, 0, swp_flags)
    if not was_topmost:
        user32.SetWindowPos(hwnd, wintypes.HWND(_HWND_NOTOPMOST), 0, 0, 0, 0, swp_flags)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    return bool(user32.GetForegroundWindow() == hwnd)


def focus_process_window(
    proc: Any,
    *,
    timeout: float = 8.0,
    poll_interval: float = 0.05,
) -> bool:
    """Wait for a launched child process's visible main window and bring it to foreground."""
    if sys.platform != "win32":
        return False
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False

    poll_fn = getattr(proc, "poll", None)
    interval = max(0.01, float(poll_interval))
    deadline = time.monotonic() + max(0.0, float(timeout))
    hwnd: int | None = None

    while True:
        if callable(poll_fn) and poll_fn() is not None:
            return False
        hwnd = find_process_window(pid)
        if hwnd is not None:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.debug("Timed out waiting for visible window of mpv pid=%d", pid)
            return False
        time.sleep(min(interval, remaining))

    focused = bring_window_to_foreground(hwnd)
    if not focused and (not callable(poll_fn) or poll_fn() is None):
        time.sleep(0.12)
        if not callable(poll_fn) or poll_fn() is None:
            hwnd = find_process_window(pid) or hwnd
            focused = bring_window_to_foreground(hwnd)

    if focused:
        logger.info("Brought mpv window (pid=%d, hwnd=0x%x) to foreground", pid, hwnd)
    else:
        logger.debug("Failed to bring mpv window (pid=%d, hwnd=0x%x) to foreground", pid, hwnd)
    return focused


def get_hud_script_path() -> Path:
    """Return the path to the bundled mpv Lua HUD script."""
    return Path(__file__).resolve().parent / "mpv_scripts" / "sjtu_sub_hud.lua"


def get_thumb_script_path() -> Path:
    """Return the path to the bundled Referer-aware uosc thumbnailer script."""
    return Path(__file__).resolve().parent / "mpv_scripts" / "sjtu_thumb.lua"


def build_mpv_pipe_path(job_id: str) -> str:
    """Return a clean Windows named pipe path for a playback job."""
    safe = "".join(c for c in job_id if c.isalnum() or c in ("-", "_"))
    return rf"\\.\pipe\sjtu-mpv-{safe}"


def launch_mpv(
    *,
    mpv_path: str,
    video_edl_path: Path,
    sub_path: Path,
    pipe_path: str,
    media_title: str,
    referer: str = "",
    audio_edl_path: Path | None = None,
    script_path: Path | None = None,
    thumb_script_path: Path | None = None,
    subtitle_display_mode: SubtitleDisplayMode | None = None,
    dock_margin_ratio: float = 0.14,
    extra_args: list[str] | None = None,
) -> subprocess.Popen[bytes]:
    """Launch mpv with EDL timeline, UTF-8 ASS subtitles, and IPC server enabled."""
    cmd: list[str] = [
        mpv_path,
        "--autocreate-playlist=no",
        "--sub-codepage=utf8",
        "--sub-use-margins=yes",
        "--sub-ass-force-margins=yes",
        f"--sub-file={sub_path}",
        f"--force-media-title={media_title}",
        f"--input-ipc-server={pipe_path}",
    ]
    if referer.strip():
        cmd.append(f"--http-header-fields=Referer: {referer.strip()}")
    if audio_edl_path is not None:
        cmd.append(f"--audio-file={audio_edl_path}")
    if script_path is not None and script_path.is_file():
        cmd.append(f"--script={script_path}")
        cmd.append(f"--script-opts-append=sjtu_sub_hud-dock_margin_ratio={dock_margin_ratio:.3f}")
        if subtitle_display_mode is not None:
            cmd.append(f"--script-opts-append=sjtu_sub_hud-initial_mode={subtitle_display_mode}")
    if thumb_script_path is not None and thumb_script_path.is_file():
        cmd.append(f"--script={thumb_script_path}")
        cmd.append("--script-opts-append=thumb_engine-load=no")
        cmd.append("--script-opts-append=uosc-thumbnail_provider=sjtu_thumb")
        cmd.append(f"--script-opts-append=sjtu_thumb-mpv_path={mpv_path}")
        if referer.strip():
            cmd.append(f"--script-opts-append=sjtu_thumb-referer={referer.strip()}")
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(video_edl_path))

    logger.info("Launching mpv: %s", " ".join(cmd))
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
