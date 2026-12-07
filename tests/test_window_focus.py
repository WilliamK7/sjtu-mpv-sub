"""Unit tests for Windows mpv foreground window discovery and activation helpers."""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from typing import Any

import pytest

from sjtu_mpv_sub import mpv_controller as mpv_ctrl


@dataclass
class _FakeWindow:
    hwnd: int
    pid: int
    tid: int = 100
    visible: bool = True
    owner: int = 0
    exstyle: int = 0
    iconic: bool = False
    rect: tuple[int, int, int, int] = (0, 0, 1280, 720)
    class_name: str = "mpv"


class _FakeWin32:
    def __init__(self, windows: list[_FakeWindow], *, foreground_hwnd: int = 999, cur_tid: int = 1) -> None:
        self.windows = {w.hwnd: w for w in windows}
        self.order = [w.hwnd for w in windows]
        self.foreground_hwnd = foreground_hwnd
        self.cur_tid = cur_tid
        self.async_key_states: dict[int, int] = {}
        self.events: list[tuple[str, Any]] = []
        self.attached_pairs: list[tuple[int, int]] = []
        self.allow_direct_fg = False
        self.allow_attach_fg = False
        self.allow_alt_fg = False
        self.allow_topmost_fg = False
        self.send_input_ok = True

    def EnumWindows(self, cb: Any, lparam: int) -> int:
        for hwnd in self.order:
            if not cb(hwnd, lparam):
                break
        return 1

    def GetWindowThreadProcessId(self, hwnd: int, pid_ptr: Any) -> int:
        win = self.windows.get(hwnd)
        if win is None:
            return 0
        if pid_ptr is not None:
            pid_ptr._obj.value = win.pid
        return win.tid

    def IsWindow(self, hwnd: int) -> int:
        return 1 if hwnd in self.windows else 0

    def IsWindowVisible(self, hwnd: int) -> int:
        win = self.windows.get(hwnd)
        return 1 if (win and win.visible) else 0

    def IsIconic(self, hwnd: int) -> int:
        win = self.windows.get(hwnd)
        return 1 if (win and win.iconic) else 0

    def GetWindow(self, hwnd: int, cmd: int) -> int | None:
        win = self.windows.get(hwnd)
        if win is None or cmd != mpv_ctrl._GW_OWNER:
            return None
        return win.owner or None

    def GetWindowLongW(self, hwnd: int, index: int) -> int:
        win = self.windows.get(hwnd)
        if win is None or index != mpv_ctrl._GWL_EXSTYLE:
            return 0
        return win.exstyle

    def GetClassNameW(self, hwnd: int, buf: Any, max_len: int) -> int:
        win = self.windows.get(hwnd)
        if win is None:
            return 0
        text = win.class_name[: max(0, max_len - 1)]
        buf.value = text
        return len(text)

    def GetWindowRect(self, hwnd: int, rect_ptr: Any) -> int:
        win = self.windows.get(hwnd)
        if win is None:
            return 0
        left, top, right, bottom = win.rect
        rect_ptr._obj.left = left
        rect_ptr._obj.top = top
        rect_ptr._obj.right = right
        rect_ptr._obj.bottom = bottom
        return 1

    def GetForegroundWindow(self) -> int | None:
        return self.foreground_hwnd or None

    def ShowWindow(self, hwnd: int, cmd: int) -> int:
        self.events.append(("ShowWindow", (hwnd, cmd)))
        if hwnd in self.windows and cmd == mpv_ctrl._SW_RESTORE:
            self.windows[hwnd].iconic = False
        return 1

    def BringWindowToTop(self, hwnd: int) -> int:
        self.events.append(("BringWindowToTop", hwnd))
        return 1

    def SetForegroundWindow(self, hwnd: int) -> int:
        alt_down = any(ev == ("SendInput_down", mpv_ctrl._VK_MENU) for ev in self.events) and not any(
            ev == ("SendInput_up", mpv_ctrl._VK_MENU) for ev in self.events
        )
        attached = len(self.attached_pairs) > 0
        topmost_pulsed = any(ev[0] == "SetWindowPos" and ev[1][1] == mpv_ctrl._HWND_TOPMOST for ev in self.events)
        self.events.append(("SetForegroundWindow", hwnd))

        if self.allow_direct_fg:
            self.foreground_hwnd = hwnd
            return 1
        if attached and self.allow_attach_fg:
            self.foreground_hwnd = hwnd
            return 1
        if alt_down and self.allow_alt_fg:
            self.foreground_hwnd = hwnd
            return 1
        if topmost_pulsed and self.allow_topmost_fg:
            self.foreground_hwnd = hwnd
            return 1
        return 0

    def SetActiveWindow(self, hwnd: int) -> int:
        self.events.append(("SetActiveWindow", hwnd))
        return hwnd

    def AttachThreadInput(self, id_attach: int, id_attach_to: int, attach: bool) -> int:
        pair = (id_attach, id_attach_to)
        self.events.append(("AttachThreadInput", (id_attach, id_attach_to, bool(attach))))
        if attach:
            self.attached_pairs.append(pair)
        elif pair in self.attached_pairs:
            self.attached_pairs.remove(pair)
        return 1

    def SetWindowPos(self, hwnd: int, insert_after: Any, x: int, y: int, cx: int, cy: int, flags: int) -> int:
        raw_val = insert_after.value if hasattr(insert_after, "value") else insert_after
        signed_after = ctypes.c_ssize_t(raw_val).value if raw_val is not None else 0
        self.events.append(("SetWindowPos", (hwnd, signed_after, flags)))
        win = self.windows.get(hwnd)
        if win is not None:
            if signed_after == mpv_ctrl._HWND_TOPMOST:
                win.exstyle |= mpv_ctrl._WS_EX_TOPMOST
            elif signed_after == mpv_ctrl._HWND_NOTOPMOST:
                win.exstyle &= ~mpv_ctrl._WS_EX_TOPMOST
        return 1

    def SendInput(self, count: int, inp_ptr: Any, size: int) -> int:
        assert size == ctypes.sizeof(mpv_ctrl._INPUT)
        inp = inp_ptr._obj
        assert inp.type == mpv_ctrl._INPUT_KEYBOARD
        ki = inp.union.ki
        kind = "SendInput_up" if (ki.dwFlags & mpv_ctrl._KEYEVENTF_KEYUP) else "SendInput_down"
        self.events.append((kind, ki.wVk))
        return count if self.send_input_ok else 0

    def GetAsyncKeyState(self, vk: int) -> int:
        return self.async_key_states.get(vk, 0)

    def GetCurrentThreadId(self) -> int:
        return self.cur_tid


def test_win32_input_struct_size() -> None:
    expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(mpv_ctrl._INPUT) == expected


def test_find_process_window_prioritizes_mpv_and_filters_invalid_windows(monkeypatch) -> None:
    monkeypatch.setattr(mpv_ctrl.sys, "platform", "win32")
    windows = [
        _FakeWindow(hwnd=1, pid=999, class_name="mpv"),  # wrong pid
        _FakeWindow(hwnd=2, pid=123, visible=False, class_name="mpv"),  # invisible
        _FakeWindow(hwnd=3, pid=123, owner=88, class_name="mpv"),  # owned
        _FakeWindow(hwnd=4, pid=123, exstyle=mpv_ctrl._WS_EX_TOOLWINDOW, class_name="mpv"),  # tool window
        _FakeWindow(hwnd=5, pid=123, rect=(0, 0, 0, 0), iconic=False, class_name="mpv"),  # zero size
        _FakeWindow(hwnd=6, pid=123, class_name="HelperWindow"),  # fallback
        _FakeWindow(hwnd=7, pid=123, rect=(0, 0, 0, 0), iconic=True, class_name="mpv"),  # iconic mpv allowed
    ]
    fake = _FakeWin32(windows)
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake, fake))

    assert mpv_ctrl.find_process_window(123) == 7
    assert mpv_ctrl.find_process_window(0) is None
    assert mpv_ctrl.find_process_window(-5) is None
    assert mpv_ctrl.find_process_window(True) is None  # type: ignore[arg-type]

    # Falls back to non-"mpv" visible window when no "mpv" window matches.
    fake_fallback = _FakeWin32([_FakeWindow(hwnd=10, pid=456, class_name="GenericClass")])
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_fallback, fake_fallback))
    assert mpv_ctrl.find_process_window(456) == 10


def test_bring_window_to_foreground_already_foreground_and_iconic_handling(monkeypatch) -> None:
    monkeypatch.setattr(mpv_ctrl.sys, "platform", "win32")

    # Already foreground -> immediate True, zero extra Win32 actions.
    fake_already = _FakeWin32([_FakeWindow(hwnd=20, pid=100)], foreground_hwnd=20)
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_already, fake_already))
    assert mpv_ctrl.bring_window_to_foreground(20) is True
    assert fake_already.events == []

    # Iconic window -> calls ShowWindow(..., SW_RESTORE); non-iconic -> skips ShowWindow.
    fake_iconic = _FakeWin32([_FakeWindow(hwnd=21, pid=100, iconic=True), _FakeWindow(hwnd=999, pid=200)], foreground_hwnd=999)
    fake_iconic.allow_direct_fg = True
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_iconic, fake_iconic))
    assert mpv_ctrl.bring_window_to_foreground(21) is True
    assert ("ShowWindow", (21, mpv_ctrl._SW_RESTORE)) in fake_iconic.events
    assert ("AttachThreadInput", (1, 200, True)) not in fake_iconic.events

    fake_normal = _FakeWin32([_FakeWindow(hwnd=22, pid=100, iconic=False)], foreground_hwnd=999)
    fake_normal.allow_direct_fg = True
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_normal, fake_normal))
    assert mpv_ctrl.bring_window_to_foreground(22) is True
    assert not any(ev[0] == "ShowWindow" for ev in fake_normal.events)


def test_bring_window_to_foreground_attach_alt_and_topmost_escalation(monkeypatch) -> None:
    monkeypatch.setattr(mpv_ctrl.sys, "platform", "win32")

    # Step B: AttachThreadInput succeeds and detaches both threads cleanly.
    fake_b = _FakeWin32(
        [_FakeWindow(hwnd=30, pid=100, tid=300), _FakeWindow(hwnd=999, pid=200, tid=200)],
        foreground_hwnd=999,
        cur_tid=10,
    )
    fake_b.allow_attach_fg = True
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_b, fake_b))
    assert mpv_ctrl.bring_window_to_foreground(30) is True
    assert fake_b.attached_pairs == []
    assert ("AttachThreadInput", (10, 200, True)) in fake_b.events
    assert ("AttachThreadInput", (10, 300, True)) in fake_b.events
    assert ("AttachThreadInput", (10, 300, False)) in fake_b.events
    assert ("AttachThreadInput", (10, 200, False)) in fake_b.events
    assert not any(ev[0].startswith("SendInput") for ev in fake_b.events)

    # Step C: Synthetic VK_MENU down -> SetForegroundWindow -> VK_MENU up.
    fake_c = _FakeWin32(
        [_FakeWindow(hwnd=31, pid=100, tid=300), _FakeWindow(hwnd=999, pid=200, tid=200)],
        foreground_hwnd=999,
        cur_tid=10,
    )
    fake_c.allow_alt_fg = True
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_c, fake_c))
    assert mpv_ctrl.bring_window_to_foreground(31) is True
    down_idx = fake_c.events.index(("SendInput_down", mpv_ctrl._VK_MENU))
    fg_after_down = fake_c.events.index(("SetForegroundWindow", 31), down_idx)
    up_idx = fake_c.events.index(("SendInput_up", mpv_ctrl._VK_MENU))
    assert down_idx < fg_after_down < up_idx
    assert not any(ev[0] == "SetWindowPos" for ev in fake_c.events)

    # Step C skipped when user already holds Alt; falls through to Step D (not originally topmost).
    fake_d = _FakeWin32(
        [_FakeWindow(hwnd=32, pid=100, tid=300, exstyle=0), _FakeWindow(hwnd=999, pid=200, tid=200)],
        foreground_hwnd=999,
        cur_tid=10,
    )
    fake_d.async_key_states[mpv_ctrl._VK_MENU] = -32768  # 0x8000 bit set
    fake_d.allow_topmost_fg = True
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_d, fake_d))
    assert mpv_ctrl.bring_window_to_foreground(32) is True
    assert not any(ev[0].startswith("SendInput") for ev in fake_d.events)
    swp_calls = [ev[1] for ev in fake_d.events if ev[0] == "SetWindowPos"]
    assert len(swp_calls) == 2
    assert swp_calls[0][1] == mpv_ctrl._HWND_TOPMOST
    assert swp_calls[1][1] == mpv_ctrl._HWND_NOTOPMOST
    assert (fake_d.windows[32].exstyle & mpv_ctrl._WS_EX_TOPMOST) == 0

    # Step D preserves WS_EX_TOPMOST when window was already topmost.
    fake_top = _FakeWin32(
        [_FakeWindow(hwnd=33, pid=100, tid=300, exstyle=mpv_ctrl._WS_EX_TOPMOST)],
        foreground_hwnd=999,
    )
    fake_top.allow_topmost_fg = True
    monkeypatch.setattr(mpv_ctrl, "_get_win32_apis", lambda: (fake_top, fake_top))
    assert mpv_ctrl.bring_window_to_foreground(33) is True
    swp_top_calls = [ev[1] for ev in fake_top.events if ev[0] == "SetWindowPos"]
    assert len(swp_top_calls) == 1
    assert swp_top_calls[0][1] == mpv_ctrl._HWND_TOPMOST
    assert (fake_top.windows[33].exstyle & mpv_ctrl._WS_EX_TOPMOST) != 0


def test_focus_process_window_behaviors(monkeypatch) -> None:
    monkeypatch.setattr(mpv_ctrl.sys, "platform", "win32")

    # FakeProc without .pid returns False immediately with zero Win32 lookups.
    find_calls = 0

    def counting_find(_pid: int) -> int | None:
        nonlocal find_calls
        find_calls += 1
        return None

    monkeypatch.setattr(mpv_ctrl, "find_process_window", counting_find)

    class NoPidProc:
        def poll(self):
            return None

    t0 = time.monotonic()
    assert mpv_ctrl.focus_process_window(NoPidProc(), timeout=5.0) is False
    assert (time.monotonic() - t0) < 0.05
    assert find_calls == 0

    # Exited process returns False immediately.
    class ExitedProc:
        pid = 1234

        def poll(self):
            return 0

    assert mpv_ctrl.focus_process_window(ExitedProc(), timeout=5.0) is False
    assert find_calls == 0

    # Timeout returns False after polling.
    class AliveProc:
        pid = 1234

        def poll(self):
            return None

    assert mpv_ctrl.focus_process_window(AliveProc(), timeout=0.04, poll_interval=0.01) is False
    assert find_calls >= 1

    # Retries once if first bring_window_to_foreground returns False.
    bring_attempts = 0
    monkeypatch.setattr(mpv_ctrl, "find_process_window", lambda _pid: 777)

    def flaky_bring(hwnd: int) -> bool:
        nonlocal bring_attempts
        assert hwnd == 777
        bring_attempts += 1
        return bring_attempts >= 2

    monkeypatch.setattr(mpv_ctrl, "bring_window_to_foreground", flaky_bring)
    assert mpv_ctrl.focus_process_window(AliveProc(), timeout=1.0) is True
    assert bring_attempts == 2
