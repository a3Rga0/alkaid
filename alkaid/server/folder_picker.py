"""Native Windows folder picker (IFileOpenDialog) without extra dependencies."""

from __future__ import annotations

import ctypes
import sys
import uuid
from ctypes import wintypes
from pathlib import Path
from typing import Any


class _GUID(ctypes.Structure):
    _fields_ = [
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    ]


def _guid(value: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(value).bytes_le)


def _method(obj: ctypes.c_void_p, index: int, restype: Any, *argtypes: Any):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p)).contents
    functions = ctypes.cast(vtable, ctypes.POINTER(ctypes.c_void_p))
    prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return prototype(functions[index])


def _release(obj: ctypes.c_void_p) -> None:
    if obj:
        _method(obj, 2, None)(obj)


def _check(result: int) -> None:
    if result < 0:
        raise OSError(result, f"Windows folder picker failed (HRESULT 0x{result & 0xFFFFFFFF:08X})")


def pick_native_folder(initial_path: str) -> str | None:
    """Show the modern Vista+ directory picker; None means the user cancelled."""
    if sys.platform != "win32":
        raise RuntimeError("the native folder picker is only available on Windows")

    ole32 = ctypes.windll.ole32
    shell32 = ctypes.windll.shell32
    user32 = ctypes.windll.user32
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID), ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    shell32.SHCreateItemFromParsingName.argtypes = [
        wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHCreateItemFromParsingName.restype = ctypes.c_long

    initialized = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    if initialized < 0 and initialized != -2147417850:  # RPC_E_CHANGED_MODE
        _check(initialized)
    dialog = ctypes.c_void_p()
    try:
        _check(ole32.CoCreateInstance(
            ctypes.byref(_guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")),
            None,
            0x17,  # CLSCTX_ALL
            ctypes.byref(_guid("D57C7288-D4AD-4768-BE02-9D969532D960")),
            ctypes.byref(dialog),
        ))
        set_options = _method(dialog, 9, ctypes.c_long, wintypes.DWORD)
        _check(set_options(dialog, 0x20 | 0x40 | 0x800 | 0x8))
        set_title = _method(dialog, 17, ctypes.c_long, wintypes.LPCWSTR)
        _check(set_title(dialog, "选择文件夹"))

        initial = Path(initial_path).expanduser()
        if initial.is_dir():
            folder = ctypes.c_void_p()
            shell_item_iid = _guid("43826D1E-E718-42EE-BC55-A1E261C37BFE")
            if shell32.SHCreateItemFromParsingName(
                str(initial), None, ctypes.byref(shell_item_iid), ctypes.byref(folder)
            ) >= 0:
                try:
                    set_folder = _method(dialog, 12, ctypes.c_long, ctypes.c_void_p)
                    _check(set_folder(dialog, folder))
                finally:
                    _release(folder)

        show = _method(dialog, 3, ctypes.c_long, wintypes.HWND)
        result = show(dialog, user32.GetForegroundWindow())
        if result & 0xFFFFFFFF == 0x800704C7:  # HRESULT_FROM_WIN32(ERROR_CANCELLED)
            return None
        _check(result)

        item = ctypes.c_void_p()
        get_result = _method(dialog, 20, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))
        _check(get_result(dialog, ctypes.byref(item)))
        try:
            display_name = wintypes.LPWSTR()
            get_display_name = _method(item, 5, ctypes.c_long, wintypes.DWORD, ctypes.POINTER(wintypes.LPWSTR))
            _check(get_display_name(item, 0x80058000, ctypes.byref(display_name)))  # SIGDN_FILESYSPATH
            try:
                return display_name.value
            finally:
                ole32.CoTaskMemFree(display_name)
        finally:
            _release(item)
    finally:
        _release(dialog)
        if initialized >= 0:
            ole32.CoUninitialize()
