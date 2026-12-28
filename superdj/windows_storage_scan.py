"""Count Windows audio work by enumerating full directory metadata in batches."""

import ctypes
from ctypes import wintypes
import os
import time


class _FindData(ctypes.Structure):
    _fields_ = [
        ('attributes', wintypes.DWORD),
        ('created', wintypes.FILETIME),
        ('accessed', wintypes.FILETIME),
        ('written', wintypes.FILETIME),
        ('size_high', wintypes.DWORD),
        ('size_low', wintypes.DWORD),
        ('reparse_tag', wintypes.DWORD),
        ('reserved', wintypes.DWORD),
        ('name', wintypes.WCHAR * 260),
        ('short_name', wintypes.WCHAR * 14),
    ]


def windows_tree_bytes(root, *, max_entries=200000, max_seconds=30):
    """Same byte and link accounting as a stat walk, without per-entry stat."""
    from .storage_budget import StorageLimitError, _reject_storage_link

    root = os.path.abspath(root)
    try:
        _reject_storage_link(os.lstat(root))
    except FileNotFoundError:
        return 0
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    first, following, close = kernel.FindFirstFileExW, kernel.FindNextFileW, kernel.FindClose
    pointer = ctypes.POINTER(_FindData)
    first.argtypes = [wintypes.LPCWSTR, ctypes.c_int, pointer, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    first.restype = wintypes.HANDLE
    following.argtypes = [wintypes.HANDLE, pointer]
    following.restype = wintypes.BOOL
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    invalid_handle = ctypes.c_void_p(-1).value
    if not root.startswith('\\\\?\\'):
        root = '\\\\?\\UNC\\' + root[2:] if root.startswith('\\\\') else '\\\\?\\' + root
    directories = [root]
    total = entries = 0
    deadline = time.monotonic() + max_seconds
    data = _FindData()
    view = ctypes.byref(data)
    while directories:
        if time.monotonic() > deadline:
            raise StorageLimitError('Generated-storage directory scan exceeded its time limit')
        directory = directories.pop()
        # FindExInfoBasic, FindExSearchNameMatch, FIND_FIRST_EX_LARGE_FETCH.
        handle = first(os.path.join(directory, '*'), 1, view, 0, None, 2)
        if handle == invalid_handle:
            code = ctypes.get_last_error()
            if code in (2, 3, 18):  # Empty directory or concurrently retired owned scratch.
                continue
            raise ctypes.WinError(code)
        try:
            while True:
                attributes = data.attributes
                directory_entry = bool(attributes & 0x10)
                name = data.name if directory_entry else None
                if name not in ('.', '..'):
                    if attributes & 0x400 and (data.reparse_tag & 0xffff0fff) != 0x9000001a:
                        raise StorageLimitError('Storage tree contains a link; choose a dedicated physical folder')
                    if directory_entry:
                        directories.append(os.path.join(directory, name))
                    elif not attributes & 0x40:
                        total += (data.size_high << 32) + data.size_low
                    entries += 1
                    if entries > max_entries:
                        raise StorageLimitError('Generated-storage tree contains too many entries')
                    if entries % 128 == 0 and time.monotonic() > deadline:
                        raise StorageLimitError('Generated-storage directory scan exceeded its time limit')
                if not following(handle, view):
                    code = ctypes.get_last_error()
                    if code != 18:
                        raise ctypes.WinError(code)
                    break
        finally:
            close(handle)
    return total
