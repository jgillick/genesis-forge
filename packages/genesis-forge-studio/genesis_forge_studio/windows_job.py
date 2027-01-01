"""Windows job objects, which hold a process and everything it starts, so all of it can be ended."""

from __future__ import annotations

import ctypes
from typing import Any

# The numbers below are Windows's own, from winnt.h
#: End what's in the job when its last handle closes, which includes when the studio crashes
KILL_ON_JOB_CLOSE = 0x2000
#: The kind of settings that LimitSettings holds
EXTENDED_LIMIT_INFORMATION = 9
# What the job needs to do with the process: end it, resume it, and add it to the job
PROCESS_ACCESS = 0x0001 | 0x0800 | 0x0100


class BasicLimits(ctypes.Structure):
    """Windows's ``JOBOBJECT_BASIC_LIMIT_INFORMATION``."""

    _fields_ = [
        ("per_process_user_time_limit", ctypes.c_int64),
        ("per_job_user_time_limit", ctypes.c_int64),
        ("limit_flags", ctypes.c_uint32),
        ("minimum_working_set_size", ctypes.c_size_t),
        ("maximum_working_set_size", ctypes.c_size_t),
        ("active_process_limit", ctypes.c_uint32),
        ("affinity", ctypes.c_size_t),
        ("priority_class", ctypes.c_uint32),
        ("scheduling_class", ctypes.c_uint32),
    ]


class LimitSettings(ctypes.Structure):
    """Windows's ``JOBOBJECT_EXTENDED_LIMIT_INFORMATION``."""

    _fields_ = [
        ("basic", BasicLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory_limit", ctypes.c_size_t),
        ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory_used", ctypes.c_size_t),
        ("peak_job_memory_used", ctypes.c_size_t),
    ]


class WindowsJob:
    """
    A job with one process in it, and everything that process starts from then on.

    Args:
        pid: A process that was created suspended, so it can't have started anything yet. It's
            resumed once it's in the job.

    Raises:
        OSError: If the process couldn't be put in a job. It's still suspended then.
    """

    def __init__(self, pid: int):
        self._kernel32 = self._library("kernel32")
        self._handle = self._checked(self._kernel32.CreateJobObjectW(None, None))
        try:
            self._limit()
            self._add(pid)
        except OSError:
            self.end()
            raise

    @staticmethod
    def _library(name: str) -> Any:
        library = ctypes.WinDLL(name, use_last_error=True)  # type: ignore[attr-defined]
        # Handles are as wide as pointers. ctypes would cut them down to an int otherwise.
        handle = ctypes.c_void_p
        if name == "kernel32":
            library.CreateJobObjectW.restype = handle
            library.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            library.SetInformationJobObject.argtypes = [
                handle, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
            ]  # fmt: skip
            library.OpenProcess.restype = handle
            library.OpenProcess.argtypes = [
                ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32,
            ]  # fmt: skip
            library.AssignProcessToJobObject.argtypes = [handle, handle]
            library.TerminateJobObject.argtypes = [handle, ctypes.c_uint32]
            library.CloseHandle.argtypes = [handle]
        else:
            library.NtResumeProcess.argtypes = [handle]
        return library

    @staticmethod
    def _checked(result: Any) -> Any:
        """The result of a Windows call, which is 0 or None when the call failed."""
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
        return result

    def _limit(self) -> None:
        settings = LimitSettings()
        settings.basic.limit_flags = KILL_ON_JOB_CLOSE
        self._checked(
            self._kernel32.SetInformationJobObject(
                self._handle,
                EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(settings),
                ctypes.sizeof(settings),
            )
        )

    def _add(self, pid: int) -> None:
        process = self._checked(self._kernel32.OpenProcess(PROCESS_ACCESS, False, pid))
        try:
            self._checked(
                self._kernel32.AssignProcessToJobObject(self._handle, process)
            )
            # Python closes the handle of the process's thread, which the documented
            # ResumeThread needs
            status = self._library("ntdll").NtResumeProcess(process)
            if status != 0:
                raise OSError(f"couldn't resume process {pid}: status {status:#x}")
        finally:
            self._kernel32.CloseHandle(process)

    def end(self) -> None:
        """End everything in the job. Does nothing the second time."""
        if self._handle is None:
            return
        self._kernel32.TerminateJobObject(self._handle, 1)
        self._kernel32.CloseHandle(self._handle)
        self._handle = None
