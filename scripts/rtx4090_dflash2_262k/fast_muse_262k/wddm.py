"""Optional per-process Windows residency samples, called only by the GPU runner."""
import ctypes as ct
import os


def process_memory():
    """Sum the process's GPU instances. Shared usage can include host mappings."""
    if os.name != "nt":
        return {"available": False, "reason": "WDDM counters require Windows"}

    class Value(ct.Structure):
        _fields_ = [("status", ct.c_uint32), ("value", ct.c_int64)]

    class Item(ct.Structure):
        _fields_ = [("name", ct.c_wchar_p), ("data", Value)]

    query = ct.c_void_p()

    def check(status):
        if status:
            raise OSError(f"PDH status 0x{status & 0xffffffff:08x}")

    try:
        api = ct.WinDLL("pdh.dll")
        check(api.PdhOpenQueryW(None, 0, ct.byref(query)))
        counters = {}
        for name in ("Dedicated", "Shared"):
            handle = ct.c_void_p()
            check(api.PdhAddEnglishCounterW(query, rf"\GPU Process Memory(*)\{name} Usage",
                                           0, ct.byref(handle)))
            counters[name] = handle
        check(api.PdhCollectQueryData(query))
        result = {}
        for name, handle in counters.items():
            size, count = ct.c_uint32(), ct.c_uint32()
            ptrs = (ct.byref(size), ct.byref(count))
            status = api.PdhGetFormattedCounterArrayW(handle, 0x400, *ptrs, None)
            if (status & 0xffffffff) != 0x800007d2:  # PDH_MORE_DATA
                check(status)
            buf = ct.create_string_buffer(size.value)
            check(api.PdhGetFormattedCounterArrayW(handle, 0x400, *ptrs, buf))
            rows = ct.cast(buf, ct.POINTER(Item))
            matches = [rows[i].data.value for i in range(count.value)
                       if rows[i].data.status in (0, 1)
                       and rows[i].name.startswith(f"pid_{os.getpid()}_")]
            if not matches:
                raise OSError("No GPU memory counters for this PID")
            result[name.lower() + "_bytes"] = sum(matches)
        return dict(available=True, **result)
    except (OSError, AttributeError) as exc:
        return {"available": False, "reason": str(exc)}
    finally:
        if query.value:
            api.PdhCloseQuery(query)
