"""Read Windows GPU utilization in a short-lived, isolated diagnostics process."""
import ctypes as c
import json
import os
from pathlib import Path


class Utilization(c.Structure):
    _fields_ = [("gpu", c.c_uint), ("memory", c.c_uint)]


class Memory(c.Structure):
    _fields_ = [("total", c.c_uint64), ("free", c.c_uint64), ("used", c.c_uint64)]


def sample(api):
    if api.nvmlInit_v2():
        return []
    try:
        count = c.c_uint()
        if api.nvmlDeviceGetCount_v2(c.byref(count)):
            return []
        cards = []
        for index in range(count.value):
            handle = c.c_void_p()
            load, memory = Utilization(), Memory()
            if (api.nvmlDeviceGetHandleByIndex_v2(index, c.byref(handle))
                    or api.nvmlDeviceGetUtilizationRates(handle, c.byref(load))
                    or api.nvmlDeviceGetMemoryInfo(handle, c.byref(memory))):
                continue
            if load.gpu <= 100 and memory.used <= memory.total and memory.total >= 1024**2:
                cards.append((index, load.gpu, memory.used // 1024**2, memory.total // 1024**2))
        return cards
    finally:
        api.nvmlShutdown()


if __name__ == "__main__":
    dll = Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"
    print(json.dumps(sample(c.WinDLL(str(dll)))))
