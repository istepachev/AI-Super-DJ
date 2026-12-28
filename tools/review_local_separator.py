"""Recreate the drum analysis for local two-deck reviews in memory."""
from pathlib import Path
from functools import lru_cache
import importlib.metadata
import ctypes

import numpy as np
from scipy.signal import resample_poly

from superdj.history import content_hash
from superdj.resource_limits import load_settings


@lru_cache(maxsize=1)
def local_separator(devices):
    """Load only the known local analysis model on a configured device."""
    import torch
    from demucs.repo import LocalRepo

    if importlib.metadata.version("demucs") != "4.0.1":
        raise RuntimeError("Use the configured separation environment")
    weights = Path(torch.hub.get_dir()) / "checkpoints/955717e8-8726e21a.th"
    digest = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
    if content_hash(weights) != digest:
        raise RuntimeError("Local separator weights changed")
    available = [dev for dev in devices if dev.startswith("cuda:")
                 and torch.cuda.mem_get_info(dev)[0] > 4 * 2**30]
    if not available:
        raise RuntimeError("No configured GPU has adequate headroom")
    device = max(available, key=lambda dev: torch.cuda.mem_get_info(dev)[0])
    torch.set_num_threads(1)
    model = LocalRepo(weights.parent).get_model("955717e8").eval().to(device)
    if model.samplerate != 44100:
        raise RuntimeError("Unexpected model rate")
    return device, model


def isolate_for_review(pcm, devices):
    """Return the local drum estimate for 48 kHz stereo PCM without any file I/O."""
    return isolate_views(pcm, devices, views=("drums",))["drums"]


def isolate_views(pcm, devices, *, views=("drums", "bass")):
    """Read multiple supervised estimates in one pass, never as render sources."""
    import torch
    from demucs.apply import apply_model

    if (not isinstance(views, tuple) or not views or len(set(views)) != len(views)
            or set(views) - {"drums", "bass", "other", "vocals"}):
        raise ValueError("Specify distinct local separation views")
    device, model = local_separator(tuple(devices))
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    if (not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
            or memory[2] <= (load_settings().memory_headroom_gib + 1) * 2**30):
        raise RuntimeError("Insufficient available memory for local separation")
    if pcm.ndim != 2 or pcm.shape[1] != 2 or pcm.dtype != np.float32:
        raise ValueError("Expected two-channel float32 input")
    a = resample_poly(pcm, 147, 160, axis=0)
    x = torch.from_numpy(a.T.copy())
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std()
    if not float(std) > 1.e-7:
        raise ValueError("No usable content for separation")
    with torch.inference_mode():
        y = apply_model(model, ((x-mean)/std)[None], shifts=0, split=True,
                        overlap=.25, device=device, segment=7.8, num_workers=0)
        result = {}
        for name in views:
            layer = (y[0, model.sources.index(name)].cpu()*std + mean).T.numpy()
            data = resample_poly(layer, 160, 147, axis=0)[:len(pcm)].copy()
            if data.shape != pcm.shape or data.dtype != np.float32 or not np.isfinite(data).all():
                raise RuntimeError(f"Invalid {name} estimate")
            result[name] = data
    return result
