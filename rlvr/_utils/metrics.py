"""N-gram repetition, response-length summary, and lightweight NVML telemetry."""
from __future__ import annotations

import statistics
import subprocess
import threading
from typing import Sequence

import torch


def compute_repetition_rate(token_ids: Sequence[int], n: int = 4) -> float | None:
    """Share of response n-grams beyond their first occurrence (None if len < n)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    length = len(token_ids)
    if length < n:
        return None
    total = length - n + 1
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    for idx in range(total):
        gram = tuple(int(t) for t in token_ids[idx : idx + n])
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return repeats / float(total)


def summarize_response_lengths(lengths: Sequence[int]) -> dict[str, float | int]:
    """Compute per-step response length distribution summary."""
    if not lengths:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0}
    vals = sorted(int(x) for x in lengths)
    n = len(vals)

    def _pct(q: float) -> float:
        idx = (n - 1) * q
        lo = int(idx)
        hi = min(n - 1, lo + 1)
        frac = idx - lo
        return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)

    return {
        "mean": float(sum(vals)) / float(n),
        "p50": _pct(0.50),
        "p90": _pct(0.90),
        "p95": _pct(0.95),
        "max": int(vals[-1]),
    }


class StepNvmlSampler:
    """Lightweight per-step NVML device-wide VRAM & GPU health sampler.

    Uses ``pynvml`` directly when available (sub-millisecond C call, zero subprocess
    overhead) with safe ``nvidia-smi`` fallback. No-op on CPU-only test runs.
    """

    def __init__(self, *, enabled: bool = True, interval_s: float = 0.25, device_index: int = 0):
        self.enabled = bool(enabled) and torch.cuda.is_available()
        self.interval_s = float(interval_s)
        self.device_index = int(device_index)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._nvml = None
        self._handle = None
        self._reset_buffers()
        if self.enabled:
            try:
                import pynvml  # type: ignore

                pynvml.nvmlInit()
                self._nvml = pynvml
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            except Exception:
                self._nvml = None
                self._handle = None

    def _reset_buffers(self) -> None:
        self._mems_mb: list[float] = []
        self._utils: list[float] = []
        self._powers_w: list[float] = []
        self._clocks_mhz: list[float] = []
        self._temps_c: list[float] = []

    def _sample_once(self) -> None:
        if self._nvml is not None and self._handle is not None:
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem_mb = float(mem.used) / (1024.0 * 1024.0)
                util_pct = float(util.gpu)
                try:
                    power_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                except Exception:
                    power_w = None
                try:
                    clk_mhz = float(
                        self._nvml.nvmlDeviceGetClockInfo(
                            self._handle, self._nvml.NVML_CLOCK_SM
                        )
                    )
                except Exception:
                    clk_mhz = None
                try:
                    temp_c = float(
                        self._nvml.nvmlDeviceGetTemperature(
                            self._handle, self._nvml.NVML_TEMPERATURE_GPU
                        )
                    )
                except Exception:
                    temp_c = None
                with self._lock:
                    self._mems_mb.append(mem_mb)
                    self._utils.append(util_pct)
                    if power_w is not None:
                        self._powers_w.append(power_w)
                    if clk_mhz is not None:
                        self._clocks_mhz.append(clk_mhz)
                    if temp_c is not None:
                        self._temps_c.append(temp_c)
                return
            except Exception:
                return
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1.5,
            ).strip()
            if not out:
                return
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 5:
                with self._lock:
                    self._mems_mb.append(float(parts[0]))
                    self._utils.append(float(parts[1]))
                    try:
                        self._powers_w.append(float(parts[2]))
                    except ValueError:
                        pass
                    try:
                        self._clocks_mhz.append(float(parts[3]))
                    except ValueError:
                        pass
                    try:
                        self._temps_c.append(float(parts[4]))
                    except ValueError:
                        pass
        except Exception:
            return

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def snapshot_and_reset(self) -> dict[str, float | int | None]:
        if not self.enabled:
            return {
                "samples": 0,
                "device_peak_vram_mb": None,
                "gpu_util_mean_pct": None,
                "gpu_power_mean_w": None,
                "gpu_sm_clock_mean_mhz": None,
                "gpu_temp_max_c": None,
            }
        self._sample_once()
        with self._lock:
            mems = list(self._mems_mb)
            utils = list(self._utils)
            powers = list(self._powers_w)
            clocks = list(self._clocks_mhz)
            temps = list(self._temps_c)
            self._reset_buffers()
        return {
            "samples": len(mems),
            "device_peak_vram_mb": max(mems) if mems else None,
            "gpu_util_mean_pct": statistics.mean(utils) if utils else None,
            "gpu_power_mean_w": statistics.mean(powers) if powers else None,
            "gpu_sm_clock_mean_mhz": statistics.mean(clocks) if clocks else None,
            "gpu_temp_max_c": max(temps) if temps else None,
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None

