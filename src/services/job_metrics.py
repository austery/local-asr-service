"""Per-request observations shared by the gateway and its run record."""

import math
from dataclasses import dataclass, field
from time import monotonic

_NUMERIC = {"asr.inference_s", "asr.memory.peak_bytes", "asr.memory.process_jobs"}
_METHODS = {"mlx_peak_per_job", "process_peak_rss"}


@dataclass
class JobMetrics:
    values: dict[str, float | int | str] = field(default_factory=dict)
    queued_at: float | None = None

    def receive(self, payload: dict[object, object]) -> None:
        if not payload and self.queued_at is not None and "asr.queue_s" not in self.values:
            load = self.values.get("asr.load_s", 0)
            self.values["asr.queue_s"] = max(0.0, monotonic() - self.queued_at - float(load))
        for name, value in payload.items():
            if type(name) is not str:
                continue
            if name in _NUMERIC and (type(value) is int or type(value) is float and math.isfinite(value)):
                if value >= 0:
                    self.values[name] = value
            elif name == "asr.memory.method" and type(value) is str and value in _METHODS:
                self.values[name] = value
