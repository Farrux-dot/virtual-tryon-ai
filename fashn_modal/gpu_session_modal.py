"""Documented Modal SDK adapter for the CPU-only GPU session manager."""

from __future__ import annotations

from typing import Any

from .gpu_session import (
    AutoscalerSettings,
    BackendInfo,
    RuntimeStats,
)


class ModalGpuControlGateway:
    """Translate Modal 1.6.2 public SDK values into the pure state machine."""

    def __init__(self, backend_function: Any):
        self.backend = backend_function

    def backend_info(self) -> BackendInfo:
        info = self.backend.info(refresh=True)
        gpus = list(info.gpus or [])
        cpu = info.cpu if isinstance(info.cpu, (int, float)) else None
        memory = info.memory_mib if isinstance(info.memory_mib, int) else None
        if len(gpus) != 1:
            return BackendInfo("UNKNOWN", 0, cpu, memory)
        gpu_type, gpu_count = gpus[0]
        return BackendInfo(str(gpu_type), int(gpu_count), cpu, memory)

    def autoscaler_settings(self) -> AutoscalerSettings:
        value = self.backend.autoscaler.settings()
        return AutoscalerSettings(
            min_containers=int(value.min_containers or 0),
            max_containers=(
                None if value.max_containers is None else int(value.max_containers)
            ),
            buffer_containers=int(value.buffer_containers or 0),
            scaledown_window=int(value.scaledown_window or 60),
        )

    def update_autoscaler(self, settings: AutoscalerSettings) -> AutoscalerSettings:
        settings.validate()
        value = self.backend.autoscaler.update(
            min_containers=settings.min_containers,
            max_containers=settings.max_containers,
            buffer_containers=settings.buffer_containers,
            scaledown_window=settings.scaledown_window,
        )
        return AutoscalerSettings(
            min_containers=int(value.min_containers or 0),
            max_containers=(
                None if value.max_containers is None else int(value.max_containers)
            ),
            buffer_containers=int(value.buffer_containers or 0),
            scaledown_window=int(value.scaledown_window or settings.scaledown_window),
        )

    def current_stats(self) -> RuntimeStats:
        value = self.backend.get_current_stats()
        return RuntimeStats(
            backlog=max(0, int(value.backlog)),
            live_containers=max(0, int(value.num_total_runners)),
            running_inputs=max(0, int(value.num_running_inputs)),
        )
