from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True, frozen=True)
class RuntimeConfig:
    available_cpus: int
    torch_threads: int
    data_workers: int
    interop_threads: int


def _parse_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw in {None, ''}:
        return None
    value = int(raw)
    if value < 0:
        raise ValueError(f'{name} must be non-negative, got {value}.')
    return value


def resolve_runtime_config() -> RuntimeConfig:
    available_cpus = max(1, os.cpu_count() or 1)

    default_data_workers = 0 if available_cpus == 1 else min(16, max(2, available_cpus // 4))
    default_data_workers = min(default_data_workers, max(0, available_cpus - 1))
    data_workers = _parse_int_env('SL_DATA_WORKERS')
    if data_workers is None:
        data_workers = default_data_workers

    default_torch_threads = max(1, available_cpus - data_workers)
    torch_threads = _parse_int_env('SL_CPU_THREADS')
    if torch_threads is None:
        torch_threads = default_torch_threads
    torch_threads = max(1, torch_threads)

    default_interop_threads = max(1, min(8, torch_threads))
    interop_threads = _parse_int_env('SL_INTEROP_THREADS')
    if interop_threads is None:
        interop_threads = default_interop_threads
    interop_threads = max(1, interop_threads)

    return RuntimeConfig(
        available_cpus=available_cpus,
        torch_threads=torch_threads,
        data_workers=max(0, data_workers),
        interop_threads=interop_threads,
    )


def dataloader_kwargs(num_workers: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {'num_workers': max(0, num_workers)}
    if num_workers > 0:
        kwargs['persistent_workers'] = True
        kwargs['prefetch_factor'] = 2
    return kwargs
