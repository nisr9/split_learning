from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fmt_seconds(value: float | None) -> str:
    if value is None:
        return 'n/a'
    seconds = max(0, int(round(value)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f'{hours:d}h {minutes:02d}m {secs:02d}s'
    if minutes:
        return f'{minutes:d}m {secs:02d}s'
    return f'{secs:d}s'


def _svg_escape(text: str) -> str:
    return (
        text.replace('&', '&amp;')
        .replace('<', '&lt;')
        .replace('>', '&gt;')
        .replace('"', '&quot;')
    )


def _format_elapsed_axis(seconds: float, max_elapsed: float) -> str:
    if max_elapsed >= 7200:
        return f'{seconds / 3600.0:.1f}h'
    if max_elapsed >= 120:
        return f'{seconds / 60.0:.1f}m'
    return f'{seconds:.0f}s'


@dataclass(slots=True)
class ProgressPoint:
    elapsed_seconds: float
    progress_percent: float


class StudyProgressTracker:
    def __init__(
        self,
        *,
        output_root: str | Path,
        total_training_units: int,
        total_stage_units: int = 5,
        plot_refresh_interval_sec: float = 15.0,
    ) -> None:
        self.output_root = Path(output_root)
        self.progress_root = self.output_root / 'progress'
        self.progress_root.mkdir(parents=True, exist_ok=True)
        self.events_path = self.progress_root / 'progress_events.csv'
        self.latest_path = self.progress_root / 'progress_latest.json'
        self.plot_path = self.progress_root / 'progress.svg'

        self.total_training_units = max(0, total_training_units)
        self.total_stage_units = max(0, total_stage_units)
        self.total_units = max(1, self.total_training_units + self.total_stage_units)
        self.completed_training_units = 0
        self.stage_totals: dict[str, int] = {}
        self.stage_completed_units_by_stage: dict[str, int] = {}
        self.start_time = time.monotonic()
        self.plot_refresh_interval_sec = max(1.0, plot_refresh_interval_sec)
        self.last_plot_refresh = 0.0
        self.event_index = 0
        self.points: list[ProgressPoint] = []

        with self.events_path.open('w', newline='') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    'event_index',
                    'timestamp_utc',
                    'elapsed_seconds',
                    'progress_percent',
                    'completed_units',
                    'total_units',
                    'stage',
                    'dataset_id',
                    'model_id',
                    'seed',
                    'epoch',
                    'max_epoch',
                    'batch_index',
                    'batches_per_epoch',
                    'checkpoint',
                    'detail',
                    'stage_completed_units',
                    'stage_total_units',
                    'stage_progress_percent',
                    'eta_seconds',
                ],
            )
            writer.writeheader()
        self._emit(stage='start', detail='study initialized', force_plot=True)

    def training_started(self, *, dataset_id: str, model_id: str, seed: int, epochs: int, batches_per_epoch: int) -> None:
        self._emit(
            stage='train',
            dataset_id=dataset_id,
            model_id=model_id,
            seed=seed,
            epoch=0,
            max_epoch=epochs,
            batch_index=0,
            batches_per_epoch=batches_per_epoch,
            detail='training started',
        )

    def training_progress(
        self,
        *,
        dataset_id: str,
        model_id: str,
        seed: int,
        epoch: int,
        max_epoch: int,
        batch_index: int,
        batches_per_epoch: int,
        batch_delta: int,
        detail: str | None = None,
    ) -> None:
        self.completed_training_units = min(
            self.total_training_units,
            self.completed_training_units + max(0, batch_delta),
        )
        self._emit(
            stage='train',
            dataset_id=dataset_id,
            model_id=model_id,
            seed=seed,
            epoch=epoch,
            max_epoch=max_epoch,
            batch_index=batch_index,
            batches_per_epoch=batches_per_epoch,
            detail=detail or 'training progress',
        )

    def checkpoint_dumped(
        self,
        *,
        dataset_id: str,
        model_id: str,
        seed: int,
        checkpoint: int,
        epochs: int,
        detail: str,
    ) -> None:
        self._emit(
            stage='checkpoint',
            dataset_id=dataset_id,
            model_id=model_id,
            seed=seed,
            epoch=checkpoint,
            max_epoch=epochs,
            checkpoint=checkpoint,
            detail=detail,
            force_plot=True,
        )

    def training_completed(self, *, dataset_id: str, model_id: str, seed: int, epochs: int, batches_per_epoch: int) -> None:
        self._emit(
            stage='train',
            dataset_id=dataset_id,
            model_id=model_id,
            seed=seed,
            epoch=epochs,
            max_epoch=epochs,
            batch_index=batches_per_epoch,
            batches_per_epoch=batches_per_epoch,
            detail='training completed',
            force_plot=True,
        )

    def set_stage_total(self, stage: str, total_units: int) -> None:
        total_units = max(1, int(total_units))
        previous_total = self.stage_totals.get(stage, 0)
        if previous_total == total_units:
            return
        self.stage_totals[stage] = total_units
        self.stage_completed_units_by_stage.setdefault(stage, 0)
        self.total_stage_units += total_units - previous_total
        self.total_units = max(1, self.total_training_units + self.total_stage_units)

    def stage_started(self, stage: str, detail: str, total_units: int | None = None) -> None:
        if total_units is not None:
            self.set_stage_total(stage, total_units)
        self._emit(stage=stage, detail=detail, force_plot=True)

    def stage_progress(
        self,
        stage: str,
        *,
        completed_units: int,
        total_units: int | None = None,
        detail: str,
        dataset_id: str = '',
        model_id: str = '',
        seed: int | None = None,
        checkpoint: int | None = None,
        force_plot: bool = False,
    ) -> None:
        if total_units is not None:
            self.set_stage_total(stage, total_units)
        stage_total = self.stage_totals.get(stage, 1)
        self.stage_completed_units_by_stage[stage] = min(stage_total, max(0, int(completed_units)))
        self._emit(
            stage=stage,
            dataset_id=dataset_id,
            model_id=model_id,
            seed=seed,
            checkpoint=checkpoint,
            detail=detail,
            force_plot=force_plot,
        )

    def stage_completed(self, stage: str, detail: str) -> None:
        self.set_stage_total(stage, self.stage_totals.get(stage, 1))
        self.stage_completed_units_by_stage[stage] = self.stage_totals[stage]
        self._emit(stage=stage, detail=detail, force_plot=True)

    def finalize(self, detail: str = 'study completed') -> None:
        self.completed_training_units = self.total_training_units
        for stage, total_units in self.stage_totals.items():
            self.stage_completed_units_by_stage[stage] = total_units
        self._emit(stage='complete', detail=detail, force_plot=True)

    def _emit(
        self,
        *,
        stage: str,
        dataset_id: str = '',
        model_id: str = '',
        seed: int | None = None,
        epoch: int | None = None,
        max_epoch: int | None = None,
        batch_index: int | None = None,
        batches_per_epoch: int | None = None,
        checkpoint: int | None = None,
        detail: str = '',
        force_plot: bool = False,
    ) -> None:
        elapsed_seconds = time.monotonic() - self.start_time
        completed_stage_units = sum(self.stage_completed_units_by_stage.values())
        completed_units = self.completed_training_units + completed_stage_units
        progress_percent = 100.0 * completed_units / self.total_units
        stage_total_units = self.stage_totals.get(stage, 0)
        stage_completed_units = self.stage_completed_units_by_stage.get(stage, 0)
        stage_progress_percent = None
        if stage_total_units > 0:
            stage_progress_percent = 100.0 * stage_completed_units / stage_total_units
        eta_seconds = None
        if completed_units > 0 and completed_units < self.total_units:
            rate = completed_units / max(elapsed_seconds, 1e-9)
            eta_seconds = (self.total_units - completed_units) / max(rate, 1e-9)

        row = {
            'event_index': self.event_index,
            'timestamp_utc': _utc_now_iso(),
            'elapsed_seconds': f'{elapsed_seconds:.6f}',
            'progress_percent': f'{progress_percent:.6f}',
            'completed_units': completed_units,
            'total_units': self.total_units,
            'stage': stage,
            'dataset_id': dataset_id,
            'model_id': model_id,
            'seed': '' if seed is None else seed,
            'epoch': '' if epoch is None else epoch,
            'max_epoch': '' if max_epoch is None else max_epoch,
            'batch_index': '' if batch_index is None else batch_index,
            'batches_per_epoch': '' if batches_per_epoch is None else batches_per_epoch,
            'checkpoint': '' if checkpoint is None else checkpoint,
            'detail': detail,
            'stage_completed_units': stage_completed_units,
            'stage_total_units': stage_total_units,
            'stage_progress_percent': '' if stage_progress_percent is None else f'{stage_progress_percent:.6f}',
            'eta_seconds': '' if eta_seconds is None else f'{eta_seconds:.6f}',
        }
        with self.events_path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)

        self.latest_path.write_text(
            json.dumps(
                {
                    'timestamp_utc': row['timestamp_utc'],
                    'elapsed_seconds': elapsed_seconds,
                    'progress_percent': progress_percent,
                    'completed_units': completed_units,
                    'total_units': self.total_units,
                    'stage': stage,
                    'dataset_id': dataset_id,
                    'model_id': model_id,
                    'seed': seed,
                    'epoch': epoch,
                    'max_epoch': max_epoch,
                    'batch_index': batch_index,
                    'batches_per_epoch': batches_per_epoch,
                    'checkpoint': checkpoint,
                    'detail': detail,
                    'stage_completed_units': stage_completed_units,
                    'stage_total_units': stage_total_units,
                    'stage_progress_percent': stage_progress_percent,
                    'eta_seconds': eta_seconds,
                },
                indent=2,
            )
        )

        self.points.append(ProgressPoint(elapsed_seconds=elapsed_seconds, progress_percent=progress_percent))
        self.event_index += 1
        stage_pct_text = 'n/a' if stage_progress_percent is None else f'{stage_progress_percent:6.2f}%'
        print(
            f"[progress] {progress_percent:6.2f}% | stage={stage} | "
            f"stage_pct={stage_pct_text} | "
            f"{dataset_id}/{model_id}/seed={seed if seed is not None else '-'} | "
            f"epoch={epoch if epoch is not None else '-'} "
            f"batch={batch_index if batch_index is not None else '-'}/{batches_per_epoch if batches_per_epoch is not None else '-'} | "
            f"eta={_fmt_seconds(eta_seconds)} | {detail}"
        )
        now = time.monotonic()
        if force_plot or now - self.last_plot_refresh >= self.plot_refresh_interval_sec:
            self._write_svg()
            self.last_plot_refresh = now

    def _write_svg(self) -> None:
        width = 1000
        height = 360
        margin_left = 70
        margin_right = 24
        margin_top = 24
        margin_bottom = 48
        plot_width = width - margin_left - margin_right
        plot_height = height - margin_top - margin_bottom

        max_elapsed = max((point.elapsed_seconds for point in self.points), default=1.0)
        max_elapsed = max(max_elapsed, 1.0)

        def x_coord(elapsed: float) -> float:
            return margin_left + (elapsed / max_elapsed) * plot_width

        def y_coord(progress_percent: float) -> float:
            return margin_top + (1.0 - progress_percent / 100.0) * plot_height

        polyline_points = ' '.join(
            f'{x_coord(point.elapsed_seconds):.2f},{y_coord(point.progress_percent):.2f}'
            for point in self.points
        )

        grid_lines = []
        labels = []
        for pct in range(0, 101, 10):
            y = y_coord(float(pct))
            grid_lines.append(f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" y2="{y:.2f}" stroke="#d7dde5" stroke-width="1"/>')
            labels.append(
                f'<text x="{margin_left - 10}" y="{y + 4:.2f}" text-anchor="end" font-size="11" fill="#334155">{pct}%</text>'
            )

        x_ticks = []
        for idx in range(6):
            frac = idx / 5 if 5 else 0.0
            elapsed = frac * max_elapsed
            x = x_coord(elapsed)
            x_ticks.append(f'<line x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{height - margin_bottom}" stroke="#eef2f7" stroke-width="1"/>')
            x_ticks.append(
                f'<text x="{x:.2f}" y="{height - margin_bottom + 18}" text-anchor="middle" font-size="11" fill="#334155">{_format_elapsed_axis(elapsed, max_elapsed)}</text>'
            )

        latest = self.points[-1] if self.points else ProgressPoint(0.0, 0.0)
        summary_text = (
            f'Progress: {latest.progress_percent:.2f}% | '
            f'Elapsed: {_fmt_seconds(latest.elapsed_seconds)} | '
            f'Generated: {_utc_now_iso()}'
        )
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
  <text x="{margin_left}" y="18" font-size="16" font-weight="700" fill="#0f172a">Core Image Study Progress</text>
  <text x="{margin_left}" y="{height - 10}" font-size="11" fill="#475569">Elapsed time</text>
  <text x="{margin_left}" y="{height - margin_bottom + 32}" font-size="11" fill="#475569">{_svg_escape(summary_text)}</text>
  <text x="18" y="{margin_top + 8}" font-size="11" fill="#475569" transform="rotate(-90 18,{margin_top + 8})">Completion</text>
  {"".join(grid_lines)}
  {"".join(labels)}
  {"".join(x_ticks)}
  <rect x="{margin_left}" y="{margin_top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#94a3b8" stroke-width="1"/>
  <polyline fill="none" stroke="#0f766e" stroke-width="2" points="{polyline_points}"/>
  <circle cx="{x_coord(latest.elapsed_seconds):.2f}" cy="{y_coord(latest.progress_percent):.2f}" r="3.5" fill="#0f766e"/>
</svg>
'''
        self.plot_path.write_text(svg)
