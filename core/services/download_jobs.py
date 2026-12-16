"""Download de modelos GGUF em segundo plano com progresso percentual."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .job_progress import format_duration
from .llm import LLMManager
from .model_presets import MODEL_PRESETS


class DownloadJobAlreadyRunningError(RuntimeError):
    """Já existe um download em andamento."""


@dataclass
class DownloadJob:
    job_id: str
    preset_key: str
    model_name: str
    total_bytes: int
    status: str = "running"
    downloaded_bytes: int = 0
    step: str = "Baixando modelo do Hugging Face..."
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    error: str | None = None
    file_path: str | None = None


class DownloadJobManager:
    """Executa o download de um `.gguf` por vez e expõe snapshots."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._job: DownloadJob | None = None

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._job and self._job.status == "running")

    def start_job(self, preset_key: str) -> dict[str, Any]:
        if preset_key not in MODEL_PRESETS:
            raise ValueError(f"Preset de modelo desconhecido: '{preset_key}'.")
        preset = MODEL_PRESETS[preset_key]
        estimated_total = int(float(preset.get("file_size_mb") or 0) * 1024 * 1024)
        with self._lock:
            if self._job and self._job.status == "running":
                raise DownloadJobAlreadyRunningError(
                    "Já existe um download em andamento. Aguarde ele terminar."
                )
            job = DownloadJob(
                job_id=uuid.uuid4().hex,
                preset_key=preset_key,
                model_name=str(preset.get("name") or preset_key),
                total_bytes=estimated_total,
                step=f"Baixando {preset.get('name') or preset_key} do Hugging Face...",
            )
            self._job = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job,),
            daemon=True,
            name=f"download-{job.job_id[:8]}",
        )
        thread.start()
        return self._snapshot_job(job)

    def _run_job(self, job: DownloadJob) -> None:
        def on_progress(downloaded: int, total: int) -> None:
            with self._lock:
                if self._job is not job:
                    return
                if total > 0:
                    job.total_bytes = max(job.total_bytes, int(total))
                job.downloaded_bytes = max(job.downloaded_bytes, int(downloaded))
                if job.total_bytes > 0:
                    percent = min(
                        99.0, (job.downloaded_bytes / job.total_bytes) * 100.0
                    )
                    job.step = f"Baixando {job.model_name}... ({percent:.0f}%)"

        try:
            manager = LLMManager.get_instance()
            path, _was_downloaded, _download_time = manager.download_model_file(
                job.preset_key, progress_callback=on_progress
            )
        except Exception as exc:  # pragma: no cover - falhas de rede/disco
            with self._lock:
                job.status = "error"
                job.error = str(exc)
                job.step = f"Falha ao baixar {job.model_name}."
                job.finished_at = time.monotonic()
            return

        with self._lock:
            if job.total_bytes <= 0:
                job.total_bytes = 1
            job.downloaded_bytes = job.total_bytes
            job.file_path = str(path)
            job.status = "done"
            job.step = f"{job.model_name} baixado e pronto para carregar na RAM."
            job.finished_at = time.monotonic()

    def _snapshot_job(self, job: DownloadJob) -> dict[str, Any]:
        now = job.finished_at or time.monotonic()
        elapsed = max(0.0, now - job.started_at)
        total = max(1, job.total_bytes)
        if job.status == "done":
            percent = 100.0
        else:
            percent = min(
                100.0,
                (job.downloaded_bytes / total) * 100.0 if job.total_bytes > 0 else 0.0,
            )
        eta: float | None = None
        if (
            job.status == "running"
            and job.downloaded_bytes > 0
            and job.total_bytes > job.downloaded_bytes
            and elapsed > 0
        ):
            rate = job.downloaded_bytes / elapsed
            eta = (job.total_bytes - job.downloaded_bytes) / rate if rate > 0 else None
        elif job.finished_at is not None:
            eta = 0.0
        return {
            "job_id": job.job_id,
            "preset_key": job.preset_key,
            "model_name": job.model_name,
            "status": job.status,
            "is_active": job.status == "running",
            "step": job.step,
            "downloaded_bytes": job.downloaded_bytes,
            "total_bytes": job.total_bytes,
            "downloaded_mb": round(job.downloaded_bytes / (1024 * 1024), 1),
            "total_mb": round(job.total_bytes / (1024 * 1024), 1),
            "progress_percent": round(percent, 1),
            "progress_css": f"{percent:.1f}",
            "progress_percent_int": int(round(percent)),
            "elapsed_seconds": round(elapsed, 1),
            "elapsed_label": format_duration(elapsed),
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "eta_label": format_duration(eta) if eta is not None else None,
            "error": job.error,
            "file_path": job.file_path,
        }

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            if self._job is None:
                return None
            return self._snapshot_job(self._job)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._job
            if job is None or job.job_id != job_id:
                return None
            return self._snapshot_job(job)

    def reset(self) -> None:
        with self._lock:
            self._job = None


job_manager = DownloadJobManager()
