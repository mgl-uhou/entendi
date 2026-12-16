"""Gerenciamento em segundo plano da bateria de avaliação com progresso."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .benchmark import BenchmarkCancelled, run_benchmark, select_benchmark_cases
from .job_progress import format_duration
from .llm import LLMManager


class BenchmarkJobAlreadyRunningError(RuntimeError):
    """Já existe uma avaliação em andamento."""


@dataclass
class BenchmarkJob:
    job_id: str
    preset_keys: list[str]
    limite: int | None
    case_ids: list[str] | None
    repeats: int
    total_steps: int
    previous_model: dict[str, Any]
    cancel_event: threading.Event = field(default_factory=threading.Event)
    status: str = "running"
    cancel_requested: bool = False
    step: str = "Preparando avaliação..."
    completed_steps: int = 0
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    eta_seconds: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    execucao_id: int | None = None


class BenchmarkJobManager:
    """Executa `run_benchmark` em thread e expõe snapshots thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._job: BenchmarkJob | None = None

    def is_active(self) -> bool:
        with self._lock:
            return bool(
                self._job and self._job.status in {"running", "cancelling"}  # noqa: PLR6201
            )

    def start_job(
        self,
        preset_keys: Iterable[str],
        limite: int | None = None,
        repeats: int = 1,
        allow_download: bool = True,
        case_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        keys = [str(key).strip() for key in preset_keys if str(key).strip()]
        if not keys:
            raise ValueError(
                "Selecione pelo menos um modelo para executar a avaliação."
            )
        selected_case_ids = (
            [str(item) for item in case_ids if str(item).strip()]
            if case_ids is not None
            else None
        )
        cases = select_benchmark_cases(case_ids=selected_case_ids, limite=limite)
        if not cases:
            raise ValueError("Nenhum caso de benchmark selecionado.")
        repetitions = max(1, int(repeats))
        total_steps = len(keys) * (len(cases) * repetitions + 1)

        manager = LLMManager.get_instance()
        status = manager.get_status()
        previous_model = {
            "was_loaded": bool(status.get("is_loaded")),
            "preset_key": status.get("current_preset_key"),
            "n_threads": status.get("current_n_threads"),
            "n_ctx": status.get("current_n_ctx"),
        }

        with self._lock:
            if self._job and self._job.status in {"running", "cancelling"}:
                raise BenchmarkJobAlreadyRunningError(
                    "Já existe uma avaliação em andamento. Aguarde ou pare a atual."
                )
            job = BenchmarkJob(
                job_id=uuid.uuid4().hex,
                preset_keys=keys,
                limite=limite,
                case_ids=selected_case_ids,
                repeats=repetitions,
                total_steps=total_steps,
                previous_model=previous_model,
            )
            self._job = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job, allow_download),
            daemon=True,
            name=f"benchmark-{job.job_id[:8]}",
        )
        thread.start()
        return self.snapshot() or self._snapshot_job(job)

    def _run_job(self, job: BenchmarkJob, allow_download: bool) -> None:
        def on_progress(event: dict[str, Any]) -> None:
            with self._lock:
                if self._job is not job:
                    return
                step = str(event.get("step") or "").strip()
                if step:
                    job.step = step
                completed = event.get("completed")
                if completed is not None:
                    job.completed_steps = max(
                        job.completed_steps, min(int(completed), job.total_steps)
                    )

        try:
            result = run_benchmark(
                preset_keys=job.preset_keys,
                case_ids=job.case_ids,
                limite=job.limite,
                repeats=job.repeats,
                allow_download=allow_download,
                on_progress=on_progress,
                cancel_event=job.cancel_event,
            )
        except BenchmarkCancelled:
            self._finalize_cancelled(job)
            return
        except Exception as exc:
            self._finalize_error(job, exc)
            return

        with self._lock:
            should_cancel = job.cancel_requested
            if not should_cancel:
                job.status = "done"
                job.result = result
                job.completed_steps = job.total_steps
                job.step = "Avaliação concluída."
                job.eta_seconds = 0.0
                job.finished_at = time.monotonic()
        if should_cancel:
            self._finalize_cancelled(job)

    def _restore_previous_model(self, previous: dict[str, Any]) -> None:
        manager = LLMManager.get_instance()
        preset_key = previous.get("preset_key")
        if previous.get("was_loaded") and preset_key:
            try:
                manager.load_model(
                    preset_key,
                    n_threads=previous.get("n_threads"),
                    n_ctx=previous.get("n_ctx"),
                    force_reload=True,
                    allow_download=False,
                )
                return
            except Exception:
                pass
        try:
            manager.unload_model()
        except Exception:
            pass

    def _finalize_cancelled(self, job: BenchmarkJob) -> None:
        with self._lock:
            job.status = "cancelling"
            job.step = "Parando avaliação e revertendo alterações..."
            job.cancel_requested = True
        self._restore_previous_model(job.previous_model)
        with self._lock:
            job.status = "cancelled"
            job.result = None
            job.error = None
            job.step = "Avaliação interrompida e revertida."
            job.eta_seconds = 0.0
            job.finished_at = time.monotonic()

    def _finalize_error(self, job: BenchmarkJob, exc: Exception) -> None:
        with self._lock:
            job.status = "cancelling"
            job.step = "Erro na avaliação; revertendo alterações..."
        self._restore_previous_model(job.previous_model)
        with self._lock:
            job.status = "error"
            job.result = None
            job.error = str(exc)
            job.step = "Avaliação interrompida por erro."
            job.eta_seconds = 0.0
            job.finished_at = time.monotonic()

    def request_cancel(self) -> dict[str, Any] | None:
        with self._lock:
            job = self._job
            if job is None:
                return None
            if job.status == "running":
                job.cancel_requested = True
                job.cancel_event.set()
                job.step = "Parando avaliação e revertendo alterações..."
            return self._snapshot_job(job)

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            if self._job is None:
                return None
            return self._snapshot_job(self._job)

    def _snapshot_job(self, job: BenchmarkJob) -> dict[str, Any]:
        now = job.finished_at or time.monotonic()
        elapsed = max(0.0, now - job.started_at)
        total = max(1, job.total_steps)
        if job.status == "done":
            percent = 100.0
        else:
            percent = min(100.0, (job.completed_steps / total) * 100.0)
        effective_status = job.status
        step = job.step
        if job.status == "running" and job.cancel_requested:
            effective_status = "cancelling"
            step = "Parando avaliação e revertendo alterações..."
        eta: float | None = None
        if effective_status == "running" and job.completed_steps > 0 and elapsed > 0:
            remaining = max(0, job.total_steps - job.completed_steps)
            eta = (elapsed / job.completed_steps) * remaining
        elif job.finished_at is not None:
            eta = 0.0
        is_active = effective_status in {"running", "cancelling"}
        return {
            "job_id": job.job_id,
            "status": effective_status,
            "is_active": is_active,
            "cancel_requested": job.cancel_requested,
            "step": step,
            "completed_steps": job.completed_steps,
            "total_steps": job.total_steps,
            "progress_percent": round(percent, 1),
            "progress_css": f"{percent:.1f}",
            "progress_percent_int": int(round(percent)),
            "elapsed_seconds": round(elapsed, 1),
            "elapsed_label": format_duration(elapsed),
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "eta_label": format_duration(eta) if eta is not None else None,
            "result": job.result,
            "error": job.error,
            "execucao_id": job.execucao_id,
            "preset_keys": list(job.preset_keys),
        }

    def persist_result(
        self,
        job_id: str,
        persist_fn: Callable[[dict[str, Any], list[str]], Any],
    ) -> int | None:
        """Persiste o resultado uma única vez e retorna o id da execução."""
        with self._lock:
            job = self._job
            if (
                job is None
                or job.job_id != job_id
                or job.status != "done"
                or job.result is None
            ):
                return None
            if job.execucao_id is not None:
                return job.execucao_id
            execucao = persist_fn(job.result, list(job.preset_keys))
            job.execucao_id = int(execucao.id)
            return job.execucao_id

    def reset(self) -> None:
        with self._lock:
            if self._job is not None:
                self._job.cancel_event.set()
            self._job = None


job_manager = BenchmarkJobManager()
