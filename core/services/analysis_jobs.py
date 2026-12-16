"""Execução em segundo plano da análise de mensagem com progresso."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .analyzer import AnalysisError, analyze_message
from .job_progress import format_duration
from .llm import InferenceMetrics, ModelDownloadRequiredError

logger = logging.getLogger(__name__)

ESTIMATED_COMPLETION_TOKENS = 260


class AnalysisJobAlreadyRunningError(RuntimeError):
    """Já existe uma análise em andamento."""


@dataclass
class AnalysisJob:
    job_id: str
    texto: str
    status: str = "running"
    step: str = "Preparando modelo local na RAM..."
    detail: str = "Isso pode levar alguns segundos na primeira execução."
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    tokens_generated: int = 0
    result: dict[str, Any] | None = None
    metrics: InferenceMetrics | None = None
    error: str | None = None
    acao_necessaria: str | None = None
    historico_id: int | None = None


class AnalysisJobManager:
    """Mantém uma análise em thread com progresso baseado em tokens."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._job: AnalysisJob | None = None

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._job and self._job.status == "running")

    def start_job(self, texto: str) -> dict[str, Any]:
        with self._lock:
            if self._job and self._job.status == "running":
                raise AnalysisJobAlreadyRunningError(
                    "Já existe uma explicação em andamento. Aguarde terminar."
                )
            job = AnalysisJob(job_id=uuid.uuid4().hex, texto=texto)
            self._job = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job,),
            daemon=True,
            name=f"analise-{job.job_id[:8]}",
        )
        thread.start()
        return self._snapshot_job(job)

    def _run_job(self, job: AnalysisJob) -> None:
        def on_token(tokens: int) -> None:
            with self._lock:
                if self._job is not job:
                    return
                job.tokens_generated = max(job.tokens_generated, int(tokens))
                job.step = "Lendo e simplificando a mensagem..."
                job.detail = f"{job.tokens_generated} token(s) gerados."

        try:
            result, metrics = analyze_message(job.texto, token_callback=on_token)
        except ModelDownloadRequiredError as exc:
            self._finish_error(job, str(exc), "abrir_modelo")
            return
        except ValueError as exc:
            self._finish_error(job, str(exc))
            return
        except AnalysisError as exc:
            logger.warning("Erro ao interpretar resposta do LLM: %s", exc)
            self._finish_error(
                job,
                (
                    "Não foi possível organizar a resposta deste modelo em formato "
                    f"estruturado. Detalhe: {exc}"
                ),
            )
            return
        except Exception as exc:  # pragma: no cover - falha inesperada de runtime
            logger.exception("Falha inesperada ao analisar mensagem")
            self._finish_error(
                job,
                (
                    "Ocorreu um erro ao carregar ou executar o modelo local. "
                    f"Verifique a aba Modelos e tente novamente. Detalhe: {exc}"
                ),
            )
            return

        with self._lock:
            job.status = "done"
            job.result = result
            job.metrics = metrics
            job.step = "Explicação pronta."
            job.detail = "Cada passo foi conferido contra o texto original."
            job.finished_at = time.monotonic()

    def _finish_error(
        self, job: AnalysisJob, message: str, acao_necessaria: str | None = None
    ) -> None:
        with self._lock:
            job.status = "error"
            job.error = message
            job.acao_necessaria = acao_necessaria
            job.step = "Não foi possível concluir a explicação."
            job.detail = ""
            job.finished_at = time.monotonic()

    def _snapshot_job(self, job: AnalysisJob) -> dict[str, Any]:
        now = job.finished_at or time.monotonic()
        elapsed = max(0.0, now - job.started_at)
        if job.status == "done":
            percent = 100.0
        elif job.status == "error":
            percent = 100.0
        else:
            percent = min(
                95.0,
                8.0 + (job.tokens_generated / ESTIMATED_COMPLETION_TOKENS) * 87.0,
            )
        eta: float | None = None
        if job.status == "running" and job.tokens_generated > 0 and elapsed > 0:
            remaining_tokens = max(
                0, ESTIMATED_COMPLETION_TOKENS - job.tokens_generated
            )
            eta = (elapsed / job.tokens_generated) * remaining_tokens
        elif job.finished_at is not None:
            eta = 0.0
        return {
            "job_id": job.job_id,
            "status": job.status,
            "is_active": job.status == "running",
            "step": job.step,
            "detail": job.detail,
            "tokens_generated": job.tokens_generated,
            "progress_percent": round(percent, 1),
            "progress_css": f"{percent:.1f}",
            "progress_percent_int": int(round(percent)),
            "elapsed_seconds": round(elapsed, 1),
            "elapsed_label": format_duration(elapsed),
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "eta_label": format_duration(eta) if eta is not None else None,
            "error": job.error,
            "acao_necessaria": job.acao_necessaria,
        }

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            if self._job is None:
                return None
            return self._snapshot_job(self._job)

    def get_final_payload(
        self,
        job_id: str,
        persist_fn: Callable[[dict[str, Any], InferenceMetrics, str], Any],
    ) -> dict[str, Any] | None:
        """Retorna payload final e persiste o histórico apenas uma vez."""
        with self._lock:
            job = self._job
            if job is None or job.job_id != job_id:
                return None
            if job.status == "done":
                if job.historico_id is None and job.result is not None:
                    historico = persist_fn(job.result, job.metrics, job.texto)
                    job.historico_id = int(historico.id)
                return {
                    "status": "done",
                    "resultado": job.result,
                    "metrics": job.metrics,
                    "texto_original": job.texto,
                    "historico_id": job.historico_id,
                }
            if job.status == "error":
                return {
                    "status": "error",
                    "erro": job.error,
                    "acao_necessaria": job.acao_necessaria,
                }
            return {"status": "running"}

    def reset(self) -> None:
        with self._lock:
            self._job = None


job_manager = AnalysisJobManager()
