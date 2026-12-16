"""Gerenciamento do motor de IA local (llama-cpp-python) e métricas de hardware.

Este módulo mantém um único modelo GGUF carregado na RAM do processo Django
(padrão singleton protegido por `threading.Lock`) para evitar concorrência
na CPU e permitir comparações precisas de memória e velocidade (tokens/s).
"""

from __future__ import annotations

import gc
import inspect
import io
import os
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from django.conf import settings

from .metrics import (
    InferenceMetrics,
    ModelLoadMetrics,
    get_process_ram_mb,
    get_system_hardware_info,
)
from .model_presets import (
    DEFAULT_N_CTX,
    DEFAULT_PRESET_KEY,
    MODEL_PRESETS,
    REQUIRED_QUANTIZATION,
)

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - fallback defensivo
    hf_hub_download = None  # type: ignore[assignment]

try:
    from llama_cpp import Llama
except ImportError:  # pragma: no cover - fallback defensivo
    Llama = None  # type: ignore[assignment]

try:
    from tqdm import tqdm as _base_tqdm
except ImportError:  # pragma: no cover - fallback defensivo
    _base_tqdm = None  # type: ignore[assignment]


def _make_progress_tqdm(
    progress_callback: Callable[[int, int], None],
) -> type[Any] | None:
    """Cria uma classe tqdm que reporta bytes baixados para um callback."""
    if _base_tqdm is None:
        return None

    class _DownloadProgressTqdm(_base_tqdm):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["file"] = io.StringIO()
            kwargs["leave"] = False
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)

        def _report(self) -> None:
            try:
                total = int(self.total or 0)
                current = int(self.n or 0)
                if total >= 1024 * 1024:
                    progress_callback(max(0, min(current, total)), total)
            except Exception:
                pass

        def update(self, n: int = 1) -> bool | None:  # type: ignore[override]
            result = super().update(n)
            self._report()
            return result

        def close(self) -> None:
            self._report()
            super().close()

    return _DownloadProgressTqdm


__all__ = [
    "DEFAULT_N_CTX",
    "DEFAULT_PRESET_KEY",
    "MODEL_PRESETS",
    "REQUIRED_QUANTIZATION",
    "InferenceCancelled",
    "InferenceMetrics",
    "LLMManager",
    "ModelDownloadRequiredError",
    "ModelLoadMetrics",
    "get_process_ram_mb",
    "get_system_hardware_info",
]


class ModelDownloadRequiredError(RuntimeError):
    """Erro usado quando a análise precisa de um modelo ainda não baixado."""


class InferenceCancelled(RuntimeError):
    """Interrupção solicitada durante a geração de tokens."""


class LLMManager:
    """Singleton responsável por baixar, carregar, trocar e executar o LLM local."""

    _instance: LLMManager | None = None
    _instance_lock = threading.Lock()

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        configured_dir = cache_dir or getattr(
            settings, "MODELS_CACHE_DIR", Path("models_cache")
        )
        self.cache_dir = Path(configured_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._llm: Any = None
        self._current_preset_key: str | None = None
        self._current_n_threads: int = self.default_n_threads()
        self._current_n_ctx: int = DEFAULT_N_CTX
        self._load_metrics: ModelLoadMetrics | None = None
        self._last_inference_metrics: InferenceMetrics | None = None

    @classmethod
    def get_instance(cls) -> LLMManager:
        """Retorna a instância única do gerenciador de LLM."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @staticmethod
    def default_n_threads() -> int:
        """Calcula um número seguro de threads físicas para inferência em CPU."""
        physical = psutil.cpu_count(logical=False)
        if physical and physical > 0:
            return physical
        logical = os.cpu_count() or 4
        return max(1, logical // 2)

    @staticmethod
    def _sanitize_n_threads(n_threads: int | None, fallback: int) -> int:
        max_threads = max(1, os.cpu_count() or 32)
        value = fallback if n_threads is None else int(n_threads)
        return max(1, min(value, max_threads))

    @staticmethod
    def _sanitize_n_ctx(n_ctx: int | None, fallback: int) -> int:
        value = fallback if n_ctx is None else int(n_ctx)
        return max(512, min(value, 32768))

    def ensure_model_file(
        self,
        preset_key: str,
        allow_download: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[Path, bool, float]:
        """Garante que o arquivo .gguf exista em `./models_cache/`.

        Retorna `(caminho_arquivo, foi_baixado, tempo_download_s)`. Quando
        `allow_download` é `False`, nunca acessa a internet: exige que o arquivo
        já esteja em cache e levanta `ModelDownloadRequiredError` caso contrário.
        """
        if preset_key not in MODEL_PRESETS:
            raise ValueError(f"Preset de modelo desconhecido: '{preset_key}'.")

        preset = MODEL_PRESETS[preset_key]
        local_path = self.cache_dir / preset["filename"]

        if local_path.exists() and local_path.stat().st_size > 0:
            return local_path, False, 0.0

        if not allow_download:
            raise ModelDownloadRequiredError(
                f"O modelo {preset['name']} ({preset['quantization']}) ainda não está "
                "no computador. Abra a aba 'Modelos' e confirme o download antes "
                "de analisar uma mensagem."
            )

        if hf_hub_download is None:
            raise RuntimeError(
                "A biblioteca 'huggingface-hub' não está instalada no ambiente."
            )

        t0 = time.perf_counter()
        tqdm_class = (
            _make_progress_tqdm(progress_callback) if progress_callback else None
        )
        download_kwargs: dict[str, Any] = {
            "repo_id": preset["repo_id"],
            "filename": preset["filename"],
            "local_dir": str(self.cache_dir),
        }
        if tqdm_class is not None:
            download_kwargs["tqdm_class"] = tqdm_class
        downloaded_path = hf_hub_download(**download_kwargs)
        download_time_s = round(time.perf_counter() - t0, 3)
        resolved_path = Path(downloaded_path)
        if not resolved_path.exists() or resolved_path.stat().st_size == 0:
            raise RuntimeError(
                f"Download de '{preset['filename']}' concluiu sem arquivo válido."
            )
        if progress_callback:
            file_size = resolved_path.stat().st_size
            progress_callback(file_size, file_size)
        return resolved_path, True, download_time_s

    def download_model_file(
        self,
        preset_key: str,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[Path, bool, float]:
        """Baixa o arquivo .gguf para o cache local reportando progresso."""
        return self.ensure_model_file(
            preset_key,
            allow_download=True,
            progress_callback=progress_callback,
        )

    def _create_llama(
        self,
        model_path: Path,
        n_ctx: int,
        n_threads: int,
        n_gpu_layers: int,
    ) -> Any:
        """Factory isolada para instanciar `llama_cpp.Llama` (facilita mocks)."""
        if Llama is None:
            raise RuntimeError(
                "A biblioteca 'llama-cpp-python' não está instalada no ambiente."
            )
        return Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def _unload_unlocked(self) -> bool:
        """Descarrega explicitamente o modelo atual da RAM (requer `_lock`)."""
        if self._llm is None:
            self._current_preset_key = None
            self._load_metrics = None
            return False

        llm_ref = self._llm
        self._llm = None
        self._current_preset_key = None
        self._load_metrics = None

        close_fn = getattr(llm_ref, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

        del llm_ref
        gc.collect()
        return True

    def unload_model(self) -> dict[str, Any]:
        """Descarrega o modelo da RAM e retorna o impacto na memória do processo."""
        with self._lock:
            ram_before = get_process_ram_mb()
            unloaded = self._unload_unlocked()
            ram_after = get_process_ram_mb()
            return {
                "unloaded": unloaded,
                "ram_before_mb": ram_before,
                "ram_after_mb": ram_after,
                "ram_freed_mb": round(max(0.0, ram_before - ram_after), 2),
            }

    def _load_unlocked(
        self,
        preset_key: str,
        n_threads: int | None = None,
        n_ctx: int | None = None,
        force_reload: bool = False,
        allow_download: bool = True,
    ) -> ModelLoadMetrics:
        """Carrega um preset na RAM (deve ser chamado com `self._lock` adquirido)."""
        if preset_key not in MODEL_PRESETS:
            raise ValueError(f"Preset de modelo desconhecido: '{preset_key}'.")

        target_threads = self._sanitize_n_threads(n_threads, self._current_n_threads)
        target_ctx = self._sanitize_n_ctx(n_ctx, self._current_n_ctx)

        if (
            not force_reload
            and self._llm is not None
            and self._current_preset_key == preset_key
            and self._current_n_threads == target_threads
            and self._current_n_ctx == target_ctx
            and self._load_metrics is not None
        ):
            return self._load_metrics

        model_path, was_downloaded, download_time_s = self.ensure_model_file(
            preset_key, allow_download=allow_download
        )
        file_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

        # Libera explicitamente o modelo anterior antes de alocar o próximo.
        self._unload_unlocked()

        preset = MODEL_PRESETS[preset_key]
        n_gpu_layers = int(getattr(settings, "ENTENDI_N_GPU_LAYERS", 0))

        ram_before_mb = get_process_ram_mb()
        t0 = time.perf_counter()
        self._llm = self._create_llama(
            model_path=model_path,
            n_ctx=target_ctx,
            n_threads=target_threads,
            n_gpu_layers=n_gpu_layers,
        )
        load_time_s = round(time.perf_counter() - t0, 3)
        ram_after_mb = get_process_ram_mb()

        self._current_preset_key = preset_key
        self._current_n_threads = target_threads
        self._current_n_ctx = target_ctx
        self._load_metrics = ModelLoadMetrics(
            preset_key=preset_key,
            model_name=preset["name"],
            quantization=preset["quantization"],
            file_path=str(model_path),
            file_size_mb=file_size_mb,
            ram_before_mb=ram_before_mb,
            ram_after_mb=ram_after_mb,
            ram_delta_mb=round(ram_after_mb - ram_before_mb, 2),
            load_time_s=load_time_s,
            download_time_s=download_time_s,
            was_downloaded=was_downloaded,
            n_threads=target_threads,
            n_ctx=target_ctx,
        )
        return self._load_metrics

    def load_model(
        self,
        preset_key: str,
        n_threads: int | None = None,
        n_ctx: int | None = None,
        force_reload: bool = False,
        allow_download: bool = True,
    ) -> ModelLoadMetrics:
        """Garante download/cache, descarrega o modelo anterior e carrega o novo."""
        with self._lock:
            return self._load_unlocked(
                preset_key=preset_key,
                n_threads=n_threads,
                n_ctx=n_ctx,
                force_reload=force_reload,
                allow_download=allow_download,
            )

    def _supports_chat_template_kwargs(self) -> bool:
        """Verifica se `create_chat_completion` aceita `chat_template_kwargs`."""
        try:
            sig = inspect.signature(self._llm.create_chat_completion)
        except (TypeError, ValueError):
            return False

        if "chat_template_kwargs" in sig.parameters:
            return True
        return any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )

    def _count_tokens(self, text: str) -> int:
        try:
            return len(
                self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
            )
        except Exception:
            return 0

    def _generate_streaming_cancellable(
        self,
        kwargs: dict[str, Any],
        cancel_event: threading.Event | None,
        token_callback: Callable[[int], None] | None,
    ) -> tuple[str, int]:
        """Gera em streaming permitindo interromper e reportar tokens."""
        stream_kwargs = {**kwargs, "stream": True}
        chunks = self._llm.create_chat_completion(**stream_kwargs)
        parts: list[str] = []
        chunk_count = 0
        try:
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    raise InferenceCancelled("Geração cancelada pelo usuário.")
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    delta_content = delta.get("content")
                    if delta_content:
                        parts.append(delta_content)
                        chunk_count += 1
                        if token_callback is not None:
                            token_callback(chunk_count)
        finally:
            close_fn = getattr(chunks, "close", None)
            if callable(close_fn):
                close_fn()
        content = "".join(parts)
        completion_tokens = self._count_tokens(content) or chunk_count
        return content, completion_tokens

    def generate_chat_completion(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.15,
        max_tokens: int = 512,
        allow_download: bool = False,
        cancel_event: threading.Event | None = None,
        token_callback: Callable[[int], None] | None = None,
    ) -> tuple[str, InferenceMetrics]:
        """Executa inferência em chat garantindo exclusividade na CPU via Lock.

        Por padrão não baixa modelos durante a análise: o download exige ação
        explícita do usuário (consentimento) na tela de escolha de modelo.
        """
        with self._lock:
            if self._llm is None:
                self._load_unlocked(
                    preset_key=DEFAULT_PRESET_KEY,
                    n_threads=self._current_n_threads,
                    n_ctx=self._current_n_ctx,
                    allow_download=allow_download,
                )

            kwargs: dict[str, Any] = {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if response_format is not None:
                kwargs["response_format"] = response_format

            # Em builds que expõem `chat_template_kwargs`, desabilita o modo
            # thinking do Qwen 3.5 para não conflitar com a gramática JSON.
            if self._supports_chat_template_kwargs():
                kwargs["chat_template_kwargs"] = {"enable_thinking": False}

            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelled("Geração cancelada pelo usuário.")

            use_streaming = cancel_event is not None or token_callback is not None
            t0 = time.perf_counter()
            if use_streaming:
                content, completion_tokens = self._generate_streaming_cancellable(
                    kwargs, cancel_event, token_callback
                )
                elapsed_s = max(time.perf_counter() - t0, 1e-6)
                prompt_tokens = sum(
                    self._count_tokens(str(message.get("content") or ""))
                    for message in messages
                )
                total_tokens = prompt_tokens + completion_tokens
            else:
                response = self._llm.create_chat_completion(**kwargs)
                elapsed_s = max(time.perf_counter() - t0, 1e-6)
                choices = response.get("choices") or []
                if not choices:
                    raise RuntimeError(
                        "O modelo não retornou nenhuma escolha de resposta."
                    )
                content = (choices[0].get("message") or {}).get("content") or ""
                usage = response.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                total_tokens = int(
                    usage.get("total_tokens") or (prompt_tokens + completion_tokens)
                )
            inference_time_s = round(elapsed_s, 3)
            tokens_per_second = (
                round(completion_tokens / elapsed_s, 2)
                if completion_tokens > 0
                else 0.0
            )

            load_metrics = self._load_metrics
            preset_key = self._current_preset_key or DEFAULT_PRESET_KEY
            preset = MODEL_PRESETS.get(preset_key, {})

            metrics = InferenceMetrics(
                preset_key=preset_key,
                model_name=(
                    load_metrics.model_name
                    if load_metrics
                    else preset.get("name", preset_key)
                ),
                quantization=(
                    load_metrics.quantization
                    if load_metrics
                    else preset.get("quantization", "desconhecida")
                ),
                n_threads=self._current_n_threads,
                n_ctx=self._current_n_ctx,
                inference_time_s=inference_time_s,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                tokens_per_second=tokens_per_second,
                process_ram_mb=get_process_ram_mb(),
                load_time_s=load_metrics.load_time_s if load_metrics else 0.0,
                timestamp=datetime.now(UTC).isoformat(),
            )
            self._last_inference_metrics = metrics
            return content, metrics

    def get_status(self) -> dict[str, Any]:
        """Retorna estado atual do modelo, cache em disco e hardware."""
        with self._lock:
            presets_info = []
            for key, cfg in MODEL_PRESETS.items():
                file_path = self.cache_dir / cfg["filename"]
                is_cached = file_path.exists() and file_path.stat().st_size > 0
                cached_size_mb = (
                    round(file_path.stat().st_size / (1024 * 1024), 2)
                    if is_cached
                    else None
                )
                presets_info.append(
                    {
                        "key": key,
                        **cfg,
                        "is_cached": is_cached,
                        "cached_size_mb": cached_size_mb,
                        "is_active": self._llm is not None
                        and self._current_preset_key == key,
                    }
                )

            selected_key = self._current_preset_key or DEFAULT_PRESET_KEY
            selected_preset = MODEL_PRESETS.get(selected_key, {})
            selected_file = self.cache_dir / str(selected_preset.get("filename", ""))
            selected_cached = (
                bool(selected_preset.get("filename"))
                and selected_file.exists()
                and selected_file.stat().st_size > 0
            )

            return {
                "is_loaded": self._llm is not None,
                "current_preset_key": self._current_preset_key,
                "default_preset_key": DEFAULT_PRESET_KEY,
                "selected_preset_key": selected_key,
                "selected_model_name": selected_preset.get("name", selected_key),
                "selected_quantization": selected_preset.get("quantization", "Q4_K_M"),
                "selected_is_cached": selected_cached,
                "loaded_model_name": (
                    self._load_metrics.model_name if self._load_metrics else None
                ),
                "current_n_threads": self._current_n_threads,
                "current_n_ctx": self._current_n_ctx,
                "default_n_threads": self.default_n_threads(),
                "cache_dir": str(self.cache_dir),
                "load_metrics": (
                    self._load_metrics.to_dict() if self._load_metrics else None
                ),
                "last_inference_metrics": (
                    self._last_inference_metrics.to_dict()
                    if self._last_inference_metrics
                    else None
                ),
                "hardware": get_system_hardware_info(),
                "presets": presets_info,
            }
