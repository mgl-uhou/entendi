"""Views Django + HTMX para o Entendi (Usuário, Modelos, Histórico e Avaliação)."""

from __future__ import annotations

import json
import logging
from typing import Any

from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .content import EXEMPLOS_MENSAGENS
from .models import AnaliseHistorico, BenchmarkExecucao
from .services import (
    BENCHMARK_CASES,
    FAST_BENCHMARK_CASE_IDS,
    MODEL_PRESETS,
    LLMManager,
    ModelDownloadRequiredError,
    build_history_context,
    get_scan_roots,
    import_local_model,
    scan_local_gguf_models,
)
from .services.analysis_jobs import AnalysisJobAlreadyRunningError
from .services.analysis_jobs import job_manager as analysis_job_manager
from .services.benchmark_jobs import BenchmarkJobAlreadyRunningError
from .services.benchmark_jobs import job_manager as benchmark_job_manager
from .services.download_jobs import DownloadJobAlreadyRunningError
from .services.download_jobs import job_manager as download_job_manager

logger = logging.getLogger(__name__)


def _get_benchmark_context() -> dict[str, Any]:
    """Contexto da aba de avaliação (última execução e metadados dos casos)."""
    ultima = BenchmarkExecucao.objects.first()
    categorias = sorted({case.categoria for case in BENCHMARK_CASES})
    return {
        "benchmark_execucao": ultima,
        "benchmark_resultado": ultima.resultado_json if ultima else None,
        "benchmark_ranking": ultima.ranking_json if ultima else [],
        "benchmark_total_casos": len(BENCHMARK_CASES),
        "benchmark_categorias": categorias,
    }


@require_GET
def index(request: HttpRequest) -> HttpResponse:
    """Página principal com abas de Usuário, Modelos, Histórico e Avaliação."""
    manager = LLMManager.get_instance()
    status = manager.get_status()
    cached_keys = [preset["key"] for preset in status["presets"] if preset["is_cached"]]
    default_benchmark_key = (
        status["selected_preset_key"]
        if status["selected_is_cached"]
        else (cached_keys[0] if cached_keys else None)
    )
    context: dict[str, Any] = {
        "exemplos": EXEMPLOS_MENSAGENS,
        "status": status,
        "benchmark_default_preset_key": default_benchmark_key,
        "analysis_job": analysis_job_manager.snapshot(),
        "benchmark_job": benchmark_job_manager.snapshot(),
        "download_job": download_job_manager.snapshot(),
        **build_history_context(),
        **_get_benchmark_context(),
    }
    return render(request, "core/index.html", context)


def _model_catalog_context() -> dict[str, Any]:
    manager = LLMManager.get_instance()
    return {
        "status": manager.get_status(),
        "download_job": download_job_manager.snapshot(),
    }


@require_GET
def modelos_catalogo(request: HttpRequest) -> HttpResponse:
    """Retorna o catálogo da aba Modelos com o status atual atualizado."""
    return render(
        request,
        "core/partials/model_catalog.html",
        _model_catalog_context(),
    )


@require_GET
def analise_pronto(request: HttpRequest) -> HttpResponse:
    """Retorna o botão de análise habilitado apenas quando há modelo carregado."""
    manager = LLMManager.get_instance()
    return render(
        request,
        "core/partials/analysis_action.html",
        {"status": manager.get_status()},
    )


def _persist_analysis(
    resultado: dict[str, Any], metrics: Any, texto: str
) -> AnaliseHistorico:
    return AnaliseHistorico.objects.create(
        texto_original=texto,
        resultado_json=resultado,
        preset_key=metrics.preset_key,
        modelo_nome=metrics.model_name,
        quantizacao=metrics.quantization,
        n_threads=metrics.n_threads,
        n_ctx=metrics.n_ctx,
        ram_processo_mb=metrics.process_ram_mb,
        tempo_carregamento_s=metrics.load_time_s,
        tempo_inferencia_s=metrics.inference_time_s,
        tokens_prompt=metrics.prompt_tokens,
        tokens_gerados=metrics.completion_tokens,
        tokens_por_segundo=metrics.tokens_per_second,
    )


@require_POST
def analisar_mensagem(request: HttpRequest) -> HttpResponse:
    """Inicia a análise da mensagem em segundo plano com barra de progresso."""
    texto = (request.POST.get("mensagem") or "").strip()
    if not texto:
        return render(
            request,
            "core/partials/analysis_result.html",
            {"erro": "Cole ou digite uma mensagem antes de clicar em Explicar."},
        )
    if benchmark_job_manager.is_active():
        return render(
            request,
            "core/partials/analysis_result.html",
            {
                "erro": (
                    "A avaliação de modelos está usando a CPU agora. "
                    "Aguarde terminar ou pare a avaliação antes de explicar."
                )
            },
        )
    try:
        job = analysis_job_manager.start_job(texto)
    except AnalysisJobAlreadyRunningError:
        job = analysis_job_manager.snapshot()
    if not job or job.get("status") != "running":
        return _analysis_progress_response(request)
    return render(
        request,
        "core/partials/analysis_progress.html",
        {"job": job},
    )


@require_GET
def analise_progresso(request: HttpRequest) -> HttpResponse:
    """Retorna progresso percentual ou o resultado final da análise."""
    return _analysis_progress_response(request)


def _analysis_progress_response(request: HttpRequest) -> HttpResponse:
    snap = analysis_job_manager.snapshot()
    if snap is None:
        return render(
            request,
            "core/partials/analysis_result.html",
            {"erro": "Nenhuma explicação está em andamento no momento."},
        )
    if snap["status"] == "running":
        return render(
            request,
            "core/partials/analysis_progress.html",
            {"job": snap},
        )

    payload = analysis_job_manager.get_final_payload(snap["job_id"], _persist_analysis)
    if payload is None:
        return render(
            request,
            "core/partials/analysis_result.html",
            {"erro": "A explicação não está mais disponível."},
        )
    if payload["status"] == "error":
        return render(
            request,
            "core/partials/analysis_result.html",
            {
                "erro": payload.get("erro") or "Erro ao analisar a mensagem.",
                "acao_necessaria": payload.get("acao_necessaria"),
            },
        )

    metrics = payload.get("metrics")
    response = render(
        request,
        "core/partials/analysis_result.html",
        {
            "resultado": payload.get("resultado"),
            "metrics": metrics.to_dict() if metrics else None,
            "texto_original": payload.get("texto_original"),
        },
    )
    response["HX-Trigger"] = json.dumps(
        {"historyUpdated": True, "modelStatusUpdated": True}
    )
    return response


@require_GET
def modelo_status(request: HttpRequest) -> HttpResponse:
    """Retorna o painel HTMX com o estado atual do modelo na RAM e hardware."""
    manager = LLMManager.get_instance()
    return render(
        request,
        "core/partials/model_status.html",
        {"status": manager.get_status()},
    )


@require_POST
def carregar_modelo(request: HttpRequest) -> HttpResponse:
    """Baixa (se necessário) e carrega o preset selecionado na RAM.

    A interface só dispara este endpoint depois que o usuário confirma o
    diálogo de consentimento (download, uso de disco, RAM e CPU).
    """
    manager = LLMManager.get_instance()
    preset_key = (request.POST.get("preset_key") or "").strip()
    n_threads_raw = request.POST.get("n_threads")
    n_ctx_raw = request.POST.get("n_ctx")

    feedback_erro: str | None = None
    feedback_sucesso: str | None = None

    try:
        n_threads = int(n_threads_raw) if n_threads_raw else None
        n_ctx = int(n_ctx_raw) if n_ctx_raw else None
        load_metrics = manager.load_model(
            preset_key=preset_key,
            n_threads=n_threads,
            n_ctx=n_ctx,
            force_reload=True,
            allow_download=False,
        )
        feedback_sucesso = (
            f"Modelo {load_metrics.model_name} ({load_metrics.quantization}) "
            f"carregado do cache local (./models_cache). "
            f"Load em {load_metrics.load_time_s:.2f}s com {load_metrics.n_threads} threads "
            f"(Δ RAM: {load_metrics.ram_delta_mb:+.1f} MB)."
        )
    except ModelDownloadRequiredError as exc:
        feedback_erro = f"Baixe o modelo antes de carregar na RAM. Detalhe: {exc}"
    except (ValueError, RuntimeError) as exc:
        feedback_erro = f"Não foi possível carregar o modelo: {exc}"
    except Exception as exc:  # pragma: no cover - falhas de llama.cpp
        logger.exception("Erro ao carregar modelo %s", preset_key)
        feedback_erro = f"Erro ao inicializar o modelo na RAM: {exc}"

    response = render(
        request,
        "core/partials/model_status.html",
        {
            "status": manager.get_status(),
            "feedback_sucesso": feedback_sucesso,
            "feedback_erro": feedback_erro,
        },
    )
    response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
    return response


@require_POST
def baixar_modelo(request: HttpRequest) -> HttpResponse:
    """Inicia o download do modelo selecionado com barra de progresso."""
    preset_key = (request.POST.get("preset_key") or "").strip()
    if not preset_key:
        return render(
            request,
            "core/partials/model_download_progress.html",
            {
                "download_feedback": "Selecione um modelo para baixar.",
                "download_feedback_nivel": "danger",
            },
        )
    try:
        job = download_job_manager.start_job(preset_key)
    except DownloadJobAlreadyRunningError as exc:
        current = download_job_manager.snapshot()
        if current and current.get("preset_key") == preset_key:
            return render(
                request,
                "core/partials/model_download_progress.html",
                {"job": current},
            )
        return render(
            request,
            "core/partials/model_download_progress.html",
            {
                "download_feedback": str(exc),
                "download_feedback_nivel": "warning",
            },
        )
    except ValueError as exc:
        return render(
            request,
            "core/partials/model_download_progress.html",
            {
                "download_feedback": str(exc),
                "download_feedback_nivel": "danger",
            },
        )
    return render(
        request,
        "core/partials/model_download_progress.html",
        {"job": job},
    )


def _render_download_snapshot(
    request: HttpRequest, snap: dict[str, Any] | None
) -> HttpResponse:
    if snap is None:
        return render(
            request,
            "core/partials/model_download_progress.html",
            {
                "download_feedback": "Nenhum download está em andamento.",
                "download_feedback_nivel": "warning",
            },
        )
    if snap["status"] == "running":
        return render(
            request,
            "core/partials/model_download_progress.html",
            {"job": snap},
        )
    if snap["status"] == "done":
        response = render(
            request,
            "core/partials/model_download_progress.html",
            {
                "download_feedback": (
                    f"Modelo {snap['model_name']} baixado com sucesso. "
                    "Agora clique em Carregar na RAM."
                ),
                "download_feedback_nivel": "success",
            },
        )
        response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
        return response
    return render(
        request,
        "core/partials/model_download_progress.html",
        {
            "download_feedback": (
                f"Falha no download de {snap['model_name']}: {snap['error']}"
            ),
            "download_feedback_nivel": "danger",
        },
    )


@require_GET
def baixar_modelo_progresso(request: HttpRequest) -> HttpResponse:
    """Retorna o progresso percentual do download em andamento."""
    return _render_download_snapshot(request, download_job_manager.snapshot())


@require_POST
def descarregar_modelo(request: HttpRequest) -> HttpResponse:
    """Descarrega explicitamente o modelo atual da RAM."""
    manager = LLMManager.get_instance()
    resultado = manager.unload_model()

    if resultado["unloaded"]:
        feedback_sucesso = (
            f"Modelo descarregado da RAM. Memória do processo: "
            f"{resultado['ram_before_mb']:.1f} MB → {resultado['ram_after_mb']:.1f} MB."
        )
    else:
        feedback_sucesso = "Nenhum modelo estava carregado na RAM no momento."

    response = render(
        request,
        "core/partials/model_status.html",
        {
            "status": manager.get_status(),
            "feedback_sucesso": feedback_sucesso,
        },
    )
    response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
    return response


@require_POST
def buscar_modelos_locais(request: HttpRequest) -> HttpResponse:
    """Procura arquivos .gguf no computador após confirmação explícita."""
    roots = get_scan_roots()
    encontrados = scan_local_gguf_models(roots=roots)
    return render(
        request,
        "core/partials/local_models_result.html",
        {
            "modelos_locais": encontrados,
            "total_encontrados": len(encontrados),
            "pastas_verificadas": [str(path) for path in roots],
        },
    )


@require_POST
def importar_modelo_local(request: HttpRequest) -> HttpResponse:
    """Copia um .gguf encontrado para o cache local após confirmação."""
    caminho = (request.POST.get("path") or "").strip()
    manager = LLMManager.get_instance()
    feedback_erro: str | None = None
    feedback_sucesso: str | None = None
    try:
        resultado = import_local_model(
            caminho,
            roots=get_scan_roots(),
            cache_dir=manager.cache_dir,
        )
        if resultado["already_cached"]:
            feedback_sucesso = (
                f"O arquivo {resultado['filename']} já está disponível no cache "
                "local do Entendi."
            )
        else:
            feedback_sucesso = (
                f"Arquivo {resultado['filename']} copiado para o cache local. "
                "Agora você pode carregar este modelo na RAM."
            )
    except (ValueError, OSError) as exc:
        feedback_erro = f"Não foi possível importar o arquivo: {exc}"

    response = render(
        request,
        "core/partials/local_import_feedback.html",
        {"feedback_sucesso": feedback_sucesso, "feedback_erro": feedback_erro},
    )
    response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
    return response


def _persist_benchmark(
    resultado: dict[str, Any], preset_keys: list[str]
) -> BenchmarkExecucao:
    modelos_avaliados = preset_keys or [
        item.get("preset_key")
        for item in resultado.get("modelos", [])
        if item.get("preset_key")
    ]
    return BenchmarkExecucao.objects.create(
        modelos_avaliados=modelos_avaliados,
        total_casos=resultado.get("total_casos", 0),
        repeticoes=resultado.get("repeticoes", 1),
        resultado_json=resultado,
        ranking_json=resultado.get("ranking", []),
    )


def _render_benchmark_snapshot(
    request: HttpRequest, snap: dict[str, Any]
) -> HttpResponse:
    status = snap["status"]
    if status in {"running", "cancelling"}:
        return render(
            request,
            "core/partials/benchmark_progress.html",
            {"job": snap},
        )
    if status == "done":
        execucao_id = benchmark_job_manager.persist_result(
            snap["job_id"], _persist_benchmark
        )
        execucao = (
            BenchmarkExecucao.objects.filter(pk=execucao_id).first()
            if execucao_id
            else None
        )
        resultado = snap.get("result") or {}
        response = render(
            request,
            "core/partials/benchmark_result.html",
            {
                "benchmark_resultado": resultado,
                "benchmark_ranking": resultado.get("ranking", []),
                "benchmark_execucao": execucao,
                "benchmark_total_casos": len(BENCHMARK_CASES),
                "benchmark_categorias": sorted(
                    {case.categoria for case in BENCHMARK_CASES}
                ),
            },
        )
        response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
        return response
    if status == "cancelled":
        context = {
            **_get_benchmark_context(),
            "benchmark_feedback": (
                "Avaliação interrompida. O resultado parcial foi descartado, "
                "nada foi salvo no histórico e o modelo anterior foi restaurado."
            ),
            "benchmark_feedback_nivel": "warning",
        }
        response = render(request, "core/partials/benchmark_result.html", context)
        response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
        return response
    context = {
        **_get_benchmark_context(),
        "benchmark_feedback": (
            "A avaliação foi interrompida por um erro: "
            f"{snap.get('error') or 'erro desconhecido'}. "
            "O resultado parcial foi descartado e o modelo anterior foi restaurado."
        ),
        "benchmark_feedback_nivel": "danger",
    }
    response = render(request, "core/partials/benchmark_result.html", context)
    response["HX-Trigger"] = json.dumps({"modelStatusUpdated": True})
    return response


@require_POST
def executar_benchmark(request: HttpRequest) -> HttpResponse:
    """Inicia a bateria de testes em segundo plano com progresso percentual."""
    presets = [
        key.strip() for key in request.POST.getlist("preset_keys") if key.strip()
    ]
    if not presets:
        return render(
            request,
            "core/partials/benchmark_result.html",
            {
                "benchmark_erro": (
                    "Selecione pelo menos um modelo para executar a avaliação."
                )
            },
        )
    desconhecidos = [key for key in presets if key not in MODEL_PRESETS]
    if desconhecidos:
        return render(
            request,
            "core/partials/benchmark_result.html",
            {
                "benchmark_erro": (
                    "Modelo(s) desconhecido(s): " + ", ".join(desconhecidos)
                )
            },
        )
    manager = LLMManager.get_instance()
    faltando = [
        key
        for key in presets
        if not (
            (manager.cache_dir / MODEL_PRESETS[key]["filename"]).exists()
            and (manager.cache_dir / MODEL_PRESETS[key]["filename"]).stat().st_size > 0
        )
    ]
    if faltando:
        nomes = ", ".join(MODEL_PRESETS[key]["name"] for key in faltando)
        return render(
            request,
            "core/partials/benchmark_result.html",
            {
                "benchmark_erro": (
                    f"Baixe primeiro na aba Modelos: {nomes}. "
                    "A avaliação só executa modelos já baixados no cache local."
                )
            },
        )

    try:
        limite_raw = request.POST.get("limite_casos")
        repeticoes_raw = request.POST.get("repeticoes")
        abrangencia = (request.POST.get("abrangencia") or "rapida").strip()
        if limite_raw:
            limite = int(limite_raw)
            case_ids = None
        elif abrangencia == "completa":
            limite = None
            case_ids = None
        else:
            limite = None
            case_ids = list(FAST_BENCHMARK_CASE_IDS)
        repeticoes = max(1, min(int(repeticoes_raw), 3)) if repeticoes_raw else 1
    except ValueError:
        return render(
            request,
            "core/partials/benchmark_result.html",
            {"benchmark_erro": "Parâmetros numéricos inválidos na avaliação."},
        )

    try:
        snap = benchmark_job_manager.start_job(
            preset_keys=presets,
            limite=limite,
            case_ids=case_ids,
            repeats=repeticoes,
            allow_download=False,
        )
    except BenchmarkJobAlreadyRunningError:
        snap = benchmark_job_manager.snapshot()
        if snap is None:
            return render(
                request,
                "core/partials/benchmark_result.html",
                {
                    "benchmark_erro": (
                        "Já existe uma avaliação em andamento. Aguarde ou pare a atual."
                    )
                },
            )
    except ValueError as exc:
        return render(
            request,
            "core/partials/benchmark_result.html",
            {"benchmark_erro": str(exc)},
        )
    return render(
        request,
        "core/partials/benchmark_progress.html",
        {"job": snap},
    )


@require_GET
def benchmark_progress(request: HttpRequest) -> HttpResponse:
    """Retorna o progresso percentual ou o resultado final da avaliação."""
    snap = benchmark_job_manager.snapshot()
    if snap is None:
        return render(
            request,
            "core/partials/benchmark_result.html",
            _get_benchmark_context(),
        )
    return _render_benchmark_snapshot(request, snap)


@require_POST
def parar_benchmark(request: HttpRequest) -> HttpResponse:
    """Solicita interrupção da avaliação e desfaz alterações parciais."""
    snap = benchmark_job_manager.request_cancel()
    if snap is None:
        context = {
            **_get_benchmark_context(),
            "benchmark_feedback": "Nenhuma avaliação está em andamento.",
            "benchmark_feedback_nivel": "warning",
        }
        return render(request, "core/partials/benchmark_result.html", context)
    return _render_benchmark_snapshot(request, snap)


@require_GET
def historico_tabela(request: HttpRequest) -> HttpResponse:
    """Retorna o partial HTMX da tabela de histórico e comparativo de modelos."""
    return render(
        request,
        "core/partials/history_table.html",
        build_history_context(),
    )


@require_POST
def limpar_historico(request: HttpRequest) -> HttpResponse:
    """Apaga os registros de histórico no SQLite e re-renderiza a tabela."""
    AnaliseHistorico.objects.all().delete()
    return render(
        request,
        "core/partials/history_table.html",
        {
            **build_history_context(),
            "feedback_historico": "Histórico de análises limpo com sucesso.",
        },
    )
