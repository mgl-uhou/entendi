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
    AnalysisError,
    LLMManager,
    ModelDownloadRequiredError,
    analyze_message,
    build_history_context,
    get_scan_roots,
    import_local_model,
    run_benchmark,
    scan_local_gguf_models,
)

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
    context: dict[str, Any] = {
        "exemplos": EXEMPLOS_MENSAGENS,
        "status": manager.get_status(),
        **build_history_context(),
        **_get_benchmark_context(),
    }
    return render(request, "core/index.html", context)


@require_GET
def modelos_catalogo(request: HttpRequest) -> HttpResponse:
    """Retorna o catálogo da aba Modelos com o status atual atualizado."""
    manager = LLMManager.get_instance()
    return render(
        request,
        "core/partials/model_catalog.html",
        {"status": manager.get_status()},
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


@require_POST
def analisar_mensagem(request: HttpRequest) -> HttpResponse:
    """Analisa a mensagem colada usando o LLM local e persiste no SQLite."""
    texto = (request.POST.get("mensagem") or "").strip()
    if not texto:
        return render(
            request,
            "core/partials/analysis_result.html",
            {"erro": "Cole ou digite uma mensagem antes de clicar em Explicar."},
        )

    try:
        resultado, metrics = analyze_message(texto)
    except ValueError as exc:
        return render(
            request,
            "core/partials/analysis_result.html",
            {"erro": str(exc)},
        )
    except ModelDownloadRequiredError as exc:
        return render(
            request,
            "core/partials/analysis_result.html",
            {"erro": str(exc), "acao_necessaria": "abrir_modelo"},
        )
    except AnalysisError as exc:
        logger.warning("Erro ao interpretar resposta do LLM: %s", exc)
        return render(
            request,
            "core/partials/analysis_result.html",
            {
                "erro": (
                    "Não foi possível organizar a resposta deste modelo em formato "
                    f"estruturado. Detalhe: {exc}"
                )
            },
        )
    except (
        Exception
    ) as exc:  # pragma: no cover - falhas inesperadas de runtime/download
        logger.exception("Falha inesperada ao analisar mensagem")
        return render(
            request,
            "core/partials/analysis_result.html",
            {
                "erro": (
                    "Ocorreu um erro ao carregar ou executar o modelo local. "
                    f"Verifique a aba Modelos e tente novamente. Detalhe: {exc}"
                )
            },
        )

    AnaliseHistorico.objects.create(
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

    response = render(
        request,
        "core/partials/analysis_result.html",
        {
            "resultado": resultado,
            "metrics": metrics.to_dict(),
            "texto_original": texto,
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
            allow_download=True,
        )
        origem = (
            f"baixado do Hugging Face em {load_metrics.download_time_s:.2f}s"
            if load_metrics.was_downloaded
            else "carregado do cache local (./models_cache)"
        )
        feedback_sucesso = (
            f"Modelo {load_metrics.model_name} ({load_metrics.quantization}) {origem}. "
            f"Load em {load_metrics.load_time_s:.2f}s com {load_metrics.n_threads} threads "
            f"(Δ RAM: {load_metrics.ram_delta_mb:+.1f} MB)."
        )
    except (ValueError, RuntimeError) as exc:
        feedback_erro = f"Não foi possível carregar o modelo: {exc}"
    except Exception as exc:  # pragma: no cover - falhas de rede/disco/llama.cpp
        logger.exception("Erro ao carregar modelo %s", preset_key)
        feedback_erro = f"Erro ao baixar ou inicializar o modelo: {exc}"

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


@require_POST
def executar_benchmark(request: HttpRequest) -> HttpResponse:
    """Executa a bateria de testes nos modelos escolhidos e persiste o resultado."""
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

    try:
        limite_raw = request.POST.get("limite_casos")
        repeticoes_raw = request.POST.get("repeticoes")
        limite = int(limite_raw) if limite_raw else None
        repeticoes = max(1, min(int(repeticoes_raw), 3)) if repeticoes_raw else 1
    except ValueError:
        return render(
            request,
            "core/partials/benchmark_result.html",
            {"benchmark_erro": "Parâmetros numéricos inválidos na avaliação."},
        )

    try:
        resultado = run_benchmark(
            preset_keys=presets,
            limite=limite,
            repeats=repeticoes,
            allow_download=True,
        )
    except ValueError as exc:
        return render(
            request,
            "core/partials/benchmark_result.html",
            {"benchmark_erro": str(exc)},
        )
    except Exception as exc:  # pragma: no cover - falha real de runtime
        logger.exception("Erro ao executar benchmark")
        return render(
            request,
            "core/partials/benchmark_result.html",
            {"benchmark_erro": f"Erro ao executar a avaliação: {exc}"},
        )

    execucao = BenchmarkExecucao.objects.create(
        modelos_avaliados=presets,
        total_casos=resultado["total_casos"],
        repeticoes=resultado["repeticoes"],
        resultado_json=resultado,
        ranking_json=resultado["ranking"],
    )
    return render(
        request,
        "core/partials/benchmark_result.html",
        {
            "benchmark_resultado": resultado,
            "benchmark_ranking": resultado["ranking"],
            "benchmark_execucao": execucao,
            "benchmark_total_casos": len(BENCHMARK_CASES),
            "benchmark_categorias": sorted(
                {case.categoria for case in BENCHMARK_CASES}
            ),
        },
    )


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
