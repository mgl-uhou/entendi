"""Views Django + HTMX para o Entendi (Modo Usuário e Modo Técnico)."""

from __future__ import annotations

import json
import logging
from typing import Any

from django.db.models import Avg, Count
from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .models import AnaliseHistorico
from .services import AnalysisError, LLMManager, analyze_message

logger = logging.getLogger(__name__)


EXEMPLOS_MENSAGENS: list[dict[str, str]] = [
    {
        "id": "banco",
        "titulo": "Aviso Bancário",
        "descricao": "Contestação de compra e prazo pelo aplicativo",
        "texto": (
            "BANCO CENTRAL DIGITAL - NOTIFICAÇÃO PREVENTIVA: Identificamos uma "
            "tentativa de transação atípica via PIX no valor de R$ 1.480,00 às "
            "21h14. Por medida de segurança, o pagamento foi retido cautelarmente "
            "e sua autenticação de dois fatores (2FA) foi temporariamente suspensa. "
            "Caso não reconheça a operação, acesse exclusivamente o aplicativo "
            "oficial do banco, vá em 'Segurança > Contestar Operação' e confirme "
            "sua identidade em até 48 horas. Não responda este SMS nem clique em "
            "links enviados por terceiros."
        ),
    },
    {
        "id": "escola",
        "titulo": "Comunicado Escolar",
        "descricao": "Rematrícula com documentos e prazo na secretaria",
        "texto": (
            "SECRETARIA MUNICIPAL DE EDUCAÇÃO - COMUNICADO DE REMATRÍCULA 2027: "
            "Informamos aos responsáveis que a renovação de matrícula dos alunos "
            "do Ensino Fundamental deverá ser efetivada presencialmente na "
            "secretaria da unidade escolar entre os dias 12 e 23 de janeiro, das "
            "8h às 16h. É imprescindível apresentar documento oficial com foto do "
            "responsável, comprovante de residência atualizado (últimos 90 dias) "
            "e caderneta de vacinação da criança. O não comparecimento dentro do "
            "prazo estipulado implicará a perda da reserva de vaga."
        ),
    },
    {
        "id": "tecnico",
        "titulo": "Informativo Técnico",
        "descricao": "Termos técnicos sem nenhuma ação obrigatória",
        "texto": (
            "AVISO DE MANUTENÇÃO PROGRAMADA: Informamos que no próximo domingo, das "
            "02h00 às 05h00, realizaremos atualização de firmware nos servidores de "
            "autenticação e migração de DNS da plataforma de serviços ao cidadão. "
            "Durante essa janela, poderá ocorrer latência elevada ou indisponibilidade "
            "intermitente de alguns endpoints. Nenhuma ação é necessária por parte "
            "dos usuários; os serviços serão restabelecidos automaticamente após a "
            "conclusão dos procedimentos."
        ),
    },
]


def _build_history_context() -> dict[str, Any]:
    """Monta o contexto do histórico SQLite e do comparativo agregado."""
    registros = list(AnaliseHistorico.objects.all()[:50])
    comparativo = list(
        AnaliseHistorico.objects.values(
            "modelo_nome",
            "quantizacao",
            "n_threads",
        )
        .annotate(
            total_execucoes=Count("id"),
            media_tokens_s=Avg("tokens_por_segundo"),
            media_ram_mb=Avg("ram_processo_mb"),
            media_load_s=Avg("tempo_carregamento_s"),
            media_inferencia_s=Avg("tempo_inferencia_s"),
        )
        .order_by("modelo_nome", "quantizacao", "n_threads")
    )
    return {
        "historico": registros,
        "comparativo": comparativo,
    }


@require_GET
def index(request: HttpRequest) -> HttpResponse:
    """Página principal com abas de Modo Usuário e Modo Técnico / Arquitetura."""
    manager = LLMManager.get_instance()
    context: dict[str, Any] = {
        "exemplos": EXEMPLOS_MENSAGENS,
        "status": manager.get_status(),
        **_build_history_context(),
    }
    return render(request, "core/index.html", context)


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
    except Exception as exc:  # pragma: no cover - falhas inesperadas de runtime/download
        logger.exception("Falha inesperada ao analisar mensagem")
        return render(
            request,
            "core/partials/analysis_result.html",
            {
                "erro": (
                    "Ocorreu um erro ao carregar ou executar o modelo local. "
                    f"Verifique o Modo Técnico e tente novamente. Detalhe: {exc}"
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
    """Baixa (se necessário) e carrega o preset selecionado na RAM."""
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

    return render(
        request,
        "core/partials/model_status.html",
        {
            "status": manager.get_status(),
            "feedback_sucesso": feedback_sucesso,
            "feedback_erro": feedback_erro,
        },
    )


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

    return render(
        request,
        "core/partials/model_status.html",
        {
            "status": manager.get_status(),
            "feedback_sucesso": feedback_sucesso,
        },
    )


@require_GET
def historico_tabela(request: HttpRequest) -> HttpResponse:
    """Retorna o partial HTMX da tabela de histórico e comparativo de modelos."""
    return render(
        request,
        "core/partials/history_table.html",
        _build_history_context(),
    )


@require_POST
def limpar_historico(request: HttpRequest) -> HttpResponse:
    """Apaga os registros de histórico no SQLite e re-renderiza a tabela."""
    AnaliseHistorico.objects.all().delete()
    return render(
        request,
        "core/partials/history_table.html",
        {
            **_build_history_context(),
            "feedback_historico": "Histórico de análises limpo com sucesso.",
        },
    )
