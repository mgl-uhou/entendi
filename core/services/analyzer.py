"""Analisador confiável de mensagens com saída JSON estruturada e validação."""

from __future__ import annotations

import difflib
import json
import re
import threading
import unicodedata
from collections.abc import Callable
from typing import Any

from .input_extractors import BaseInputExtractor, PlainTextExtractor
from .llm import InferenceMetrics, LLMManager

ANALYSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resumo": {"type": "string"},
        "passos": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "acao": {"type": "string"},
                    "trecho_original": {"type": "string"},
                },
                "required": ["acao", "trecho_original"],
                "additionalProperties": False,
            },
        },
        "termos": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "termo": {"type": "string"},
                    "explicacao": {"type": "string"},
                },
                "required": ["termo", "explicacao"],
                "additionalProperties": False,
            },
        },
        "pontos_incertos": {
            "type": "array",
            "maxItems": 3,
            "items": {"type": "string"},
        },
        "risco_golpe": {"type": "integer"},
    },
    "required": ["resumo", "passos", "termos", "pontos_incertos", "risco_golpe"],
    "additionalProperties": False,
}

# Esquema e prompt enxutos usados apenas na bateria de avaliação: a pontuação
# não usa risco_golpe nem pontos_incertos, então omiti-los acelera cada caso.
BENCHMARK_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resumo": {"type": "string"},
        "passos": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "acao": {"type": "string"},
                    "trecho_original": {"type": "string"},
                },
                "required": ["acao", "trecho_original"],
                "additionalProperties": False,
            },
        },
        "termos": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "termo": {"type": "string"},
                    "explicacao": {"type": "string"},
                },
                "required": ["termo", "explicacao"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["resumo", "passos", "termos"],
    "additionalProperties": False,
}

BENCHMARK_SYSTEM_PROMPT = (
    "Assistente do Entendi: explique mensagens difíceis em português brasileiro "
    "simples. REGRAS: nunca invente instruções, passos, prazos, links, telefones "
    "ou recomendações ausentes do texto original. Em passos, liste SOMENTE ações "
    "explícitas no texto, cada uma com trecho_original fiel e curto (até 10 "
    "palavras); se for apenas informativo, use passos: []. Em termos, explique "
    "com até 10 palavras apenas palavras difíceis, técnicas, jurídicas, "
    "bancárias ou siglas presentes no texto. Seja MUITO breve: resumo até 2 "
    "frases curtas, no máximo 3 passos e 3 termos. Responda apenas com JSON "
    "válido no esquema pedido, sem texto fora do JSON."
)

SYSTEM_PROMPT = (
    "Assistente do Entendi: explique mensagens difíceis em português brasileiro "
    "simples e claro. REGRAS: nunca invente instruções, passos, prazos, links, "
    "telefones ou recomendações ausentes do texto original. Em passos, liste "
    "SOMENTE ações explícitas no texto, cada uma com trecho_original fiel e "
    "curto (até 12 palavras); se for apenas informativo, use passos: []. Em "
    "termos, explique com uma frase apenas palavras difíceis, técnicas, "
    "jurídicas, bancárias ou siglas presentes no texto. Em pontos_incertos, "
    "aponte ambiguidades, dados faltantes ou urgência; se não houver, use []. "
    "Em risco_golpe, dê um inteiro de 0 a 100 para a probabilidade de a mensagem "
    "ser golpe ou maliciosa, considerando apenas sinais presentes no texto "
    "(pedido de senha/código, links suspeitos, urgência, pagamento a pessoa "
    "física, dados pessoais ou promessa boa demais); use 0 se não houver sinais. "
    "Seja breve: resumo até 2 frases, no máximo 4 passos, 4 termos e 3 pontos "
    "incertos. Responda apenas com JSON válido no esquema pedido, sem texto "
    "fora do JSON."
)


class AnalysisError(Exception):
    """Erro base durante a análise da mensagem."""


class AnalysisParseError(AnalysisError):
    """Erro ao interpretar o JSON retornado pelo modelo."""


def _normalize_text(text: str) -> str:
    """Remove acentos, pontuação e espaços extras para comparação textual."""
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = without_accents.lower()
    alnum_spaced = re.sub(r"[^a-z0-9]+", " ", lowered)
    return " ".join(alnum_spaced.split())


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extrai e decodifica o JSON gerado pelo modelo, tolerando ruído eventual."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise AnalysisParseError("O modelo retornou uma resposta vazia.")

    cleaned = re.sub(
        r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE
    ).strip()

    fence_match = re.search(
        r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = cleaned[first_brace : last_brace + 1]
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError as inner_exc:
                raise AnalysisParseError(
                    f"Não foi possível converter a saída do modelo em JSON: {inner_exc}"
                ) from inner_exc
        else:
            raise AnalysisParseError(
                "A saída do modelo não contém um objeto JSON válido."
            ) from exc

    if not isinstance(parsed, dict):
        raise AnalysisParseError("O JSON retornado pelo modelo não é um objeto.")
    return parsed


def check_excerpt_grounding(excerpt: str, original_text: str) -> tuple[bool, str]:
    """Verifica se `trecho_original` aparece no texto colado pelo usuário.

    Retorna `(verificado, nivel_confianca)` onde `nivel_confianca` é
    `"alta"`, `"media"` ou `"baixa"`.
    """
    norm_excerpt = _normalize_text(excerpt)
    norm_original = _normalize_text(original_text)

    if not norm_excerpt or not norm_original:
        return False, "baixa"

    if norm_excerpt in norm_original:
        return True, "alta"

    excerpt_tokens = norm_excerpt.split()
    significant_tokens = [
        tok for tok in excerpt_tokens if len(tok) >= 2
    ] or excerpt_tokens
    original_token_set = set(norm_original.split())

    matched_tokens = sum(1 for tok in significant_tokens if tok in original_token_set)
    token_overlap = matched_tokens / len(significant_tokens)

    if token_overlap >= 0.75:
        orig_words = norm_original.split()
        window_size = min(len(orig_words), max(len(excerpt_tokens), 1))
        step = max(1, len(excerpt_tokens) // 3)
        best_ratio = 0.0

        for start in range(0, max(1, len(orig_words) - window_size + 1), step):
            window_str = " ".join(orig_words[start : start + window_size + 2])
            ratio = difflib.SequenceMatcher(None, norm_excerpt, window_str).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                if best_ratio >= 0.72:
                    return True, "media"

    return False, "baixa"


def validate_and_enrich_analysis(
    raw_data: dict[str, Any], original_text: str
) -> dict[str, Any]:
    """Valida os campos do JSON e sinaliza passos sem lastro no texto original."""
    if not isinstance(raw_data, dict):
        raise AnalysisParseError("Estrutura JSON inválida para validação.")

    resumo = str(raw_data.get("resumo") or "").strip()
    if not resumo:
        raise AnalysisParseError("O campo 'resumo' veio vazio na resposta do modelo.")

    raw_passos = raw_data.get("passos")
    if raw_passos is None:
        raw_passos = []
    if not isinstance(raw_passos, list):
        raise AnalysisParseError("O campo 'passos' deve ser uma lista.")

    validated_passos: list[dict[str, Any]] = []
    verified_count = 0
    unverified_count = 0

    for item in raw_passos:
        if not isinstance(item, dict):
            continue
        acao = str(item.get("acao") or "").strip()
        trecho_original = str(item.get("trecho_original") or "").strip()
        if not acao and not trecho_original:
            continue

        verificado, confianca = check_excerpt_grounding(trecho_original, original_text)
        if verificado:
            verified_count += 1
            aviso_validacao = ""
        else:
            unverified_count += 1
            aviso_validacao = (
                "Trecho citado não foi encontrado com clareza no texto original. "
                "Confira a mensagem original antes de seguir este passo."
            )

        validated_passos.append(
            {
                "acao": acao,
                "trecho_original": trecho_original,
                "verificado": verificado,
                "confianca": confianca,
                "aviso_validacao": aviso_validacao,
            }
        )

    raw_termos = raw_data.get("termos")
    if raw_termos is None:
        raw_termos = []
    if not isinstance(raw_termos, list):
        raise AnalysisParseError("O campo 'termos' deve ser uma lista.")

    validated_termos: list[dict[str, str]] = []
    for item in raw_termos:
        if not isinstance(item, dict):
            continue
        termo = str(item.get("termo") or "").strip()
        explicacao = str(item.get("explicacao") or "").strip()
        if termo and explicacao:
            validated_termos.append({"termo": termo, "explicacao": explicacao})

    raw_incertos = raw_data.get("pontos_incertos")
    if raw_incertos is None:
        raw_incertos = []
    if not isinstance(raw_incertos, list):
        raise AnalysisParseError("O campo 'pontos_incertos' deve ser uma lista.")

    pontos_incertos = [str(item).strip() for item in raw_incertos if str(item).strip()]

    raw_risco = raw_data.get("risco_golpe", 0)
    try:
        risco_golpe = int(round(float(raw_risco)))
    except (TypeError, ValueError):
        risco_golpe = 0
    risco_golpe = max(0, min(100, risco_golpe))
    if risco_golpe >= 70:
        risco_nivel = "alto"
    elif risco_golpe >= 40:
        risco_nivel = "moderado"
    else:
        risco_nivel = "baixo"

    return {
        "resumo": resumo,
        "passos": validated_passos,
        "termos": validated_termos,
        "pontos_incertos": pontos_incertos,
        "risco_golpe": risco_golpe,
        "risco_nivel": risco_nivel,
        "validacao": {
            "total_passos": len(validated_passos),
            "passos_verificados": verified_count,
            "passos_nao_verificados": unverified_count,
            "todos_verificados": unverified_count == 0,
        },
    }


def analyze_message(
    raw_input: Any,
    llm_manager: LLMManager | None = None,
    extractor: BaseInputExtractor | None = None,
    temperature: float = 0.15,
    cancel_event: threading.Event | None = None,
    token_callback: Callable[[int], None] | None = None,
    fast_mode: bool = False,
) -> tuple[dict[str, Any], InferenceMetrics]:
    """Extrai o texto, executa a IA local com JSON Schema e valida a resposta."""
    text_extractor = extractor or PlainTextExtractor()
    original_text = text_extractor.extract_text(raw_input)

    manager = llm_manager or LLMManager.get_instance()
    system_prompt = BENCHMARK_SYSTEM_PROMPT if fast_mode else SYSTEM_PROMPT
    json_schema = BENCHMARK_JSON_SCHEMA if fast_mode else ANALYSIS_JSON_SCHEMA
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f'Analise esta mensagem:\n\n"""\n{original_text}\n"""',
        },
    ]

    completion_kwargs: dict[str, Any] = {
        "messages": messages,
        "response_format": {
            "type": "json_object",
            "schema": json_schema,
        },
        "temperature": temperature,
        "max_tokens": 288 if fast_mode else 512,
    }
    if cancel_event is not None:
        completion_kwargs["cancel_event"] = cancel_event
    if token_callback is not None:
        completion_kwargs["token_callback"] = token_callback
    raw_output, metrics = manager.generate_chat_completion(**completion_kwargs)

    parsed_json = extract_json_payload(raw_output)
    validated_result = validate_and_enrich_analysis(parsed_json, original_text)
    return validated_result, metrics
