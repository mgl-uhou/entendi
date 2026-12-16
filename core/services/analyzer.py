"""Analisador confiável de mensagens com saída JSON estruturada e validação."""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from typing import Any

from .input_extractors import BaseInputExtractor, PlainTextExtractor
from .llm import InferenceMetrics, LLMManager

ANALYSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resumo": {"type": "string"},
        "passos": {
            "type": "array",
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
            "items": {"type": "string"},
        },
    },
    "required": ["resumo", "passos", "termos", "pontos_incertos"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Você é o assistente do Entendi, especializado em explicar mensagens, "
    "avisos e comunicados difíceis em português brasileiro simples, claro e "
    "respeitoso.\n\n"
    "REGRAS CRÍTICAS DE CONFIABILIDADE (OBRIGATÓRIAS):\n"
    "1. NUNCA invente instruções, passos, prazos, documentos, links, endereços, "
    "telefones ou recomendações que NÃO estejam explicitamente escritos no "
    "texto original enviado pelo usuário.\n"
    '2. Em "passos", inclua SOMENTE ações que o leitor realmente precisa fazer '
    "de acordo com o texto original. Se a mensagem for apenas informativa e não "
    'exigir nenhuma ação do leitor, retorne "passos": [].\n'
    '3. Para cada item em "passos", o campo "trecho_original" DEVE ser uma '
    "citação fiel (trecho exato ou quase idêntico) retirada do texto original "
    "que comprova aquela ação.\n"
    '4. Em "termos", explique de forma simples apenas palavras difíceis, '
    "termos técnicos, jurídicos, bancários ou siglas que aparecem no texto "
    "original.\n"
    '5. Em "pontos_incertos", aponte trechos ambíguos, informações incompletas '
    "(ex: prazo sem data exata, canal não especificado) ou sinais de "
    "urgência/atenção presentes no texto. Se não houver nenhum ponto incerto, "
    "retorne [].\n"
    "6. Responda ESTRITAMENTE em JSON válido conforme o esquema solicitado, "
    "sem texto extra fora do JSON."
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

    return {
        "resumo": resumo,
        "passos": validated_passos,
        "termos": validated_termos,
        "pontos_incertos": pontos_incertos,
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
) -> tuple[dict[str, Any], InferenceMetrics]:
    """Extrai o texto, executa a IA local com JSON Schema e valida a resposta."""
    text_extractor = extractor or PlainTextExtractor()
    original_text = text_extractor.extract_text(raw_input)

    manager = llm_manager or LLMManager.get_instance()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Analise a mensagem abaixo seguindo rigorosamente as regras e o "
                "esquema JSON:\n\n"
                f'"""\n{original_text}\n"""'
            ),
        },
    ]

    raw_output, metrics = manager.generate_chat_completion(
        messages=messages,
        response_format={
            "type": "json_object",
            "schema": ANALYSIS_JSON_SCHEMA,
        },
        temperature=temperature,
        max_tokens=1024,
    )

    parsed_json = extract_json_payload(raw_output)
    validated_result = validate_and_enrich_analysis(parsed_json, original_text)
    return validated_result, metrics
