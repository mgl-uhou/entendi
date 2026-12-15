"""Testes unitários e de integração para serviços, validação e views HTMX."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import Client, TestCase
from django.urls import reverse

from core.models import AnaliseHistorico
from core.services.analyzer import (
    ANALYSIS_JSON_SCHEMA,
    AnalysisParseError,
    analyze_message,
    check_excerpt_grounding,
    extract_json_payload,
    validate_and_enrich_analysis,
)
from core.services.input_extractors import PlainTextExtractor
from core.services.llm import DEFAULT_PRESET_KEY, LLMManager


class FakeLlama:
    """Mock leve de `llama_cpp.Llama` para testes sem pesos GGUF."""

    def __init__(self, response_content: str, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.response_content = response_content
        self.calls: list[dict] = []
        self.closed = False

    def create_chat_completion(
        self,
        messages,
        response_format=None,
        temperature=0.2,
        max_tokens=None,
    ):
        self.calls.append(
            {
                "messages": messages,
                "response_format": response_format,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return {
            "choices": [{"message": {"content": self.response_content}}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 60,
                "total_tokens": 180,
            },
        }

    def close(self) -> None:
        self.closed = True


class PlainTextExtractorTests(TestCase):
    def test_normalizes_line_endings_and_strips(self):
        extractor = PlainTextExtractor()
        result = extractor.extract_text("  Linha 1\r\nLinha 2\rLinha 3  ")
        self.assertEqual(result, "Linha 1\nLinha 2\nLinha 3")

    def test_rejects_empty_text(self):
        extractor = PlainTextExtractor()
        with self.assertRaises(ValueError):
            extractor.extract_text("   \n\t ")


class AnalyzerValidationTests(TestCase):
    def test_extract_json_payload_handles_think_and_markdown_fences(self):
        raw = (
            "<think>raciocínio interno do modelo</think>\n"
            "```json\n"
            '{"resumo": "Tudo certo.", "passos": [], "termos": [], "pontos_incertos": []}'
            "\n```"
        )
        parsed = extract_json_payload(raw)
        self.assertEqual(parsed["resumo"], "Tudo certo.")

    def test_extract_json_payload_invalid_raises(self):
        with self.assertRaises(AnalysisParseError):
            extract_json_payload("resposta sem json algum")

    def test_grounding_exact_and_accent_insensitive(self):
        original = "Compareça à secretaria entre os dias 12 e 23 de janeiro."
        verified, confidence = check_excerpt_grounding(
            "compareca a secretaria entre os dias 12 e 23 de janeiro", original
        )
        self.assertTrue(verified)
        self.assertEqual(confidence, "alta")

    def test_grounding_approximate_match(self):
        original = (
            "Acesse exclusivamente o aplicativo oficial do banco e confirme sua "
            "identidade em até 48 horas."
        )
        verified, confidence = check_excerpt_grounding(
            "acesse o aplicativo oficial do banco e confirme identidade em ate 48 horas",
            original,
        )
        self.assertTrue(verified)
        self.assertIn(confidence, {"alta", "media"})

    def test_validate_and_enrich_flags_hallucinated_step(self):
        original = "Aviso: manutenção programada no domingo das 02h às 05h."
        raw_data = {
            "resumo": "O sistema passará por manutenção no domingo.",
            "passos": [
                {
                    "acao": "Ligue para 0800-999-0000 imediatamente.",
                    "trecho_original": "Ligue para 0800-999-0000 para confirmar.",
                }
            ],
            "termos": [],
            "pontos_incertos": [],
        }

        validated = validate_and_enrich_analysis(raw_data, original)
        self.assertEqual(validated["validacao"]["total_passos"], 1)
        self.assertEqual(validated["validacao"]["passos_verificados"], 0)
        self.assertEqual(validated["validacao"]["passos_nao_verificados"], 1)
        self.assertFalse(validated["validacao"]["todos_verificados"])
        self.assertFalse(validated["passos"][0]["verificado"])
        self.assertEqual(validated["passos"][0]["confianca"], "baixa")
        self.assertTrue(validated["passos"][0]["aviso_validacao"])

    def test_validate_allows_empty_passos_for_informative_messages(self):
        original = "Informamos que não haverá aula amanhã devido ao feriado."
        raw_data = {
            "resumo": "Não haverá aula amanhã por causa do feriado.",
            "passos": [],
            "termos": [],
            "pontos_incertos": [],
        }
        validated = validate_and_enrich_analysis(raw_data, original)
        self.assertEqual(validated["passos"], [])
        self.assertTrue(validated["validacao"]["todos_verificados"])


class LLMManagerTests(TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp_dir.name)
        LLMManager._instance = None

    def tearDown(self):
        if LLMManager._instance is not None:
            LLMManager._instance.unload_model()
            LLMManager._instance = None
        self.tmp_dir.cleanup()

    def test_singleton_identity(self):
        m1 = LLMManager.get_instance()
        m2 = LLMManager.get_instance()
        self.assertIs(m1, m2)

    def test_download_cache_and_explicit_unload_on_swap(self):
        manager = LLMManager(cache_dir=self.cache_dir)
        created_llamas: list[FakeLlama] = []

        def fake_download(repo_id, filename, local_dir):
            target = Path(local_dir) / filename
            target.write_bytes(b"GGUF_FAKE_DATA" * 1024)
            return str(target)

        def fake_create_llama(model_path, n_ctx, n_threads, n_gpu_layers):
            instance = FakeLlama(
                response_content=json.dumps(
                    {
                        "resumo": "Resumo mockado.",
                        "passos": [],
                        "termos": [],
                        "pontos_incertos": [],
                    }
                ),
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_threads=n_threads,
            )
            created_llamas.append(instance)
            return instance

        with (
            patch("core.services.llm.hf_hub_download", side_effect=fake_download) as dl_mock,
            patch.object(manager, "_create_llama", side_effect=fake_create_llama),
            patch("core.services.llm.gc.collect") as gc_mock,
        ):
            load1 = manager.load_model("qwen3.5-0.8b-q4_k_m", n_threads=2, n_ctx=2048)
            self.assertTrue(load1.was_downloaded)
            self.assertEqual(dl_mock.call_count, 1)
            self.assertEqual(len(created_llamas), 1)
            self.assertFalse(created_llamas[0].closed)

            # Recarregar mesmo arquivo do cache não deve chamar hf_hub_download novamente
            load1_cached = manager.load_model(
                "qwen3.5-0.8b-q4_k_m", n_threads=4, n_ctx=2048
            )
            self.assertFalse(load1_cached.was_downloaded)
            self.assertEqual(dl_mock.call_count, 1)
            self.assertTrue(created_llamas[0].closed)
            self.assertGreaterEqual(gc_mock.call_count, 1)

            # Trocar para outro modelo descarrega o anterior explicitamente
            load2 = manager.load_model("qwen3.5-2b-q4_k_m", n_threads=4, n_ctx=4096)
            self.assertTrue(load2.was_downloaded)
            self.assertTrue(created_llamas[1].closed)
            self.assertEqual(load2.preset_key, "qwen3.5-2b-q4_k_m")

    def test_analyze_message_uses_json_schema_and_calculates_tokens_per_sec(self):
        manager = LLMManager(cache_dir=self.cache_dir)
        cached_file = self.cache_dir / "Qwen3.5-4B-Q4_K_M.gguf"
        cached_file.write_bytes(b"FAKE" * 512)

        payload_json = json.dumps(
            {
                "resumo": "A escola pediu que você leve documentos até dia 23.",
                "passos": [
                    {
                        "acao": "Levar documento com foto na secretaria.",
                        "trecho_original": "apresentar documento oficial com foto",
                    }
                ],
                "termos": [
                    {
                        "termo": "Rematrícula",
                        "explicacao": "Renovação da matrícula do aluno na escola.",
                    }
                ],
                "pontos_incertos": [],
            }
        )
        fake_llm = FakeLlama(response_content=payload_json)

        with patch.object(manager, "_create_llama", return_value=fake_llm):
            result, metrics = analyze_message(
                "Comunicado: é necessário apresentar documento oficial com foto.",
                llm_manager=manager,
            )

        self.assertEqual(metrics.preset_key, DEFAULT_PRESET_KEY)
        self.assertEqual(metrics.completion_tokens, 60)
        self.assertGreater(metrics.tokens_per_second, 0)
        self.assertEqual(len(fake_llm.calls), 1)
        self.assertEqual(
            fake_llm.calls[0]["response_format"],
            {"type": "json_object", "schema": ANALYSIS_JSON_SCHEMA},
        )
        self.assertTrue(result["passos"][0]["verificado"])


class ViewsAndHistoryIntegrationTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.tmp_dir = tempfile.TemporaryDirectory()
        LLMManager._instance = LLMManager(cache_dir=Path(self.tmp_dir.name))

    def tearDown(self):
        if LLMManager._instance is not None:
            LLMManager._instance.unload_model()
            LLMManager._instance = None
        self.tmp_dir.cleanup()

    def test_index_renders_modes_and_examples(self):
        response = self.client.get(reverse("core:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Modo Usuário")
        self.assertContains(response, "Modo Técnico / Arquitetura")
        self.assertContains(response, "Aviso Bancário")

    def test_analisar_mensagem_empty_returns_friendly_error(self):
        response = self.client.post(reverse("core:analisar_mensagem"), {"mensagem": "  "})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Cole ou digite uma mensagem")
        self.assertEqual(AnaliseHistorico.objects.count(), 0)

    def test_analisar_mensagem_persists_sqlite_history(self):
        manager = LLMManager.get_instance()
        cached_file = manager.cache_dir / "Qwen3.5-4B-Q4_K_M.gguf"
        cached_file.write_bytes(b"FAKE" * 512)

        payload_json = json.dumps(
            {
                "resumo": "O banco bloqueou o PIX por segurança.",
                "passos": [
                    {
                        "acao": "Acesse o aplicativo oficial do banco.",
                        "trecho_original": "acesse exclusivamente o aplicativo oficial do banco",
                    }
                ],
                "termos": [
                    {"termo": "2FA", "explicacao": "Confirmação em duas etapas."}
                ],
                "pontos_incertos": ["Mensagem envolve movimentação financeira."],
            }
        )
        fake_llm = FakeLlama(response_content=payload_json)

        with patch.object(manager, "_create_llama", return_value=fake_llm):
            response = self.client.post(
                reverse("core:analisar_mensagem"),
                {
                    "mensagem": (
                        "Pagamento retido. Caso não reconheça, acesse exclusivamente "
                        "o aplicativo oficial do banco."
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "O banco bloqueou o PIX por segurança.")
        self.assertContains(response, "Confirmado no texto")
        self.assertIn("HX-Trigger", response.headers)
        self.assertEqual(AnaliseHistorico.objects.count(), 1)

        registro = AnaliseHistorico.objects.first()
        self.assertEqual(registro.preset_key, DEFAULT_PRESET_KEY)
        self.assertEqual(registro.tokens_gerados, 60)

        hist_resp = self.client.get(reverse("core:historico_tabela"))
        self.assertEqual(hist_resp.status_code, 200)
        self.assertContains(hist_resp, "Qwen 3.5 4B")

        clear_resp = self.client.post(reverse("core:limpar_historico"))
        self.assertEqual(clear_resp.status_code, 200)
        self.assertEqual(AnaliseHistorico.objects.count(), 0)

    def test_carregar_e_descarregar_modelo_views(self):
        manager = LLMManager.get_instance()
        cached_file = manager.cache_dir / "Qwen3.5-0.8B-Q4_K_M.gguf"
        cached_file.write_bytes(b"FAKE" * 512)
        fake_llm = FakeLlama(response_content="{}")

        with patch.object(manager, "_create_llama", return_value=fake_llm):
            load_resp = self.client.post(
                reverse("core:carregar_modelo"),
                {
                    "preset_key": "qwen3.5-0.8b-q4_k_m",
                    "n_threads": "2",
                    "n_ctx": "2048",
                },
            )

        self.assertEqual(load_resp.status_code, 200)
        self.assertContains(load_resp, "Qwen 3.5 0.8B")
        self.assertContains(load_resp, "Carregado em RAM")

        unload_resp = self.client.post(reverse("core:descarregar_modelo"))
        self.assertEqual(unload_resp.status_code, 200)
        self.assertContains(unload_resp, "Modelo descarregado da RAM")
        self.assertTrue(fake_llm.closed)
