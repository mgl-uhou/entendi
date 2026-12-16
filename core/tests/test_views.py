"""Testes de integração das views HTMX e persistência no SQLite."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import Client, TestCase
from django.urls import reverse

from core.models import AnaliseHistorico
from core.services.llm import DEFAULT_PRESET_KEY, LLMManager
from core.tests.fakes import FakeLlama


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
        response = self.client.post(
            reverse("core:analisar_mensagem"), {"mensagem": "  "}
        )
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
                        "trecho_original": (
                            "acesse exclusivamente o aplicativo oficial do banco"
                        ),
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
