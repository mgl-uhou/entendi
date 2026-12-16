"""Testes de integração das views HTMX e persistência no SQLite."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import Client, TestCase
from django.urls import reverse

from core.models import AnaliseHistorico, BenchmarkExecucao
from core.services.llm import DEFAULT_PRESET_KEY, MODEL_PRESETS, LLMManager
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
        self.assertContains(response, "Usuário")
        self.assertContains(response, "Modelos")
        self.assertContains(response, "Histórico")
        self.assertContains(response, "Avaliação")
        self.assertContains(response, "Aviso Bancário")
        self.assertContains(response, "Sugestões")
        self.assertContains(response, "Qwen 3.5 4B")
        self.assertContains(response, "Q4_K_M")
        self.assertContains(response, 'data-theme="dark"')
        self.assertContains(response, 'id="confirm-dialog"')
        self.assertNotContains(response, 'id="model-dialog"')
        self.assertNotContains(response, "O modelo em uso aparece no topo")
        self.assertNotContains(response, "Selecione um modelo no topo")
        self.assertContains(response, 'id="tpl-skeleton-analysis"')
        self.assertContains(response, "data-open-models-tab")
        self.assertEqual(response.content.decode().count("Selecionar modelo"), 1)
        self.assertEqual(response.content.decode().count("Explicar mensagem"), 1)
        self.assertContains(
            response, 'data-confirm-title="Carregar este modelo na RAM?"'
        )
        self.assertContains(
            response, 'data-confirm-title="Permitir busca por modelos no computador?"'
        )

    def test_modelos_catalogo_partial(self):
        response = self.client.get(reverse("core:modelos_catalogo"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Qwen 3.5 4B")
        self.assertContains(response, "Q4_K_M")
        self.assertContains(response, "Download necessário")
        self.assertContains(response, 'id="form-modelos"')

    def test_analysis_action_desabilitado_sem_modelo_e_habilitado_com_modelo(self):
        sem_modelo = self.client.get(reverse("core:analise_pronto"))
        self.assertEqual(sem_modelo.status_code, 200)
        self.assertContains(sem_modelo, "disabled")
        self.assertContains(sem_modelo, "Selecionar modelo")
        self.assertNotContains(sem_modelo, "Selecione um modelo no topo")

        manager = LLMManager.get_instance()
        cached_file = manager.cache_dir / "Qwen3.5-4B-Q4_K_M.gguf"
        cached_file.write_bytes(b"FAKE" * 512)
        with patch.object(
            manager,
            "_create_llama",
            return_value=FakeLlama(response_content="{}"),
        ):
            self.client.post(
                reverse("core:carregar_modelo"),
                {"preset_key": "qwen3.5-4b-q4_k_m"},
            )

        com_modelo = self.client.get(reverse("core:analise_pronto"))
        self.assertEqual(com_modelo.status_code, 200)
        self.assertNotContains(com_modelo, "disabled")
        self.assertContains(com_modelo, "Qwen 3.5 4B")
        self.assertContains(com_modelo, "Trocar modelo")
        self.assertNotContains(com_modelo, "Selecionar modelo")

    def test_analisar_mensagem_sem_modelo_em_cache_nao_baixa_sozinho(self):
        response = self.client.post(
            reverse("core:analisar_mensagem"),
            {"mensagem": "Aviso importante para teste sem modelo em cache."},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ainda não está no computador")
        self.assertContains(response, "Selecionar modelo")
        self.assertEqual(AnaliseHistorico.objects.count(), 0)

    def test_analisar_mensagem_empty_returns_friendly_error(self):
        response = self.client.post(
            reverse("core:analisar_mensagem"), {"mensagem": "  "}
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Cole ou digite uma mensagem")
        self.assertEqual(AnaliseHistorico.objects.count(), 0)

    def test_analisar_mensagem_persists_sqlite_history(self):
        manager = LLMManager.get_instance()
        cached_file = manager.cache_dir / MODEL_PRESETS[DEFAULT_PRESET_KEY]["filename"]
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
        self.assertContains(hist_resp, MODEL_PRESETS[DEFAULT_PRESET_KEY]["name"])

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

    def test_buscar_e_importar_modelo_local_com_consentimento(self):
        root = Path(self.tmp_dir.name) / "downloads"
        root.mkdir()
        arquivo = root / "Qwen3.5-0.8B-Q4_K_M.gguf"
        arquivo.write_bytes(b"GGUF" * 1024)

        with patch("core.views.get_scan_roots", return_value=[root]):
            search_resp = self.client.post(reverse("core:buscar_modelos_locais"))
            self.assertEqual(search_resp.status_code, 200)
            self.assertContains(search_resp, "Qwen3.5-0.8B-Q4_K_M.gguf")
            self.assertContains(search_resp, "Importar para o cache")

            import_resp = self.client.post(
                reverse("core:importar_modelo_local"),
                {"path": str(arquivo)},
            )
            self.assertEqual(import_resp.status_code, 200)
            self.assertContains(import_resp, "copiado para o cache local")

        manager = LLMManager.get_instance()
        self.assertTrue((manager.cache_dir / arquivo.name).exists())

    def test_executar_benchmark_sem_modelos_retorna_erro_amigavel(self):
        response = self.client.post(reverse("core:executar_benchmark"), {})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Selecione pelo menos um modelo")

    def test_executar_benchmark_persiste_resultado(self):
        resultado_mock = {
            "versao": "1.0",
            "gerado_em": "2026-12-16T12:00:00+00:00",
            "total_casos": 24,
            "repeticoes": 1,
            "modelos": [],
            "ranking": [
                {
                    "preset_key": "qwen3.5-4b-q4_k_m",
                    "model_name": "Qwen 3.5 4B",
                    "quantization": "Q4_K_M",
                    "score_medio": 88.5,
                    "taxa_alucinacao": 4.2,
                    "taxa_grounding": 95.8,
                    "taxa_json_valido": 100.0,
                    "tokens_por_segundo_medio": 4.2,
                }
            ],
        }
        with patch(
            "core.views.run_benchmark", return_value=resultado_mock
        ) as bench_mock:
            response = self.client.post(
                reverse("core:executar_benchmark"),
                {
                    "preset_keys": ["qwen3.5-4b-q4_k_m"],
                    "repeticoes": "1",
                },
            )
        self.assertEqual(bench_mock.call_count, 1)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Ranking de qualidade e alucinação")
        self.assertContains(response, "Qwen 3.5 4B")
        self.assertContains(response, "88,5/100")
        execucao = BenchmarkExecucao.objects.first()
        self.assertIsNotNone(execucao)
        self.assertEqual(execucao.total_casos, 24)
        self.assertEqual(execucao.modelos_avaliados, ["qwen3.5-4b-q4_k_m"])
