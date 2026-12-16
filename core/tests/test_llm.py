"""Testes do gerenciador de LLM local e do pipeline de análise."""

from __future__ import annotations

import json
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase

from core.services.analyzer import (
    ANALYSIS_JSON_SCHEMA,
    BENCHMARK_JSON_SCHEMA,
    analyze_message,
)
from core.services.llm import (
    DEFAULT_PRESET_KEY,
    MODEL_PRESETS,
    REQUIRED_QUANTIZATION,
    InferenceCancelled,
    LLMManager,
    ModelDownloadRequiredError,
)
from core.tests.fakes import FakeLlama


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

    def test_catalogo_tem_varios_modelos_e_todos_usam_q4_k_m(self):
        self.assertEqual(len(MODEL_PRESETS), 7)
        self.assertIn(DEFAULT_PRESET_KEY, MODEL_PRESETS)
        self.assertEqual(
            sum(1 for key in MODEL_PRESETS if key.startswith("qwen3.5-")),
            4,
        )
        for key, preset in MODEL_PRESETS.items():
            with self.subTest(preset=key):
                self.assertEqual(preset["quantization"], REQUIRED_QUANTIZATION)
                self.assertTrue(preset["repo_id"])
                self.assertTrue(preset["filename"].lower().endswith(".gguf"))
                self.assertGreater(preset["file_size_mb"], 0)

    def test_inferencia_nao_baixa_modelo_ausente_sem_consentimento(self):
        manager = LLMManager(cache_dir=self.cache_dir)
        with self.assertRaises(ModelDownloadRequiredError):
            manager.generate_chat_completion(
                [{"role": "user", "content": "teste"}],
            )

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
            patch(
                "core.services.llm.hf_hub_download", side_effect=fake_download
            ) as dl_mock,
            patch.object(manager, "_create_llama", side_effect=fake_create_llama),
            patch("core.services.llm.gc.collect") as gc_mock,
        ):
            load1 = manager.load_model("qwen3.5-0.8b-q4_k_m", n_threads=2, n_ctx=2048)
            self.assertTrue(load1.was_downloaded)
            self.assertEqual(dl_mock.call_count, 1)
            self.assertEqual(len(created_llamas), 1)
            self.assertFalse(created_llamas[0].closed)

            # Recarregar do cache não deve chamar hf_hub_download novamente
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
        cached_file = self.cache_dir / MODEL_PRESETS[DEFAULT_PRESET_KEY]["filename"]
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

    def test_analyze_message_streaming_reports_token_progress(self):
        manager = LLMManager(cache_dir=self.cache_dir)
        cached_file = self.cache_dir / MODEL_PRESETS[DEFAULT_PRESET_KEY]["filename"]
        cached_file.write_bytes(b"FAKE" * 512)
        payload_json = json.dumps(
            {
                "resumo": "Resumo streaming.",
                "passos": [],
                "termos": [],
                "pontos_incertos": [],
                "risco_golpe": 10,
            }
        )
        fake_llm = FakeLlama(response_content=payload_json)
        seen_tokens: list[int] = []

        with patch.object(manager, "_create_llama", return_value=fake_llm):
            result, metrics = analyze_message(
                "Mensagem de teste.",
                llm_manager=manager,
                token_callback=seen_tokens.append,
            )

        self.assertTrue(seen_tokens)
        self.assertEqual(result["risco_golpe"], 10)
        self.assertEqual(metrics.completion_tokens, 60)

    def test_analyze_message_fast_mode_uses_compact_schema_and_less_tokens(self):
        manager = LLMManager(cache_dir=self.cache_dir)
        cached_file = self.cache_dir / MODEL_PRESETS[DEFAULT_PRESET_KEY]["filename"]
        cached_file.write_bytes(b"FAKE" * 512)
        payload_json = json.dumps(
            {
                "resumo": "Resumo rápido.",
                "passos": [],
                "termos": [],
            }
        )
        fake_llm = FakeLlama(response_content=payload_json)

        with patch.object(manager, "_create_llama", return_value=fake_llm):
            result, _metrics = analyze_message(
                "Mensagem de teste.",
                llm_manager=manager,
                fast_mode=True,
            )

        self.assertEqual(result["resumo"], "Resumo rápido.")
        self.assertEqual(
            fake_llm.calls[0]["response_format"],
            {"type": "json_object", "schema": BENCHMARK_JSON_SCHEMA},
        )
        self.assertEqual(fake_llm.calls[0]["max_tokens"], 288)

    def test_generate_chat_completion_cancel_event_aborts_before_streaming(self):
        manager = LLMManager(cache_dir=self.cache_dir)
        cached_file = self.cache_dir / MODEL_PRESETS[DEFAULT_PRESET_KEY]["filename"]
        cached_file.write_bytes(b"FAKE" * 512)
        fake_llm = FakeLlama(response_content="{}")
        cancel_event = threading.Event()
        cancel_event.set()

        with patch.object(manager, "_create_llama", return_value=fake_llm):
            with self.assertRaises(InferenceCancelled):
                manager.generate_chat_completion(
                    [{"role": "user", "content": "teste"}],
                    cancel_event=cancel_event,
                )
        self.assertEqual(fake_llm.calls, [])
