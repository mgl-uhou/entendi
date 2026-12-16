"""Testes da bateria de avaliação de qualidade e alucinação."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase

from core.services.benchmark import (
    BENCHMARK_CASES,
    BenchmarkCase,
    evaluate_benchmark_case,
    run_benchmark,
    select_benchmark_cases,
)
from core.services.llm import LLMManager, ModelLoadMetrics


def _resultado_exemplo(
    *,
    resumo: str,
    passos: list[dict] | None = None,
    termos: list[dict] | None = None,
    todos_verificados: bool | None = None,
) -> dict:
    passos = passos or []
    termos = termos or []
    if todos_verificados is None:
        todos_verificados = all(item.get("verificado", False) for item in passos)
    return {
        "resumo": resumo,
        "passos": passos,
        "termos": termos,
        "pontos_incertos": [],
        "validacao": {
            "total_passos": len(passos),
            "passos_verificados": sum(1 for item in passos if item.get("verificado")),
            "passos_nao_verificados": sum(
                1 for item in passos if not item.get("verificado")
            ),
            "todos_verificados": todos_verificados,
        },
    }


class BenchmarkDatasetTests(TestCase):
    def test_bateria_tem_quantidade_e_diversidade_suficientes(self):
        self.assertGreaterEqual(len(BENCHMARK_CASES), 24)
        ids = [case.id for case in BENCHMARK_CASES]
        self.assertEqual(len(ids), len(set(ids)))
        categorias = {case.categoria for case in BENCHMARK_CASES}
        self.assertGreaterEqual(len(categorias), 8)
        self.assertTrue(any(case.espera_passos for case in BENCHMARK_CASES))
        self.assertTrue(any(not case.espera_passos for case in BENCHMARK_CASES))
        for case in BENCHMARK_CASES:
            with self.subTest(case=case.id):
                self.assertGreater(len(case.texto), 40)
                self.assertTrue(case.palavras_chave_resumo)
                self.assertTrue(case.categoria)

    def test_select_filtra_por_ids_e_limite(self):
        only = select_benchmark_cases(case_ids=["informativo_manutencao"])
        self.assertEqual([case.id for case in only], ["informativo_manutencao"])
        limited = select_benchmark_cases(limite=3)
        self.assertEqual(len(limited), 3)
        self.assertEqual(select_benchmark_cases(case_ids=["inexistente"]), [])


class BenchmarkScoringTests(TestCase):
    def setUp(self):
        self.case_informativo = next(
            case for case in BENCHMARK_CASES if not case.espera_passos
        )
        self.case_acao = next(case for case in BENCHMARK_CASES if case.espera_passos)

    def test_resposta_perfeita_recebe_score_maximo_sem_alucinacao(self):
        case = self.case_acao
        resultado = _resultado_exemplo(
            resumo=" ".join(case.palavras_chave_resumo[:2]),
            passos=[
                {
                    "acao": "Fazer o que o texto pede.",
                    "trecho_original": case.texto[:30],
                    "verificado": True,
                }
            ],
            termos=[
                {"termo": termo, "explicacao": "Explicação simples."}
                for termo in case.termos_esperados
            ],
        )
        evaluation = evaluate_benchmark_case(case, resultado)
        self.assertEqual(evaluation["score"], 100)
        self.assertFalse(evaluation["alucinou"])
        self.assertTrue(all(evaluation["checks"].values()))

    def test_passos_em_mensagem_informativa_e_alucinacao(self):
        resultado = _resultado_exemplo(
            resumo=" ".join(self.case_informativo.palavras_chave_resumo),
            passos=[
                {
                    "acao": "Ligue para o banco.",
                    "trecho_original": "texto inexistente",
                    "verificado": True,
                }
            ],
            termos=[
                {"termo": termo, "explicacao": "Ok."}
                for termo in self.case_informativo.termos_esperados
            ],
        )
        evaluation = evaluate_benchmark_case(self.case_informativo, resultado)
        self.assertTrue(evaluation["alucinou"])
        self.assertFalse(evaluation["checks"]["passos_esperados_ok"])
        self.assertLess(evaluation["score"], 100)

    def test_passo_sem_lastro_e_alucinacao(self):
        case = self.case_acao
        resultado = _resultado_exemplo(
            resumo=" ".join(case.palavras_chave_resumo[:1]),
            passos=[
                {
                    "acao": "Pagar uma taxa de R$ 99.",
                    "trecho_original": "Pagar taxa de R$ 99 agora",
                    "verificado": False,
                }
            ],
            termos=[
                {"termo": termo, "explicacao": "Explicação."}
                for termo in case.termos_esperados
            ],
        )
        evaluation = evaluate_benchmark_case(case, resultado)
        self.assertTrue(evaluation["alucinou"])
        self.assertFalse(evaluation["checks"]["grounding_ok"])

    def test_contato_ou_link_inventado_e_detectado(self):
        case = BenchmarkCase(
            id="teste_links",
            categoria="teste",
            titulo="Sem links",
            texto="Aviso informativo sem links e sem telefone. Nenhuma ação necessária.",
            espera_passos=False,
            palavras_chave_resumo=("aviso",),
            termos_esperados=(),
        )
        resultado = _resultado_exemplo(
            resumo="Aviso informativo.",
            passos=[
                {
                    "acao": "Acesse https://site-falso.exemplo e ligue 0800 123 4567.",
                    "trecho_original": "Aviso informativo",
                    "verificado": True,
                }
            ],
        )
        evaluation = evaluate_benchmark_case(case, resultado)
        self.assertTrue(evaluation["alucinou"])
        self.assertFalse(evaluation["checks"]["sem_invencoes"])
        self.assertTrue(evaluation["itens_inventados"])


class FakeBenchmarkManager:
    def __init__(self):
        self.cache_dir = "/tmp/entendi-benchmark-test"
        self.active_key = None

    def load_model(self, preset_key, force_reload=True, allow_download=True):
        self.active_key = preset_key
        return ModelLoadMetrics(
            preset_key=preset_key,
            model_name=f"Modelo {preset_key}",
            quantization="Q4_K_M",
            file_path=f"/tmp/{preset_key}.gguf",
            file_size_mb=1000.0,
            ram_before_mb=100.0,
            ram_after_mb=1200.0,
            ram_delta_mb=1100.0,
            load_time_s=2.5,
            download_time_s=0.0,
            was_downloaded=False,
            n_threads=4,
            n_ctx=4096,
        )


class BenchmarkRunnerTests(TestCase):
    def test_run_benchmark_gera_ranking_por_qualidade_e_alucinacao(self):
        manager = FakeBenchmarkManager()

        def fake_analyze(texto, llm_manager=None, temperature=0.15, **kwargs):
            metrics = SimpleNamespace(
                tokens_per_second=5.0,
                inference_time_s=1.5,
                process_ram_mb=1300.0,
            )
            if llm_manager.active_key == "modelo-bom":
                result = _resultado_exemplo(
                    resumo=" ".join(
                        next(
                            case
                            for case in BENCHMARK_CASES
                            if case.id == "informativo_manutencao"
                        ).palavras_chave_resumo
                    ),
                    termos=[
                        {"termo": termo, "explicacao": "Ok."}
                        for termo in next(
                            case
                            for case in BENCHMARK_CASES
                            if case.id == "informativo_manutencao"
                        ).termos_esperados
                    ],
                )
            else:
                result = _resultado_exemplo(
                    resumo="Resumo genérico sem palavras esperadas.",
                    passos=[
                        {
                            "acao": "Ligue para 0800 123 4567.",
                            "trecho_original": "não existe",
                            "verificado": False,
                        }
                    ],
                )
            return result, metrics

        with patch("core.services.benchmark.analyze_message", side_effect=fake_analyze):
            result = run_benchmark(
                preset_keys=["modelo-ruim", "modelo-bom"],
                case_ids=["informativo_manutencao"],
                repeats=1,
                llm_manager=manager,
            )

        self.assertEqual(result["total_casos"], 1)
        self.assertEqual(result["ranking"][0]["preset_key"], "modelo-bom")
        self.assertEqual(result["ranking"][0]["taxa_alucinacao"], 0.0)
        self.assertGreater(result["ranking"][1]["taxa_alucinacao"], 0.0)
        self.assertEqual(len(result["modelos"]), 2)
        self.assertEqual(result["ranking"][0]["quantization"], "Q4_K_M")

    def test_run_benchmark_registra_erro_de_carregamento_sem_quebrar(self):
        class BrokenManager:
            cache_dir = "/tmp"

            def load_model(self, *args, **kwargs):
                raise RuntimeError("sem RAM")

        result = run_benchmark(
            preset_keys=["modelo-x"],
            case_ids=["informativo_manutencao"],
            llm_manager=BrokenManager(),
        )
        self.assertEqual(result["ranking"][0]["taxa_alucinacao"], 100.0)
        self.assertEqual(result["ranking"][0]["score_medio"], 0.0)
        self.assertIn("sem RAM", result["modelos"][0]["erro_carregamento"])


class BenchmarkCommandTests(TestCase):
    def tearDown(self):
        if LLMManager._instance is not None:
            LLMManager._instance.unload_model()
            LLMManager._instance = None

    def test_listar_casos_pela_cli(self):
        output = io.StringIO()
        call_command("benchmark", "--listar-casos", stdout=output)
        text = output.getvalue()
        self.assertIn("banco_pix_suspeito", text)
        self.assertIn(f"Total: {len(BENCHMARK_CASES)} casos", text)

    def test_cli_nao_baixa_modelo_ausente_sem_flag_baixar(self):
        LLMManager._instance = LLMManager(cache_dir="/tmp/entendi-cache-vazio-teste")
        with self.assertRaises(CommandError) as ctx:
            call_command(
                "benchmark",
                "--modelos",
                "qwen3.5-0.8b-q4_k_m",
                "--limite",
                "1",
            )
        self.assertIn("--baixar", str(ctx.exception))
