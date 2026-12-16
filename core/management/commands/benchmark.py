"""Executa a bateria de qualidade e alucinação dos modelos locais via CLI."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from core.models import BenchmarkExecucao
from core.services import (
    BENCHMARK_CASES,
    MODEL_PRESETS,
    REQUIRED_QUANTIZATION,
    LLMManager,
    run_benchmark,
    serialize_cases,
)


class Command(BaseCommand):
    help = (
        "Executa a bateria de testes de análise nos modelos Q4_K_M selecionados "
        "e gera um ranking de qualidade e alucinação."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--modelos",
            default="qwen3.5-4b-q4_k_m",
            help=(
                "Chaves separadas por vírgula (use 'todos' para todos os presets). "
                f"Padrão: qwen3.5-4b-q4_k_m. Quantização obrigatória: "
                f"{REQUIRED_QUANTIZATION}."
            ),
        )
        parser.add_argument(
            "--casos",
            default="",
            help="Ids de casos separados por vírgula (padrão: todos).",
        )
        parser.add_argument(
            "--limite",
            type=int,
            default=None,
            help="Limita a quantidade de casos executados (útil para testes rápidos).",
        )
        parser.add_argument(
            "--repeticoes",
            type=int,
            default=1,
            help="Repetições de cada caso (1 a 3, padrão: 1).",
        )
        parser.add_argument(
            "--baixar",
            action="store_true",
            help=(
                "Autoriza explicitamente o download de modelos ausentes para "
                "models_cache/. Sem esta flag, o comando não acessa a internet."
            ),
        )
        parser.add_argument(
            "--sem-salvar",
            action="store_true",
            help="Não grava o resultado no SQLite (apenas imprime o ranking).",
        )
        parser.add_argument(
            "--listar-casos",
            action="store_true",
            help="Lista os casos da bateria e encerra.",
        )

    def handle(self, *args, **options):
        if options["listar_casos"]:
            for case in serialize_cases():
                self.stdout.write(
                    f"{case['id']} [{case['categoria']}] "
                    f"passos={'sim' if case['espera_passos'] else 'não'} — "
                    f"{case['titulo']}"
                )
            self.stdout.write(
                self.style.SUCCESS(f"Total: {len(BENCHMARK_CASES)} casos.")
            )
            return

        modelos_arg = options["modelos"].strip()
        if modelos_arg == "todos":
            presets = list(MODEL_PRESETS.keys())
        else:
            presets = [item.strip() for item in modelos_arg.split(",") if item.strip()]
        if not presets:
            raise CommandError("Informe pelo menos um modelo em --modelos.")

        desconhecidos = [key for key in presets if key not in MODEL_PRESETS]
        if desconhecidos:
            raise CommandError("Modelo(s) desconhecido(s): " + ", ".join(desconhecidos))
        erradas = [
            key
            for key in presets
            if MODEL_PRESETS[key]["quantization"] != REQUIRED_QUANTIZATION
        ]
        if erradas:
            raise CommandError(
                "Todos os modelos avaliados precisam usar "
                f"{REQUIRED_QUANTIZATION}: {', '.join(erradas)}"
            )

        manager = LLMManager.get_instance()
        faltando = [
            key
            for key in presets
            if not (
                (manager.cache_dir / MODEL_PRESETS[key]["filename"]).exists()
                and (manager.cache_dir / MODEL_PRESETS[key]["filename"]).stat().st_size
                > 0
            )
        ]
        if faltando and not options["baixar"]:
            raise CommandError(
                "Os modelos abaixo não estão em cache e o comando não baixa "
                "nada sem consentimento explícito. Rode novamente com --baixar "
                "para autorizar o download:\n  - " + "\n  - ".join(faltando)
            )
        if faltando:
            self.stdout.write(
                self.style.WARNING(
                    "Download autorizado via --baixar para: " + ", ".join(faltando)
                )
            )

        case_ids = [
            item.strip() for item in options["casos"].split(",") if item.strip()
        ]
        repeticoes = max(1, min(int(options["repeticoes"]), 3))

        def progresso(mensagem: str) -> None:
            self.stdout.write(mensagem)

        resultado = run_benchmark(
            preset_keys=presets,
            case_ids=case_ids or None,
            limite=options["limite"],
            repeats=repeticoes,
            llm_manager=manager,
            allow_download=options["baixar"],
            progress_callback=progresso,
        )

        self.stdout.write("\nRanking (melhor primeiro):")
        for posicao, item in enumerate(resultado["ranking"], start=1):
            self.stdout.write(
                f"{posicao}. {item['model_name']} ({item['quantization']}) — "
                f"score {item['score_medio']:.1f} | "
                f"alucinação {item['taxa_alucinacao']:.1f}% | "
                f"grounding {item['taxa_grounding']:.1f}% | "
                f"{item['tokens_por_segundo_medio']:.1f} tok/s"
            )

        if not options["sem_salvar"]:
            BenchmarkExecucao.objects.create(
                modelos_avaliados=presets,
                total_casos=resultado["total_casos"],
                repeticoes=resultado["repeticoes"],
                resultado_json=resultado,
                ranking_json=resultado["ranking"],
            )
            self.stdout.write(self.style.SUCCESS("Resultado salvo no SQLite."))
