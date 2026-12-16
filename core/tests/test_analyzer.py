"""Testes de validação e extração JSON do analisador."""

from __future__ import annotations

from django.test import TestCase

from core.services.analyzer import (
    AnalysisParseError,
    check_excerpt_grounding,
    extract_json_payload,
    validate_and_enrich_analysis,
)


class AnalyzerValidationTests(TestCase):
    def test_extract_json_payload_handles_think_and_markdown_fences(self):
        raw = (
            "<think>raciocínio interno do modelo</think>\n"
            "```json\n"
            '{"resumo": "Tudo certo.", "passos": [], "termos": [], '
            '"pontos_incertos": []}\n```'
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
            "acesse o aplicativo oficial do banco e confirme identidade "
            "em ate 48 horas",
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

    def test_validate_includes_risk_percentage_clamped_and_level(self):
        original = "Mensagem de teste."
        raw_data = {
            "resumo": "Mensagem de teste.",
            "passos": [],
            "termos": [],
            "pontos_incertos": [],
            "risco_golpe": 85,
        }
        validated = validate_and_enrich_analysis(raw_data, original)
        self.assertEqual(validated["risco_golpe"], 85)
        self.assertEqual(validated["risco_nivel"], "alto")

        raw_data["risco_golpe"] = 150
        self.assertEqual(
            validate_and_enrich_analysis(raw_data, original)["risco_golpe"], 100
        )
        raw_data["risco_golpe"] = -10
        self.assertEqual(
            validate_and_enrich_analysis(raw_data, original)["risco_golpe"], 0
        )
        raw_data.pop("risco_golpe")
        validated_default = validate_and_enrich_analysis(raw_data, original)
        self.assertEqual(validated_default["risco_golpe"], 0)
        self.assertEqual(validated_default["risco_nivel"], "baixo")
