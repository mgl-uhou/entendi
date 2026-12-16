"""Testes dos extratores de entrada."""

from __future__ import annotations

from django.test import TestCase

from core.services.input_extractors import PlainTextExtractor


class PlainTextExtractorTests(TestCase):
    def test_normalizes_line_endings_and_strips(self):
        extractor = PlainTextExtractor()
        result = extractor.extract_text("  Linha 1\r\nLinha 2\rLinha 3  ")
        self.assertEqual(result, "Linha 1\nLinha 2\nLinha 3")

    def test_rejects_empty_text(self):
        extractor = PlainTextExtractor()
        with self.assertRaises(ValueError):
            extractor.extract_text("   \n\t ")
