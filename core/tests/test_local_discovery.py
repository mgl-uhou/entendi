"""Testes da busca consentida e importação de modelos locais."""

from __future__ import annotations

import tempfile
from pathlib import Path

from django.test import TestCase

from core.services.local_discovery import (
    import_local_model,
    scan_local_gguf_models,
)


class LocalDiscoveryTests(TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp_dir.name)
        self.root = self.base / "downloads"
        self.root.mkdir()
        self.cache_dir = self.base / "cache"
        self.cache_dir.mkdir()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_scan_encontra_apenas_gguf_e_associa_preset(self):
        known = self.root / "Qwen3.5-0.8B-Q4_K_M.gguf"
        known.write_bytes(b"GGUF" * 512)
        other = self.root / "modelo-desconhecido.gguf"
        other.write_bytes(b"GGUF" * 128)
        (self.root / "leiame.txt").write_text("não é modelo")
        nested = self.root / "subpasta"
        nested.mkdir()
        nested_known = nested / "LFM3-1.7B-Q4_K_M.gguf"
        nested_known.write_bytes(b"GGUF" * 256)

        found = scan_local_gguf_models(roots=[self.root])
        filenames = {item["filename"]: item for item in found}

        self.assertIn(known.name, filenames)
        self.assertIn(other.name, filenames)
        self.assertIn(nested_known.name, filenames)
        self.assertNotIn("leiame.txt", filenames)
        self.assertEqual(
            filenames[known.name]["matched_preset_key"],
            "qwen3.5-0.8b-q4_k_m",
        )
        self.assertIsNone(filenames[other.name]["matched_preset_key"])
        self.assertFalse(filenames[known.name]["in_cache"])

    def test_scan_ignora_arquivos_fora_das_roots(self):
        outside = self.base / "fora"
        outside.mkdir()
        (outside / "Qwen3.5-0.8B-Q4_K_M.gguf").write_bytes(b"GGUF")
        found = scan_local_gguf_models(roots=[self.root])
        self.assertEqual(found, [])

    def test_scan_ignora_symlink_que_aponta_para_fora(self):
        outside = self.base / "fora"
        outside.mkdir()
        target = outside / "Qwen3.5-0.8B-Q4_K_M.gguf"
        target.write_bytes(b"GGUF")
        link = self.root / "Qwen3.5-0.8B-Q4_K_M.gguf"
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest("sistema não suporta symlink")
        found = scan_local_gguf_models(roots=[self.root])
        self.assertEqual(found, [])

    def test_import_copia_arquivo_permitido_e_nao_sobrescreve(self):
        source = self.root / "Qwen3.5-0.8B-Q4_K_M.gguf"
        source.write_bytes(b"GGUF_DATA" * 256)

        result = import_local_model(source, roots=[self.root], cache_dir=self.cache_dir)
        self.assertTrue(result["copied"])
        self.assertFalse(result["already_cached"])
        self.assertEqual(result["preset_key"], "qwen3.5-0.8b-q4_k_m")
        target = self.cache_dir / source.name
        self.assertTrue(target.exists())
        self.assertEqual(target.read_bytes(), source.read_bytes())

        second = import_local_model(source, roots=[self.root], cache_dir=self.cache_dir)
        self.assertFalse(second["copied"])
        self.assertTrue(second["already_cached"])

    def test_import_rejeita_arquivo_fora_das_roots(self):
        outside = self.base / "fora"
        outside.mkdir()
        source = outside / "Qwen3.5-0.8B-Q4_K_M.gguf"
        source.write_bytes(b"GGUF")
        with self.assertRaises(ValueError):
            import_local_model(source, roots=[self.root], cache_dir=self.cache_dir)

    def test_import_rejeita_arquivo_desconhecido_ou_nao_gguf(self):
        unknown = self.root / "desconhecido.gguf"
        unknown.write_bytes(b"GGUF")
        with self.assertRaises(ValueError):
            import_local_model(unknown, roots=[self.root], cache_dir=self.cache_dir)

        text_file = self.root / "Qwen3.5-0.8B-Q4_K_M.txt"
        text_file.write_text("não é gguf")
        with self.assertRaises(ValueError):
            import_local_model(text_file, roots=[self.root], cache_dir=self.cache_dir)
