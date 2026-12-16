"""Descoberta consentida de modelos GGUF já presentes no computador.

Nada é lido do disco sem uma chamada explícita do endpoint de busca (que na
interface só é disparado depois que a pessoa confirma o diálogo de permissão).
A busca é restrita a pastas conhecidas e não segue links simbólicos.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from django.conf import settings

from .model_presets import MODEL_PRESETS

MAX_SCAN_DEPTH = 5
MAX_SCAN_FILES = 500


def get_scan_roots(extra_roots: Iterable[str | Path] | None = None) -> list[Path]:
    """Retorna as pastas conhecidas onde modelos locais podem estar."""
    home = Path.home()
    configured = getattr(settings, "ENTENDI_LOCAL_SCAN_ROOTS", None)
    if configured:
        candidates = [Path(str(item)).expanduser() for item in configured]
    else:
        candidates = [
            home / "Downloads",
            home / "Documents",
            home / "Models",
            home / "Modelos",
            home / ".cache" / "huggingface",
            home / ".cache" / "lm-studio",
            home / ".ollama" / "models",
            Path(getattr(settings, "MODELS_CACHE_DIR", Path("models_cache"))),
        ]
    if extra_roots:
        candidates.extend(Path(item).expanduser() for item in extra_roots)

    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key not in seen and resolved.is_dir():
            seen.add(key)
            unique.append(resolved)
    return unique


def _preset_by_filename() -> dict[str, str]:
    return {cfg["filename"].lower(): key for key, cfg in MODEL_PRESETS.items()}


def _is_within(path: Path, roots: Iterable[Path]) -> bool:
    resolved = path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except (ValueError, OSError):
            continue
    return False


def scan_local_gguf_models(
    roots: Iterable[Path] | None = None,
    max_depth: int = MAX_SCAN_DEPTH,
    max_files: int = MAX_SCAN_FILES,
) -> list[dict[str, Any]]:
    """Procura arquivos `.gguf` em pastas permitidas, sem alterar nada no disco.

    Retorna uma lista de dicionários com caminho, tamanho e o preset
    correspondente (quando o nome do arquivo bate com o catálogo).
    """
    scan_roots = list(roots) if roots is not None else get_scan_roots()
    cache_dir = Path(
        getattr(settings, "MODELS_CACHE_DIR", Path("models_cache"))
    ).resolve()
    presets_by_filename = _preset_by_filename()
    found: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    inspected = 0

    for root in scan_roots:
        root_path = Path(root)
        if not root_path.exists() or not root_path.is_dir():
            continue
        root_depth = len(root_path.parts)

        for current, dirnames, filenames in os.walk(root_path, followlinks=False):
            current_path = Path(current)
            depth = len(current_path.parts) - root_depth
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    name
                    for name in dirnames
                    if not name.startswith(".") or name in {"huggingface", "lm-studio"}
                ]

            for filename in filenames:
                if not filename.lower().endswith(".gguf"):
                    continue
                inspected += 1
                if inspected > max_files:
                    break
                file_path = current_path / filename
                try:
                    resolved = file_path.resolve()
                    stat = resolved.stat()
                except OSError:
                    continue
                if not stat.st_size or not resolved.is_file():
                    continue
                if not _is_within(resolved, [root_path]):
                    continue
                key = str(resolved)
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                matched_preset = presets_by_filename.get(filename.lower())
                found.append(
                    {
                        "path": key,
                        "filename": filename,
                        "size_mb": round(stat.st_size / (1024 * 1024), 1),
                        "matched_preset_key": matched_preset,
                        "matched_model_name": (
                            MODEL_PRESETS[matched_preset]["name"]
                            if matched_preset
                            else None
                        ),
                        "in_cache": _is_within(resolved, [cache_dir]),
                    }
                )
            if inspected > max_files:
                break

    found.sort(key=lambda item: (-item["size_mb"], item["filename"].lower()))
    return found


def import_local_model(
    source_path: str | Path,
    roots: Iterable[Path] | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Copia um `.gguf` permitido para o cache local do Entendi.

    Só aceita arquivos dentro das pastas de busca autorizadas e com nome que
    corresponda a um preset conhecido do catálogo. Não sobrescreve arquivos.
    """
    allowed_roots = list(roots) if roots is not None else get_scan_roots()
    source = Path(source_path).expanduser()
    if not source.exists() or not source.is_file():
        raise ValueError("Arquivo local não encontrado.")

    resolved = source.resolve()
    if not _is_within(resolved, allowed_roots):
        raise ValueError("Arquivo fora das pastas autorizadas para busca.")

    if resolved.suffix.lower() != ".gguf":
        raise ValueError("Apenas arquivos .gguf podem ser importados.")

    preset_key = _preset_by_filename().get(resolved.name.lower())
    if not preset_key:
        raise ValueError(
            "Este arquivo não corresponde a nenhum modelo do catálogo Entendi."
        )

    target_dir = Path(
        cache_dir
        if cache_dir is not None
        else getattr(settings, "MODELS_CACHE_DIR", Path("models_cache"))
    ).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / MODEL_PRESETS[preset_key]["filename"]

    if target.exists() and target.stat().st_size > 0:
        return {
            "copied": False,
            "already_cached": True,
            "preset_key": preset_key,
            "filename": target.name,
            "target_path": str(target),
        }

    temp_target = target.with_suffix(target.suffix + ".tmp")
    shutil.copy2(resolved, temp_target)
    os.replace(temp_target, target)
    return {
        "copied": True,
        "already_cached": False,
        "preset_key": preset_key,
        "filename": target.name,
        "target_path": str(target),
    }
