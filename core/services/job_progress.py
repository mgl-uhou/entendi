"""Utilidades compartilhadas para jobs em segundo plano com progresso."""

from __future__ import annotations


def format_duration(seconds: float | None) -> str:
    """Formata segundos em um texto curto para a interface."""
    if seconds is None:
        return ""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}min {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}min"
