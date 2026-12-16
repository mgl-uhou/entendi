"""Modelos de persistência do Entendi em SQLite."""

from django.db import models


class AnaliseHistorico(models.Model):
    """Registro de cada execução de análise e métricas de hardware coletadas."""

    texto_original = models.TextField("Texto original")
    resultado_json = models.JSONField("Resultado JSON estruturado")
    preset_key = models.CharField("Preset do modelo", max_length=100)
    modelo_nome = models.CharField("Nome do modelo", max_length=150)
    quantizacao = models.CharField("Quantização", max_length=50)
    n_threads = models.PositiveIntegerField("Threads de CPU")
    n_ctx = models.PositiveIntegerField("Janela de contexto", default=4096)
    ram_processo_mb = models.FloatField("RAM do processo (MB)")
    tempo_carregamento_s = models.FloatField("Tempo de carregamento (s)")
    tempo_inferencia_s = models.FloatField("Tempo de inferência (s)")
    tokens_prompt = models.PositiveIntegerField("Tokens do prompt", default=0)
    tokens_gerados = models.PositiveIntegerField("Tokens gerados")
    tokens_por_segundo = models.FloatField("Tokens por segundo")
    criado_em = models.DateTimeField("Criado em", auto_now_add=True)

    class Meta:
        ordering = ["-criado_em"]
        verbose_name = "Análise no Histórico"
        verbose_name_plural = "Histórico de Análises"

    def __str__(self) -> str:
        return (
            f"{self.modelo_nome} ({self.quantizacao}) — "
            f"{self.tokens_por_segundo:.2f} tok/s"
        )


class BenchmarkExecucao(models.Model):
    """Resultado persistido de uma execução da bateria de avaliação."""

    criado_em = models.DateTimeField("Criado em", auto_now_add=True)
    modelos_avaliados = models.JSONField("Modelos avaliados", default=list)
    total_casos = models.PositiveIntegerField("Total de casos", default=0)
    repeticoes = models.PositiveIntegerField("Repetições por caso", default=1)
    resultado_json = models.JSONField("Resultado completo (JSON)", default=dict)
    ranking_json = models.JSONField("Ranking (JSON)", default=list)

    class Meta:
        ordering = ["-criado_em"]
        verbose_name = "Execução de Avaliação"
        verbose_name_plural = "Execuções de Avaliação"

    def __str__(self) -> str:
        return (
            f"Avaliação com {len(self.modelos_avaliados)} modelo(s) — "
            f"{self.total_casos} caso(s)"
        )
