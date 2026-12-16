"""Mapeamento de URLs da aplicação core."""

from django.urls import path

from . import views

app_name = "core"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/analisar/", views.analisar_mensagem, name="analisar_mensagem"),
    path("api/analise/progresso/", views.analise_progresso, name="analise_progresso"),
    path("api/analise/pronto/", views.analise_pronto, name="analise_pronto"),
    path("api/modelo/status/", views.modelo_status, name="modelo_status"),
    path("api/modelos/catalogo/", views.modelos_catalogo, name="modelos_catalogo"),
    path("api/modelo/carregar/", views.carregar_modelo, name="carregar_modelo"),
    path("api/modelo/baixar/", views.baixar_modelo, name="baixar_modelo"),
    path(
        "api/modelo/baixar/progresso/",
        views.baixar_modelo_progresso,
        name="baixar_modelo_progresso",
    ),
    path(
        "api/modelo/descarregar/",
        views.descarregar_modelo,
        name="descarregar_modelo",
    ),
    path(
        "api/modelo/locais/buscar/",
        views.buscar_modelos_locais,
        name="buscar_modelos_locais",
    ),
    path(
        "api/modelo/locais/importar/",
        views.importar_modelo_local,
        name="importar_modelo_local",
    ),
    path(
        "api/benchmark/executar/", views.executar_benchmark, name="executar_benchmark"
    ),
    path(
        "api/benchmark/progresso/",
        views.benchmark_progress,
        name="benchmark_progress",
    ),
    path("api/benchmark/parar/", views.parar_benchmark, name="parar_benchmark"),
    path("api/historico/", views.historico_tabela, name="historico_tabela"),
    path("api/historico/limpar/", views.limpar_historico, name="limpar_historico"),
]
