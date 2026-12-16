# Entendi — Explicador de Mensagens Difíceis (v1)

O **Entendi** é uma aplicação web local desenvolvida para ajudar pessoas com dificuldade de compreensão digital a entender mensagens, instruções e avisos recebidos por SMS, WhatsApp, bancos, escolas ou órgãos públicos — rodando **100% localmente na CPU** com modelos **Qwen 3.5 (GGUF)** via `llama-cpp-python`.

Além da interface acessível voltada ao usuário final (**Modo Usuário**), o projeto foi construído no contexto da disciplina de **Arquitetura de Computadores** com um **Modo Técnico / Arquitetura** dedicado a medir e comparar o impacto de diferentes tamanhos de modelo, quantizações e threads de CPU sobre RAM, tempo de carregamento e velocidade de geração (`tokens/s`).

---

## Confiabilidade e Regra Anti-Alucinação

A regra crítica do Entendi é **nunca inventar instruções, passos, links, telefones ou prazos que não estejam no texto original**:

1. **Saída estruturada em JSON Schema:** `core/services/analyzer.py` envia `ANALYSIS_JSON_SCHEMA` no parâmetro `response_format` do `llama-cpp-python` (gramática GBNF) com temperatura baixa (`0.15`), exigindo os campos `resumo`, `passos` (`acao` + `trecho_original`), `termos` e `pontos_incertos`.
2. **Prompt de sistema estrito:** proíbe inventar ações não explícitas e orienta o modelo a retornar `passos: []` quando a mensagem for apenas informativa.
3. **Validação em Python (`validate_and_enrich_analysis`):** após receber o JSON, cada passo tem seu `trecho_original` verificado contra o texto colado pelo usuário (normalização de acentos/pontuação + correspondência direta ou aproximada). Passos cujo trecho não seja encontrado no texto original recebem destaque visual de alerta na interface.

---

## Stack Tecnológica

- **Backend:** Python + Django + SQLite (sem login)
- **Frontend:** Django Templates + HTMX + Tailwind CSS via CDN (sem Node.js e sem build step)
- **Motor de IA Local:** `llama-cpp-python` (GGUF) embarcado no processo Django como singleton em RAM (`LLMManager`) protegido por `threading.Lock`
- **Cache / Download:** `huggingface-hub` baixando arquivos `.gguf` sob demanda para `./models_cache/`
- **Métricas de Hardware:** `psutil` (RAM do processo e núcleos de CPU) + métricas nativas de tokens/tempo do `llama.cpp`

---

## Estrutura do Projeto

```text
entendi/
├── entendi_project/
│   ├── settings.py               # Configurações Django, MODELS_CACHE_DIR, pt-br
│   └── urls.py                   # Rotas principais e /admin/
├── core/
│   ├── admin.py                  # Registro no Django Admin
│   ├── content.py                # Exemplos de mensagens exibidos na interface
│   ├── models.py                 # Model AnaliseHistorico (SQLite)
│   ├── urls.py                   # Rotas do app core
│   ├── views.py                  # Endpoints HTML e HTMX
│   ├── services/
│   │   ├── analyzer.py           # JSON Schema, prompt estrito e validação em Python
│   │   ├── history.py            # Consultas do histórico e comparativo agregado
│   │   ├── input_extractors.py   # Extração modular (pronto para OCR futuro)
│   │   ├── llm.py                # Singleton LLMManager, cache HF, RAM e threads
│   │   ├── metrics.py            # Dataclasses de métricas e coleta de hardware
│   │   └── model_presets.py      # Catálogo de modelos GGUF e padrões
│   ├── static/core/
│   │   ├── css/app.css           # Estilos auxiliares (indicadores HTMX/spinner)
│   │   └── js/
│   │       ├── app.js            # Alternância entre Modo Usuário e Técnico
│   │       └── index.js          # Preenchimento de exemplos e limpeza do campo
│   ├── templates/core/
│   │   ├── base.html
│   │   ├── index.html
│   │   └── partials/
│   │       ├── analysis_result.html
│   │       ├── model_status.html
│   │       └── history_table.html
│   └── tests/
│       ├── fakes.py              # Dobles de teste reutilizáveis
│       ├── test_analyzer.py
│       ├── test_input_extractors.py
│       ├── test_llm.py
│       └── test_views.py
├── models_cache/                 # Pasta local para arquivos .gguf baixados
├── pyproject.toml                # Configuração de lint/format (Ruff)
├── requirements.txt
├── requirements-dev.txt
└── manage.py
```

---

## Instalação e Execução Local

### 1. Pré-requisitos
- Python 3.11+ (com suporte a `venv`)
- Compilador C/C++ e CMake (caso o `pip` precise compilar o `llama-cpp-python` para sua arquitetura)
- Acesso à internet apenas na primeira vez que baixar cada arquivo `.gguf` do Hugging Face

### 2. Criar ambiente virtual e instalar dependências

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Aplicar migrações do SQLite

```bash
python manage.py migrate
```

### 4. Iniciar o servidor Django

> **Importante:** Utilize `--noreload` para evitar que o auto-reloader do Django crie dois processos Python e duplique o consumo de RAM do modelo GGUF.

```bash
python manage.py runserver --noreload
```

Acesse no navegador: `http://127.0.0.1:8000/`

### Variáveis de ambiente (opcionais)

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `DJANGO_SECRET_KEY` | chave de desenvolvimento | Chave secreta do Django |
| `DJANGO_DEBUG` | `true` | Habilita modo debug (`true`/`false`) |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1,[::1]` | Hosts permitidos, separados por vírgula |
| `ENTENDI_N_GPU_LAYERS` | `0` | Camadas enviadas para GPU (0 = 100% CPU) |

---

## Modelos Pré-configurados e Extensibilidade

O catálogo `MODEL_PRESETS` em `core/services/llm.py` vem configurado com a família **Qwen 3.5 (GGUF)**:

| Preset | Quantização | Perfil |
| --- | --- | --- |
| `qwen3.5-0.8b-q4_k_m` | `Q4_K_M` | Ultra leve — ideal para baixa RAM ou testes rápidos |
| `qwen3.5-2b-q4_k_m` | `Q4_K_M` | Leve — rápido em CPU com boa qualidade |
| `qwen3.5-4b-q4_k_m` | `Q4_K_M` | **Padrão equilibrado** — recomendado para 8–16 GB RAM |
| `qwen3.5-4b-q8_0` | `Q8_0` | Comparativo 8-bit no mesmo 4B (maior precisão vs maior RAM) |
| `qwen3.5-9b-q4_k_m` | `Q4_K_M` | Pesado — maior capacidade, exige mais RAM e CPU |

Para adicionar novos modelos ou quantizações (ex: `Q5_K_M`), basta incluir uma nova entrada no dicionário `MODEL_PRESETS` em `core/services/llm.py` informando `repo_id` e `filename`.

---

## Roteiro para Apresentação (Modo Técnico / Arquitetura)

1. Abra a aba **Modo Usuário** e clique em um dos **3 exemplos prontos** (ex: *Aviso Bancário* ou *Informativo Técnico*) para demonstrar a explicação em 4 cards, a verificação de trechos e o caso `passos: []` em textos meramente informativos.
2. Alterne para a aba **Modo Técnico / Arquitetura** para visualizar:
   - Núcleos físicos/lógicos detectados, RAM livre/total do sistema e RAM do processo Django.
   - Status do modelo carregado na RAM (tamanho `.gguf` em disco, RAM antes/depois do load, tempo de carregamento, `n_threads` e `n_ctx`).
3. **Experimento 1 — Impacto do tamanho do modelo (`0.8B` vs `4B` vs `9B`):**
   - Selecione `Qwen 3.5 0.8B (Q4_K_M)` e clique em **Carregar modelo na RAM**. Observe o descarregamento explícito (`del` + `gc.collect()`) do modelo anterior e o novo uso de RAM.
   - Execute uma análise no Modo Usuário e repita com `4B` e `9B`.
4. **Experimento 2 — Impacto da quantização (`Q4_K_M` vs `Q8_0`):**
   - Compare `Qwen 3.5 4B (Q4_K_M)` com `Qwen 3.5 4B (Q8_0)` no comparativo agregado do SQLite (RAM ocupada vs `tokens/s`).
5. **Experimento 3 — Escalonamento de threads (`n_threads`):**
   - Teste o mesmo modelo com `n_threads = 2`, `4` e `n_threads = núcleos físicos` para observar na tabela de histórico o ganho (ou saturação por largura de banda de memória) em `tokens/s`.

---

## Extensibilidade Futura (OCR na v2)

O módulo `core/services/input_extractors.py` define a interface `BaseInputExtractor`. Para suportar fotos de cartas, prints de WhatsApp ou PDFs na v2 usando `indra-ocr` ou `Tesseract`, basta criar uma subclasse (ex: `TesseractOCRExtractor`) e passá-la para `analyze_message(payload, extractor=...)` sem modificar `llm.py` ou `analyzer.py`.

---

## Testes Automatizados

Os testes validam extração de JSON, detecção de alucinação em passos, singleton/cache/unload do `LLMManager` e fluxos HTMX/SQLite usando mocks de `Llama` e `hf_hub_download` (sem baixar arquivos `.gguf` reais):

```bash
.venv/bin/python manage.py check
.venv/bin/python manage.py test core -v 2
```

## Qualidade de Código

O projeto usa [Ruff](https://docs.astral.sh/ruff/) para lint e formatação consistente (configurado em `pyproject.toml`) e `.editorconfig` para padronizar o editor:

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```
