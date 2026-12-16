# Entendi — Explicador de Mensagens Difíceis (v1)

O **Entendi** é uma aplicação web local desenvolvida para ajudar pessoas com dificuldade de compreensão digital a entender mensagens, instruções e avisos recebidos por SMS, WhatsApp, bancos, escolas ou órgãos públicos — rodando **100% localmente na CPU** com modelos **GGUF Q4_K_M** via `llama-cpp-python`.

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
│   ├── management/commands/
│   │   └── benchmark.py          # CLI da bateria de avaliação
│   ├── services/
│   │   ├── analyzer.py           # JSON Schema, prompt estrito e validação em Python
│   │   ├── benchmark.py          # Dataset, pontuação e execução da bateria
│   │   ├── history.py            # Consultas do histórico e comparativo agregado
│   │   ├── input_extractors.py   # Extração modular (pronto para OCR futuro)
│   │   ├── llm.py                # Singleton LLMManager, cache HF, RAM e threads
│   │   ├── local_discovery.py    # Busca consentida/importação de .gguf locais
│   │   ├── metrics.py            # Dataclasses de métricas e coleta de hardware
│   │   └── model_presets.py      # Catálogo de modelos Q4_K_M e padrões
│   ├── static/core/
│   │   ├── css/app.css           # Design system (temas, animações, skeleton)
│   │   ├── icons/                # Ícones SVG (Lucide)
│   │   ├── img/                  # Logo e ilustração (Flaticon)
│   │   └── js/app.js             # Tema, abas, diálogos, HTMX e loading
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
│       ├── test_benchmark.py
│       ├── test_input_extractors.py
│       ├── test_llm.py
│       ├── test_local_discovery.py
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

Todos os modelos do catálogo usam a **mesma quantização (`Q4_K_M`)** para permitir comparações justas de qualidade, alucinação, RAM e velocidade. O catálogo fica em `core/services/model_presets.py` (`MODEL_PRESETS`):

| Preset | Provedor | Params | Arquivo | Perfil |
| --- | --- | --- | --- | --- |
| `qwen3.5-0.8b-q4_k_m` | Qwen (Alibaba) | 0.8B | 508 MB | Ultra leve — ideal para baixa RAM ou testes rápidos |
| `qwen3.5-2b-q4_k_m` | Qwen (Alibaba) | 2B | 1.222 MB | Leve — rápido em CPU com boa qualidade |
| `qwen3.5-4b-q4_k_m` | Qwen (Alibaba) | 4B | 2.614 MB | **Padrão equilibrado** — recomendado para 8–16 GB RAM |
| `qwen3.5-9b-q4_k_m` | Qwen (Alibaba) | 9B | 5.417 MB | Pesado — maior capacidade, exige mais RAM e CPU |
| `llama-3.2-1b-instruct-q4_k_m` | Meta | 1B | 770 MB | Muito leve e rápido para máquinas modestas |
| `llama-3.2-3b-instruct-q4_k_m` | Meta | 3B | 1.926 MB | Equilibrado — comparativo direto com Qwen 3.5 4B |
| `gemma-4-e2b-it-q4_k_m` | Google DeepMind | E2B | 2.963 MB | Multilíngue moderno e eficiente |
| `gemma-4-e4b-it-q4_k_m` | Google DeepMind | E4B | 4.747 MB | Alta qualidade entre modelos pequenos |
| `smollm3-3b-q4_k_m` | Hugging Face | 3B | 1.827 MB | Aberto e multilíngue, bom seguimento de instruções |
| `phi-4-mini-instruct-q4_k_m` | Microsoft | 3.8B | 2.376 MB | Raciocínio compacto |
| `granite-4.2-3b-q4_k_m` | IBM | 3B | 2.140 MB | Corporativo multilíngue (inclui português) |
| `granite-4.2-8b-q4_k_m` | IBM | 8B | 5.100 MB | Maior precisão, exige bastante RAM |
| `ministral-3-3b-instruct-q4_k_m` | Mistral AI | 3B | 2.048 MB | Multilíngue eficiente |
| `lfm3-1.7b-q4_k_m` | Liquid AI | 1.7B | 1.049 MB | Compacto e rápido |

Para adicionar novos modelos, inclua uma nova entrada em `MODEL_PRESETS` informando `repo_id`, `filename`, `file_size_mb` e mantendo `quantization = "Q4_K_M"`. O título do modelo ativo aparece no cabeçalho e pode ser alterado no diálogo **Alterar**, sempre com confirmação antes de baixar/carregar.

---

---

## Roteiro para Apresentação (Modo Técnico / Arquitetura)

1. Abra a aba **Modo Usuário** e clique em um dos **3 exemplos prontos** (ex: *Aviso Bancário* ou *Informativo Técnico*) para demonstrar a explicação em 4 cards, a verificação de trechos e o caso `passos: []` em textos meramente informativos.
2. Alterne para a aba **Modo Técnico / Arquitetura** para visualizar:
   - Núcleos físicos/lógicos detectados, RAM livre/total do sistema e RAM do processo Django.
   - Status do modelo carregado na RAM (tamanho `.gguf` em disco, RAM antes/depois do load, tempo de carregamento, `n_threads` e `n_ctx`).
3. **Experimento 1 — Impacto do tamanho do modelo (`0.8B` vs `4B` vs `9B`):**
   - Clique no modelo no cabeçalho (**Alterar**), escolha `Qwen 3.5 0.8B (Q4_K_M)` e confirme em **Confirmar e carregar modelo**. Observe o descarregamento explícito (`del` + `gc.collect()`) do modelo anterior e o novo uso de RAM.
   - Execute uma análise no Modo Usuário e repita com `4B` e `9B`.
4. **Experimento 2 — Comparação entre famílias na mesma quantização (`Q4_K_M`):**
   - Rode a aba **Avaliação** (ou `manage.py benchmark`) com Qwen 3.5, Llama 3.2, Gemma 4, SmolLM3, Phi-4 Mini, Granite 4.2, Ministral 3 e LFM3 para comparar alucinação, score de qualidade, RAM e `tokens/s` com a mesma quantização.
5. **Experimento 3 — Escalonamento de threads (`n_threads`):**
   - Teste o mesmo modelo com `n_threads = 2`, `4` e `n_threads = núcleos físicos` para observar na tabela de histórico o ganho (ou saturação por largura de banda de memória) em `tokens/s`.

---

## Experiência de Uso, Tema e Consentimento

- **Modo claro e escuro:** botão no cabeçalho alterna o tema (também respeita `prefers-color-scheme` na primeira visita).
- **Animações acessíveis:** transições, shimmer e spinners são desativados/reduzidos quando o sistema pede `prefers-reduced-motion`.
- **Loading e skeleton:** análise, carregamento de modelo, busca local e benchmark usam skeleton no formato do conteúdo final + mensagens de progresso em etapas.
- **Diálogos de confirmação:** toda ação destrutiva ou que mexe no computador — baixar/carregar modelo, descarregar da RAM, apagar histórico, procurar modelos locais, copiar arquivo para o cache e rodar benchmark — abre um `<dialog>` acessível antes de executar. Nada é baixado automaticamente durante uma análise.
- **Busca local consentida:** o botão **Procurar modelos no computador** só varre pastas conhecidas (`~/Downloads`, `~/Documents`, `~/Models`, `~/Modelos`, `~/.cache/huggingface`, `~/.cache/lm-studio`, `~/.ollama/models` e `models_cache`) depois da confirmação e procura apenas arquivos `.gguf`. A importação só copia arquivos compatíveis com o catálogo, sem mover o original.
- **Assets:** logo `Ai brain` do Flaticon (Upnow Graphic) e ícones de interface do Lucide; créditos no rodapé.

---

## Avaliação de Qualidade e Alucinação

A aba **Avaliação** (e o comando `benchmark`) executa uma bateria determinística com **24 casos em português brasileiro** (banco, escola, saúde, governo, trabalho, golpes, informativos, utilidades, condomínio, entregas etc.). A pontuação mede: resumo esperado, presença/ausência correta de passos, grounding de trechos, ausência de telefones/links/termos inventados, termos explicados e velocidade.

```bash
# Listar casos da bateria
.venv/bin/python manage.py benchmark --listar-casos

# Rodar um modelo (sem baixar nada; usa apenas cache local)
.venv/bin/python manage.py benchmark --modelos qwen3.5-4b-q4_k_m

# Rodar vários modelos e permitir downloads explicitamente
.venv/bin/python manage.py benchmark --modelos qwen3.5-4b-q4_k_m,llama-3.2-3b-instruct-q4_k_m --baixar

# Todos os modelos do catálogo Q4_K_M
.venv/bin/python manage.py benchmark --modelos todos --baixar
```

O ranking e os casos detalhados ficam salvos no SQLite (`BenchmarkExecucao`) e aparecem na aba de avaliação da interface.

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
