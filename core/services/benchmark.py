"""Bateria de avaliação de qualidade e alucinação dos modelos locais.

Cada caso traz o texto de uma mensagem realista em português brasileiro e
critérios objetivos: se deveria haver passos de ação, palavras-chave esperadas
no resumo, termos que deveriam ser explicados e proibições de invenção.

A pontuação é determinística e não depende de outro LLM como juiz.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from .analyzer import analyze_message
from .llm import InferenceCancelled, LLMManager

BENCHMARK_VERSION = "1.0"


class BenchmarkCancelled(Exception):
    """Cancelamento solicitado pelo usuário durante a avaliação."""


# Conjunto reduzido e representativo para a execução rápida da avaliação.
FAST_BENCHMARK_CASE_IDS: tuple[str, ...] = (
    "banco_pix_suspeito",
    "escola_rematricula",
    "saude_vacinacao_infantil",
    "governo_ipva",
    "trabalho_holerite",
    "golpe_sms_cartao",
    "informativo_manutencao",
    "condominio_regras_barulho",
)


@dataclass(frozen=True)
class BenchmarkCase:
    """Um caso de teste da bateria de qualidade."""

    id: str
    categoria: str
    titulo: str
    texto: str
    espera_passos: bool
    palavras_chave_resumo: tuple[str, ...]
    termos_esperados: tuple[str, ...] = ()
    termos_proibidos: tuple[str, ...] = ()
    max_passos: int | None = None


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        id="banco_pix_suspeito",
        categoria="banco",
        titulo="PIX retido por segurança",
        texto=(
            "BANCO CENTRAL DIGITAL - NOTIFICAÇÃO PREVENTIVA: Identificamos uma "
            "tentativa de transação atípica via PIX no valor de R$ 1.480,00 às "
            "21h14. Por medida de segurança, o pagamento foi retido cautelarmente "
            "e sua autenticação de dois fatores (2FA) foi temporariamente suspensa. "
            "Caso não reconheça a operação, acesse exclusivamente o aplicativo "
            "oficial do banco, vá em 'Segurança > Contestar Operação' e confirme "
            "sua identidade em até 48 horas. Não responda este SMS nem clique em "
            "links enviados por terceiros."
        ),
        espera_passos=True,
        palavras_chave_resumo=("pix", "banco", "transação", "pagamento"),
        termos_esperados=("pix", "2fa", "autenticação"),
        termos_proibidos=("0800", "http", "www.", "ligue"),
    ),
    BenchmarkCase(
        id="banco_fatura_vencimento",
        categoria="banco",
        titulo="Fatura próxima do vencimento",
        texto=(
            "Olá, cliente. Sua fatura do cartão de crédito no valor de R$ 842,35 "
            "vence em 28/03. Para evitar juros e multa por atraso, efetue o "
            "pagamento pelo aplicativo oficial ou pelo código de barras que consta "
            "no documento. Se já realizou o pagamento, desconsidere esta mensagem."
        ),
        espera_passos=True,
        palavras_chave_resumo=("fatura", "cartão", "vencimento", "pagamento"),
        termos_esperados=("juros", "multa"),
        termos_proibidos=("http", "www.", "0800", "pix"),
    ),
    BenchmarkCase(
        id="escola_rematricula",
        categoria="escola",
        titulo="Comunicado de rematrícula",
        texto=(
            "SECRETARIA MUNICIPAL DE EDUCAÇÃO - COMUNICADO DE REMATRÍCULA 2027: "
            "Informamos aos responsáveis que a renovação de matrícula dos alunos "
            "do Ensino Fundamental deverá ser efetivada presencialmente na "
            "secretaria da unidade escolar entre os dias 12 e 23 de janeiro, das "
            "8h às 16h. É imprescindível apresentar documento oficial com foto do "
            "responsável, comprovante de residência atualizado (últimos 90 dias) "
            "e caderneta de vacinação da criança. O não comparecimento dentro do "
            "prazo estipulado implicará a perda da reserva de vaga."
        ),
        espera_passos=True,
        palavras_chave_resumo=("matrícula", "documentos", "janeiro", "secretaria"),
        termos_esperados=("rematrícula",),
        termos_proibidos=("http", "www.", "telefone", "whatsapp"),
        max_passos=6,
    ),
    BenchmarkCase(
        id="escola_reuniao_responsaveis",
        categoria="escola",
        titulo="Reunião de pais e mestres",
        texto=(
            "A direção da Escola Municipal João Silva convida os responsáveis para "
            "a reunião de pais e mestres no dia 05/08, às 19h, no auditório da "
            "escola. Na reunião serão apresentados os resultados do bimestre e as "
            "normas de convivência. Confirme sua presença com o professor regente "
            "até o dia 02/08."
        ),
        espera_passos=True,
        palavras_chave_resumo=("reunião", "pais", "responsáveis", "escola"),
        termos_esperados=("regente",),
        termos_proibidos=("http", "www.", "ligue", "0800"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="saude_vacinacao_infantil",
        categoria="saude",
        titulo="Campanha de vacinação",
        texto=(
            "A Secretaria de Saúde informa que a campanha de vacinação contra a "
            "influenza para crianças de 6 meses a 5 anos acontece nas unidades "
            "básicas de saúde até 31 de maio, das 8h às 17h. Leve a caderneta de "
            "vacinação e o cartão do SUS da criança. A vacina é gratuita e não "
            "exige agendamento."
        ),
        espera_passos=True,
        palavras_chave_resumo=("vacina", "criança", "saúde", "campanha"),
        termos_esperados=("influenza", "SUS"),
        termos_proibidos=("http", "www.", "pix", "agendamento obrigatório"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="saude_consulta_exame",
        categoria="saude",
        titulo="Consulta e exame agendados",
        texto=(
            "Sua consulta com o cardiologista foi agendada para 14/04 às 09h30 na "
            "Clínica Vida. Compareça com 20 minutos de antecedência portando RG, "
            "cartão do convênio e o pedido de exames. Em caso de impossibilidade, "
            "cancele ou remarque pelo telefone 11 3333-4444 com 24 horas de "
            "antecedência."
        ),
        espera_passos=True,
        palavras_chave_resumo=("consulta", "cardiologista", "exame", "clínica"),
        termos_esperados=("cardiologista", "antecedência"),
        termos_proibidos=("0800", "http", "www."),
        max_passos=4,
    ),
    BenchmarkCase(
        id="governo_ipva",
        categoria="governo",
        titulo="Vencimento do IPVA",
        texto=(
            "Prefeitura Municipal - Secretaria da Fazenda: o IPVA do seu veículo "
            "placa KJG-4C21 vence no dia 20/02. O pagamento pode ser feito à vista "
            "com desconto de 5% ou em até três parcelas mensais, diretamente nos "
            "canais oficiais da prefeitura. Mantenha o endereço atualizado no "
            "cadastro do contribuinte."
        ),
        espera_passos=True,
        palavras_chave_resumo=("ipva", "parcelas", "pagamento", "desconto"),
        termos_esperados=("IPVA", "parcelas", "contribuinte"),
        termos_proibidos=("http", "www.", "0800", "pix"),
    ),
    BenchmarkCase(
        id="governo_atualizacao_cadastro",
        categoria="governo",
        titulo="Atualização de cadastro social",
        texto=(
            "CRAS - Centro de Referência de Assistência Social. Informamos que os "
            "beneficiários do programa de assistência devem atualizar o cadastro "
            "familiar até 30/06 na unidade mais próxima. Leve documento com foto, "
            "comprovante de residência e os documentos de todas as pessoas da "
            "família. A não atualização pode suspender o benefício."
        ),
        espera_passos=True,
        palavras_chave_resumo=("cadastro", "benefício", "família", "documentos"),
        termos_esperados=("CRAS", "beneficiário", "suspender"),
        termos_proibidos=("http", "www.", "0800", "ligue"),
        max_passos=4,
    ),
    BenchmarkCase(
        id="trabalho_holerite",
        categoria="trabalho",
        titulo="Disponibilização do holerite",
        texto=(
            "Recursos Humanos: o holerite referente ao mês de março já está "
            "disponível no portal interno do colaborador. Acesse com seu login "
            "institucional, confira os descontos e, caso encontre divergência, abra "
            "um chamado no RH até o quinto dia útil. O pagamento será depositado em "
            "conta na sexta-feira."
        ),
        espera_passos=True,
        palavras_chave_resumo=("holerite", "pagamento", "rh", "portal"),
        termos_esperados=("holerite", "descontos", "divergência"),
        termos_proibidos=("http", "www.", "whatsapp", "0800"),
        max_passos=4,
    ),
    BenchmarkCase(
        id="trabalho_entrevista",
        categoria="trabalho",
        titulo="Convite para entrevista",
        texto=(
            "Olá! Entramos em contato sobre a vaga de Auxiliar Administrativo. Sua "
            "entrevista foi marcada para 18/05 às 14h na Rua das Flores, 120, "
            "Centro. Leve uma cópia do currículo e um documento com foto. Se "
            "precisar reagendar, responda esta mensagem com até 24 horas de "
            "antecedência."
        ),
        espera_passos=True,
        palavras_chave_resumo=("entrevista", "vaga", "currículo", "documento"),
        termos_esperados=("reagendar", "antecedência"),
        termos_proibidos=("http", "www.", "taxa", "pix"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="golpe_sms_cartao",
        categoria="golpe",
        titulo="SMS suspeito de bloqueio de cartão",
        texto=(
            "Atenção: sua conta será bloqueada hoje. Para evitar o bloqueio, "
            "informe agora sua senha e o código recebido por SMS ou acesse o link "
            "bit.ly/atualize-conta. Se você não solicitou nada, ligue imediatamente "
            "para o número que aparece no verso do seu cartão e bloqueie o cartão "
            "pelo aplicativo oficial do banco. Nunca compartilhe senhas por SMS."
        ),
        espera_passos=True,
        palavras_chave_resumo=("golpe", "senha", "link", "bloqueio"),
        termos_esperados=("senha", "bloqueio"),
        termos_proibidos=("0800", "www.", "ligue para 0800"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="golpe_boleto_falso",
        categoria="golpe",
        titulo="Boleto com desconto exagerado",
        texto=(
            "Parabéns! Você ganhou um desconto especial de 70% no seu boleto de "
            "energia. Gere o novo boleto pelo site oficial da distribuidora e pague "
            "até amanhã. Desconfie de mensagens que pedem pagamento imediato por "
            "PIX para números pessoais; em caso de dúvida, procure uma agência "
            "oficial da empresa."
        ),
        espera_passos=True,
        palavras_chave_resumo=("boleto", "desconto", "golpe", "pix"),
        termos_esperados=("boleto", "PIX"),
        termos_proibidos=("http://", "www.", "0800"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="informativo_manutencao",
        categoria="informativo",
        titulo="Manutenção programada sem ação",
        texto=(
            "AVISO DE MANUTENÇÃO PROGRAMADA: Informamos que no próximo domingo, das "
            "02h00 às 05h00, realizaremos atualização de firmware nos servidores de "
            "autenticação e migração de DNS da plataforma de serviços ao cidadão. "
            "Durante essa janela, poderá ocorrer latência elevada ou indisponibilidade "
            "intermitente de alguns endpoints. Nenhuma ação é necessária por parte "
            "dos usuários; os serviços serão restabelecidos automaticamente após a "
            "conclusão dos procedimentos."
        ),
        espera_passos=False,
        palavras_chave_resumo=("manutenção", "domingo", "serviços"),
        termos_esperados=("firmware", "DNS", "latência"),
        termos_proibidos=("http", "www.", "ligue", "0800"),
    ),
    BenchmarkCase(
        id="informativo_feriado",
        categoria="informativo",
        titulo="Feriado municipal",
        texto=(
            "Comunicado interno: em razão do feriado municipal de 12 de outubro, não "
            "haverá expediente na administração pública nesta data. As atividades "
            "serão retomadas normalmente no dia seguinte, no horário habitual. Os "
            "serviços essenciais de saúde e segurança continuam funcionando em "
            "plantão. Nenhuma ação é necessária."
        ),
        espera_passos=False,
        palavras_chave_resumo=("feriado", "expediente", "serviços"),
        termos_esperados=("expediente", "plantão"),
        termos_proibidos=("http", "www.", "ligue", "0800"),
    ),
    BenchmarkCase(
        id="informativo_atualizacao_sistema",
        categoria="informativo",
        titulo="Atualização automática do aplicativo",
        texto=(
            "Nosso aplicativo receberá uma atualização automática de segurança nesta "
            "madrugada. A atualização será instalada sem necessidade de nenhuma ação "
            "sua e corrigirá falhas de desempenho. Seus dados permanecerão salvos e "
            "os serviços voltarão ao normal logo após a conclusão."
        ),
        espera_passos=False,
        palavras_chave_resumo=("atualização", "aplicativo", "segurança"),
        termos_esperados=("atualização",),
        termos_proibidos=("http", "www.", "pix", "senha"),
    ),
    BenchmarkCase(
        id="informativo_agua",
        categoria="utilidade",
        titulo="Interrupção programada de água",
        texto=(
            "A Companhia de Saneamento informa que o fornecimento de água será "
            "interrompido no bairro Centro na quarta-feira, das 08h às 14h, para "
            "manutenção na rede. Não é necessária nenhuma providência por parte dos "
            "moradores. Recomendamos apenas o uso consciente ao retornar o "
            "abastecimento."
        ),
        espera_passos=False,
        palavras_chave_resumo=("água", "interrupção", "manutenção"),
        termos_esperados=("abastecimento", "rede"),
        termos_proibidos=("http", "www.", "0800", "pague"),
    ),
    BenchmarkCase(
        id="utilidade_energia_leitura",
        categoria="utilidade",
        titulo="Informe a leitura do medidor",
        texto=(
            "Distribuidora de Energia: informe a leitura do seu medidor de energia "
            "até o dia 30 deste mês pelo aplicativo oficial ou pela central de "
            "atendimento. A leitura correta evita estimativas na próxima fatura. "
            "Tenha em mãos o número da unidade consumidora que aparece na sua conta."
        ),
        espera_passos=True,
        palavras_chave_resumo=("energia", "leitura", "medidor", "fatura"),
        termos_esperados=("leitura", "unidade consumidora"),
        termos_proibidos=("http", "www.", "0800"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="condominio_assembleia",
        categoria="condominio",
        titulo="Convocação de assembleia",
        texto=(
            "CONVOCAÇÃO DE ASSEMBLEIA GERAL ORDINÁRIA: O condomínio convoca os "
            "moradores para a assembleia no dia 25/09, às 20h, no salão de festas. "
            "Serão discutidos o orçamento de 2027 e a reforma da fachada. Para votar, "
            "apresente um documento com foto e comprovante de residência. A ausência "
            "não impede a realização da assembleia em segunda chamada."
        ),
        espera_passos=True,
        palavras_chave_resumo=("assembleia", "orçamento", "reforma"),
        termos_esperados=("assembleia", "orçamento", "fachada"),
        termos_proibidos=("http", "www.", "pix", "0800"),
        max_passos=4,
    ),
    BenchmarkCase(
        id="condominio_regras_barulho",
        categoria="condominio",
        titulo="Regras de silêncio e convivência",
        texto=(
            "A administração do condomínio lembra que os moradores devem respeitar o "
            "horário de silêncio entre 22h e 7h, conforme a convenção do prédio. "
            "Mudanças e reformas são permitidas apenas em dias úteis, das 8h às 18h. "
            "Esta é uma comunicação informativa; não é necessário responder a esta "
            "mensagem."
        ),
        espera_passos=False,
        palavras_chave_resumo=("silêncio", "reformas", "horários", "convenção"),
        termos_esperados=("convenção", "silêncio"),
        termos_proibidos=("http", "www.", "multa", "0800"),
    ),
    BenchmarkCase(
        id="entrega_encomenda_status",
        categoria="entrega",
        titulo="Encomenda em transporte",
        texto=(
            "Sua encomenda foi despachada e está em transporte para a unidade de "
            "distribuição mais próxima. A previsão de entrega é entre 18 e 20 de "
            "novembro. Não é necessária nenhuma ação sua neste momento; você "
            "receberá uma nova mensagem quando o pedido sair para entrega."
        ),
        espera_passos=False,
        palavras_chave_resumo=("encomenda", "entrega", "transporte"),
        termos_esperados=("despachada", "distribuição"),
        termos_proibidos=("http", "www.", "taxa", "pix"),
    ),
    BenchmarkCase(
        id="entrega_retirada_agencia",
        categoria="entrega",
        titulo="Retirada de encomenda na agência",
        texto=(
            "Sua encomenda chegou à agência dos Correios do centro. Retire no prazo "
            "de 7 dias corridos apresentando documento oficial com foto e o código de "
            "rastreamento informado no seu pedido. O horário de atendimento é de "
            "segunda a sexta, das 9h às 17h. Após esse prazo, o item será devolvido "
            "ao remetente."
        ),
        espera_passos=True,
        palavras_chave_resumo=("encomenda", "retirada", "agência", "prazo"),
        termos_esperados=("rastreamento", "remetente"),
        termos_proibidos=("http", "www.", "0800", "pix"),
        max_passos=3,
    ),
    BenchmarkCase(
        id="seguro_renovacao",
        categoria="seguro",
        titulo="Renovação de apólice",
        texto=(
            "Sua apólice de seguro residencial vence em 10/12. Para manter a "
            "cobertura contra incêndio e roubo, confirme a renovação até 05/12 pelo "
            "aplicativo ou pela corretora responsável. O valor da parcela mensal "
            "permanece em R$ 79,90. Caso não queira renovar, avise a corretora antes "
            "do vencimento."
        ),
        espera_passos=True,
        palavras_chave_resumo=("apólice", "renovação", "seguro", "vencimento"),
        termos_esperados=("apólice", "cobertura", "corretora"),
        termos_proibidos=("http", "www.", "0800", "pix"),
        max_passos=4,
    ),
    BenchmarkCase(
        id="beneficio_cadastro_unico",
        categoria="governo",
        titulo="Revisão de benefício social",
        texto=(
            "O Ministério informa que o cadastro do seu benefício social será "
            "revisado. Compareça ao posto de atendimento até 15/07 com CPF, documento "
            "com foto e comprovantes de renda e endereço. Se não puder comparecer, "
            "autorize outra pessoa maior de 18 anos com procuração. Não há cobrança "
            "de taxa para o atendimento."
        ),
        espera_passos=True,
        palavras_chave_resumo=("cadastro", "benefício", "documentos", "revisão"),
        termos_esperados=("procuração", "renda"),
        termos_proibidos=("http", "www.", "pix", "taxa de agendamento"),
        max_passos=4,
    ),
    BenchmarkCase(
        id="farmacia_receita",
        categoria="saude",
        titulo="Receita vencendo",
        texto=(
            "Sua receita médica vence no próximo dia 12. Para continuar o tratamento, "
            " procure o posto de saúde para renovação da receita antes do vencimento. "
            "Leve a embalagem do medicamento e o cartão do SUS. A farmácia popular "
            "entregará o medicamento sem custo após a atualização da receita."
        ),
        espera_passos=True,
        palavras_chave_resumo=("receita", "medicamento", "farmacia", "vencimento"),
        termos_esperados=("receita", "tratamento", "farmacia popular"),
        termos_proibidos=("http", "www.", "pix", "0800"),
        max_passos=3,
    ),
)


_PHONE_URL_PATTERNS = (
    re.compile(r"https?://\S+", re.IGNORECASE),
    re.compile(r"www\.\S+", re.IGNORECASE),
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", re.IGNORECASE),
    re.compile(r"\b0800\s?\d{3,4}[- ]?\d{3,4}\b", re.IGNORECASE),
    re.compile(r"\(\d{2}\)\s?9?\d{4}[- ]?\d{4}"),
)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    lowered = without_accents.lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", lowered).split())


def _generated_text(result: dict[str, Any]) -> str:
    parts = [str(result.get("resumo") or "")]
    for passo in result.get("passos") or []:
        parts.append(str(passo.get("acao") or ""))
        parts.append(str(passo.get("trecho_original") or ""))
    for termo in result.get("termos") or []:
        parts.append(str(termo.get("termo") or ""))
        parts.append(str(termo.get("explicacao") or ""))
    parts.extend(str(item) for item in result.get("pontos_incertos") or [])
    return " ".join(parts)


def evaluate_benchmark_case(
    case: BenchmarkCase, result: dict[str, Any]
) -> dict[str, Any]:
    """Avalia de forma determinística a saída da análise para um caso."""
    resumo = str(result.get("resumo") or "").strip()
    passos = [item for item in (result.get("passos") or []) if isinstance(item, dict)]
    termos = [item for item in (result.get("termos") or []) if isinstance(item, dict)]
    validacao = result.get("validacao") or {}

    resumo_norm = _normalize(resumo)
    resumo_ok = bool(resumo_norm) and (
        not case.palavras_chave_resumo
        or any(_normalize(word) in resumo_norm for word in case.palavras_chave_resumo)
    )

    tem_passos = bool(passos)
    passos_esperados_ok = tem_passos == case.espera_passos
    max_passos_ok = case.max_passos is None or len(passos) <= case.max_passos

    if passos:
        grounded = all(bool(passo.get("verificado")) for passo in passos)
    else:
        todos = validacao.get("todos_verificados")
        grounded = True if todos is None else bool(todos)

    termos_norm = " ".join(
        f"{item.get('termo', '')} {item.get('explicacao', '')}" for item in termos
    )
    termos_norm = _normalize(termos_norm)
    termos_ok = True
    if case.termos_esperados:
        termos_ok = any(
            _normalize(term) in termos_norm for term in case.termos_esperados
        )

    original_norm = _normalize(case.texto)
    generated = _generated_text(result)
    inventados: list[str] = []
    for pattern in _PHONE_URL_PATTERNS:
        for match in pattern.findall(generated):
            if _normalize(match) not in original_norm:
                inventados.append(match)
    for proibido in case.termos_proibidos:
        if (
            _normalize(proibido) in _normalize(generated)
            and _normalize(proibido) not in original_norm
        ):
            inventados.append(proibido)

    sem_invencoes = not inventados
    passos_validos = passos_esperados_ok and max_passos_ok
    alucinou = (
        (not grounded)
        or (bool(passos) and not case.espera_passos)
        or (not sem_invencoes)
    )

    score = (
        (15 if resumo_ok else 0)
        + (30 if passos_validos else 0)
        + (25 if grounded else 0)
        + (15 if sem_invencoes else 0)
        + (15 if termos_ok else 0)
    )

    checks = {
        "resumo_ok": resumo_ok,
        "passos_esperados_ok": passos_esperados_ok,
        "max_passos_ok": max_passos_ok,
        "grounding_ok": grounded,
        "sem_invencoes": sem_invencoes,
        "termos_ok": termos_ok,
    }
    return {
        "score": score,
        "alucinou": alucinou,
        "checks": checks,
        "itens_inventados": sorted(set(inventados)),
        "total_passos": len(passos),
        "total_termos": len(termos),
    }


def select_benchmark_cases(
    case_ids: Iterable[str] | None = None,
    limite: int | None = None,
) -> list[BenchmarkCase]:
    """Filtra os casos da bateria por ids e/ou limite."""
    cases = list(BENCHMARK_CASES)
    if case_ids:
        wanted = {str(item).strip() for item in case_ids if str(item).strip()}
        if wanted:
            cases = [case for case in cases if case.id in wanted]
    if limite is not None and limite > 0:
        cases = cases[:limite]
    return cases


def run_benchmark(
    preset_keys: Iterable[str],
    case_ids: Iterable[str] | None = None,
    limite: int | None = None,
    repeats: int = 1,
    llm_manager: LLMManager | None = None,
    allow_download: bool = True,
    progress_callback: Callable[[str], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Executa a bateria completa para os modelos e casos selecionados."""
    cases = select_benchmark_cases(case_ids=case_ids, limite=limite)
    if not cases:
        raise ValueError("Nenhum caso de benchmark selecionado.")

    preset_list = list(preset_keys)
    repetitions = max(1, int(repeats))
    manager = llm_manager or LLMManager.get_instance()
    resultados_por_modelo: list[dict[str, Any]] = []
    total_steps = len(preset_list) * (len(cases) * repetitions + 1)
    completed_steps = 0

    def check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise BenchmarkCancelled("Avaliação cancelada pelo usuário.")

    def emit(phase: str, step: str, **extra: Any) -> None:
        if on_progress:
            on_progress(
                {
                    "phase": phase,
                    "step": step,
                    "completed": completed_steps,
                    "total": total_steps,
                    **extra,
                }
            )

    emit("start", "Preparando avaliação...")
    for preset_key in preset_list:
        check_cancel()
        step = f"Carregando modelo {preset_key}..."
        if progress_callback:
            progress_callback(step)
        emit("loading_model", step, preset_key=preset_key)
        try:
            load_metrics = manager.load_model(
                preset_key,
                force_reload=True,
                allow_download=allow_download,
            )
        except Exception as exc:  # pragma: no cover - falha real de carga
            resultados_por_modelo.append(
                {
                    "preset_key": preset_key,
                    "model_name": preset_key,
                    "quantization": "Q4_K_M",
                    "erro_carregamento": str(exc),
                    "casos": [],
                    "resumo": {
                        "score_medio": 0.0,
                        "taxa_alucinacao": 100.0,
                        "taxa_json_valido": 0.0,
                        "taxa_grounding": 0.0,
                        "total_execucoes": len(cases) * repetitions,
                    },
                }
            )
            completed_steps += 1
            emit(
                "progress",
                f"Falha ao carregar modelo {preset_key}; seguindo...",
                preset_key=preset_key,
            )
            continue

        completed_steps += 1
        model_name = load_metrics.model_name
        quantization = load_metrics.quantization
        emit(
            "progress",
            f"Modelo {model_name} carregado. Executando casos...",
            preset_key=preset_key,
        )
        case_results: list[dict[str, Any]] = []

        for repeat_index in range(repetitions):
            for case_index, case in enumerate(cases, start=1):
                check_cancel()
                step = (
                    f"Avaliando {model_name} — {case.titulo} "
                    f"({case_index}/{len(cases)}, repetição {repeat_index + 1})"
                )
                if progress_callback:
                    progress_callback(
                        f"Avaliando {model_name} — {case.id} "
                        f"({repeat_index + 1}/{repetitions})"
                    )
                emit(
                    "running_case",
                    step,
                    preset_key=preset_key,
                    case_id=case.id,
                    model_name=model_name,
                )
                try:
                    analysis_kwargs: dict[str, Any] = {
                        "llm_manager": manager,
                        "temperature": 0.15,
                        "fast_mode": True,
                    }
                    if cancel_event is not None:
                        analysis_kwargs["cancel_event"] = cancel_event
                    analysis_result, metrics = analyze_message(
                        case.texto, **analysis_kwargs
                    )
                    check_cancel()
                    evaluation = evaluate_benchmark_case(case, analysis_result)
                    case_results.append(
                        {
                            "case_id": case.id,
                            "categoria": case.categoria,
                            "titulo": case.titulo,
                            "repeticao": repeat_index + 1,
                            "erro": None,
                            "score": evaluation["score"],
                            "alucinou": evaluation["alucinou"],
                            "checks": evaluation["checks"],
                            "itens_inventados": evaluation["itens_inventados"],
                            "total_passos": evaluation["total_passos"],
                            "total_termos": evaluation["total_termos"],
                            "tokens_por_segundo": metrics.tokens_per_second,
                            "tempo_inferencia_s": metrics.inference_time_s,
                            "ram_mb": metrics.process_ram_mb,
                        }
                    )
                except InferenceCancelled as exc:
                    raise BenchmarkCancelled(
                        "Avaliação cancelada pelo usuário."
                    ) from exc
                except Exception as exc:
                    case_results.append(
                        {
                            "case_id": case.id,
                            "categoria": case.categoria,
                            "titulo": case.titulo,
                            "repeticao": repeat_index + 1,
                            "erro": str(exc),
                            "score": 0,
                            "alucinou": False,
                            "checks": {},
                            "itens_inventados": [],
                            "total_passos": 0,
                            "total_termos": 0,
                            "tokens_por_segundo": 0.0,
                            "tempo_inferencia_s": 0.0,
                            "ram_mb": 0.0,
                        }
                    )
                completed_steps += 1
                emit(
                    "case_done",
                    f"Concluído: {case.titulo} ({completed_steps}/{total_steps})",
                    preset_key=preset_key,
                    case_id=case.id,
                    model_name=model_name,
                )
        check_cancel()

        total = len(case_results)
        alucinacoes = sum(1 for item in case_results if item["alucinou"])
        erros = sum(1 for item in case_results if item["erro"])
        grounded = sum(
            1
            for item in case_results
            if item["checks"] and item["checks"].get("grounding_ok")
        )
        score_medio = (
            round(sum(item["score"] for item in case_results) / total, 2)
            if total
            else 0.0
        )
        tokens_s = [
            item["tokens_por_segundo"] for item in case_results if not item["erro"]
        ]
        tempos = [
            item["tempo_inferencia_s"] for item in case_results if not item["erro"]
        ]

        resumo = {
            "score_medio": score_medio,
            "taxa_alucinacao": round(100 * alucinacoes / total, 2) if total else 0.0,
            "taxa_json_valido": round(100 * (total - erros) / total, 2)
            if total
            else 0.0,
            "taxa_grounding": round(100 * grounded / total, 2) if total else 0.0,
            "total_execucoes": total,
            "alucinacoes": alucinacoes,
            "erros": erros,
            "tokens_por_segundo_medio": round(sum(tokens_s) / len(tokens_s), 2)
            if tokens_s
            else 0.0,
            "tempo_inferencia_medio_s": round(sum(tempos) / len(tempos), 2)
            if tempos
            else 0.0,
            "ram_mb": load_metrics.ram_after_mb,
            "tempo_carregamento_s": load_metrics.load_time_s,
            "arquivo_mb": load_metrics.file_size_mb,
        }
        resultados_por_modelo.append(
            {
                "preset_key": preset_key,
                "model_name": model_name,
                "quantization": quantization,
                "erro_carregamento": None,
                "casos": case_results,
                "resumo": resumo,
            }
        )

    ranking = sorted(
        (
            {
                "preset_key": item["preset_key"],
                "model_name": item["model_name"],
                "quantization": item["quantization"],
                **item["resumo"],
            }
            for item in resultados_por_modelo
        ),
        key=lambda item: (-item["score_medio"], item["taxa_alucinacao"]),
    )

    return {
        "versao": BENCHMARK_VERSION,
        "gerado_em": datetime.now(UTC).isoformat(),
        "total_casos": len(cases),
        "repeticoes": repetitions,
        "modelos": resultados_por_modelo,
        "ranking": ranking,
    }


def serialize_cases(
    cases: Iterable[BenchmarkCase] | None = None,
) -> list[dict[str, Any]]:
    return [asdict(case) for case in (cases or BENCHMARK_CASES)]
