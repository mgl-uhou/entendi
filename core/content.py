"""Conteúdos fixos exibidos na interface do modo usuário."""

from __future__ import annotations

EXEMPLOS_MENSAGENS: list[dict[str, str]] = [
    {
        "id": "banco",
        "titulo": "Aviso Bancário",
        "descricao": "Contestação de compra e prazo pelo aplicativo",
        "texto": (
            "BANCO CENTRAL DIGITAL - NOTIFICAÇÃO PREVENTIVA: Identificamos uma "
            "tentativa de transação atípica via PIX no valor de R$ 1.480,00 às "
            "21h14. Por medida de segurança, o pagamento foi retido cautelarmente "
            "e sua autenticação de dois fatores (2FA) foi temporariamente suspensa. "
            "Caso não reconheça a operação, acesse exclusivamente o aplicativo "
            "oficial do banco, vá em 'Segurança > Contestar Operação' e confirme "
            "sua identidade em até 48 horas. Não responda este SMS nem clique em "
            "links enviados por terceiros."
        ),
    },
    {
        "id": "escola",
        "titulo": "Comunicado Escolar",
        "descricao": "Rematrícula com documentos e prazo na secretaria",
        "texto": (
            "SECRETARIA MUNICIPAL DE EDUCAÇÃO - COMUNICADO DE REMATRÍCULA 2027: "
            "Informamos aos responsáveis que a renovação de matrícula dos alunos "
            "do Ensino Fundamental deverá ser efetivada presencialmente na "
            "secretaria da unidade escolar entre os dias 12 e 23 de janeiro, das "
            "8h às 16h. É imprescindível apresentar documento oficial com foto do "
            "responsável, comprovante de residência atualizado (últimos 90 dias) "
            "e caderneta de vacinação da criança. O não comparecimento dentro do "
            "prazo estipulado implicará a perda da reserva de vaga."
        ),
    },
    {
        "id": "tecnico",
        "titulo": "Informativo Técnico",
        "descricao": "Termos técnicos sem nenhuma ação obrigatória",
        "texto": (
            "AVISO DE MANUTENÇÃO PROGRAMADA: Informamos que no próximo domingo, das "
            "02h00 às 05h00, realizaremos atualização de firmware nos servidores de "
            "autenticação e migração de DNS da plataforma de serviços ao cidadão. "
            "Durante essa janela, poderá ocorrer latência elevada ou indisponibilidade "
            "intermitente de alguns endpoints. Nenhuma ação é necessária por parte "
            "dos usuários; os serviços serão restabelecidos automaticamente após a "
            "conclusão dos procedimentos."
        ),
    },
]
