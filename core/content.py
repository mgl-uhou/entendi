"""Conteúdos fixos exibidos na interface do modo usuário."""

from __future__ import annotations

EXEMPLOS_MENSAGENS: list[dict[str, str]] = [
    {
        "id": "banco",
        "titulo": "Aviso Bancário",
        "descricao": "Contestação de compra e prazo pelo aplicativo",
        "icone": "banknote",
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
        "icone": "graduation-cap",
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
        "icone": "file-text",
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
    {
        "id": "golpe_sms",
        "titulo": "SMS de Golpe",
        "descricao": "Ameaça de bloqueio pedindo senha e link",
        "icone": "circle-alert",
        "texto": (
            "ATENÇÃO: sua conta será bloqueada hoje. Para evitar o bloqueio, "
            "informe agora sua senha e o código recebido por SMS ou acesse o link "
            "bit.ly/atualize-conta. Nunca compartilhe senhas por SMS."
        ),
    },
    {
        "id": "golpe_boleto",
        "titulo": "Boleto Falso",
        "descricao": "Desconto exagerado com pagamento por PIX pessoal",
        "icone": "receipt",
        "texto": (
            "Parabéns! Você ganhou um desconto especial de 70% no seu boleto de "
            "energia. Gere o novo boleto pelo site oficial da distribuidora e pague "
            "até amanhã. Desconfie de mensagens que pedem pagamento imediato por "
            "PIX para números pessoais; em caso de dúvida, procure uma agência "
            "oficial da empresa."
        ),
    },
    {
        "id": "golpe_pix",
        "titulo": "Golpe do PIX",
        "descricao": "Comprovante falso e pedido urgente de devolução",
        "icone": "wallet",
        "texto": (
            "Oi, sou o novo inquilino. Fiz um PIX de R$ 950,00 para você por engano, "
            "segue o comprovante. Preciso que devolva agora para outra chave PIX "
            "porque o meu banco está bloqueado. Se não devolver hoje vou perder a "
            "reserva do imóvel."
        ),
    },
    {
        "id": "privacidade_dados",
        "titulo": "Pedido de Dados",
        "descricao": "Pede CPF, senha e foto de documento pelo WhatsApp",
        "icone": "shield",
        "texto": (
            "Setor de cadastro: para atualizar seu benefício, envie pelo WhatsApp "
            "uma foto do RG, CPF, comprovante de residência, selfie segurando o "
            "documento e sua senha do aplicativo. Sua análise será liberada em 10 "
            "minutos após o envio."
        ),
    },
    {
        "id": "entrega_taxa",
        "titulo": "Entrega com Taxa",
        "descricao": "Encomenda retida pedindo pagamento urgente",
        "icone": "package",
        "texto": (
            "Sua encomenda está retida na alfândega. Para liberar a entrega, pague "
            "uma taxa de R$ 27,90 pelo link encurtado informado nesta mensagem em "
            "até 24 horas. Após o pagamento, a entrega será realizada em até 2 dias."
        ),
    },
    {
        "id": "saude_consulta",
        "titulo": "Consulta e Exame",
        "descricao": "Agendamento com data, documentos e telefone oficial",
        "icone": "heart-pulse",
        "texto": (
            "Sua consulta com o cardiologista foi agendada para 14/04 às 09h30 na "
            "Clínica Vida. Compareça com 20 minutos de antecedência portando RG, "
            "cartão do convênio e o pedido de exames. Em caso de impossibilidade, "
            "cancele ou remarque pelo telefone 11 3333-4444 com 24 horas de "
            "antecedência."
        ),
    },
    {
        "id": "governo_cadastro",
        "titulo": "Atualização de Cadastro",
        "descricao": "Benefício social com prazo e documentos",
        "icone": "landmark",
        "texto": (
            "CRAS - Centro de Referência de Assistência Social. Informamos que os "
            "beneficiários do programa de assistência devem atualizar o cadastro "
            "familiar até 30/06 na unidade mais próxima. Leve documento com foto, "
            "comprovante de residência e os documentos de todas as pessoas da "
            "família. A não atualização pode suspender o benefício."
        ),
    },
]
