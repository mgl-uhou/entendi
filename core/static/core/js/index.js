const EXEMPLOS_MAP = (() => {
    const el = document.getElementById("exemplos-data");
    if (!el) return {};
    const items = JSON.parse(el.textContent);
    const map = {};
    for (const item of items) {
        map[item.id] = item.texto;
    }
    return map;
})();

function preencherExemplo(id) {
    const textarea = document.getElementById("mensagem");
    if (textarea && EXEMPLOS_MAP[id]) {
        textarea.value = EXEMPLOS_MAP[id];
        textarea.focus();
    }
}

function limparMensagem() {
    const textarea = document.getElementById("mensagem");
    if (textarea) {
        textarea.value = "";
        textarea.focus();
    }
}
