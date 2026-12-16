/* Entendi — interações da interface (tema, abas, diálogos, HTMX e skeleton). */

(function () {
    "use strict";

    const root = document.documentElement;
    const liveRegion = document.getElementById("global-live");

    function announce(message) {
        if (!liveRegion) return;
        liveRegion.textContent = "";
        window.setTimeout(() => {
            liveRegion.textContent = message;
        }, 30);
    }

    /* ---------------- Tema claro / escuro ---------------- */
    const themeButton = document.getElementById("btn-theme");

    function applyTheme(theme) {
        const resolved = theme === "light" ? "light" : "dark";
        root.dataset.theme = resolved;
        if (themeButton) {
            themeButton.setAttribute(
                "aria-label",
                resolved === "dark"
                    ? "Alternar para tema claro"
                    : "Alternar para tema escuro"
            );
        }
    }

    if (themeButton) {
        applyTheme(root.dataset.theme || "dark");
        themeButton.addEventListener("click", () => {
            const next = root.dataset.theme === "dark" ? "light" : "dark";
            localStorage.setItem("entendi-theme", next);
            applyTheme(next);
        });
    }

    /* ---------------- Abas de modo ---------------- */
    const tabButtons = Array.from(document.querySelectorAll("[data-tab-target]"));
    const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));

    function activateTab(name, updateHash) {
        const exists = tabButtons.some(
            (button) => button.dataset.tabTarget === name
        );
        const target = exists ? name : "usuario";
        tabButtons.forEach((button) => {
            const active = button.dataset.tabTarget === target;
            button.classList.toggle("is-active", active);
            button.setAttribute("aria-selected", active ? "true" : "false");
            button.tabIndex = active ? 0 : -1;
        });
        tabPanels.forEach((panel) => {
            panel.classList.toggle("hidden", panel.id !== `tab-panel-${target}`);
        });
        if (updateHash) {
            history.replaceState(null, "", `#${target}`);
        }
    }

    tabButtons.forEach((button) => {
        button.addEventListener("click", () =>
            activateTab(button.dataset.tabTarget, true)
        );
        button.addEventListener("keydown", (event) => {
            if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
            event.preventDefault();
            const index = tabButtons.indexOf(button);
            const delta = event.key === "ArrowRight" ? 1 : -1;
            const next =
                tabButtons[(index + delta + tabButtons.length) % tabButtons.length];
            next.focus();
            activateTab(next.dataset.tabTarget, true);
        });
    });

    if (window.location.hash) {
        const initial = window.location.hash.replace("#", "");
        if (["usuario", "tecnico", "avaliacao"].includes(initial)) {
            activateTab(initial, false);
        }
    }

    /* ---------------- Exemplos e contador de caracteres ---------------- */
    let exemplosMap = {};
    try {
        const dataElement = document.getElementById("exemplos-data");
        if (dataElement) {
            const items = JSON.parse(dataElement.textContent);
            for (const item of items) {
                exemplosMap[item.id] = item.texto;
            }
        }
    } catch (error) {
        exemplosMap = {};
    }

    const textarea = document.getElementById("mensagem");
    const charCount = document.getElementById("char-count");

    function updateCharCount() {
        if (!textarea || !charCount) return;
        const total = textarea.value.length;
        charCount.textContent = `${total} caractere${total === 1 ? "" : "s"}`;
    }

    window.preencherExemplo = function (id) {
        if (textarea && exemplosMap[id]) {
            textarea.value = exemplosMap[id];
            updateCharCount();
            textarea.focus();
            textarea.dispatchEvent(new Event("input", { bubbles: true }));
        }
    };

    window.limparMensagem = function () {
        if (!textarea) return;
        textarea.value = "";
        updateCharCount();
        textarea.focus();
    };

    if (textarea) {
        textarea.addEventListener("input", updateCharCount);
        updateCharCount();
    }

    /* ---------------- Diálogos ---------------- */
    function openDialog(dialog) {
        if (!dialog) return;
        if (typeof dialog.showModal === "function") {
            if (!dialog.open) dialog.showModal();
        } else {
            dialog.setAttribute("open", "");
        }
    }

    function closeDialog(dialog) {
        if (!dialog) return;
        if (typeof dialog.close === "function") {
            if (dialog.open) dialog.close();
        } else {
            dialog.removeAttribute("open");
        }
    }

    document.querySelectorAll("dialog").forEach((dialog) => {
        dialog.addEventListener("click", (event) => {
            if (event.target === dialog) closeDialog(dialog);
        });
        dialog.querySelectorAll("[data-close-dialog]").forEach((button) => {
            button.addEventListener("click", () => closeDialog(dialog));
        });
    });

    const modelDialog = document.getElementById("model-dialog");
    document
        .querySelectorAll("#btn-open-model, [data-open-model-dialog]")
        .forEach((button) => {
            button.addEventListener("click", () => openDialog(modelDialog));
        });

    const confirmDialog = document.getElementById("confirm-dialog");
    const confirmTitle = document.getElementById("confirm-title");
    const confirmMessage = document.getElementById("confirm-message");
    const confirmOk = document.getElementById("confirm-ok");
    const confirmCancel = document.getElementById("confirm-cancel");
    const confirmIcon = document.getElementById("confirm-icon");
    let confirmResolver = null;

    function askConfirm(options) {
        return new Promise((resolve) => {
            if (!confirmDialog) {
                resolve(window.confirm(options.message || "Confirmar ação?"));
                return;
            }
            confirmResolver = resolve;
            confirmTitle.textContent = options.title || "Confirmar ação";
            confirmMessage.textContent = options.message || "";
            confirmOk.textContent = options.okText || "Confirmar";
            confirmCancel.textContent = options.cancelText || "Cancelar";
            const isDanger = Boolean(options.danger);
            confirmOk.classList.toggle("btn-danger", isDanger);
            confirmOk.classList.toggle("btn-primary", !isDanger);
            confirmIcon.classList.toggle("is-danger", isDanger);
            confirmIcon.innerHTML = `<span class="icon ${
                isDanger ? "icon-trash-2" : "icon-triangle-alert"
            }" aria-hidden="true"></span>`;
            openDialog(confirmDialog);
            confirmCancel.focus();
        });
    }

    function settleConfirm(value) {
        if (!confirmResolver) return;
        const resolver = confirmResolver;
        confirmResolver = null;
        closeDialog(confirmDialog);
        resolver(value);
    }

    if (confirmDialog) {
        confirmOk.addEventListener("click", () => settleConfirm(true));
        confirmCancel.addEventListener("click", () => settleConfirm(false));
        confirmDialog.addEventListener("close", () => settleConfirm(false));
        confirmDialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            settleConfirm(false);
        });
    }

    /* ---------------- Toasts ---------------- */
    const toastContainer = document.createElement("div");
    toastContainer.className = "toast-container";
    toastContainer.setAttribute("aria-live", "polite");
    document.body.appendChild(toastContainer);

    function showToast(message, type) {
        if (!message) return;
        const toast = document.createElement("div");
        toast.className = `toast toast-${type || "info"}`;
        toast.innerHTML = `<span class="icon ${
            type === "danger" ? "icon-circle-alert" : "icon-circle-check"
        }" aria-hidden="true"></span><span></span>`;
        toast.querySelector("span:last-child").textContent = message;
        toastContainer.appendChild(toast);
        window.setTimeout(() => {
            toast.classList.add("is-leaving");
            window.setTimeout(() => toast.remove(), 300);
        }, 6500);
    }

    /* ---------------- HTMX: diálogo de confirmação customizado ---------------- */
    document.body.addEventListener("htmx:confirm", (event) => {
        const element = event.target;
        if (!element || !element.hasAttribute("data-confirm-title")) return;
        event.preventDefault();

        let message = element.getAttribute("data-confirm-message") || "";

        if (element.id === "form-modelos") {
            const selected = element.querySelector(
                'input[name="preset_key"]:checked'
            );
            if (selected) {
                const name = selected.dataset.modelName || "modelo";
                const size = selected.dataset.modelSize || "?";
                const ram = selected.dataset.modelRam || "?";
                const cached = selected.dataset.modelCached === "true";
                message = cached
                    ? `O modelo ${name} já está em cache local. Ele será alocado na RAM (~${ram}) e substituirá qualquer modelo carregado agora.`
                    : `O modelo ${name} ainda não está em cache. Serão baixados cerca de ${size} MB do Hugging Face e alocados ~${ram} de RAM. O download e o uso de memória só acontecem após sua confirmação.`;
            }
        }

        if (element.id === "form-benchmark") {
            const selected = element.querySelectorAll(
                'input[name="preset_keys"]:checked'
            );
            if (selected.length === 0) {
                showToast(
                    "Selecione pelo menos um modelo para executar a avaliação.",
                    "danger"
                );
                return;
            }
        }

        askConfirm({
            title: element.getAttribute("data-confirm-title"),
            message,
            okText: element.getAttribute("data-confirm-ok"),
            danger: element.getAttribute("data-confirm-danger") === "true",
        }).then((confirmed) => {
            if (confirmed) {
                event.detail.issueRequest(true);
            }
        });
    });

    /* ---------------- Loading: skeleton + mensagens em etapas ---------------- */
    const stagedTimers = new WeakMap();

    function startStagedLoading(container) {
        if (!container) return;
        const title = container.querySelector("[data-loading-title]");
        if (!title) return;
        let messages = [];
        try {
            messages = JSON.parse(title.dataset.stageMessages || "[]");
        } catch (error) {
            messages = [];
        }
        if (!messages.length) return;
        clearInterval(stagedTimers.get(container));
        let index = 0;
        const original = title.textContent;
        title.dataset.originalText = original;
        title.textContent = messages[0];
        announce(messages[0]);
        const timer = window.setInterval(() => {
            index = (index + 1) % messages.length;
            title.textContent = messages[index];
            announce(messages[index]);
        }, 2600);
        stagedTimers.set(container, timer);
    }

    function stopStagedLoading(container) {
        if (!container) return;
        const timer = stagedTimers.get(container);
        if (timer) {
            clearInterval(timer);
            stagedTimers.delete(container);
        }
        const title = container.querySelector("[data-loading-title]");
        if (title && title.dataset.originalText) {
            title.textContent = title.dataset.originalText;
            delete title.dataset.originalText;
        }
    }

    function skeletonConfig(element) {
        if (!element) return null;
        if (element.id === "form-analise") {
            return {
                targetSelector: "#resultado-analise",
                templateSelector: "#tpl-skeleton-analysis",
            };
        }
        const form = element.closest ? element.closest("form") : null;
        const source = form || element;
        const targetSelector = source.dataset
            ? source.dataset.skeletonTarget
            : null;
        const templateSelector = source.dataset
            ? source.dataset.skeletonTemplate
            : null;
        if (!targetSelector || !templateSelector) return null;
        return { targetSelector, templateSelector };
    }

    document.body.addEventListener("htmx:beforeRequest", (event) => {
        const element = event.detail.elt;
        const source =
            element.closest && element.closest("form") ? element.closest("form") : element;

        if (
            source &&
            source.id === "form-analise" &&
            source.dataset.modelConfirmed !== "true"
        ) {
            const modelLoaded = Boolean(
                document.querySelector("#header-model-slot .status-dot-on")
            );
            if (!modelLoaded) {
                event.preventDefault();
                const modelName =
                    (
                        document.querySelector("#header-model-slot .model-pill-name") ||
                        { textContent: "modelo selecionado" }
                    ).textContent.trim() || "modelo selecionado";
                askConfirm({
                    title: "Carregar o modelo na RAM para analisar?",
                    message: `Nenhum modelo está carregado agora. Ao analisar, o modelo ${modelName} será alocado na memória RAM do computador. Nada será baixado da internet sem sua confirmação no botão “Alterar”.`,
                    okText: "Carregar e analisar",
                }).then((confirmed) => {
                    if (!confirmed) return;
                    source.dataset.modelConfirmed = "true";
                    source.requestSubmit();
                });
                return;
            }
        }

        const config = skeletonConfig(element);
        if (config) {
            const target = document.querySelector(config.targetSelector);
            const template = document.querySelector(config.templateSelector);
            if (target && template) {
                if (!target.dataset.loading) {
                    target.dataset.previousHtml = target.innerHTML;
                    target.dataset.loading = "true";
                    target.innerHTML = template.innerHTML;
                    target.setAttribute("aria-busy", "true");
                }
            }
        }
        const indicatorSelector =
            source && source.getAttribute
                ? source.getAttribute("hx-indicator")
                : null;
        const indicator = indicatorSelector
            ? document.querySelector(indicatorSelector)
            : null;
        startStagedLoading(indicator);
    });

    document.body.addEventListener("htmx:afterSwap", (event) => {
        const target = event.detail.target;
        if (target) {
            target.setAttribute("aria-busy", "false");
            delete target.dataset.previousHtml;
            delete target.dataset.loading;
        }
        const element = event.detail.elt;
        if (element && element.id === "form-modelos") {
            const feedback = document.querySelector("#painel-modelo .alert");
            if (feedback) {
                showToast(
                    feedback.textContent.trim(),
                    feedback.classList.contains("alert-danger")
                        ? "danger"
                        : "success"
                );
            }
            closeDialog(modelDialog);
        }
    });

    document.body.addEventListener("htmx:afterRequest", (event) => {
        const element = event.detail.elt;
        const source =
            element.closest && element.closest("form") ? element.closest("form") : element;
        const indicatorSelector =
            source && source.getAttribute
                ? source.getAttribute("hx-indicator")
                : null;
        const indicator = indicatorSelector
            ? document.querySelector(indicatorSelector)
            : null;
        stopStagedLoading(indicator);

        const config = skeletonConfig(element);
        if (config && !event.detail.successful) {
            const target = document.querySelector(config.targetSelector);
            if (target && target.dataset.previousHtml) {
                target.innerHTML = target.dataset.previousHtml;
                target.setAttribute("aria-busy", "false");
                delete target.dataset.previousHtml;
                delete target.dataset.loading;
            }
            showToast(
                "Não foi possível concluir a solicitação. Verifique a conexão e tente novamente.",
                "danger"
            );
        }

        const target = config
            ? document.querySelector(config.targetSelector)
            : null;
        if (target) {
            target.setAttribute("aria-busy", "false");
        }
        if (source && source.id === "form-analise") {
            delete source.dataset.modelConfirmed;
        }
    });

    document.body.addEventListener("htmx:responseError", () => {
        showToast("Erro de resposta do servidor local.", "danger");
    });

    document.body.addEventListener("htmx:sendError", () => {
        showToast("Não foi possível falar com o servidor local.", "danger");
    });
})();
