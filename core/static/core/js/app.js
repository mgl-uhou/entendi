function switchTab(tabName) {
    const panelUsuario = document.getElementById("tab-panel-usuario");
    const panelTecnico = document.getElementById("tab-panel-tecnico");
    const btnUsuario = document.getElementById("tab-btn-usuario");
    const btnTecnico = document.getElementById("tab-btn-tecnico");

    const activeClasses = ["bg-sky-800", "text-white", "shadow-sm"];
    const inactiveClasses = ["text-slate-800", "hover:bg-slate-200"];

    if (tabName === "tecnico") {
        panelUsuario.classList.add("hidden");
        panelTecnico.classList.remove("hidden");
        btnUsuario.setAttribute("aria-selected", "false");
        btnTecnico.setAttribute("aria-selected", "true");

        btnTecnico.classList.add(...activeClasses);
        btnTecnico.classList.remove(...inactiveClasses);
        btnUsuario.classList.remove(...activeClasses);
        btnUsuario.classList.add(...inactiveClasses);
    } else {
        panelTecnico.classList.add("hidden");
        panelUsuario.classList.remove("hidden");
        btnTecnico.setAttribute("aria-selected", "false");
        btnUsuario.setAttribute("aria-selected", "true");

        btnUsuario.classList.add(...activeClasses);
        btnUsuario.classList.remove(...inactiveClasses);
        btnTecnico.classList.remove(...activeClasses);
        btnTecnico.classList.add(...inactiveClasses);
    }
}
