(function () {
    document.addEventListener('click', function (event) {
        const toggle = event.target.closest('.sidebar-toggle');
        if (!toggle) return;

        event.preventDefault();
        event.stopImmediatePropagation();

        const sidebar = document.getElementById('proofpilotSidebar');
        const backdrop = document.getElementById('sidebarBackdrop');
        if (!sidebar) return;

        if (window.matchMedia('(min-width: 761px)').matches) {
            const expanded = sidebar.classList.toggle('desktop-expanded');
            toggle.setAttribute('aria-expanded', String(expanded));
            toggle.setAttribute('aria-label', expanded ? 'Collapse navigation' : 'Expand navigation');
        } else {
            const expanded = sidebar.classList.toggle('open');
            if (backdrop) backdrop.classList.toggle('open', expanded);
            toggle.setAttribute('aria-expanded', String(expanded));
            toggle.setAttribute('aria-label', expanded ? 'Close navigation' : 'Open navigation');
        }
    }, true);

    document.addEventListener('keydown', function (event) {
        if (event.key !== 'Escape') return;
        const sidebar = document.getElementById('proofpilotSidebar');
        const backdrop = document.getElementById('sidebarBackdrop');
        const toggle = document.getElementById('sidebarToggle');
        if (!sidebar) return;

        sidebar.classList.remove('desktop-expanded', 'open');
        if (backdrop) backdrop.classList.remove('open');
        if (toggle) {
            toggle.setAttribute('aria-expanded', 'false');
            toggle.setAttribute('aria-label', 'Open navigation');
        }
    });
})();
