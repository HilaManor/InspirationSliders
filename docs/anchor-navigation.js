// A restored URL should land immediately; subsequent anchor clicks can scroll smoothly.
(() => {
    if (!location.hash) return;
    const initialHash = location.hash;
    const style = document.createElement('style');
    style.textContent = ':root { scroll-behavior: auto !important; }';
    document.head.append(style);
    let interacted = false;
    const cancel = () => { interacted = true; };
    for (const event of ['pointerdown', 'wheel', 'touchstart', 'keydown']) {
        window.addEventListener(event, cancel, {once: true, passive: true});
    }

    window.addEventListener('load', async () => {
        if (document.fonts) await document.fonts.ready;
        requestAnimationFrame(() => {
            if (!interacted && location.hash === initialHash) {
                try {
                    const target = document.getElementById(decodeURIComponent(initialHash.slice(1)));
                    if (target) target.scrollIntoView({behavior: 'instant'});
                } catch (error) {
                    // A malformed fragment should leave normal browser navigation intact.
                }
            }
            requestAnimationFrame(() => {
                style.remove();
                for (const event of ['pointerdown', 'wheel', 'touchstart', 'keydown']) {
                    window.removeEventListener(event, cancel);
                }
            });
        });
    }, {once: true});
})();
