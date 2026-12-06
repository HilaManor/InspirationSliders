// Shared playback for the two independent, image-based magnitude explorers.
window.initializeMagnitudePlayback = (root, strength, update, autoplay = true) => {
    const control = strength.closest('.teaser-control');
    control.classList.add('teaser-magnitude-control');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'explorer-autoplay';
    button.innerHTML = '<span class="explorer-play-icon" aria-hidden="true"></span>'
        + '<span class="explorer-pause-icon" aria-hidden="true"></span>';
    control.append(button);
    let playing = false;
    let direction = 1;
    let timer = null;
    let generation = 0;

    function schedule(token) {
        const delay = Number(strength.value) >= Number(strength.max) ? 500 : 120;
        timer = setTimeout(async () => {
            if (!playing || token !== generation) return;
            // Keep playback from fetching images while the tab or explorer is offscreen.
            const bounds = root.getBoundingClientRect();
            if (!document.hidden && bounds.bottom > 0 && bounds.top < window.innerHeight) {
                const current = Number(strength.value);
                const minimum = Number(strength.min);
                const maximum = Number(strength.max);
                if (current >= maximum) direction = -1;
                else if (current <= minimum) direction = 1;
                strength.value = Math.max(minimum, Math.min(maximum, current + direction));
                // Wait for decoding so slower connections still display each selected frame.
                await update();
            }
            if (playing && token === generation) schedule(token);
        }, delay);
    }

    function setPlaying(active) {
        playing = active;
        generation += 1;
        clearTimeout(timer);
        button.setAttribute('aria-pressed', String(active));
        const label = `${active ? 'Pause' : 'Start'} inspiration magnitude auto-play`;
        button.setAttribute('aria-label', label);
        button.title = label;
        if (active) schedule(generation);
    }

    button.addEventListener('click', () => setPlaying(!playing));
    strength.addEventListener('input', () => setPlaying(false));
    setPlaying(autoplay && !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
};
