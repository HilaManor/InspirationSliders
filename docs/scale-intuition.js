(() => {
    const root = document.querySelector('.scale-intuition');
    if (!root) return;

    const reference = root.querySelector('#scale-reference');
    const cutoff = root.querySelector('#scale-cutoff');
    const sourceLine = root.querySelector('.scale-source-line');
    const inspirationLine = root.querySelector('.scale-inspiration-line');
    const marker = root.querySelector('.scale-cutoff-marker');
    const description = root.querySelector('#scale-plot-description');
    const autoplay = root.querySelector('.scale-autoplay');
    let playing = false;
    let frame = null;
    let previousTime = null;
    let elapsed = 0;

    function update() {
        cutoff.value = Math.max(20, Number(cutoff.value));
        const cutoffScale = Number(cutoff.value);
        const inspiration = Number(reference.value) / 100;
        const boundary = cutoffScale / 100;
        const transitionWidth = Math.min(0.06, boundary);
        const source = [];
        const inspired = [];
        // Include transition endpoints explicitly, even when they fall between samples.
        const positions = new Set([0, 1, boundary, Math.max(0, boundary - transitionWidth)]);
        for (let i = 0; i <= 400; i += 1) positions.add(i / 400);
        [...positions].sort((a, b) => a - b).forEach((position, index) => {
            let retained = 1;
            if (boundary === 0) retained = 0;
            else if (boundary < 1) {
                const t = Math.max(0, Math.min(1, (position - boundary + transitionWidth) / transitionWidth));
                retained = 1 - t * t * (3 - 2 * t);
            }
            const purple = inspiration * retained;
            const x = 80 + position * 580;
            const command = index === 0 ? 'M' : 'L';
            inspired.push(`${command} ${x.toFixed(2)} ${(305 - purple * 250).toFixed(2)}`);
            source.push(`${command} ${x.toFixed(2)} ${(55 + purple * 250).toFixed(2)}`);
        });
        sourceLine.setAttribute('d', source.join(' '));
        inspirationLine.setAttribute('d', inspired.join(' '));
        // Separate coincident curves with dashes so both colors remain visible at 50%.
        sourceLine.style.strokeDasharray = inspiration === 0.5 ? '9 9' : 'none';
        const markerX = 80 + boundary * 580;
        marker.setAttribute('d', `M ${markerX} 55 V 305`);
        marker.toggleAttribute('hidden', boundary === 0 || boundary === 1);
        for (const input of [reference, cutoff]) {
            const value = input === cutoff ? cutoffScale : Number(input.value);
            root.querySelector(`output[for="${input.id}"]`).textContent = `${value}%`;
            input.style.setProperty('--range-progress', `${input.value}%`);
            input.setAttribute('aria-valuetext', `${value} percent${input === cutoff ? ' cutoff scale' : ''}`);
        }
        description.textContent = `Reference inspiration is ${reference.value} percent. Cutoff scale is ${cutoffScale} `
            + 'percent. Below the cutoff, purple shows inspiration and orange shows the complementary source '
            + 'contribution. Above the cutoff, source contributes 100 percent and inspiration contributes zero.';
    }

    function animate(time) {
        if (!playing) return;
        if (previousTime !== null) elapsed += Math.min(time - previousTime, 100);
        previousTime = time;
        reference.value = Math.round(50 + 50 * Math.sin(elapsed * 2 * Math.PI / 3000));
        cutoff.value = Math.round(60 + 40 * Math.cos(elapsed * 2 * Math.PI / 12000));
        update();
        frame = requestAnimationFrame(animate);
    }

    function setPlaying(active) {
        playing = active;
        autoplay.setAttribute('aria-pressed', String(active));
        const label = active ? 'Pause auto-play' : 'Start auto-play';
        autoplay.setAttribute('aria-label', label);
        autoplay.setAttribute('title', label);
        cancelAnimationFrame(frame);
        previousTime = null;
        if (active) frame = requestAnimationFrame(animate);
    }

    for (const input of [reference, cutoff]) {
        input.addEventListener('input', () => {
            setPlaying(false);
            update();
        });
    }
    autoplay.addEventListener('click', () => setPlaying(!playing));
    document.addEventListener('visibilitychange', () => { previousTime = null; });
    update();
    root.querySelector('.scale-intuition-controls').hidden = false;
    autoplay.hidden = false;
    setPlaying(!window.matchMedia('(prefers-reduced-motion: reduce)').matches);
})();
