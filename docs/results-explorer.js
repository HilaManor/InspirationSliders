// Independent appendix explorer; the upper teaser keeps its original behavior.
(() => {
    const root = document.getElementById('results-explorer');
    if (!root) return;

    async function initialize() {
        const status = root.querySelector('#results-status');
        const strength = root.querySelector('#results-strength');
        const scale = root.querySelector('#results-scale');
        const result = root.querySelector('#results-result');
        const imageIds = ['#results-source', '#results-reference', '#results-result'];
        const decoded = new Map();
        const warmed = new Set();
        let selected = 0;
        let revision = 0;
        let loadingTimer = null;

        function decode(src) {
            if (!decoded.has(src)) {
                const image = new Image();
                image.src = src;
                const promise = image.decode().catch(error => {
                    decoded.delete(src);
                    throw error;
                });
                decoded.set(src, promise);
            }
            return decoded.get(src);
        }

        try {
            const response = await fetch('resources/results-explorer/manifest.json');
            if (!response.ok) throw new Error('Manifest unavailable');
            const examples = await response.json();
            const buttons = examples.map((example, index) => {
                const button = root.querySelectorAll('.teaser-examples button')[index];
                button.disabled = false;
                button.addEventListener('click', () => { selected = index; update(); });
                return button;
            });
            async function update() {
                const token = ++revision;
                const example = examples[selected];
                strength.max = example.strengths.length - 1;
                const strengthIndex = Math.min(Number(strength.value), Number(strength.max));
                const scaleIndex = Number(scale.max) - Number(scale.value);
                const scaleName = ['Fine', 'Medium', 'Coarse'][scaleIndex];
                const magnitude = example.strengths[strengthIndex];
                buttons.forEach((button, index) => button.setAttribute('aria-pressed', index === selected));
                strength.setAttribute('aria-valuetext', `${Math.round(magnitude * 100)} percent inspiration`);
                scale.setAttribute('aria-valuetext', scaleName);
                for (const input of [strength, scale]) {
                    input.style.setProperty('--range-progress', `${100 * input.value / input.max}%`);
                }
                clearTimeout(loadingTimer);
                status.textContent = '';
                loadingTimer = setTimeout(() => {
                    if (token === revision) status.textContent = 'Loading result…';
                }, 500);
                result.setAttribute('aria-busy', 'true');
                const paths = [example.image_a, example.image_b, example.results[scaleIndex][strengthIndex]];
                try {
                    await Promise.all(paths.map(decode));
                    if (token !== revision) return;
                    imageIds.forEach((id, index) => {
                        const image = root.querySelector(id);
                        image.src = paths[index];
                        image.alt = `${['Source', 'Inspiration', 'Result'][index]}: ${example.name}`;
                    });
                    result.setAttribute('aria-label', `${example.name}, ${scaleName} scale, magnitude ${magnitude}`);
                    result.setAttribute('aria-busy', 'false');
                    status.textContent = '';
                    if (!warmed.has(example)) {
                        warmed.add(example);
                        // Fetch only this pair's remaining images, without decoding or retaining their pixels.
                        example.results.flat().forEach(src => { const image = new Image(); image.src = src; });
                    }
                } catch (error) {
                    if (token !== revision) return;
                    result.setAttribute('aria-busy', 'false');
                    status.textContent = 'This result could not load. Please try another setting.';
                } finally {
                    if (token === revision) clearTimeout(loadingTimer);
                }
            }

            strength.addEventListener('input', update);
            scale.addEventListener('input', update);
            root.querySelector('.teaser-controls').hidden = false;
            await update();
            window.initializeMagnitudePlayback(root, strength, update, false);
        } catch (error) {
            status.textContent = 'Interactive controls are unavailable. Please reload to try again.';
        }
    }

    if ('IntersectionObserver' in window) {
        const observer = new IntersectionObserver(entries => {
            if (entries.some(entry => entry.isIntersecting)) {
                observer.disconnect();
                initialize();
            }
        }, {rootMargin: '500px'});
        observer.observe(root);
    } else {
        initialize();
    }
})();
