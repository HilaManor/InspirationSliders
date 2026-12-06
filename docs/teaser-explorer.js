(async () => {
    const root = document.querySelector('.teaser-explorer');
    if (!root) return;
    const status = root.querySelector('#teaser-status');
    const loader = new window.ExplorerImageLoader();
    let finishPreload;
    window.topExplorerPreloaded = new Promise(resolve => { finishPreload = resolve; });
    const initialThumbnails = [...root.querySelectorAll('.teaser-thumbnail-pair img')].slice(0, 8);
    const thumbnailsReady = Promise.allSettled(initialThumbnails.map(async image => {
        await image.decode();
        loader.remember(image.getAttribute('src'));
    }));
    try {
        const manifests = await Promise.all([
            'resources/explorer/manifest.json', 'resources/results-explorer/manifest.json',
        ].map(async path => {
            const response = await fetch(path);
            if (!response.ok) throw new Error('Manifest unavailable');
            return response.json();
        }));
        // The appendix manifest's last four entries are the original teaser pairs.
        const examples = [...manifests[0], ...manifests[1].slice(0, 12)];
        let selected = 0;
        let revision = 0;
        let loadingTimer = null;
        let debounceTimer = null;
        let visiblePage = 0;
        let startupLocked = true;
        const startupUrls = examples[0].results[1];
        const strength = root.querySelector('#teaser-strength');
        const scale = root.querySelector('#teaser-scale');
        const result = root.querySelector('#teaser-result');
        const frame = result.closest('figure');
        const overlay = document.createElement('div');
        overlay.className = 'explorer-loading-overlay';
        overlay.hidden = true;
        overlay.innerHTML = '<span class="explorer-loading-spinner" aria-hidden="true"></span>'
            + '<span class="explorer-loading-message">Loading result…</span>';
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'explorer-retry';
        retry.textContent = 'Try again';
        retry.hidden = true;
        retry.addEventListener('click', () => update());
        overlay.append(retry);
        frame.append(overlay);
        status.classList.add('explorer-accessible-status');
        const buttons = examples.map((example, index) => {
            const button = root.querySelectorAll('.teaser-examples button')[index];
            button.disabled = false;
            button.addEventListener('click', () => { selected = index; update(); });
            return button;
        });
        initializeCarousel();

        function initializeCarousel() {
            const selector = root.querySelector('.teaser-examples');
            const pages = Math.ceil(buttons.length / 4);
            const carousel = document.createElement('div');
            carousel.className = 'example-carousel';
            selector.before(carousel);
            const viewport = document.createElement('div');
            viewport.style.cssText = 'display:grid; overflow:hidden; min-width:0;';
            selector.style.gridArea = '1 / 1';
            selector.style.minWidth = '0';
            carousel.append(viewport);
            viewport.append(selector);
            let outgoing = null;
            const navigation = document.createElement('div');
            navigation.className = 'example-carousel-navigation';
            navigation.setAttribute('role', 'group');
            navigation.setAttribute('aria-label', 'Example carousel pages');
            let page = 0;
            const createButton = (label, content, action) => {
                const button = document.createElement('button');
                button.type = 'button';
                button.setAttribute('aria-label', label);
                button.innerHTML = content;
                button.addEventListener('click', action);
                navigation.append(button);
                return button;
            };
            const previousButton = createButton('Previous four examples', '<span class="carousel-chevron carousel-chevron-left" aria-hidden="true"></span>',
                () => show(page - 1));
            previousButton.className = 'example-carousel-arrow';
            carousel.prepend(previousButton);
            const dots = Array.from({length: pages}, (_, index) => createButton(
                `Show examples ${index * 4 + 1}–${Math.min((index + 1) * 4, buttons.length)}`,
                '<span class="example-carousel-dot" aria-hidden="true"></span>', () => show(index),
            ));
            const nextButton = createButton('Next four examples', '<span class="carousel-chevron" aria-hidden="true"></span>',
                () => show(page + 1));
            nextButton.className = 'example-carousel-arrow';
            carousel.append(nextButton);
            const announcement = document.createElement('span');
            announcement.className = 'example-carousel-announcement';
            announcement.setAttribute('aria-live', 'polite');
            navigation.append(announcement);
            carousel.after(navigation);

            function show(next, animate = true) {
                const previous = page;
                page = (next + pages) % pages;
                visiblePage = page;
                prioritize();
                selector.getAnimations().forEach(animation => animation.cancel());
                if (outgoing) outgoing.remove();
                outgoing = null;
                const sliding = animate && page !== previous &&
                    !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                if (sliding) {
                    outgoing = selector.cloneNode(true);
                    outgoing.inert = true;
                    outgoing.setAttribute('aria-hidden', 'true');
                    outgoing.removeAttribute('id');
                    outgoing.querySelectorAll('[id]').forEach(element => element.removeAttribute('id'));
                    outgoing.style.pointerEvents = 'none';
                    viewport.append(outgoing);
                }
                const focused = buttons.includes(document.activeElement);
                buttons.forEach((button, index) => { button.hidden = Math.floor(index / 4) !== page; });
                dots.forEach((dot, index) => dot.setAttribute('aria-current', index === page ? 'page' : 'false'));
                announcement.textContent = `Examples ${page * 4 + 1}–${Math.min((page + 1) * 4, buttons.length)} of ${buttons.length}`;
                if (focused) buttons[page * 4].focus();
                if (sliding) {
                    const direction = next > previous ? 1 : -1;
                    const timing = {duration: 200, easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)'};
                    const departing = outgoing;
                    departing.animate([
                        {transform: 'translateX(0)'},
                        {transform: `translateX(${-direction * 100}%)`},
                    ], timing).finished.catch(() => {}).finally(() => departing.remove());
                    selector.animate([
                        {transform: `translateX(${direction * 100}%)`},
                        {transform: 'translateX(0)'},
                    ], timing);
                }
            }
            selector.addEventListener('keydown', event => {
                if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
                event.preventDefault();
                show(page + (event.key === 'ArrowRight' ? 1 : -1));
            });
            let touchStart = null;
            selector.addEventListener('touchstart', event => {
                touchStart = [event.touches[0].clientX, event.touches[0].clientY];
            }, {passive: true});
            selector.addEventListener('touchend', event => {
                if (!touchStart) return;
                const dx = event.changedTouches[0].clientX - touchStart[0];
                const dy = event.changedTouches[0].clientY - touchStart[1];
                if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) show(page + (dx < 0 ? 1 : -1));
                touchStart = null;
            }, {passive: true});
            show(0, false);
            selector.classList.add('carousel-ready');
        }
        function prioritize() {
            const example = examples[selected];
            const row = Number(scale.value);
            const index = Number(strength.value);
            const visible = examples.slice(visiblePage * 4, visiblePage * 4 + 4);
            const thumbnails = visible.flatMap(item => [item.image_a, item.image_b]);
            const neighbors = [index - 1, index + 1].filter(i => i >= 0 && i < example.strengths.length);
            const nearby = example.strengths.map((_, i) => i).sort((a, b) => Math.abs(a - index) - Math.abs(b - index));
            const selectedResults = [row, ...[0, 1, 2].filter(i => i !== row)]
                .flatMap(r => nearby.map(i => example.results[r][i]));
            loader.prioritize([
                ...thumbnails,
                ...neighbors.map(i => example.results[row][i]),
                ...(startupLocked ? startupUrls : []),
                ...visible.filter(item => item !== example).map(item => item.results[row][index]),
                ...selectedResults,
                ...examples.flatMap(item => [item.image_a, item.image_b, ...item.results.flat()]),
            ]);
        }

        function update({debounce = false} = {}) {
            const token = ++revision;
            const example = examples[selected];
            strength.max = example.strengths.length - 1;
            const index = Number(strength.value);
            const magnitude = Math.round(100 * example.strengths[index]);
            buttons.forEach((button, index) => button.setAttribute('aria-pressed', index === selected));
            strength.setAttribute('aria-valuetext', `${magnitude} percent inspiration`);
            const scaleIndex = Number(scale.value);
            const scaleName = ['Fine', 'Medium', 'Coarse'][scaleIndex];
            scale.setAttribute('aria-valuetext', scaleName);
            [strength, scale].forEach(input => input.style.setProperty('--range-progress', `${100 * input.value / input.max}%`));
            clearTimeout(loadingTimer);
            clearTimeout(debounceTimer);
            debounceTimer = null;
            status.textContent = '';
            overlay.hidden = true;
            retry.hidden = true;
            frame.classList.remove('explorer-pending', 'explorer-load-error');
            frame.setAttribute('aria-busy', 'true');
            const paths = [example.image_a, example.image_b, example.results[scaleIndex][index]];
            const cached = paths.every(path => loader.has(path));
            loader.want(paths, debounce && !cached);
            prioritize();
            loadingTimer = setTimeout(() => {
                if (token !== revision) return;
                frame.classList.add('explorer-pending');
                overlay.hidden = false;
                overlay.querySelector('.explorer-loading-message').textContent = 'Loading result…';
                status.textContent = 'Loading result…';
            }, 20);
            const selection = {token, example, scaleName, magnitude, paths};
            if (debounce && !cached) {
                debounceTimer = setTimeout(() => {
                    debounceTimer = null;
                    render(selection);
                }, 80);
                return Promise.resolve(false);
            }
            return render(selection);
        }

        async function render({token, example, scaleName, magnitude, paths}) {
            try {
                const loaded = await loader.load(paths);
                if (token !== revision) return;
                if (loaded.some(value => !value)) throw new Error('Image unavailable');
                await Promise.all(paths.map(async (src, index) => {
                    const current = root.querySelector(['#teaser-source', '#teaser-reference', '#teaser-result'][index]);
                    if (current.getAttribute('src') === src && current.complete && current.naturalWidth) return;
                    const image = new Image();
                    image.src = src;
                    await image.decode();
                }));
                if (token !== revision) return;
                ['#teaser-source', '#teaser-reference', '#teaser-result'].forEach((id, index) => {
                    const image = root.querySelector(id);
                    image.src = paths[index];
                    image.alt = `${['Source', 'Inspiration', 'Result'][index]}: ${example.name}`;
                });
                status.textContent = '';
                result.setAttribute('aria-label', `${example.name}, ${scaleName} scale, strength ${magnitude} percent`);
                overlay.hidden = true;
                frame.classList.remove('explorer-pending', 'explorer-load-error');
            } catch (error) {
                if (token !== revision) return;
                status.textContent = 'This result could not load. Try again or choose another setting.';
                frame.classList.add('explorer-pending', 'explorer-load-error');
                overlay.hidden = false;
                overlay.querySelector('.explorer-loading-message').textContent = 'Could not load this result.';
                retry.hidden = false;
            } finally {
                if (token === revision) {
                    clearTimeout(loadingTimer);
                    frame.setAttribute('aria-busy', 'false');
                }
            }
        }
        for (const input of [strength, scale]) {
            input.addEventListener('input', () => update({debounce: true}));
            const flush = () => { if (debounceTimer !== null) update(); };
            input.addEventListener('change', flush);
            input.addEventListener('pointerup', flush);
        }
        const controls = root.querySelector('.teaser-controls');
        controls.hidden = false;
        window.initializeMagnitudePlayback(root, strength, update, false);
        const interactiveControls = [strength, scale, ...controls.querySelectorAll('button')];
        interactiveControls.forEach(control => { control.disabled = true; });
        controls.setAttribute('aria-busy', 'true');
        const startup = document.createElement('div');
        startup.className = 'explorer-startup-overlay';
        startup.setAttribute('role', 'status');
        startup.innerHTML = '<div class="explorer-startup-message">'
            + '<span class="explorer-loading-spinner" aria-hidden="true"></span>'
            + '<strong>Loading interactive display…</strong></div>';
        const startupRetry = document.createElement('button');
        startupRetry.type = 'button';
        startupRetry.className = 'explorer-retry';
        startupRetry.textContent = 'Try again';
        startupRetry.hidden = true;
        startup.querySelector('.explorer-startup-message').append(startupRetry);
        startupRetry.addEventListener('click', () => {
            for (const url of startupUrls) {
                const entry = loader.record(url);
                if (entry.state === 'failed') {
                    entry.state = 'queued';
                    entry.failures = 0;
                }
            }
            loader.pump();
            checkStartup();
        });
        root.querySelector('.teaser-stage').append(startup);
        let minimumElapsed = false;
        let startupCheck = null;
        function checkStartup() {
            clearTimeout(startupCheck);
            if (!startupLocked) return;
            if (minimumElapsed && startupUrls.every(url => loader.has(url))) {
                startupLocked = false;
                startup.remove();
                interactiveControls.forEach(control => { control.disabled = false; });
                controls.setAttribute('aria-busy', 'false');
                prioritize();
                return;
            }
            const failed = startupUrls.some(url => {
                const entry = loader.record(url);
                return entry.state === 'failed' && entry.failures >= 2;
            });
            startupRetry.hidden = !failed;
            startup.classList.toggle('explorer-load-error', failed);
            startup.querySelector('strong').textContent = failed
                ? 'Some images could not load. Please try again.' : 'Loading interactive display…';
            startupCheck = setTimeout(checkStartup, 100);
        }
        setTimeout(() => {
            minimumElapsed = true;
            checkStartup();
        }, 5000);
        checkStartup();
        const initialResult = update();
        Promise.allSettled([thumbnailsReady, initialResult]).then(() => {
            loader.backgroundEnabled = true;
            loader.pump();
            loader.whenPreloaded().then(finishPreload);
        });
    } catch (error) {
        finishPreload();
        status.textContent = 'Interactive controls are unavailable. Please reload to try again.';
    }
})();
