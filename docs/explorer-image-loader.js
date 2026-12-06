// Fetch into the browser cache; keep decoded pixels only for the displayed images.
window.ExplorerImageLoader = class {
    constructor() {
        this.records = new Map();
        this.active = new Set();
        this.foreground = new Set();
        this.order = [];
        this.deferred = false;
        this.backgroundEnabled = false;
        this.preloadWaiters = [];
        document.addEventListener('visibilitychange', () => this.pump());
    }

    whenPreloaded() {
        return new Promise(resolve => {
            this.preloadWaiters.push(resolve);
            this.pump();
        });
    }

    record(url) {
        if (!this.records.has(url)) {
            this.records.set(url, {url, state: 'queued', failures: 0, waiters: []});
        }
        return this.records.get(url);
    }

    has(url) {
        return this.record(url).state === 'loaded';
    }

    remember(url) {
        this.record(url).state = 'loaded';
        this.pump();
    }

    prioritize(urls) {
        this.order = [...new Set(urls)];
        this.order.forEach(url => this.record(url));
        this.pump();
    }

    want(urls, deferred = false) {
        const next = new Set(urls);
        for (const url of this.foreground) {
            if (!next.has(url)) this.settle(this.record(url), false);
        }
        this.foreground = next;
        this.deferred = deferred;
        for (const url of next) {
            const entry = this.record(url);
            if (entry.state === 'failed') entry.state = 'queued';
        }
        for (const entry of this.active) {
            if (entry.lane === 'foreground' && !next.has(entry.url)) entry.controller.abort();
        }
        this.pump();
    }

    load(urls) {
        this.want(urls);
        return Promise.all(urls.map(url => {
            const entry = this.record(url);
            if (entry.state === 'loaded') return true;
            if (entry.state === 'failed') return false;
            return new Promise(resolve => entry.waiters.push(resolve));
        }));
    }

    settle(entry, loaded) {
        entry.waiters.splice(0).forEach(resolve => resolve(loaded));
    }

    pump() {
        if (!this.deferred) {
            for (const url of this.foreground) {
                if ([...this.active].filter(entry => entry.lane === 'foreground').length >= 3) break;
                const entry = this.record(url);
                if (entry.state === 'queued') this.start(entry, 'foreground');
            }
        }
        if (!this.backgroundEnabled || document.hidden) return;
        for (const url of this.order) {
            if ([...this.active].filter(entry => entry.lane === 'background').length >= 3) break;
            const entry = this.record(url);
            // A debounced selection waits for its foreground request; other preloads keep running.
            if (this.foreground.has(url) && entry.state !== 'failed') continue;
            if (entry.state === 'queued' || (entry.state === 'failed' && entry.failures < 2)) {
                this.start(entry, 'background');
            }
        }
        this.finishPreload();
    }

    finishPreload() {
        const finished = this.order.every(url => {
            const entry = this.record(url);
            return entry.state === 'loaded' || (entry.state === 'failed' && entry.failures >= 2);
        });
        if (this.backgroundEnabled && !this.active.size && finished) {
            this.preloadWaiters.splice(0).forEach(resolve => resolve());
        }
    }

    async start(entry, lane) {
        entry.state = 'loading';
        entry.lane = lane;
        entry.controller = new AbortController();
        this.active.add(entry);
        let timedOut = false;
        const timeout = setTimeout(() => {
            timedOut = true;
            entry.controller.abort();
        }, 30000);
        try {
            const response = await fetch(entry.url, {
                signal: entry.controller.signal, cache: 'force-cache', credentials: 'same-origin',
                priority: lane === 'foreground' ? 'high' : 'low',
            });
            if (!response.ok) throw new Error(`Image unavailable: ${response.status}`);
            await response.blob();
            entry.state = 'loaded';
            this.settle(entry, true);
        } catch (error) {
            if (entry.controller.signal.aborted && !timedOut) {
                entry.state = 'queued';
            } else {
                entry.state = 'failed';
                entry.failures += 1;
                this.settle(entry, false);
            }
        } finally {
            clearTimeout(timeout);
            this.active.delete(entry);
            entry.controller = null;
            this.pump();
        }
    }
};
