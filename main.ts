import { App, Plugin, PluginSettingTab, Setting, TFile, setIcon } from 'obsidian';

declare const __HEIC_WORKER_CODE__: string;

/* ========================================================================== *
 *  Settings                                                                  *
 * ========================================================================== */

type BackgroundMode = 'transparent' | 'black' | 'white' | 'custom';

interface HeicViewerSettings {
    invertColors: boolean;
    backgroundMode: BackgroundMode;
    customBackgroundColor: string;
}

const DEFAULT_SETTINGS: HeicViewerSettings = {
    invertColors: false,
    backgroundMode: 'transparent',
    customBackgroundColor: '#161616'
};

// Max longest-edge pixels for inline note/card embeds. Full resolution is
// loaded on demand when the user opens the fullscreen lightbox.
const INLINE_MAX_DIMENSION = 1600;

function backgroundColorFor(mode: BackgroundMode, custom: string): string {
    switch (mode) {
        case 'black': return '#000000';
        case 'white': return '#ffffff';
        case 'custom': return custom || '#161616';
        default: return 'transparent';
    }
}

function setBackground(el: HTMLElement, mode: BackgroundMode, custom: string) {
    const color = backgroundColorFor(mode, custom);
    el.classList.add('heic-bg');
    el.setCssProps({ '--heic-bg': color });
    el.setCssStyles({ background: color, border: 'none', boxShadow: 'none' });
}

function setInvert(img: HTMLElement, invert: boolean) {
    img.setCssStyles({ filter: invert ? 'invert(1) hue-rotate(180deg)' : '' });
}

function stylePlaceholder(el: HTMLElement, isError = false) {
    el.setCssStyles({
        padding: '2em',
        textAlign: 'center',
        borderRadius: 'var(--radius-m)',
        color: isError ? 'var(--text-error)' : 'var(--text-muted)',
        border: isError
            ? '1px solid var(--text-error)'
            : '1px dashed var(--background-modifier-border)'
    });
}

function readEmbedSize(embed: HTMLElement): { width?: number; height?: number } {
    const widthAttr = Number(embed.getAttribute('width'));
    const heightAttr = Number(embed.getAttribute('height'));
    if (widthAttr > 0 || heightAttr > 0) {
        return {
            width: widthAttr > 0 ? widthAttr : undefined,
            height: heightAttr > 0 ? heightAttr : undefined
        };
    }

    for (const attr of ['alt', 'src']) {
        const value = embed.getAttribute(attr);
        if (!value) continue;
        const match = /(?:\||>\s*)(\d+)(?:\s*[x×]\s*(\d+))?\s*$/.exec(value);
        if (match) {
            return {
                width: Number(match[1]),
                height: match[2] ? Number(match[2]) : undefined
            };
        }
    }

    return {};
}

/* ========================================================================== *
 *  WebAssembly Worker Pool (non-blocking parallel HEIC decoding)             *
 * ========================================================================== */

interface WorkerSuccessBlob {
    id: number;
    ok: true;
    kind: 'blob';
    blob: Blob;
    width: number;
    height: number;
    downscaled: boolean;
}

interface WorkerSuccessRgba {
    id: number;
    ok: true;
    kind: 'rgba';
    rgba: ArrayBuffer;
    width: number;
    height: number;
    downscaled: boolean;
}

interface WorkerFailure {
    id: number;
    ok: false;
    error: string;
}

type WorkerResponse = WorkerSuccessBlob | WorkerSuccessRgba | WorkerFailure;

interface DecodedEntry {
    url: string;
    downscaled: boolean;
    fullUrl?: string;
}

interface QueuedJob {
    buffer: ArrayBuffer;
    maxDimension: number;
    resolve: (result: { blob: Blob; downscaled: boolean }) => void;
    reject: (err: Error) => void;
}

interface WorkerSlot {
    worker: Worker;
    busy: boolean;
    currentJob: QueuedJob | null;
}

async function encodeRgbaOnMainThread(
    rgbaBuffer: ArrayBuffer,
    srcW: number,
    srcH: number,
    maxDimension: number
): Promise<{ blob: Blob; downscaled: boolean }> {
    let targetW = srcW;
    let targetH = srcH;
    if (maxDimension > 0 && Math.max(srcW, srcH) > maxDimension) {
        const ratio = maxDimension / Math.max(srcW, srcH);
        targetW = Math.max(1, Math.round(srcW * ratio));
        targetH = Math.max(1, Math.round(srcH * ratio));
    }
    const downscaled = targetW !== srcW || targetH !== srcH;

    const srcCanvas = activeDocument.createElement('canvas');
    srcCanvas.width = srcW;
    srcCanvas.height = srcH;
    const srcCtx = srcCanvas.getContext('2d');
    if (!srcCtx) throw new Error('no canvas context');
    srcCtx.putImageData(new ImageData(new Uint8ClampedArray(rgbaBuffer), srcW, srcH), 0, 0);

    let outCanvas = srcCanvas;
    if (downscaled) {
        outCanvas = activeDocument.createElement('canvas');
        outCanvas.width = targetW;
        outCanvas.height = targetH;
        const outCtx = outCanvas.getContext('2d');
        if (!outCtx) throw new Error('no canvas context');
        outCtx.imageSmoothingEnabled = true;
        outCtx.imageSmoothingQuality = 'high';
        outCtx.drawImage(srcCanvas, 0, 0, targetW, targetH);
    }

    const webp = await new Promise<Blob | null>(resolve => {
        outCanvas.toBlob(blob => resolve(blob), 'image/webp', 0.88);
    });
    if (webp && webp.size > 0) {
        return { blob: webp, downscaled };
    }

    const png = await new Promise<Blob | null>(resolve => {
        outCanvas.toBlob(blob => resolve(blob), 'image/png');
    });
    if (!png) throw new Error('image encoding failed');
    return { blob: png, downscaled };
}

class HeicWorkerPool {
    private workerUrl: string | null = null;
    private slots: WorkerSlot[] = [];
    private queue: QueuedJob[] = [];
    private nextId = 1;
    private readonly maxWorkers: number;

    constructor() {
        const cores = typeof navigator !== 'undefined' && navigator.hardwareConcurrency
            ? navigator.hardwareConcurrency
            : 2;
        this.maxWorkers = Math.max(1, Math.min(cores, 3));
    }

    decode(buffer: ArrayBuffer, maxDimension: number): Promise<{ blob: Blob; downscaled: boolean }> {
        return new Promise((resolve, reject) => {
            this.queue.push({ buffer, maxDimension, resolve, reject });
            this.pump();
        });
    }

    dispose() {
        for (const slot of this.slots) {
            slot.worker.terminate();
            if (slot.currentJob) {
                slot.currentJob.reject(new Error('plugin unloaded'));
                slot.currentJob = null;
            }
        }
        this.slots = [];
        for (const job of this.queue) {
            job.reject(new Error('plugin unloaded'));
        }
        this.queue = [];
        if (this.workerUrl) {
            URL.revokeObjectURL(this.workerUrl);
            this.workerUrl = null;
        }
    }

    private ensureWorkerUrl(): string {
        if (!this.workerUrl) {
            const blob = new Blob([__HEIC_WORKER_CODE__], { type: 'application/javascript' });
            this.workerUrl = URL.createObjectURL(blob);
        }
        return this.workerUrl;
    }

    private createSlot(): WorkerSlot {
        const worker = new Worker(this.ensureWorkerUrl());
        const slot: WorkerSlot = { worker, busy: false, currentJob: null };

        worker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
            const job = slot.currentJob;
            slot.currentJob = null;
            slot.busy = false;
            this.pump();

            if (!job) return;
            const res = event.data;
            if (!res.ok) {
                job.reject(new Error(res.error));
                return;
            }

            if (res.kind === 'blob') {
                job.resolve({ blob: res.blob, downscaled: res.downscaled });
            } else {
                encodeRgbaOnMainThread(res.rgba, res.width, res.height, job.maxDimension)
                    .then(job.resolve)
                    .catch(err => job.reject(err instanceof Error ? err : new Error(String(err))));
            }
        });

        worker.addEventListener('error', event => {
            const job = slot.currentJob;
            slot.currentJob = null;
            slot.busy = false;
            this.slots = this.slots.filter(s => s !== slot);
            worker.terminate();
            if (job) {
                job.reject(new Error(event.message || 'HEIC worker error'));
            }
            this.pump();
        });

        this.slots.push(slot);
        return slot;
    }

    private pump() {
        while (this.queue.length > 0) {
            let slot = this.slots.find(s => !s.busy);
            if (!slot && this.slots.length < this.maxWorkers) {
                try {
                    slot = this.createSlot();
                } catch (err) {
                    const job = this.queue.shift();
                    if (job) {
                        job.reject(err instanceof Error ? err : new Error(String(err)));
                    }
                    return;
                }
            }
            if (!slot) return;

            const job = this.queue.shift();
            if (!job) return;

            slot.busy = true;
            slot.currentJob = job;
            const id = this.nextId++;
            slot.worker.postMessage(
                { id, buffer: job.buffer, maxDimension: job.maxDimension },
                [job.buffer]
            );
        }
    }
}

/* ========================================================================== *
 *  Plugin: finds HEIC embeds and swaps in converted images                   *
 * ========================================================================== */

export default class HeicViewerPlugin extends Plugin {
    settings!: HeicViewerSettings;

    private pool!: HeicWorkerPool;
    private cache = new Map<string, DecodedEntry>();
    private cacheOrder: string[] = [];
    private pending = new Map<string, Promise<DecodedEntry>>();
    private pendingFull = new Map<string, Promise<string>>();
    private readonly CACHE_LIMIT = 40;

    async onload() {
        await this.loadSettings();
        this.pool = new HeicWorkerPool();
        this.addSettingTab(new HeicSettingTab(this.app, this));
        this.registerInterval(window.setInterval(() => this.scan(), 300));
    }

    onunload() {
        this.pool?.dispose();
        this.cache.forEach(entry => {
            URL.revokeObjectURL(entry.url);
            if (entry.fullUrl) URL.revokeObjectURL(entry.fullUrl);
        });
        this.cache.clear();
        this.cacheOrder = [];
        this.pending.clear();
        this.pendingFull.clear();
    }

    async loadSettings() {
        const data = (await this.loadData()) as Partial<HeicViewerSettings> | null;
        this.settings = Object.assign({}, DEFAULT_SETTINGS, data);
    }

    async saveSettings() {
        await this.saveData(this.settings);
        this.refreshRenderedImages();
    }

    /* ---- Embed scanning ---------------------------------------------------- */

    private scan() {
        activeDocument.querySelectorAll('.internal-embed').forEach(el => {
            if (!el.instanceOf(HTMLElement)) return;
            const rawSrc = el.getAttribute('src');
            if (!rawSrc) return;

            const src = rawSrc.split('|')[0].trim();
            const lower = src.toLowerCase();
            if (!lower.endsWith('.heic') && !lower.endsWith('.heif')) return;

            void this.ensureRendered(el, src);

            const img = el.querySelector('img.heic-image');
            if (img && img.instanceOf(HTMLElement)) this.applySize(el, img);

            el.childNodes.forEach(child => {
                if (!child.instanceOf(HTMLElement)) return;
                if (child.hasClass('heic-own')) return;
                if (child.getCssPropertyValue('display') === 'none') return;
                child.setCssStyles({ display: 'none' });
            });
        });
    }

    private applySize(embed: HTMLElement, img: HTMLElement) {
        const { width, height } = readEmbedSize(embed);
        const signature = `${width ?? ''}x${height ?? ''}`;
        if (img.getAttribute('data-heic-size') === signature) return;
        img.setAttribute('data-heic-size', signature);

        img.setCssStyles({
            width: width ? `${width}px` : 'auto',
            height: height ? `${height}px` : 'auto',
            maxWidth: '100%'
        });
    }

    private async ensureRendered(embed: HTMLElement, src: string) {
        if (embed.getAttribute('data-heic') === 'done') return;
        embed.setAttribute('data-heic', 'done');

        const activeFile = this.app.workspace.getActiveFile();
        const file = this.app.metadataCache.getFirstLinkpathDest(src, activeFile ? activeFile.path : '');
        if (!(file instanceof TFile)) return;

        const cached = this.cache.get(file.path);
        if (cached) {
            this.remember(file.path, cached);
            this.showImage(embed, file, cached, src);
            return;
        }

        const placeholder = embed.createEl('div', {
            text: 'Scroll to load HEIC…',
            cls: 'heic-own heic-placeholder'
        });
        stylePlaceholder(placeholder);
        const observer = new IntersectionObserver((entries, obs) => {
            entries.forEach(entry => {
                if (!entry.isIntersecting) return;
                obs.unobserve(entry.target);
                placeholder.setText('Converting HEIC…');
                void this.convert(embed, file, src, placeholder);
            });
        }, { rootMargin: '120px' });
        observer.observe(placeholder);
    }

    private decodeInline(file: TFile): Promise<DecodedEntry> {
        const existing = this.pending.get(file.path);
        if (existing) return existing;

        const task = (async () => {
            const buffer = await this.app.vault.readBinary(file);
            const { blob, downscaled } = await this.pool.decode(buffer, INLINE_MAX_DIMENSION);
            const entry: DecodedEntry = {
                url: URL.createObjectURL(blob),
                downscaled
            };
            this.remember(file.path, entry);
            return entry;
        })();

        this.pending.set(file.path, task);
        task.finally(() => this.pending.delete(file.path));
        return task;
    }

    private decodeFullResolution(file: TFile, entry: DecodedEntry): Promise<string> {
        if (!entry.downscaled) return Promise.resolve(entry.url);
        if (entry.fullUrl) return Promise.resolve(entry.fullUrl);

        const existing = this.pendingFull.get(file.path);
        if (existing) return existing;

        const task = (async () => {
            const buffer = await this.app.vault.readBinary(file);
            const { blob } = await this.pool.decode(buffer, 0);
            const fullUrl = URL.createObjectURL(blob);
            entry.fullUrl = fullUrl;
            return fullUrl;
        })();

        this.pendingFull.set(file.path, task);
        task.finally(() => this.pendingFull.delete(file.path));
        return task;
    }

    private async convert(embed: HTMLElement, file: TFile, src: string, placeholder: HTMLElement) {
        try {
            const entry = await this.decodeInline(file);
            placeholder.remove();
            this.showImage(embed, file, entry, src);
        } catch (error: unknown) {
            placeholder.setText(`Failed to convert ${src}: ${error instanceof Error ? error.message : String(error)}`);
            placeholder.addClass('heic-error');
            stylePlaceholder(placeholder, true);
        }
    }

    private remember(path: string, entry: DecodedEntry) {
        this.cache.set(path, entry);
        this.cacheOrder = this.cacheOrder.filter(p => p !== path);
        this.cacheOrder.push(path);
        if (this.cacheOrder.length > this.CACHE_LIMIT) {
            const oldest = this.cacheOrder.shift();
            if (oldest) {
                const oldEntry = this.cache.get(oldest);
                if (oldEntry) {
                    URL.revokeObjectURL(oldEntry.url);
                    if (oldEntry.fullUrl) URL.revokeObjectURL(oldEntry.fullUrl);
                }
                this.cache.delete(oldest);
            }
        }
    }

    /* ---- Rendering ----------------------------------------------------------- */

    private showImage(embed: HTMLElement, file: TFile, entry: DecodedEntry, src: string) {
        const img = embed.createEl('img', { cls: 'heic-own heic-image', attr: { alt: src } });
        img.src = entry.url;
        img.setCssStyles({
            maxWidth: '100%',
            borderRadius: 'var(--radius-m)',
            cursor: 'zoom-in'
        });

        this.applySize(embed, img);

        setInvert(img, this.settings.invertColors);
        setBackground(embed, this.settings.backgroundMode, this.settings.customBackgroundColor);

        let downX = 0, downY = 0, downTime = 0;
        img.addEventListener('pointerdown', event => {
            downX = event.clientX;
            downY = event.clientY;
            downTime = Date.now();
        }, { capture: true });
        img.addEventListener('pointerup', event => {
            const moved = Math.hypot(event.clientX - downX, event.clientY - downY) > 10;
            const quick = Date.now() - downTime < 500;
            if (moved || !quick) return;
            event.preventDefault();
            event.stopPropagation();
            event.stopImmediatePropagation();

            const initialUrl = entry.fullUrl || entry.url;
            const lightbox = new HeicLightbox(initialUrl, this.settings);
            lightbox.open();

            if (entry.downscaled && !entry.fullUrl) {
                void this.decodeFullResolution(file, entry)
                    .then(fullUrl => lightbox.upgradeImage(fullUrl))
                    .catch(() => {
                        // Keep the already-visible 1600px preview if full decode fails.
                    });
            }
        }, { capture: true });
        img.addEventListener('click', event => {
            event.preventDefault();
            event.stopPropagation();
            event.stopImmediatePropagation();
        }, { capture: true });

        img.addEventListener('error', () => {
            const msg = embed.createEl('div', {
                text: `Couldn't display ${src}.`,
                cls: 'heic-own heic-placeholder heic-error'
            });
            stylePlaceholder(msg, true);
            img.replaceWith(msg);
        });
    }

    private refreshRenderedImages() {
        activeDocument.querySelectorAll('img.heic-image').forEach(img => {
            if (img.instanceOf(HTMLElement)) setInvert(img, this.settings.invertColors);
            const embed = img.closest('.internal-embed');
            if (embed && embed.instanceOf(HTMLElement)) {
                setBackground(embed, this.settings.backgroundMode, this.settings.customBackgroundColor);
            }
        });
    }
}

/* ========================================================================== *
 *  Settings tab                                                              *
 * ========================================================================== */

class HeicSettingTab extends PluginSettingTab {
    constructor(app: App, private plugin: HeicViewerPlugin) {
        super(app, plugin);
    }

    display(): void {
        const { containerEl } = this;
        containerEl.empty();

        new Setting(containerEl)
            .setName('Invert image colors')
            .setDesc('Inverts all HEIC images. Useful for reading scanned documents in dark themes.')
            .addToggle(toggle => toggle
                .setValue(this.plugin.settings.invertColors)
                .onChange(async value => {
                    this.plugin.settings.invertColors = value;
                    await this.plugin.saveSettings();
                }));

        new Setting(containerEl)
            .setName('Background behind transparency')
            .setDesc('How to fill transparent regions of HEIC images.')
            .addDropdown(dropdown => dropdown
                .addOption('transparent', 'Transparent (default)')
                .addOption('black', 'Black')
                .addOption('white', 'White')
                .addOption('custom', 'Custom color')
                .setValue(this.plugin.settings.backgroundMode)
                .onChange(async value => {
                    this.plugin.settings.backgroundMode = value as BackgroundMode;
                    await this.plugin.saveSettings();
                    this.display();
                }));

        if (this.plugin.settings.backgroundMode === 'custom') {
            new Setting(containerEl)
                .setName('Custom background color')
                .addColorPicker(picker => picker
                    .setValue(this.plugin.settings.customBackgroundColor)
                    .onChange(async value => {
                        this.plugin.settings.customBackgroundColor = value;
                        await this.plugin.saveSettings();
                    }));
        }
    }
}

/* ========================================================================== *
 *  Lightbox                                                                  *
 * ========================================================================== */

type LightboxBackground = 'default' | 'black' | 'white';

class HeicLightbox {
    private root: HTMLElement;
    private imgEl!: HTMLImageElement;
    private closed = false;

    private scale = 1;
    private tx = 0;
    private ty = 0;
    private readonly MIN_SCALE = 0.2;
    private readonly MAX_SCALE = 8;

    private background: LightboxBackground = 'default';
    private invert = false;

    private pointers = new Map<number, { x: number; y: number }>();
    private pinchStartDistance = 0;
    private pinchStartScale = 1;
    private panStart: { x: number; y: number; tx: number; ty: number } | null = null;
    private tapStart: { x: number; y: number; time: number } | null = null;

    private onKeyDown = (event: KeyboardEvent) => {
        if (event.key === 'Escape') this.close();
    };

    constructor(imageUrl: string, private settings: HeicViewerSettings) {
        this.invert = settings.invertColors;

        this.root = activeDocument.createElement('div');
        this.root.addClass('heic-lightbox');
        this.root.setCssStyles({
            position: 'fixed',
            top: '0',
            right: '0',
            bottom: '0',
            left: '0',
            zIndex: '9999',
            overflow: 'hidden',
            cursor: 'grab',
            touchAction: 'none'
        });
        this.applyBackground();

        this.imgEl = this.root.createEl('img', { cls: 'heic-lightbox-image' });
        this.imgEl.src = imageUrl;
        this.imgEl.draggable = false;
        setInvert(this.imgEl, this.invert);
        this.imgEl.setCssStyles({
            width: '100%',
            height: '100%',
            objectFit: 'contain',
            transformOrigin: 'center center',
            userSelect: 'none',
            cursor: 'inherit'
        });

        this.buildControls();
        this.bindGestures();
    }

    open() {
        activeDocument.body.appendChild(this.root);
        activeDocument.addEventListener('keydown', this.onKeyDown);
    }

    upgradeImage(fullUrl: string) {
        if (this.closed) return;
        this.imgEl.src = fullUrl;
    }

    close() {
        if (this.closed) return;
        this.closed = true;
        activeDocument.removeEventListener('keydown', this.onKeyDown);
        this.root.remove();
    }

    private applyBackground() {
        let color: string;
        if (this.background === 'black') {
            color = '#000000';
        } else if (this.background === 'white') {
            color = '#ffffff';
        } else if (this.settings.backgroundMode === 'transparent') {
            color = 'var(--background-primary)';
        } else {
            color = backgroundColorFor(this.settings.backgroundMode, this.settings.customBackgroundColor);
        }
        this.root.setCssStyles({ background: color });
    }

    private buildControls() {
        const bar = this.root.createEl('div', { cls: 'heic-lightbox-controls' });
        const isMobile = activeDocument.body.classList.contains('is-mobile');
        bar.setCssStyles({
            position: 'absolute',
            top: isMobile
                ? 'calc(max(var(--safe-area-inset-top, 0px), env(safe-area-inset-top, 0px), 44px) + 12px)'
                : 'calc(env(safe-area-inset-top, 0px) + 12px)',
            right: '12px',
            display: 'flex',
            gap: '8px',
            zIndex: '1'
        });
        bar.addEventListener('pointerdown', event => event.stopPropagation());

        this.button(bar, 'contrast', 'Invert image colors', () => {
            this.invert = !this.invert;
            setInvert(this.imgEl, this.invert);
        });
        this.button(bar, 'paintbrush', 'Cycle background (setting / black / white)', () => {
            this.background =
                this.background === 'default' ? 'black' :
                this.background === 'black' ? 'white' : 'default';
            this.applyBackground();
        });
        this.button(bar, 'zoom-out', 'Zoom out', () => this.setScale(this.scale / 1.5));
        this.button(bar, 'zoom-in', 'Zoom in', () => this.setScale(this.scale * 1.5));
        this.button(bar, 'x', 'Close', () => this.close());
    }

    private button(bar: HTMLElement, icon: string, label: string, onClick: () => void) {
        const btn = bar.createEl('button', { cls: 'heic-lightbox-button', attr: { 'aria-label': label } });
        btn.setCssStyles({
            width: '44px',
            height: '44px',
            borderRadius: '50%',
            border: 'none',
            padding: '0',
            backgroundColor: 'var(--background-modifier-hover)',
            color: 'var(--text-normal)',
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
        });
        setIcon(btn, icon);
        btn.addEventListener('click', onClick);
    }

    private setScale(value: number) {
        this.scale = Math.min(this.MAX_SCALE, Math.max(this.MIN_SCALE, value));
        if (this.scale <= 1) {
            this.tx = 0;
            this.ty = 0;
        }
        this.applyTransform();
    }

    private applyTransform() {
        this.imgEl.setCssStyles({
            transform: `translate(${this.tx}px, ${this.ty}px) scale(${this.scale})`
        });
    }

    private pointerDistance(): number {
        const [a, b] = [...this.pointers.values()];
        return Math.hypot(a.x - b.x, a.y - b.y);
    }

    private bindGestures() {
        const surface = this.root;

        surface.addEventListener('pointerdown', event => {
            surface.setPointerCapture(event.pointerId);
            this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });

            if (this.pointers.size === 1) {
                this.tapStart = this.scale <= 1
                    ? { x: event.clientX, y: event.clientY, time: Date.now() }
                    : null;
                if (this.scale > 1) {
                    this.panStart = { x: event.clientX, y: event.clientY, tx: this.tx, ty: this.ty };
                    surface.setCssStyles({ cursor: 'grabbing' });
                }
            } else if (this.pointers.size === 2) {
                this.tapStart = null;
                this.panStart = null;
                this.pinchStartDistance = this.pointerDistance();
                this.pinchStartScale = this.scale;
            }
        });

        surface.addEventListener('pointermove', event => {
            const p = this.pointers.get(event.pointerId);
            if (!p) return;
            p.x = event.clientX;
            p.y = event.clientY;

            if (this.tapStart && Math.hypot(event.clientX - this.tapStart.x, event.clientY - this.tapStart.y) > 10) {
                this.tapStart = null;
            }

            if (this.pointers.size === 2 && this.pinchStartDistance > 0) {
                this.setScale(this.pinchStartScale * (this.pointerDistance() / this.pinchStartDistance));
            } else if (this.pointers.size === 1 && this.panStart) {
                this.tx = this.panStart.tx + (event.clientX - this.panStart.x);
                this.ty = this.panStart.ty + (event.clientY - this.panStart.y);
                this.applyTransform();
            }
        });

        const endPointer = (event: PointerEvent) => {
            if (!this.pointers.delete(event.pointerId)) return;
            if (this.pointers.size < 2) this.pinchStartDistance = 0;
            if (this.pointers.size === 0) {
                const tap = this.tapStart;
                this.tapStart = null;
                this.panStart = null;
                surface.setCssStyles({ cursor: 'grab' });
                if (tap && Date.now() - tap.time < 300) {
                    this.close();
                }
            }
        };
        surface.addEventListener('pointerup', endPointer);
        surface.addEventListener('pointercancel', endPointer);

        surface.addEventListener('wheel', event => {
            event.preventDefault();
            this.setScale(this.scale * (1 - event.deltaY * 0.0015));
        }, { passive: false });
    }
}