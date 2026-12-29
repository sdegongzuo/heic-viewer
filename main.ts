import { App, Platform, Plugin, PluginSettingTab, Setting, TFile, setIcon } from 'obsidian';
import {
    ExifJpegPreview,
    HeicColorSpace,
    HeicHdrTransfer,
    WebCodecsHeicDecoder,
    extractExifJpegThumbnail,
    parseHeicForWebCodecs
} from './webcodecs-heic';

declare const __HEIC_WORKER_CODE__: string;
declare const __HEIC_WEBCODECS_WORKER_CODE__: string;

/* ========================================================================== *
 *  Settings & Constants                                                      *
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

// Max longest-edge pixels for inline note/card embeds. Higher resolution is
// loaded on demand only when the user actually zooms in inside the lightbox.
const INLINE_MAX_DIMENSION = 1600;
const LIGHTBOX_ZOOM_MAX_DIMENSION = 4096;
const LIGHTBOX_ZOOM_TRIGGER = 1.25;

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

function stylePlaceholder(el: HTMLElement, isError = false, embedSize?: { width?: number; height?: number }) {
    el.setCssStyles({
        padding: '1.5em',
        minHeight: embedSize?.height ? `${embedSize.height}px` : '200px',
        width: embedSize?.width ? `${embedSize.width}px` : '100%',
        maxWidth: '100%',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        textAlign: 'center',
        boxSizing: 'border-box',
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

function get2DContext(
    canvas: HTMLCanvasElement,
    colorSpace?: HeicColorSpace
): CanvasRenderingContext2D | null {
    if (colorSpace === 'display-p3') {
        try {
            const p3 = (canvas as unknown as {
                getContext(id: '2d', opts?: { colorSpace?: string }): CanvasRenderingContext2D | null;
            }).getContext('2d', { colorSpace: 'display-p3' });
            if (p3) return p3;
        } catch {
            // Fall back to default sRGB 2D context.
        }
    }
    return canvas.getContext('2d');
}

function estimateCachedEntryBytes(blobSize: number, width: number, height: number): number {
    // Compressed Blob bytes pinned in memory + modest decoded backing-store weight.
    return Math.max(1, blobSize + Math.round(width * height * 0.5));
}

function computeTargetSize(srcW: number, srcH: number, maxDimension: number): { targetW: number; targetH: number; downscaled: boolean } {
    if (maxDimension > 0 && Math.max(srcW, srcH) > maxDimension) {
        const ratio = maxDimension / Math.max(srcW, srcH);
        const targetW = Math.max(1, Math.round(srcW * ratio));
        const targetH = Math.max(1, Math.round(srcH * ratio));
        return { targetW, targetH, downscaled: targetW !== srcW || targetH !== srcH };
    }
    return { targetW: srcW, targetH: srcH, downscaled: false };
}

function scheduleIdle(fn: () => void, timeout = 300) {
    const ric = (window as unknown as {
        requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
    }).requestIdleCallback;
    if (typeof ric === 'function') {
        ric(fn, { timeout });
    } else {
        window.setTimeout(fn, 50);
    }
}

async function canvasToBlob(canvas: HTMLCanvasElement, hasAlpha: boolean): Promise<Blob> {
    const primaryMime = hasAlpha ? 'image/webp' : 'image/jpeg';
    const primaryQuality = hasAlpha ? 0.88 : 0.89;
    const primary = await new Promise<Blob | null>(resolve => {
        canvas.toBlob(blob => resolve(blob), primaryMime, primaryQuality);
    });
    if (primary && primary.size > 0) return primary;

    const png = await new Promise<Blob | null>(resolve => {
        canvas.toBlob(blob => resolve(blob), 'image/png');
    });
    if (!png) throw new Error('canvas encoding failed');
    return png;
}

function viewportPriorityFor(el: HTMLElement | null): number {
    if (!el || !el.isConnected) return Number.POSITIVE_INFINITY;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) return 0;
    const vh = activeWindow?.innerHeight || window.innerHeight || 900;
    // Currently visible inside viewport: highest priority (0..vh), ordered top-to-bottom.
    if (rect.bottom >= 0 && rect.top <= vh) {
        return Math.max(0, rect.top);
    }
    // Near viewport (within prefetch margin): medium priority.
    const dist = rect.top < 0 ? -rect.bottom : rect.top - vh;
    return 10000 + dist;
}

/* ========================================================================== *
 *  WebAssembly Worker Pool (shared compiled WASM, priority queue, tile split)*
 * ========================================================================== */

interface TilingInfo {
    numCols: number;
    numRows: number;
    tileW: number;
    tileH: number;
    imgW: number;
    imgH: number;
}

interface InspectResult {
    width: number;
    height: number;
    hasAlpha: boolean;
    lumaBits: number;
    hasThumbnail: boolean;
    thumbW: number;
    thumbH: number;
    tiling: TilingInfo | null;
}

interface DecodedOutput {
    kind: 'bitmap' | 'blob' | 'rgba';
    bitmap?: ImageBitmap;
    blob?: Blob;
    rgba?: ArrayBuffer;
    width: number;
    height: number;
    downscaled: boolean;
    hasAlpha: boolean;
}

interface TileSliceResult {
    bitmap: ImageBitmap;
    dstY: number;
    sliceH: number;
}

interface WorkerReadyMsg {
    type: 'ready';
    ok: boolean;
    error?: string;
}

interface WorkerCacheEvictedMsg {
    type: 'cacheEvicted';
    fileKey: string;
}

type WorkerResponse =
    | WorkerReadyMsg
    | WorkerCacheEvictedMsg
    | ({ id: number; ok: true; kind: 'inspect' } & InspectResult)
    | { id: number; ok: true; kind: 'bitmap'; bitmap: ImageBitmap; width: number; height: number; downscaled: boolean; hasAlpha: boolean }
    | { id: number; ok: true; kind: 'blob'; blob: Blob; width: number; height: number; downscaled: boolean; hasAlpha: boolean }
    | { id: number; ok: true; kind: 'rgba'; rgba: ArrayBuffer; width: number; height: number; downscaled: boolean; hasAlpha: boolean }
    | { id: number; ok: true; kind: 'tileSlice'; bitmap: ImageBitmap; dstY: number; sliceH: number }
    | { id: number; ok: true; kind: 'encodedBlob'; blob: Blob }
    | { id: number; ok: false; error: string };

class JobCancelledError extends Error {
    constructor() {
        super('HEIC decode cancelled');
        this.name = 'JobCancelledError';
    }
}

interface QueuedWorkerJob {
    payload: Record<string, unknown>;
    transfer?: Transferable[];
    fileKey?: string;
    sourceBuffer?: ArrayBuffer;
    getPriority: () => number;
    isCancelled?: () => boolean;
    resolve: (res: WorkerResponse) => void;
    reject: (err: Error) => void;
}

interface WorkerSlot {
    worker: Worker;
    ready: boolean;
    busy: boolean;
    cachedFileKey: string | null;
    cachedAt: number;
    currentJob: QueuedWorkerJob | null;
}

interface DecodedEntry {
    url: string;
    width: number;
    height: number;
    downscaled: boolean;
    hasAlpha: boolean;
    inlineBytes: number;
    fullUrl?: string;
    fullBytes?: number;
}

class HeicWorkerPool {
    private workerUrl: string | null = null;
    private wasmBytes: Uint8Array | null = null;
    private wasmModulePromise: Promise<WebAssembly.Module | null> | null = null;
    private wasmModule: WebAssembly.Module | null = null;
    private wasmReady = false;
    private slots: WorkerSlot[] = [];
    private queue: QueuedWorkerJob[] = [];
    private nextId = 1;
    private readonly loadWasmBytes: () => Promise<Uint8Array>;
    readonly maxWorkers: number;

    constructor(loadWasmBytes: () => Promise<Uint8Array>) {
        this.loadWasmBytes = loadWasmBytes;
        const cores = typeof navigator !== 'undefined' && navigator.hardwareConcurrency
            ? navigator.hardwareConcurrency
            : 4;
        if (Platform.isMobileApp) {
            this.maxWorkers = Math.max(1, Math.min(cores, 2));
        } else {
            this.maxWorkers = Math.max(2, Math.min(cores - 1, 12));
        }
    }

    hasActiveWorkers(): boolean {
        return this.slots.length > 0;
    }

    private disposed = false;

    warmup() {
        // Start off-main-thread WASM decode & compile immediately on plugin load,
        // but only pre-warm 2 workers initially on desktop so we never contend with Obsidian startup.
        const initialWorkers = Platform.isMobileApp ? 1 : Math.min(2, this.maxWorkers);
        void this.ensureWasmModule().then(() => {
            if (this.disposed) return;
            while (this.slots.length < initialWorkers) {
                try {
                    this.createSlot();
                } catch {
                    break;
                }
            }
        }).catch(() => {
            // Ignore warmup failure.
        });
    }

    warmupMoreIdle() {
        if (Platform.isMobileApp || this.disposed) return;
        const targetWorkers = Math.min(6, this.maxWorkers);
        const step = () => {
            if (this.disposed || this.slots.length >= targetWorkers) return;
            if (!this.wasmReady) {
                void this.ensureWasmModule().then(() => scheduleIdle(step, 500)).catch(() => {});
                return;
            }
            try {
                this.createSlot();
            } catch {
                return;
            }
            if (this.slots.length < targetWorkers) {
                scheduleIdle(step, 500);
            }
        };
        scheduleIdle(step, 500);
    }

    inspect(fileKey: string, buffer: ArrayBuffer, getPriority: () => number): Promise<InspectResult> {
        return this.enqueue(
            { type: 'inspect', fileKey },
            { fileKey, sourceBuffer: buffer },
            getPriority
        ).then(res => {
            if ('kind' in res && res.kind === 'inspect') {
                return {
                    width: res.width,
                    height: res.height,
                    hasAlpha: res.hasAlpha,
                    lumaBits: res.lumaBits ?? 8,
                    hasThumbnail: res.hasThumbnail,
                    thumbW: res.thumbW,
                    thumbH: res.thumbH,
                    tiling: res.tiling
                };
            }
            throw new Error('unexpected inspect response');
        });
    }

    decodeThumbnail(
        fileKey: string,
        buffer: ArrayBuffer,
        maxDimension: number,
        getPriority: () => number,
        isCancelled?: () => boolean
    ): Promise<DecodedOutput> {
        return this.enqueue(
            { type: 'decodeThumbnail', fileKey, maxDimension },
            { fileKey, sourceBuffer: buffer },
            getPriority,
            isCancelled
        ).then(res => this.toDecodedOutput(res));
    }

    decodeFull(
        fileKey: string,
        buffer: ArrayBuffer,
        maxDimension: number,
        hasAlphaHint: boolean | undefined,
        getPriority: () => number,
        isCancelled?: () => boolean,
        hdrTransfer: HeicHdrTransfer = 'none',
        colorSpace: HeicColorSpace = 'srgb'
    ): Promise<DecodedOutput> {
        return this.enqueue(
            { type: 'decodeFull', fileKey, maxDimension, hasAlphaHint, hdrTransfer, colorSpace },
            { fileKey, sourceBuffer: buffer },
            getPriority,
            isCancelled
        ).then(res => this.toDecodedOutput(res));
    }

    encodeBitmap(bitmap: ImageBitmap, hasAlpha: boolean): Promise<Blob> {
        // Low priority (50000) so idle cache encoding never delays visible or prefetched decodes.
        return this.enqueue(
            { type: 'encodeBitmap', bitmap, hasAlpha },
            { transfer: [bitmap] },
            () => 50000
        ).then(res => {
            if ('kind' in res && res.kind === 'encodedBlob') {
                return res.blob;
            }
            throw new Error('unexpected encodeBitmap response');
        });
    }

    async decodeTiledParallel(
        fileKey: string,
        buffer: ArrayBuffer,
        tiling: TilingInfo,
        hasAlpha: boolean,
        lumaBits: number,
        targetW: number,
        targetH: number,
        getPriority: () => number,
        isCancelled: () => boolean,
        onSlice: (slice: TileSliceResult) => void,
        hdrTransfer: HeicHdrTransfer = 'none',
        colorSpace: HeicColorSpace = 'srgb'
    ): Promise<void> {
        const { numCols, numRows, tileW, tileH, imgW, imgH } = tiling;
        const scaleY = targetH / imgH;

        // 1-row work-stealing dispatch: workers dynamically pull the next row as soon as they finish,
        // eliminating straggler tails and painting top-to-bottom in ~100-250ms first-row latency.
        // Because each worker caches the parsed heif_context for fileKey, buffer is cloned at most
        // once per worker slot (not once per row).
        const promises: Promise<void>[] = [];

        for (let row = 0; row < numRows; row++) {
            const rowStart = row;
            const rowEnd = row + 1;
            const dstY = Math.floor(rowStart * tileH * scaleY);
            const dstEnd = rowEnd === numRows
                ? targetH
                : Math.min(targetH, Math.ceil(rowEnd * tileH * scaleY));
            const sliceH = Math.max(1, dstEnd - dstY);

            // Slightly prefer top rows so progressive rendering paints top-to-bottom smoothly.
            const rowBias = row * 0.25;
            const p = this.enqueue(
                {
                    type: 'decodeTileSlice',
                    fileKey,
                    hasAlpha,
                    lumaBits,
                    hdrTransfer,
                    colorSpace,
                    rowStart,
                    rowEnd,
                    numCols,
                    tileW,
                    tileH,
                    imgW,
                    imgH,
                    targetW,
                    targetH,
                    dstY,
                    sliceH
                },
                { fileKey, sourceBuffer: buffer },
                () => getPriority() + rowBias,
                isCancelled
            ).then(res => {
                if ('kind' in res && res.kind === 'tileSlice') {
                    onSlice({ bitmap: res.bitmap, dstY: res.dstY, sliceH: res.sliceH });
                    return;
                }
                throw new Error('unexpected tile slice response');
            });
            promises.push(p);
        }

        await Promise.all(promises);
    }

    dispose() {
        this.disposed = true;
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
        this.wasmBytes = null;
        this.wasmModule = null;
        this.wasmModulePromise = null;
        this.wasmReady = false;
    }

    private toDecodedOutput(res: WorkerResponse): DecodedOutput {
        if ('kind' in res) {
            if (res.kind === 'bitmap') {
                return {
                    kind: 'bitmap',
                    bitmap: res.bitmap,
                    width: res.width,
                    height: res.height,
                    downscaled: res.downscaled,
                    hasAlpha: res.hasAlpha
                };
            }
            if (res.kind === 'blob') {
                return {
                    kind: 'blob',
                    blob: res.blob,
                    width: res.width,
                    height: res.height,
                    downscaled: res.downscaled,
                    hasAlpha: res.hasAlpha
                };
            }
            if (res.kind === 'rgba') {
                return {
                    kind: 'rgba',
                    rgba: res.rgba,
                    width: res.width,
                    height: res.height,
                    downscaled: res.downscaled,
                    hasAlpha: res.hasAlpha
                };
            }
        }
        throw new Error('unexpected decode response');
    }

    private ensureWorkerUrl(): string {
        if (!this.workerUrl) {
            const blob = new Blob([__HEIC_WORKER_CODE__], { type: 'application/javascript' });
            this.workerUrl = URL.createObjectURL(blob);
        }
        return this.workerUrl;
    }

    private ensureWasmModule(): Promise<WebAssembly.Module | null> {
        if (this.wasmReady) return Promise.resolve(this.wasmModule);
        if (!this.wasmModulePromise) {
            this.wasmModulePromise = (async () => {
                // Load external libheif.wasm binary asynchronously (keeps main.js tiny for instant startup).
                const bytes = await this.loadWasmBytes();
                this.wasmBytes = bytes;
                try {
                    const mod = await WebAssembly.compile(bytes);
                    this.wasmModule = mod;
                } catch {
                    this.wasmModule = null;
                }
                this.wasmReady = true;
                return this.wasmModule;
            })();
        }
        return this.wasmModulePromise;
    }

    private postInitToWorker(worker: Worker, mod: WebAssembly.Module | null) {
        if (mod) {
            try {
                worker.postMessage({ type: 'init', wasmModule: mod });
                return;
            } catch {
                // Some Electron/WebView contexts disallow cloning WebAssembly.Module to blob: workers.
                // Fall back to transferring a copy of the raw WASM bytes.
                this.wasmModule = null;
            }
        }
        if (!this.wasmBytes) {
            throw new Error('libheif.wasm bytes not loaded');
        }
        const bytes = this.wasmBytes;
        const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        worker.postMessage({ type: 'init', wasmBytes: copy }, [copy]);
    }

    private enqueue(
        payload: Record<string, unknown>,
        opts: { transfer?: Transferable[]; fileKey?: string; sourceBuffer?: ArrayBuffer },
        getPriority: () => number,
        isCancelled?: () => boolean
    ): Promise<WorkerResponse> {
        return new Promise((resolve, reject) => {
            this.queue.push({
                payload,
                transfer: opts.transfer,
                fileKey: opts.fileKey,
                sourceBuffer: opts.sourceBuffer,
                getPriority,
                isCancelled,
                resolve,
                reject
            });
            void this.ensureWasmModule()
                .then(() => this.pump())
                .catch(err => {
                    reject(err instanceof Error ? err : new Error(String(err)));
                });
        });
    }

    private createSlot(): WorkerSlot {
        const worker = new Worker(this.ensureWorkerUrl());
        const slot: WorkerSlot = { worker, ready: false, busy: false, cachedFileKey: null, cachedAt: 0, currentJob: null };

        worker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
            const res = event.data;

            if ('type' in res && res.type === 'cacheEvicted') {
                if (slot.cachedFileKey === res.fileKey) {
                    slot.cachedFileKey = null;
                    slot.cachedAt = 0;
                }
                return;
            }

            if ('type' in res && res.type === 'ready') {
                if (res.ok) {
                    slot.ready = true;
                    this.pump();
                } else {
                    this.slots = this.slots.filter(s => s !== slot);
                    worker.terminate();
                    const err = new Error(res.error || 'HEIC worker init failed');
                    if (slot.currentJob) {
                        slot.currentJob.reject(err);
                        slot.currentJob = null;
                    }
                    this.pump();
                }
                return;
            }

            const job = slot.currentJob;
            slot.currentJob = null;
            slot.busy = false;
            this.pump();

            if (!job) return;
            if (!res.ok) {
                job.reject(new Error(res.error));
                return;
            }
            job.resolve(res);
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

        // Send pre-compiled WebAssembly.Module once (with automatic raw-bytes fallback).
        if (this.wasmReady) {
            this.postInitToWorker(worker, this.wasmModule);
        } else {
            void this.ensureWasmModule().then(mod => {
                if (this.slots.includes(slot)) {
                    this.postInitToWorker(worker, mod);
                }
            }).catch(err => {
                console.error('[HEIC Viewer] WASM init failed:', err);
            });
        }

        return slot;
    }

    private popBestJob(): QueuedWorkerJob | null {
        // Drop any cancelled queued jobs first.
        for (let i = this.queue.length - 1; i >= 0; i--) {
            const job = this.queue[i];
            if (job.isCancelled && job.isCancelled()) {
                this.queue.splice(i, 1);
                job.reject(new JobCancelledError());
            }
        }
        if (this.queue.length === 0) return null;

        let bestIdx = 0;
        let bestPrio = this.queue[0].getPriority();
        for (let i = 1; i < this.queue.length; i++) {
            const prio = this.queue[i].getPriority();
            if (prio < bestPrio) {
                bestPrio = prio;
                bestIdx = i;
            }
        }
        return this.queue.splice(bestIdx, 1)[0];
    }

    private pump() {
        if (!this.wasmReady) return;

        while (this.queue.length > 0) {
            const idleSlots = this.slots.filter(s => s.ready && !s.busy);
            if (idleSlots.length === 0) {
                if (this.slots.length < this.maxWorkers) {
                    try {
                        this.createSlot();
                    } catch (err) {
                        const job = this.queue.shift();
                        if (job) job.reject(err instanceof Error ? err : new Error(String(err)));
                    }
                }
                return;
            }

            const job = this.popBestJob();
            if (!job) return;

            // Prefer an idle worker that already holds this file's parsed heif_context (0-copy cache affinity).
            const now = Date.now();
            const isFreshCache = (s: WorkerSlot, key: string) =>
                s.cachedFileKey === key && (now - s.cachedAt) < 6000;
            const slot = (job.fileKey ? idleSlots.find(s => isFreshCache(s, job.fileKey!)) : undefined) || idleSlots[0];

            slot.busy = true;
            slot.currentJob = job;
            const id = this.nextId++;

            const msg: Record<string, unknown> = { ...job.payload, id };
            const transfer: Transferable[] = job.transfer ? [...job.transfer] : [];

            if (job.fileKey && job.sourceBuffer) {
                if (!isFreshCache(slot, job.fileKey)) {
                    const copy = job.sourceBuffer.slice(0);
                    msg.buffer = copy;
                    transfer.push(copy);
                    slot.cachedFileKey = job.fileKey;
                }
                slot.cachedAt = now;
            }

            slot.worker.postMessage(msg, transfer);
        }
    }
}

/* ========================================================================== *
 *  WebCodecs Worker Client (off-main-thread hardware decode + OffscreenCanvas)*
 * ========================================================================== */

interface WebCodecsWorkerSuccess {
    bitmap: ImageBitmap;
    width: number;
    height: number;
    downscaled: boolean;
    colorSpace: HeicColorSpace;
}

type WebCodecsWorkerMsg =
    | { id: number; ok: true; bitmap: ImageBitmap; width: number; height: number; downscaled: boolean; colorSpace?: HeicColorSpace }
    | { id: number; ok: false; workerUnsupported?: boolean; unsupported?: boolean; cancelled?: boolean; error?: string };

class WebCodecsWorkerClient {
    private worker: Worker | null = null;
    private workerUrl: string | null = null;
    private workerSupported = typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined';
    private nextId = 1;
    private inflight = new Map<number, {
        resolve: (val: WebCodecsWorkerSuccess | null) => void;
        reject: (err: Error) => void;
    }>();

    isSupported(): boolean {
        return this.workerSupported;
    }

    private ensureWorker(): Worker | null {
        if (!this.workerSupported) return null;
        if (this.worker) return this.worker;
        try {
            if (!this.workerUrl) {
                const blob = new Blob([__HEIC_WEBCODECS_WORKER_CODE__], { type: 'application/javascript' });
                this.workerUrl = URL.createObjectURL(blob);
            }
            const w = new Worker(this.workerUrl);
            w.addEventListener('message', (event: MessageEvent<WebCodecsWorkerMsg>) => {
                const msg = event.data;
                if (!msg || typeof msg.id !== 'number') return;
                const entry = this.inflight.get(msg.id);
                if (!entry) {
                    if (msg.ok && msg.bitmap) msg.bitmap.close();
                    return;
                }
                this.inflight.delete(msg.id);
                if (msg.ok) {
                    entry.resolve({
                        bitmap: msg.bitmap,
                        width: msg.width,
                        height: msg.height,
                        downscaled: msg.downscaled,
                        colorSpace: msg.colorSpace ?? 'srgb'
                    });
                    return;
                }
                if (msg.workerUnsupported) {
                    this.workerSupported = false;
                    this.terminateWorker();
                }
                if (msg.cancelled) {
                    entry.reject(new JobCancelledError());
                } else {
                    entry.resolve(null);
                }
            });
            w.addEventListener('error', () => {
                this.workerSupported = false;
                this.terminateWorker();
            });
            this.worker = w;
            return w;
        } catch {
            this.workerSupported = false;
            return null;
        }
    }

    private terminateWorker() {
        if (this.worker) {
            try {
                this.worker.terminate();
            } catch {
                // Ignore terminate error.
            }
            this.worker = null;
        }
        for (const entry of this.inflight.values()) {
            entry.resolve(null);
        }
        this.inflight.clear();
    }

    decode(
        buffer: ArrayBuffer,
        maxDimension: number,
        isCancelled: () => boolean
    ): Promise<WebCodecsWorkerSuccess | null> {
        if (!this.workerSupported || isCancelled()) return Promise.resolve(null);
        const worker = this.ensureWorker();
        if (!worker) return Promise.resolve(null);

        const id = this.nextId++;
        return new Promise((resolve, reject) => {
            this.inflight.set(id, { resolve, reject });
            try {
                // Transfer a copy so the caller's buffer stays intact for readPrefetch & fallback paths.
                const copy = buffer.slice(0);
                worker.postMessage({ type: 'decode', id, buffer: copy, maxDimension }, [copy]);
            } catch {
                this.inflight.delete(id);
                resolve(null);
            }
        });
    }

    dispose() {
        if (this.worker) {
            try {
                this.worker.postMessage({ type: 'dispose' });
            } catch {
                // Ignore.
            }
        }
        this.terminateWorker();
        if (this.workerUrl) {
            URL.revokeObjectURL(this.workerUrl);
            this.workerUrl = null;
        }
    }
}

/* ========================================================================== *
 *  Plugin: instant DOM observation, viewport-prioritized decoding & render   *
 * ========================================================================== */

interface ObservedEmbed {
    embed: HTMLElement;
    file: TFile;
    src: string;
    placeholder: HTMLElement;
    started: boolean;
}

interface LiveTarget {
    embed: HTMLElement;
    placeholder: HTMLElement;
    src: string;
    mountedCanvas: HTMLCanvasElement | null;
    paintedFull: boolean;
}

interface ActiveDecodeJob {
    key: string;
    file: TFile;
    targets: Map<HTMLElement, LiveTarget>;
    previewCanvas: HTMLCanvasElement | null;
    previewW: number;
    previewH: number;
    fullCanvas: HTMLCanvasElement | null;
    fullW: number;
    fullH: number;
    downscaled: boolean;
    hasAlpha: boolean;
    promise: Promise<DecodedEntry>;
}

export default class HeicViewerPlugin extends Plugin {
    settings!: HeicViewerSettings;

    private pool!: HeicWorkerPool;
    private webCodecs!: WebCodecsHeicDecoder;
    private webCodecsWorker!: WebCodecsWorkerClient;
    private cache = new Map<string, DecodedEntry>();
    private cacheOrder: string[] = [];
    private totalCacheBytes = 0;
    private activeJobs = new Map<string, ActiveDecodeJob>();
    private pendingFull = new Map<string, Promise<string>>();
    private readPrefetch = new Map<string, Promise<ArrayBuffer>>();
    private readonly MAX_CACHE_BYTES = Platform.isMobileApp ? 60 * 1024 * 1024 : 150 * 1024 * 1024;
    private readonly MIN_CACHE_ENTRIES = 4;

    private intersectionObserver: IntersectionObserver | null = null;
    private observedMap = new WeakMap<Element, ObservedEmbed>();
    private processedEmbeds = new WeakSet<HTMLElement>();
    private mutationObserver: MutationObserver | null = null;
    private pendingScanRoots = new Set<ParentNode>();
    private scanScheduled = false;
    private unloaded = false;
    private heicIndexBuilt = false;
    private heicByPath = new Map<string, TFile>();
    private heicByName = new Map<string, TFile[]>();

    private debugLog(event: string, detail: string) {
        try {
            const g = window as unknown as { __heicDebugLog?: string[] };
            if (!g.__heicDebugLog) g.__heicDebugLog = [];
            g.__heicDebugLog.push(`${Math.round(performance.now())}ms ${event} ${detail}`);
            if (g.__heicDebugLog.length > 60) g.__heicDebugLog.shift();
        } catch {
            // Ignore.
        }
    }

    private async loadExternalWasmBytes(): Promise<Uint8Array> {
        const pluginDir = this.manifest.dir || `${this.app.vault.configDir}/plugins/${this.manifest.id}`;
        const wasmRelPath = `${pluginDir}/libheif.wasm`;
        const adapter = this.app.vault.adapter as unknown as {
            getFullPath?: (p: string) => string;
            getResourcePath?: (p: string) => string;
            readBinary: (p: string) => Promise<ArrayBuffer>;
        };

        // 1. Desktop: direct Node fs read from OS page cache (~1ms, zero IPC/Base64).
        if (Platform.isDesktopApp && typeof adapter.getFullPath === 'function') {
            try {
                const fullPath = adapter.getFullPath(wasmRelPath);
                if (fullPath) {
                    // eslint-disable-next-line @typescript-eslint/no-var-requires
                    const fsPromises = (require('fs') as typeof import('fs')).promises;
                    const nodeBuf = await fsPromises.readFile(fullPath);
                    if (nodeBuf.byteLength > 0) {
                        return new Uint8Array(nodeBuf.buffer, nodeBuf.byteOffset, nodeBuf.byteLength);
                    }
                }
            } catch {
                // Fall through to fetch / adapter.readBinary.
            }
        }

        // 2. Mobile & fallback: stream raw binary via local asset URL.
        if (typeof adapter.getResourcePath === 'function') {
            try {
                const url = adapter.getResourcePath(wasmRelPath);
                if (url) {
                    const res = await fetch(url);
                    if (res.ok) {
                        const ab = await res.arrayBuffer();
                        if (ab.byteLength > 0) return new Uint8Array(ab);
                    }
                }
            } catch {
                // Fall through to adapter.readBinary.
            }
        }

        // 3. Universal Obsidian DataAdapter fallback.
        const ab = await adapter.readBinary(wasmRelPath);
        if (!ab || ab.byteLength === 0) {
            throw new Error(`Missing ${wasmRelPath}`);
        }
        return new Uint8Array(ab);
    }

    async onload() {
        this.unloaded = false;
        await this.loadSettings();
        this.pool = new HeicWorkerPool(() => this.loadExternalWasmBytes());
        this.webCodecs = new WebCodecsHeicDecoder(Platform.isMobileApp ? 2 : 4);
        this.webCodecsWorker = new WebCodecsWorkerClient();
        // On mobile with WebCodecs available, skip eager WASM warmup to save RAM & startup CPU;
        // WASM still initializes automatically on-demand if any image falls back.
        if (!Platform.isMobileApp || !this.webCodecs.isAvailable()) {
            this.pool.warmup();
        }
        this.addSettingTab(new HeicSettingTab(this.app, this));

        // 1. Single shared IntersectionObserver with 1-screen-ahead prefetch margin.
        this.intersectionObserver = new IntersectionObserver(
            entries => this.handleIntersections(entries),
            { rootMargin: '1000px 0px' }
        );

        // 2. Reading View: instant trigger when already mounted (unmounted nodes are caught by MutationObserver).
        this.registerMarkdownPostProcessor(el => {
            if (el.isConnected) {
                this.scanRoot(el);
            }
        });

        // 3. Live Preview / Canvas / Thino / dynamic DOM: MutationObserver batched to animation frame.
        // Attached inside onLayoutReady so we don't scan hundreds of unrelated workspace DOM nodes during startup.
        this.mutationObserver = new MutationObserver(mutations => {
            for (const m of mutations) {
                if (m.type === 'attributes') {
                    const target = m.target;
                    if (target && target.instanceOf(HTMLElement) && target.classList.contains('internal-embed')) {
                        this.scheduleScan(target);
                    }
                    continue;
                }
                const target = m.target;
                if (
                    target &&
                    target.instanceOf(HTMLElement) &&
                    target.classList.contains('internal-embed') &&
                    !target.querySelector('.heic-own')
                ) {
                    this.scheduleScan(target);
                }
                for (let i = 0; i < m.addedNodes.length; i++) {
                    const node = m.addedNodes[i];
                    if (node.nodeType !== Node.ELEMENT_NODE) continue;
                    const el = node as HTMLElement;
                    if (el.classList.contains('heic-own')) continue;
                    if (
                        el.classList.contains('internal-embed') ||
                        el.querySelector('.internal-embed')
                    ) {
                        this.scheduleScan(el.parentElement || el);
                    }
                }
            }
        });

        // 4. Event-driven vault/workspace/visibility triggers (no idle polling interval).
        this.registerEvent(this.app.workspace.on('layout-change', () => this.scheduleScan(activeDocument)));
        this.registerEvent(this.app.workspace.on('active-leaf-change', () => this.scheduleScan(activeDocument)));
        this.registerEvent(this.app.metadataCache.on('resolved', () => this.scheduleScan(activeDocument)));
        this.registerEvent(this.app.vault.on('create', f => {
            if (f instanceof TFile && this.isHeicPath(f.path)) {
                if (this.heicIndexBuilt) this.indexHeicFile(f);
                this.scheduleScan(activeDocument);
            }
        }));
        this.registerEvent(this.app.vault.on('delete', f => {
            if (f instanceof TFile && this.heicIndexBuilt && this.isHeicPath(f.path)) {
                this.unindexHeicPath(f.path);
            }
        }));
        this.registerEvent(this.app.vault.on('rename', (f, oldPath) => {
            if (this.heicIndexBuilt && this.isHeicPath(oldPath)) {
                this.unindexHeicPath(oldPath);
            }
            if (f instanceof TFile && this.isHeicPath(f.path)) {
                if (this.heicIndexBuilt) this.indexHeicFile(f);
                this.scheduleScan(activeDocument);
            }
        }));
        this.registerEvent(this.app.vault.on('modify', f => {
            if (!(f instanceof TFile)) return;
            if (!this.isHeicPath(f.path)) return;
            const newKey = this.cacheKey(f);
            // Only re-render embeds whose rendered file version actually changed.
            activeDocument.querySelectorAll('.internal-embed').forEach(el => {
                if (!el.instanceOf(HTMLElement)) return;
                const rawSrc = el.getAttribute('src');
                if (!rawSrc) return;
                const src = rawSrc.split('|')[0].trim();
                const resolved = this.resolveHeicFile(src);
                if (resolved && resolved.path === f.path && el.getAttribute('data-heic-key') !== newKey) {
                    this.processedEmbeds.delete(el);
                    this.scheduleScan(el);
                }
            });
        }));
        this.registerDomEvent(activeDocument, 'visibilitychange', () => {
            if (activeDocument.visibilityState === 'visible') {
                this.scheduleScan(activeDocument);
            }
        });
        this.app.workspace.onLayoutReady(() => {
            if (this.unloaded) return;
            this.mutationObserver?.observe(activeDocument.body, {
                childList: true,
                subtree: true,
                attributes: true,
                attributeFilter: ['src']
            });
            this.scheduleScan(activeDocument);
            if (!Platform.isMobileApp) {
                this.pool.warmupMoreIdle();
            }
        });
    }

    onunload() {
        this.unloaded = true;
        this.mutationObserver?.disconnect();
        this.mutationObserver = null;
        this.intersectionObserver?.disconnect();
        this.intersectionObserver = null;
        this.pendingScanRoots.clear();

        this.pool?.dispose();
        this.webCodecsWorker?.dispose();
        this.webCodecs?.dispose();
        activeDocument.body.removeClass('heic-lightbox-open');
        activeDocument.querySelectorAll('.heic-lightbox').forEach(el => el.remove());
        activeDocument.getElementById('heic-lightbox-runtime-style')?.remove();
        this.cache.forEach(entry => {
            URL.revokeObjectURL(entry.url);
            if (entry.fullUrl) URL.revokeObjectURL(entry.fullUrl);
        });
        this.cache.clear();
        this.cacheOrder = [];
        this.totalCacheBytes = 0;
        this.activeJobs.clear();
        this.pendingFull.clear();
        this.readPrefetch.clear();
        this.heicByPath.clear();
        this.heicByName.clear();
        this.heicIndexBuilt = false;
    }

    async loadSettings() {
        const data = (await this.loadData()) as Partial<HeicViewerSettings> | null;
        this.settings = Object.assign({}, DEFAULT_SETTINGS, data);
    }

    async saveSettings() {
        await this.saveData(this.settings);
        this.refreshRenderedImages();
    }

    /* ---- Instant DOM scanning (no 300ms polling) --------------------------- */

    private scheduleScan(root: ParentNode) {
        this.pendingScanRoots.add(root);
        if (this.scanScheduled) return;
        this.scanScheduled = true;
        requestAnimationFrame(() => {
            this.scanScheduled = false;
            const roots = [...this.pendingScanRoots];
            this.pendingScanRoots.clear();
            for (const r of roots) {
                this.scanRoot(r);
            }
        });
    }

    private scanRoot(root: ParentNode) {
        const embeds: HTMLElement[] = [];
        if (root.instanceOf(HTMLElement) && root.classList.contains('internal-embed')) {
            embeds.push(root);
        }
        root.querySelectorAll('.internal-embed').forEach(el => {
            if (el.instanceOf(HTMLElement)) embeds.push(el);
        });

        for (const el of embeds) {
            if (!el.isConnected) continue;
            const rawSrc = el.getAttribute('src');
            if (!rawSrc) continue;

            const src = rawSrc.split('|')[0].trim();
            const lower = src.toLowerCase();
            if (!lower.endsWith('.heic') && !lower.endsWith('.heif')) continue;

            this.ensureRendered(el, src);

            const visual = el.querySelector('.heic-image');
            if (visual && visual.instanceOf(HTMLElement)) this.applySize(el, visual);

            el.childNodes.forEach(child => {
                if (child.nodeType === Node.TEXT_NODE) {
                    if (child.textContent && child.textContent.trim().length > 0) {
                        child.textContent = '';
                    }
                    return;
                }
                if (!child.instanceOf(HTMLElement)) return;
                if (child.hasClass('heic-own')) return;
                if (child.getCssPropertyValue('display') === 'none') return;
                child.setCssStyles({ display: 'none' });
            });
        }
    }

    private applySize(embed: HTMLElement, visual: HTMLElement) {
        const { width, height } = readEmbedSize(embed);
        const signature = `${width ?? ''}x${height ?? ''}`;
        if (visual.getAttribute('data-heic-size') === signature) return;
        visual.setAttribute('data-heic-size', signature);

        visual.setCssStyles({
            width: width ? `${width}px` : 'auto',
            height: height ? `${height}px` : 'auto',
            maxWidth: '100%'
        });
    }

    private cacheKey(file: TFile): string {
        return `${file.path}:${file.stat.mtime}:${file.stat.size}`;
    }

    private isHeicPath(p: string): boolean {
        const lower = p.toLowerCase();
        return lower.endsWith('.heic') || lower.endsWith('.heif');
    }

    private ensureHeicIndex() {
        if (this.heicIndexBuilt) return;
        this.heicIndexBuilt = true;
        this.heicByPath.clear();
        this.heicByName.clear();
        for (const f of this.app.vault.getFiles()) {
            if (this.isHeicPath(f.path)) {
                this.indexHeicFile(f);
            }
        }
    }

    private indexHeicFile(f: TFile) {
        const lowerPath = f.path.toLowerCase();
        this.heicByPath.set(lowerPath, f);
        const slash = lowerPath.lastIndexOf('/');
        const name = slash >= 0 ? lowerPath.slice(slash + 1) : lowerPath;
        let list = this.heicByName.get(name);
        if (!list) {
            list = [];
            this.heicByName.set(name, list);
        }
        if (!list.includes(f)) list.push(f);
    }

    private unindexHeicPath(path: string) {
        const lowerPath = path.toLowerCase();
        const existing = this.heicByPath.get(lowerPath);
        this.heicByPath.delete(lowerPath);
        const slash = lowerPath.lastIndexOf('/');
        const name = slash >= 0 ? lowerPath.slice(slash + 1) : lowerPath;
        const list = this.heicByName.get(name);
        if (list) {
            const next = list.filter(item => item !== existing && item.path.toLowerCase() !== lowerPath);
            if (next.length > 0) this.heicByName.set(name, next);
            else this.heicByName.delete(name);
        }
    }

    private resolveHeicFile(src: string): TFile | null {
        const activeFile = this.app.workspace.getActiveFile();
        const sourcePath = activeFile ? activeFile.path : '';
        const direct = this.app.metadataCache.getFirstLinkpathDest(src, sourcePath);
        if (direct instanceof TFile) return direct;

        // Strip leading ../ or ./ for relative paths rendered in custom views (e.g. Thino/Memos) without an active file.
        const cleaned = decodeURIComponent(src).replace(/^(?:\.\.\/|\.\/)+/, '');
        const byCleaned = this.app.metadataCache.getFirstLinkpathDest(cleaned, sourcePath);
        if (byCleaned instanceof TFile) return byCleaned;

        // O(1) lookup via HEIC-only index (avoids scanning the entire vault on every embed during startup).
        this.ensureHeicIndex();
        const lowerCleaned = cleaned.toLowerCase();
        const exact = this.heicByPath.get(lowerCleaned);
        if (exact) return exact;

        const slash = lowerCleaned.lastIndexOf('/');
        const baseName = slash >= 0 ? lowerCleaned.slice(slash + 1) : lowerCleaned;
        const candidates = this.heicByName.get(baseName);
        if (candidates) {
            for (const f of candidates) {
                const p = f.path.toLowerCase();
                if (p === lowerCleaned || p.endsWith('/' + lowerCleaned)) {
                    return f;
                }
            }
        }
        return null;
    }

    private ensureRendered(embed: HTMLElement, src: string) {
        if (this.processedEmbeds.has(embed) && embed.querySelector('.heic-own')) return;

        const file = this.resolveHeicFile(src);
        if (!file) return;

        const key = this.cacheKey(file);
        this.processedEmbeds.add(embed);
        embed.setAttribute('data-heic-key', key);
        // Remove any stale cloned .heic-own placeholders left over from framework innerHTML copies.
        embed.querySelectorAll('.heic-own').forEach(node => node.remove());

        // 1. Hot memory cache hit -> instant <img>.
        const cached = this.cache.get(key);
        if (cached) {
            this.debugLog('ensure:cache', file.name);
            this.remember(key, cached);
            this.showCachedImage(embed, file, cached, src);
            return;
        }

        // 2. Active decode job for this exact file version -> instant zero-flash handoff / join!
        const activeJob = this.activeJobs.get(key);
        if (activeJob) {
            if (activeJob.fullCanvas) {
                this.debugLog('ensure:job-full', file.name);
                const clone = this.createDisplayCanvas(
                    embed,
                    file,
                    src,
                    activeJob.fullW,
                    activeJob.fullH,
                    activeJob.downscaled,
                    activeJob.hasAlpha,
                    key,
                    true
                );
                const cloneCtx = clone.getContext('2d');
                if (cloneCtx) {
                    cloneCtx.drawImage(activeJob.fullCanvas, 0, 0);
                    clone.setAttribute('data-heic-painted', 'full');
                    return;
                }
                clone.remove();
            }

            if (activeJob.previewCanvas) {
                this.debugLog('ensure:job-prev', file.name);
                const previewClone = this.createDisplayCanvas(
                    embed,
                    file,
                    src,
                    activeJob.previewW,
                    activeJob.previewH,
                    true,
                    false,
                    key,
                    true
                );
                const previewCtx = previewClone.getContext('2d');
                if (previewCtx) {
                    previewCtx.drawImage(activeJob.previewCanvas, 0, 0);
                    activeJob.targets.set(embed, {
                        embed,
                        placeholder: previewClone,
                        src,
                        mountedCanvas: previewClone,
                        paintedFull: false
                    });
                    return;
                }
                previewClone.remove();
            }

            // Job is still reading initial bytes; join its target list so this embed immediately
            // receives both the Exif preview AND the final canvas the millisecond they arrive.
            this.debugLog('ensure:job-join', file.name);
            const embedSize = readEmbedSize(embed);
            const placeholder = embed.createEl('div', {
                text: '',
                cls: 'heic-own heic-placeholder'
            });
            stylePlaceholder(placeholder, false, embedSize);
            window.setTimeout(() => {
                if (placeholder.isConnected && !placeholder.textContent) {
                    placeholder.setText('Decoding HEIC…');
                }
            }, 250);
            activeJob.targets.set(embed, {
                embed,
                placeholder,
                src,
                mountedCanvas: null,
                paintedFull: false
            });
            return;
        }

        // 3. No active job yet: mount clean empty box (only show "Decoding HEIC…" if still waiting
        // after 250ms so fast Exif previews appear directly with zero text flashes).
        const embedSize = readEmbedSize(embed);
        const placeholder = embed.createEl('div', {
            text: '',
            cls: 'heic-own heic-placeholder'
        });
        stylePlaceholder(placeholder, false, embedSize);

        const obsEntry: ObservedEmbed = {
            embed,
            file,
            src,
            placeholder,
            started: false
        };

        const armDelayedLabel = () => {
            window.setTimeout(() => {
                if (placeholder.isConnected && !placeholder.textContent) {
                    placeholder.setText('Decoding HEIC…');
                }
            }, 250);
        };

        // Synchronous first-screen fast path: if already inside/near viewport OR layout hasn't
        // settled yet (0x0 right after mount), start decode immediately without waiting for IO.
        const rect = placeholder.getBoundingClientRect();
        const vh = activeWindow?.innerHeight || window.innerHeight || 900;
        const layoutPending = rect.width === 0 && rect.height === 0;
        if (layoutPending || (rect.bottom >= -1000 && rect.top <= vh + 1000)) {
            obsEntry.started = true;
            this.debugLog('ensure:start-sync', file.name);
            armDelayedLabel();
            void this.startOrJoinDecode(obsEntry);
            return;
        }

        this.observedMap.set(placeholder, obsEntry);
        this.intersectionObserver?.observe(placeholder);
    }

    private handleIntersections(entries: IntersectionObserverEntry[]) {
        // Sort newly visible items top-to-bottom so the top image gets first crack at I/O & workers.
        const visible = entries
            .filter(e => e.isIntersecting)
            .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);

        for (const ioEntry of visible) {
            const item = this.observedMap.get(ioEntry.target);
            if (!item || item.started) continue;
            item.started = true;
            this.intersectionObserver?.unobserve(ioEntry.target);
            const ph = item.placeholder;
            window.setTimeout(() => {
                if (ph.isConnected && !ph.textContent) {
                    ph.setText('Decoding HEIC…');
                }
            }, 250);
            this.debugLog('ensure:start-io', item.file.name);
            void this.startOrJoinDecode(item);
        }
    }

    private async readFileBinaryOnce(
        file: TFile,
        onHead?: (headBuf: ArrayBuffer) => void
    ): Promise<ArrayBuffer> {
        const HEAD_BYTES = 131072; // 128KB covers meta + Exif JPEG thumbnail at start of HEIC

        // 1. Desktop: direct Node fs.promises.readFile from OS page cache (zero HTTP/IPC overhead).
        if (Platform.isDesktopApp) {
            try {
                const adapter = this.app.vault.adapter as unknown as { getFullPath?: (p: string) => string };
                const fullPath = typeof adapter.getFullPath === 'function' ? adapter.getFullPath(file.path) : null;
                if (fullPath) {
                    // eslint-disable-next-line @typescript-eslint/no-var-requires
                    const fsPromises = (require('fs') as typeof import('fs')).promises;
                    const nodeBuf = await fsPromises.readFile(fullPath);
                    if (nodeBuf.byteLength > 0) {
                        return nodeBuf.buffer.slice(nodeBuf.byteOffset, nodeBuf.byteOffset + nodeBuf.byteLength);
                    }
                }
            } catch {
                // Fall through to fetch / readBinary.
            }
        }

        // 2. Mobile & fallback: single fetch(getResourcePath) streaming raw binary over local asset HTTP.
        // When streaming with onHead, fire the 128KB Exif preview callback as soon as the first 128KB
        // arrives — zero extra HTTP requests and instant preview even before an 8-12MB HEIC finishes reading.
        try {
            const resourceUrl = this.app.vault.getResourcePath(file);
            if (resourceUrl) {
                const res = await fetch(resourceUrl);
                if (res.ok) {
                    if (onHead && file.stat.size > 256 * 1024 && res.body && typeof res.body.getReader === 'function') {
                        const reader = res.body.getReader();
                        const chunks: Uint8Array[] = [];
                        let total = 0;
                        let headFired = false;
                        for (;;) {
                            const { done, value } = await reader.read();
                            if (done) break;
                            if (value && value.byteLength > 0) {
                                chunks.push(value);
                                total += value.byteLength;
                                if (!headFired && total >= HEAD_BYTES) {
                                    headFired = true;
                                    const head = new Uint8Array(HEAD_BYTES);
                                    let pos = 0;
                                    for (const c of chunks) {
                                        const take = Math.min(c.byteLength, HEAD_BYTES - pos);
                                        head.set(c.subarray(0, take), pos);
                                        pos += take;
                                        if (pos >= HEAD_BYTES) break;
                                    }
                                    try {
                                        onHead(head.buffer);
                                    } catch {
                                        // Ignore preview callback errors.
                                    }
                                }
                            }
                        }
                        if (total > 0) {
                            if (chunks.length === 1 && chunks[0].byteOffset === 0 && chunks[0].byteLength === chunks[0].buffer.byteLength) {
                                return chunks[0].buffer as ArrayBuffer;
                            }
                            const out = new Uint8Array(total);
                            let offset = 0;
                            for (const c of chunks) {
                                out.set(c, offset);
                                offset += c.byteLength;
                            }
                            return out.buffer;
                        }
                    } else {
                        const buf = await res.arrayBuffer();
                        if (buf.byteLength > 0) {
                            return buf;
                        }
                    }
                }
            }
        } catch {
            // Fall back to Obsidian's vault.readBinary.
        }
        return await this.app.vault.readBinary(file);
    }

    private async readFileBinaryFast(
        file: TFile,
        onHead?: (headBuf: ArrayBuffer) => void
    ): Promise<ArrayBuffer> {
        // Guard against reading a freshly pasted/uploaded/synced HEIC mid-write (which truncates
        // bottom-row tiles at the end of mdat and produces green stripes at the bottom of the image).
        let buf = await this.readFileBinaryOnce(file, onHead);
        const isFresh = Date.now() - file.stat.mtime < 5000;
        if (isFresh && (buf.byteLength < file.stat.size || !parseHeicForWebCodecs(buf))) {
            for (let attempt = 0; attempt < 3; attempt++) {
                await new Promise<void>(resolve => window.setTimeout(resolve, 150));
                const next = await this.readFileBinaryOnce(file);
                if (next.byteLength >= buf.byteLength) {
                    buf = next;
                }
                if (buf.byteLength >= file.stat.size && parseHeicForWebCodecs(buf)) {
                    break;
                }
            }
        }
        return buf;
    }

    private async readFileHeadDesktop(file: TFile): Promise<ArrayBuffer | null> {
        const HEAD_BYTES = 131072;
        if (!Platform.isDesktopApp || file.stat.size <= 256 * 1024) return null;
        try {
            const adapter = this.app.vault.adapter as unknown as { getFullPath?: (p: string) => string };
            const fullPath = typeof adapter.getFullPath === 'function' ? adapter.getFullPath(file.path) : null;
            if (!fullPath) return null;
            // eslint-disable-next-line @typescript-eslint/no-var-requires
            const fsPromises = (require('fs') as typeof import('fs')).promises;
            const fh = await fsPromises.open(fullPath, 'r');
            try {
                const len = Math.min(HEAD_BYTES, file.stat.size);
                const nodeBuf = Buffer.allocUnsafe(len);
                const { bytesRead } = await fh.read(nodeBuf, 0, len, 0);
                if (bytesRead > 32) {
                    return nodeBuf.buffer.slice(nodeBuf.byteOffset, nodeBuf.byteOffset + bytesRead);
                }
            } finally {
                await fh.close();
            }
        } catch {
            return null;
        }
        return null;
    }

    private readBinaryPrefetched(
        file: TFile,
        onHead?: (headBuf: ArrayBuffer) => void
    ): Promise<ArrayBuffer> {
        const key = this.cacheKey(file);
        const existing = this.readPrefetch.get(key);
        if (existing) return existing;

        const task = this.readFileBinaryFast(file, onHead);
        this.readPrefetch.set(key, task);
        task.finally(() => {
            // Keep briefly for concurrent tile/duplicate embeds, then release reference to free RAM.
            window.setTimeout(() => {
                if (this.readPrefetch.get(key) === task) {
                    this.readPrefetch.delete(key);
                }
            }, 2000);
        });
        return task;
    }

    private broadcastPreview(
        job: ActiveDecodeJob,
        sourceCanvas: HTMLCanvasElement,
        width: number,
        height: number
    ) {
        if (job.fullCanvas || this.unloaded) return;
        job.previewCanvas = sourceCanvas;
        job.previewW = width;
        job.previewH = height;
        this.debugLog('preview-ready', `${job.file.name} targets=${job.targets.size}`);

        let primaryUsed = false;
        for (const target of job.targets.values()) {
            if (!target.embed.isConnected || target.paintedFull || target.mountedCanvas) continue;
            let mountEl: HTMLCanvasElement;
            if (!primaryUsed && !sourceCanvas.isConnected) {
                primaryUsed = true;
                this.configureDisplayCanvas(sourceCanvas, target.embed, job.file, target.src, width, height, true, false, job.key);
                mountEl = sourceCanvas;
            } else {
                const clone = this.createDisplayCanvas(target.embed, job.file, target.src, width, height, true, false, job.key, false);
                const cloneCtx = clone.getContext('2d');
                if (!cloneCtx) continue;
                cloneCtx.drawImage(sourceCanvas, 0, 0);
                mountEl = clone;
            }
            target.mountedCanvas = mountEl;
            this.mountDisplayCanvas(target.embed, target.placeholder, mountEl);
        }
    }

    private broadcastFull(
        job: ActiveDecodeJob,
        sourceCanvas: HTMLCanvasElement,
        width: number,
        height: number,
        downscaled: boolean,
        hasAlpha: boolean
    ) {
        if (this.unloaded) return;
        job.fullCanvas = sourceCanvas;
        job.fullW = width;
        job.fullH = height;
        job.downscaled = downscaled;
        job.hasAlpha = hasAlpha;
        this.debugLog('full-ready', `${job.file.name} targets=${job.targets.size}`);

        let primaryUsed = false;
        for (const target of job.targets.values()) {
            if (!target.embed.isConnected || target.paintedFull) continue;
            let mountEl: HTMLCanvasElement;
            if (!primaryUsed && !sourceCanvas.isConnected) {
                primaryUsed = true;
                this.configureDisplayCanvas(sourceCanvas, target.embed, job.file, target.src, width, height, downscaled, hasAlpha, job.key);
                mountEl = sourceCanvas;
            } else {
                const clone = this.createDisplayCanvas(target.embed, job.file, target.src, width, height, downscaled, hasAlpha, job.key, false);
                const cloneCtx = clone.getContext('2d');
                if (!cloneCtx) continue;
                cloneCtx.drawImage(sourceCanvas, 0, 0);
                mountEl = clone;
            }
            mountEl.setAttribute('data-heic-painted', 'full');
            const toReplace = target.mountedCanvas && target.mountedCanvas.isConnected
                ? target.mountedCanvas
                : target.placeholder;
            this.mountDisplayCanvas(target.embed, toReplace, mountEl);
            if (target.mountedCanvas && target.mountedCanvas.isConnected && target.mountedCanvas !== mountEl) {
                target.mountedCanvas.remove();
            }
            if (target.placeholder.isConnected && target.placeholder !== mountEl) {
                target.placeholder.remove();
            }
            target.mountedCanvas = mountEl;
            target.paintedFull = true;
        }
    }

    private async buildExifPreviewForJob(job: ActiveDecodeJob, exif: ExifJpegPreview): Promise<void> {
        if (job.fullCanvas || job.previewCanvas || this.unloaded) return;
        const srcW = exif.displayWidth > 0 ? exif.displayWidth : exif.thumbWidth;
        const srcH = exif.displayHeight > 0 ? exif.displayHeight : exif.thumbHeight;
        const { targetW, targetH } = computeTargetSize(srcW, srcH, INLINE_MAX_DIMENSION);

        const blob = new Blob([exif.jpeg], { type: 'image/jpeg' });
        let bmp: ImageBitmap | null = null;
        try {
            if (typeof createImageBitmap === 'function') {
                bmp = await createImageBitmap(blob);
            }
        } catch {
            bmp = null;
        }
        if (!bmp) return;
        if (job.fullCanvas || job.previewCanvas || this.unloaded) {
            bmp.close();
            return;
        }

        const preview = activeDocument.createElement('canvas');
        preview.width = targetW;
        preview.height = targetH;
        const ctx = preview.getContext('2d');
        if (!ctx) {
            bmp.close();
            return;
        }
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'medium';

        // If the Exif thumbnail orientation differs from the primary image's irot display aspect, rotate it to match.
        const primaryPortrait = srcH > srcW;
        const thumbPortrait = bmp.height > bmp.width;
        const needsPrimaryRot = exif.rotationCCW !== 0 && primaryPortrait !== thumbPortrait;
        if (needsPrimaryRot || exif.mirrorAxis !== null) {
            ctx.save();
            ctx.translate(targetW / 2, targetH / 2);
            if (exif.mirrorAxis === 0) ctx.scale(1, -1);
            else if (exif.mirrorAxis === 1) ctx.scale(-1, 1);
            if (needsPrimaryRot) ctx.rotate((-exif.rotationCCW * Math.PI) / 180);
            const swap = needsPrimaryRot && (exif.rotationCCW === 90 || exif.rotationCCW === 270);
            const dw = swap ? targetH : targetW;
            const dh = swap ? targetW : targetH;
            ctx.drawImage(bmp, -dw / 2, -dh / 2, dw, dh);
            ctx.restore();
        } else {
            ctx.drawImage(bmp, 0, 0, targetW, targetH);
        }
        bmp.close();

        this.broadcastPreview(job, preview, targetW, targetH);
    }

    /* ---- Live zero-encode-first-paint rendering pipeline ------------------- */

    private async startOrJoinDecode(item: ObservedEmbed) {
        const { embed, file, src, placeholder } = item;
        const key = this.cacheKey(file);

        // Re-check cache in case another embed finished while this item was queued in IO.
        const cached = this.cache.get(key);
        if (cached) {
            placeholder.remove();
            this.remember(key, cached);
            this.showCachedImage(embed, file, cached, src);
            return;
        }

        // If a job is already running for this file version, join it (instant handoff if already painted).
        const existingJob = this.activeJobs.get(key);
        if (existingJob) {
            const target: LiveTarget = {
                embed,
                placeholder,
                src,
                mountedCanvas: null,
                paintedFull: false
            };
            existingJob.targets.set(embed, target);
            if (existingJob.fullCanvas) {
                this.broadcastFull(
                    existingJob,
                    existingJob.fullCanvas,
                    existingJob.fullW,
                    existingJob.fullH,
                    existingJob.downscaled,
                    existingJob.hasAlpha
                );
            } else if (existingJob.previewCanvas) {
                this.broadcastPreview(existingJob, existingJob.previewCanvas, existingJob.previewW, existingJob.previewH);
            }
            return;
        }

        const targets = new Map<HTMLElement, LiveTarget>([
            [embed, { embed, placeholder, src, mountedCanvas: null, paintedFull: false }]
        ]);

        const getPriority = () => {
            let best = Number.POSITIVE_INFINITY;
            for (const t of targets.values()) {
                const p = viewportPriorityFor(t.embed);
                if (p < best) best = p;
            }
            return Number.isFinite(best) ? best : 0;
        };
        // Never cancel an already-started decode due to transient DOM detaches or tab animations:
        // cancelling mid-decode throws away finished work, flashes a second "Decoding HEIC…" box,
        // and triggers a duplicate decode. Only abort on plugin unload.
        const isCancelled = () => this.unloaded;
        const maxDimension = INLINE_MAX_DIMENSION;
        const fileKey = key;

        let job!: ActiveDecodeJob;
        let exifStarted = false;
        const triggerExifFrom = (buf: ArrayBuffer) => {
            if (exifStarted || job.fullCanvas || job.previewCanvas || this.unloaded) return;
            const exif = extractExifJpegThumbnail(buf);
            if (exif) {
                exifStarted = true;
                void this.buildExifPreviewForJob(job, exif);
            }
        };

        const task = (async (): Promise<DecodedEntry> => {
            // Single streaming read on mobile fires triggerExifFrom as soon as the first 128KB arrives;
            // on desktop, parallel 128KB fs.open peek triggers Exif preview in ~1ms.
            const fullReadPromise = this.readBinaryPrefetched(file, triggerExifFrom);
            if (Platform.isDesktopApp) {
                void this.readFileHeadDesktop(file).then(headBuf => {
                    if (headBuf) triggerExifFrom(headBuf);
                }).catch(() => {});
            }

            const buffer = await fullReadPromise;
            if (isCancelled()) throw new JobCancelledError();

            // Fallback Exif preview if file was <=256KB or stream callback didn't run.
            triggerExifFrom(buffer);

            // Parse container once in pure JS (<1ms): serves both WebCodecs capability pre-check
            // AND fast-path tiling metadata (skipping the serial WASM inspect round-trip!).
            const parsed = parseHeicForWebCodecs(buffer);
            const webCodecsSupported = parsed !== null
                && this.webCodecs.isAvailable()
                && await this.webCodecs.isConfigSupported(parsed);
            if (isCancelled()) throw new JobCancelledError();

            const colorSpace: HeicColorSpace = parsed?.colorSpace ?? 'srgb';
            const hdrTransfer: HeicHdrTransfer = parsed?.hdrTransfer ?? 'none';

            // On mobile Android WebView, GPU-direct WebGL2 + main-thread <canvas> avoids the 11MB buffer
            // copy and Worker OffscreenCanvas readback. On desktop, keep WebCodecs in the worker.
            const useWebCodecsWorker = !Platform.isMobileApp && this.webCodecsWorker.isSupported();

            // Fast path 0a: Desktop WebCodecs hardware HEVC decoder inside dedicated Worker + OffscreenCanvas.
            if (webCodecsSupported && useWebCodecsWorker) {
                const hwRes = await this.webCodecsWorker.decode(buffer, maxDimension, isCancelled);
                if (isCancelled()) {
                    hwRes?.bitmap.close();
                    throw new JobCancelledError();
                }
                if (hwRes) {
                    const hwCanvas = activeDocument.createElement('canvas');
                    hwCanvas.width = hwRes.width;
                    hwCanvas.height = hwRes.height;
                    const hwCtx = get2DContext(hwCanvas, hwRes.colorSpace);
                    if (hwCtx) {
                        hwCtx.drawImage(hwRes.bitmap, 0, 0);
                        hwRes.bitmap.close();
                        this.broadcastFull(job, hwCanvas, hwRes.width, hwRes.height, hwRes.downscaled, false);
                        return await this.finalizeCanvasToCache(hwCanvas, key, hwRes.width, hwRes.height, hwRes.downscaled, false);
                    }
                    hwRes.bitmap.close();
                }
            }

            // Fast path 0b: GPU-direct WebCodecs hardware decoder with WebGL2 tile compositor (default on mobile).
            if (webCodecsSupported && parsed && !useWebCodecsWorker) {
                const { targetW, targetH, downscaled } = computeTargetSize(parsed.displayWidth, parsed.displayHeight, maxDimension);
                const hwCanvas = activeDocument.createElement('canvas');
                hwCanvas.width = targetW;
                hwCanvas.height = targetH;
                const hwCtx = get2DContext(hwCanvas, colorSpace);
                if (hwCtx) {
                    // Instant ~20ms progressive preview from embedded HEVC thmb (only if Exif JPEG preview didn't run).
                    if (parsed.isGrid && parsed.thumbnail && !job.previewCanvas && !exifStarted) {
                        const preview = activeDocument.createElement('canvas');
                        preview.width = targetW;
                        preview.height = targetH;
                        const previewCtx = get2DContext(preview, colorSpace);
                        if (previewCtx) {
                            void this.webCodecs.decodeThumbnailToCanvas(
                                buffer,
                                parsed,
                                previewCtx,
                                targetW,
                                targetH,
                                () => Boolean(job.fullCanvas || job.previewCanvas || isCancelled())
                            ).then(ok => {
                                if (ok && !job.fullCanvas && !job.previewCanvas && !isCancelled()) {
                                    this.broadcastPreview(job, preview, targetW, targetH);
                                }
                            }).catch(() => {});
                        }
                    }

                    try {
                        const hwOk = await this.webCodecs.decodeToCanvas(
                            buffer,
                            parsed,
                            hwCtx,
                            targetW,
                            targetH,
                            isCancelled
                        );
                        if (isCancelled()) throw new JobCancelledError();
                        if (hwOk) {
                            this.broadcastFull(job, hwCanvas, targetW, targetH, downscaled, false);
                            return await this.finalizeCanvasToCache(hwCanvas, key, targetW, targetH, downscaled, false);
                        }
                    } catch (err) {
                        if (err instanceof JobCancelledError) throw err;
                        // Fall through seamlessly to SIMD128 WASM + WebGL2.
                    }
                }
            }

            // Fast metadata path: for unrotated opaque HEVC grid photos, reuse the <1ms pure-JS container
            // parse directly to skip the serial WASM inspect round-trip.
            let info: InspectResult;
            if (
                parsed &&
                parsed.isGrid &&
                parsed.rotationCCW === 0 &&
                parsed.mirrorAxis === null
            ) {
                info = {
                    width: parsed.rawWidth,
                    height: parsed.rawHeight,
                    hasAlpha: false,
                    lumaBits: parsed.lumaBits,
                    hasThumbnail: parsed.thumbnail !== null,
                    thumbW: parsed.thumbnail?.displayWidth ?? 0,
                    thumbH: parsed.thumbnail?.displayHeight ?? 0,
                    tiling: {
                        numCols: parsed.cols,
                        numRows: parsed.rows,
                        tileW: parsed.tileWidth,
                        tileH: parsed.tileHeight,
                        imgW: parsed.rawWidth,
                        imgH: parsed.rawHeight
                    }
                };
            } else {
                info = await this.pool.inspect(fileKey, buffer, getPriority);
                if (isCancelled()) throw new JobCancelledError();
            }

            const { targetW, targetH, downscaled } = computeTargetSize(info.width, info.height, maxDimension);

            // Prepare detached <canvas> so all rows/tiles finish before mounting (whole image appears at once).
            const canvas = activeDocument.createElement('canvas');
            canvas.width = targetW;
            canvas.height = targetH;
            const ctx = get2DContext(canvas, colorSpace);
            if (!ctx) throw new Error('no 2d canvas context');

            // Fast path B: Parallel 1-row work-stealing Grid-Tile decoding (with WebGL2 YUV420 GPU shader on 8-bit opaque photos).
            let tiledSuccess = false;
            if (info.tiling && typeof OffscreenCanvas !== 'undefined') {
                if (info.hasThumbnail && !job.previewCanvas && !exifStarted) {
                    const preview = activeDocument.createElement('canvas');
                    preview.width = targetW;
                    preview.height = targetH;
                    const previewCtx = get2DContext(preview, colorSpace);
                    if (previewCtx) {
                        void this.pool.decodeThumbnail(
                            fileKey,
                            buffer,
                            Math.min(512, maxDimension),
                            () => getPriority() - 500,
                            () => Boolean(job.fullCanvas || job.previewCanvas || isCancelled())
                        ).then(thumbOut => {
                            if (job.fullCanvas || job.previewCanvas || isCancelled()) {
                                thumbOut.bitmap?.close();
                                return;
                            }
                            this.drawOutputToCanvas(previewCtx, thumbOut, targetW, targetH);
                            this.broadcastPreview(job, preview, targetW, targetH);
                        }).catch(() => {});
                    }
                }

                try {
                    await this.pool.decodeTiledParallel(
                        fileKey,
                        buffer,
                        info.tiling,
                        info.hasAlpha,
                        info.lumaBits,
                        targetW,
                        targetH,
                        getPriority,
                        isCancelled,
                        slice => {
                            ctx.drawImage(slice.bitmap, 0, slice.dstY, targetW, slice.sliceH);
                            slice.bitmap.close();
                        },
                        hdrTransfer,
                        colorSpace
                    );
                    this.broadcastFull(job, canvas, targetW, targetH, downscaled, info.hasAlpha);
                    tiledSuccess = true;
                } catch (err) {
                    if (err instanceof JobCancelledError) throw err;
                    // Fall back to whole-image decode if tile decoding fails on an unusual HEIC.
                }
            }

            // Fast path C: Whole-image decode -> createImageBitmap resize -> atomic canvas mount.
            if (!tiledSuccess) {
                const out = await this.pool.decodeFull(
                    fileKey,
                    buffer,
                    maxDimension,
                    info.hasAlpha,
                    getPriority,
                    isCancelled,
                    hdrTransfer,
                    colorSpace
                );
                if (out.kind === 'blob' && out.blob) {
                    const entry: DecodedEntry = {
                        url: URL.createObjectURL(out.blob),
                        width: out.width,
                        height: out.height,
                        downscaled,
                        hasAlpha: info.hasAlpha,
                        inlineBytes: estimateCachedEntryBytes(out.blob.size, out.width, out.height)
                    };
                    this.remember(key, entry);
                    for (const t of job.targets.values()) {
                        if (!t.embed.isConnected) continue;
                        if (t.mountedCanvas?.isConnected) t.mountedCanvas.remove();
                        if (t.placeholder.isConnected) t.placeholder.remove();
                        this.showCachedImage(t.embed, file, entry, t.src);
                    }
                    return entry;
                }
                this.drawOutputToCanvas(ctx, out, targetW, targetH);
                this.broadcastFull(job, canvas, targetW, targetH, downscaled, info.hasAlpha);
            }

            // Encode to compact JPEG (opaque) or WebP (alpha) off-main-thread in idle time for in-memory LRU cache.
            return await this.finalizeCanvasToCache(canvas, key, targetW, targetH, downscaled, info.hasAlpha);
        })();

        job = {
            key,
            file,
            targets,
            previewCanvas: null,
            previewW: 0,
            previewH: 0,
            fullCanvas: null,
            fullW: 0,
            fullH: 0,
            downscaled: false,
            hasAlpha: false,
            promise: task
        };
        this.activeJobs.set(key, job);
        task.finally(() => {
            if (this.activeJobs.get(key) === job) {
                this.activeJobs.delete(key);
            }
        });

        try {
            await task;
        } catch (err: unknown) {
            if (err instanceof JobCancelledError) return;
            for (const t of job.targets.values()) {
                if (t.embed.isConnected && !t.paintedFull) {
                    const el = t.mountedCanvas && t.mountedCanvas.isConnected ? t.mountedCanvas : t.placeholder;
                    if (el.tagName === 'DIV') {
                        this.showPlaceholderError(el, t.src, err);
                    }
                }
            }
        }
    }

    private drawOutputToCanvas(
        ctx: CanvasRenderingContext2D,
        out: DecodedOutput,
        targetW: number,
        targetH: number
    ) {
        if (out.kind === 'bitmap' && out.bitmap) {
            ctx.drawImage(out.bitmap, 0, 0, targetW, targetH);
            out.bitmap.close();
            return;
        }
        if (out.kind === 'rgba' && out.rgba) {
            const tmp = activeDocument.createElement('canvas');
            tmp.width = out.width;
            tmp.height = out.height;
            const tmpCtx = tmp.getContext('2d');
            if (tmpCtx) {
                tmpCtx.putImageData(new ImageData(new Uint8ClampedArray(out.rgba), out.width, out.height), 0, 0);
                ctx.imageSmoothingEnabled = true;
                ctx.imageSmoothingQuality = 'medium';
                ctx.drawImage(tmp, 0, 0, targetW, targetH);
            }
        }
    }

    private async encodeCanvasOffMainThread(canvas: HTMLCanvasElement, hasAlpha: boolean): Promise<Blob> {
        if (this.pool.hasActiveWorkers() && typeof createImageBitmap === 'function' && typeof OffscreenCanvas !== 'undefined') {
            try {
                const bmp = await createImageBitmap(canvas);
                return await this.pool.encodeBitmap(bmp, hasAlpha);
            } catch {
                // Fall back to main-thread canvas.toBlob.
            }
        }
        return await canvasToBlob(canvas, hasAlpha);
    }

    private finalizeCanvasToCache(
        canvas: HTMLCanvasElement,
        cacheKey: string,
        width: number,
        height: number,
        downscaled: boolean,
        hasAlpha: boolean
    ): Promise<DecodedEntry> {
        return new Promise((resolve, reject) => {
            scheduleIdle(() => {
                this.encodeCanvasOffMainThread(canvas, hasAlpha)
                    .then(blob => {
                        const entry: DecodedEntry = {
                            url: URL.createObjectURL(blob),
                            width,
                            height,
                            downscaled,
                            hasAlpha,
                            inlineBytes: estimateCachedEntryBytes(blob.size, width, height)
                        };
                        this.remember(cacheKey, entry);
                        resolve(entry);
                    })
                    .catch(err => {
                        reject(err instanceof Error ? err : new Error(String(err)));
                    });
            }, 250);
        });
    }

    private configureDisplayCanvas(
        canvas: HTMLCanvasElement,
        embed: HTMLElement,
        file: TFile,
        src: string,
        width: number,
        height: number,
        downscaled: boolean,
        hasAlpha: boolean,
        cacheKey: string
    ) {
        canvas.addClass('heic-own');
        canvas.addClass('heic-image');
        canvas.setAttribute('aria-label', src);
        canvas.setCssStyles({
            maxWidth: '100%',
            height: 'auto',
            aspectRatio: `${width} / ${height}`,
            display: 'block',
            borderRadius: 'var(--radius-m)',
            cursor: 'zoom-in'
        });

        this.applySize(embed, canvas);
        setInvert(canvas, this.settings.invertColors);

        if (!canvas.getAttribute('data-heic-lightbox-bound')) {
            canvas.setAttribute('data-heic-lightbox-bound', '1');
            this.bindLightboxTrigger(canvas, async () => {
                const cached = this.cache.get(cacheKey);
                if (cached) {
                    this.openLightboxForEntry(file, cached);
                    return;
                }
                const blob = await canvasToBlob(canvas, hasAlpha);
                const entry: DecodedEntry = {
                    url: URL.createObjectURL(blob),
                    width,
                    height,
                    downscaled,
                    hasAlpha,
                    inlineBytes: estimateCachedEntryBytes(blob.size, width, height)
                };
                this.remember(cacheKey, entry);
                this.openLightboxForEntry(file, entry);
            });
        }
    }

    private mountDisplayCanvas(embed: HTMLElement, placeholder: HTMLElement, canvas: HTMLCanvasElement) {
        if (!embed.isConnected) return;
        if (placeholder.isConnected) {
            placeholder.replaceWith(canvas);
        } else if (!canvas.isConnected) {
            embed.appendChild(canvas);
        }
        setBackground(embed, this.settings.backgroundMode, this.settings.customBackgroundColor);
    }

    private createDisplayCanvas(
        embed: HTMLElement,
        file: TFile,
        src: string,
        width: number,
        height: number,
        downscaled: boolean,
        hasAlpha: boolean,
        cacheKey: string,
        attachImmediately = true
    ): HTMLCanvasElement {
        const canvas = attachImmediately
            ? embed.createEl('canvas', { cls: 'heic-own heic-image', attr: { 'aria-label': src } })
            : activeDocument.createElement('canvas');
        if (!attachImmediately) {
            canvas.addClass('heic-own');
            canvas.addClass('heic-image');
            canvas.setAttribute('aria-label', src);
        }
        canvas.width = width;
        canvas.height = height;
        canvas.setCssStyles({
            maxWidth: '100%',
            height: 'auto',
            aspectRatio: `${width} / ${height}`,
            display: 'block',
            borderRadius: 'var(--radius-m)',
            cursor: 'zoom-in'
        });

        this.applySize(embed, canvas);
        setInvert(canvas, this.settings.invertColors);
        if (attachImmediately) {
            setBackground(embed, this.settings.backgroundMode, this.settings.customBackgroundColor);
        }

        this.bindLightboxTrigger(canvas, async () => {
            const cached = this.cache.get(cacheKey);
            if (cached) {
                this.openLightboxForEntry(file, cached);
                return;
            }
            // If user clicks before idle blob encoding finishes, encode immediately from canvas.
            const blob = await canvasToBlob(canvas, hasAlpha);
            const entry: DecodedEntry = {
                url: URL.createObjectURL(blob),
                width,
                height,
                downscaled,
                hasAlpha,
                inlineBytes: estimateCachedEntryBytes(blob.size, width, height)
            };
            this.remember(cacheKey, entry);
            this.openLightboxForEntry(file, entry);
        });

        return canvas;
    }

    private showPlaceholderError(placeholder: HTMLElement, src: string, error: unknown) {
        if (error instanceof JobCancelledError) return;
        placeholder.setText(`Failed to convert ${src}: ${error instanceof Error ? error.message : String(error)}`);
        placeholder.addClass('heic-error');
        stylePlaceholder(placeholder, true);
    }

    private decodeFullResolution(file: TFile, entry: DecodedEntry): Promise<string> {
        if (!entry.downscaled) return Promise.resolve(entry.url);
        if (entry.fullUrl) return Promise.resolve(entry.fullUrl);

        const fullKey = `${file.path}:${file.stat.mtime}:${file.stat.size}:full`;
        const existing = this.pendingFull.get(fullKey);
        if (existing) return existing;

        const fileKey = `${file.path}:${file.stat.mtime}:${file.stat.size}`;
        const task = (async () => {
            const buffer = await this.readBinaryPrefetched(file);

            // Parse container once in pure JS (<1ms) to gate WebCodecs and skip serial WASM inspect.
            const parsed = parseHeicForWebCodecs(buffer);
            const colorSpace: HeicColorSpace = parsed?.colorSpace ?? 'srgb';
            const hdrTransfer: HeicHdrTransfer = parsed?.hdrTransfer ?? 'none';
            const webCodecsSupported = parsed !== null
                && this.webCodecs.isAvailable()
                && await this.webCodecs.isConfigSupported(parsed);

            const useWebCodecsWorker = !Platform.isMobileApp && this.webCodecsWorker.isSupported();

            // Try WebCodecs hardware decoder (GPU-direct on mobile, worker on desktop) for 4K lightbox zoom-in.
            if (webCodecsSupported && useWebCodecsWorker) {
                const hwRes = await this.webCodecsWorker.decode(buffer, LIGHTBOX_ZOOM_MAX_DIMENSION, () => false);
                if (hwRes) {
                    const canvas = activeDocument.createElement('canvas');
                    canvas.width = hwRes.width;
                    canvas.height = hwRes.height;
                    const ctx = get2DContext(canvas, hwRes.colorSpace);
                    if (ctx) {
                        ctx.drawImage(hwRes.bitmap, 0, 0);
                        hwRes.bitmap.close();
                        const blob = await this.encodeCanvasOffMainThread(canvas, false);
                        const fullUrl = URL.createObjectURL(blob);
                        this.attachFullUrl(entry, fullUrl, estimateCachedEntryBytes(blob.size, hwRes.width, hwRes.height));
                        return fullUrl;
                    }
                    hwRes.bitmap.close();
                }
            }
            if (webCodecsSupported && parsed && !useWebCodecsWorker) {
                const { targetW, targetH } = computeTargetSize(parsed.displayWidth, parsed.displayHeight, LIGHTBOX_ZOOM_MAX_DIMENSION);
                const canvas = activeDocument.createElement('canvas');
                canvas.width = targetW;
                canvas.height = targetH;
                const ctx = get2DContext(canvas, colorSpace);
                if (ctx) {
                    try {
                        const hwOk = await this.webCodecs.decodeToCanvas(
                            buffer,
                            parsed,
                            ctx,
                            targetW,
                            targetH,
                            () => false
                        );
                        if (hwOk) {
                            const blob = await this.encodeCanvasOffMainThread(canvas, false);
                            const fullUrl = URL.createObjectURL(blob);
                            this.attachFullUrl(entry, fullUrl, estimateCachedEntryBytes(blob.size, targetW, targetH));
                            return fullUrl;
                        }
                    } catch {
                        // Fall through to WASM.
                    }
                }
            }

            let info: InspectResult;
            if (parsed && parsed.isGrid && parsed.rotationCCW === 0 && parsed.mirrorAxis === null) {
                info = {
                    width: parsed.rawWidth,
                    height: parsed.rawHeight,
                    hasAlpha: false,
                    lumaBits: parsed.lumaBits,
                    hasThumbnail: false,
                    thumbW: 0,
                    thumbH: 0,
                    tiling: {
                        numCols: parsed.cols,
                        numRows: parsed.rows,
                        tileW: parsed.tileWidth,
                        tileH: parsed.tileHeight,
                        imgW: parsed.rawWidth,
                        imgH: parsed.rawHeight
                    }
                };
            } else {
                info = await this.pool.inspect(fileKey, buffer, () => -1000);
            }
            const { targetW, targetH } = computeTargetSize(info.width, info.height, LIGHTBOX_ZOOM_MAX_DIMENSION);

            let blob: Blob;
            if (info.tiling && typeof OffscreenCanvas !== 'undefined') {
                const canvas = activeDocument.createElement('canvas');
                canvas.width = targetW;
                canvas.height = targetH;
                const ctx = get2DContext(canvas, colorSpace);
                if (!ctx) throw new Error('no 2d canvas context');

                await this.pool.decodeTiledParallel(
                    fileKey,
                    buffer,
                    info.tiling,
                    info.hasAlpha,
                    info.lumaBits,
                    targetW,
                    targetH,
                    () => -1000,
                    () => false,
                    slice => {
                        ctx.drawImage(slice.bitmap, 0, slice.dstY, targetW, slice.sliceH);
                        slice.bitmap.close();
                    },
                    hdrTransfer,
                    colorSpace
                );
                blob = await this.encodeCanvasOffMainThread(canvas, info.hasAlpha);
            } else {
                const out = await this.pool.decodeFull(
                    fileKey,
                    buffer,
                    LIGHTBOX_ZOOM_MAX_DIMENSION,
                    info.hasAlpha,
                    () => -1000,
                    undefined,
                    hdrTransfer,
                    colorSpace
                );
                if (out.kind === 'blob' && out.blob) {
                    blob = out.blob;
                } else {
                    const canvas = activeDocument.createElement('canvas');
                    canvas.width = out.width;
                    canvas.height = out.height;
                    const ctx = get2DContext(canvas, colorSpace);
                    if (!ctx) throw new Error('no 2d canvas context');
                    this.drawOutputToCanvas(ctx, out, out.width, out.height);
                    blob = await this.encodeCanvasOffMainThread(canvas, info.hasAlpha);
                }
            }

            const fullUrl = URL.createObjectURL(blob);
            this.attachFullUrl(entry, fullUrl, estimateCachedEntryBytes(blob.size, targetW, targetH));
            return fullUrl;
        })();

        this.pendingFull.set(fullKey, task);
        task.finally(() => this.pendingFull.delete(fullKey));
        return task;
    }

    private attachFullUrl(entry: DecodedEntry, fullUrl: string, fullBytes: number) {
        if (entry.fullUrl) {
            URL.revokeObjectURL(entry.fullUrl);
            this.totalCacheBytes = Math.max(0, this.totalCacheBytes - (entry.fullBytes ?? 0));
        }
        entry.fullUrl = fullUrl;
        entry.fullBytes = fullBytes;
        this.totalCacheBytes += fullBytes;
        this.evictCacheIfNeeded();
    }

    private remember(key: string, entry: DecodedEntry) {
        const existing = this.cache.get(key);
        if (existing && existing !== entry) {
            URL.revokeObjectURL(existing.url);
            if (existing.fullUrl) URL.revokeObjectURL(existing.fullUrl);
            this.totalCacheBytes = Math.max(0, this.totalCacheBytes - existing.inlineBytes - (existing.fullBytes ?? 0));
        }
        if (existing !== entry) {
            this.totalCacheBytes += entry.inlineBytes + (entry.fullBytes ?? 0);
        }
        this.cache.set(key, entry);
        this.cacheOrder = this.cacheOrder.filter(k => k !== key);
        this.cacheOrder.push(key);
        this.evictCacheIfNeeded();
    }

    private evictCacheIfNeeded() {
        // Pass 1: drop heavy 4K fullUrl blobs from oldest entries first while keeping inline previews cached.
        if (this.totalCacheBytes > this.MAX_CACHE_BYTES) {
            for (const k of this.cacheOrder) {
                if (this.totalCacheBytes <= this.MAX_CACHE_BYTES) break;
                const entry = this.cache.get(k);
                if (entry?.fullUrl) {
                    URL.revokeObjectURL(entry.fullUrl);
                    entry.fullUrl = undefined;
                    this.totalCacheBytes = Math.max(0, this.totalCacheBytes - (entry.fullBytes ?? 0));
                    entry.fullBytes = 0;
                }
            }
        }
        // Pass 2: evict oldest entries completely until under memory budget (keep at least MIN_CACHE_ENTRIES).
        while (this.totalCacheBytes > this.MAX_CACHE_BYTES && this.cacheOrder.length > this.MIN_CACHE_ENTRIES) {
            const oldest = this.cacheOrder.shift();
            if (!oldest) break;
            const oldEntry = this.cache.get(oldest);
            if (oldEntry) {
                URL.revokeObjectURL(oldEntry.url);
                if (oldEntry.fullUrl) URL.revokeObjectURL(oldEntry.fullUrl);
                this.totalCacheBytes = Math.max(0, this.totalCacheBytes - oldEntry.inlineBytes - (oldEntry.fullBytes ?? 0));
            }
            this.cache.delete(oldest);
        }
    }

    /* ---- Rendering cached images & Lightbox trigger ------------------------ */

    private openLightboxForEntry(file: TFile, entry: DecodedEntry) {
        const initialUrl = entry.fullUrl || entry.url;
        let fullRequested = !entry.downscaled || Boolean(entry.fullUrl);

        const lightbox = new HeicLightbox(initialUrl, this.settings, () => {
            if (fullRequested) return;
            fullRequested = true;
            void this.decodeFullResolution(file, entry)
                .then(fullUrl => lightbox.upgradeImage(fullUrl))
                .catch(() => {
                    fullRequested = false;
                });
        });
        lightbox.open();
    }

    private bindLightboxTrigger(el: HTMLElement, onOpen: () => void | Promise<void>) {
        let downX = 0, downY = 0, downTime = 0;
        el.addEventListener('pointerdown', event => {
            downX = event.clientX;
            downY = event.clientY;
            downTime = Date.now();
        }, { capture: true });
        el.addEventListener('pointerup', event => {
            const moved = Math.hypot(event.clientX - downX, event.clientY - downY) > 10;
            const quick = Date.now() - downTime < 500;
            if (moved || !quick) return;
            event.preventDefault();
            event.stopPropagation();
            event.stopImmediatePropagation();
            void onOpen();
        }, { capture: true });
        el.addEventListener('click', event => {
            event.preventDefault();
            event.stopPropagation();
            event.stopImmediatePropagation();
        }, { capture: true });
    }

    private showCachedImage(embed: HTMLElement, file: TFile, entry: DecodedEntry, src: string) {
        const img = embed.createEl('img', { cls: 'heic-own heic-image', attr: { alt: src, decoding: 'async' } });
        img.src = entry.url;
        img.setCssStyles({
            maxWidth: '100%',
            borderRadius: 'var(--radius-m)',
            cursor: 'zoom-in'
        });

        this.applySize(embed, img);

        setInvert(img, this.settings.invertColors);
        setBackground(embed, this.settings.backgroundMode, this.settings.customBackgroundColor);

        this.bindLightboxTrigger(img, () => this.openLightboxForEntry(file, entry));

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
        activeDocument.querySelectorAll('.heic-image').forEach(el => {
            if (el.instanceOf(HTMLElement)) setInvert(el, this.settings.invertColors);
            const embed = el.closest('.internal-embed');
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
 *  Lightbox (lazy high-res upgrade only when zoomed past 1.25x)              *
 * ========================================================================== */

type LightboxBackground = 'default' | 'black' | 'white';

class HeicLightbox {
    private root: HTMLElement;
    private imgEl!: HTMLImageElement;
    private closed = false;
    private usingModal = false;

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

    private onDialogCancel = (event: Event) => {
        event.preventDefault();
        this.close();
    };

    constructor(
        imageUrl: string,
        private settings: HeicViewerSettings,
        private onNeedFullRes?: () => void
    ) {
        this.invert = settings.invertColors;

        // Use native <dialog> top-layer when supported so the lightbox always sits above
        // Obsidian's mobile header bar, floating action buttons, and any high z-index UI.
        const supportsDialog = typeof HTMLDialogElement !== 'undefined';
        this.root = activeDocument.createElement(supportsDialog ? 'dialog' : 'div');
        this.root.addClass('heic-lightbox');
        this.root.setCssStyles({
            position: 'fixed',
            top: '0',
            right: '0',
            bottom: '0',
            left: '0',
            width: '100%',
            height: '100%',
            maxWidth: 'none',
            maxHeight: 'none',
            margin: '0',
            padding: '0',
            border: 'none',
            zIndex: '2147483647',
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
        // Ensure critical mobile lightbox CSS is always present even if styles.css was cached/missing.
        if (!activeDocument.getElementById('heic-lightbox-runtime-style')) {
            const styleEl = activeDocument.createElement('style');
            styleEl.id = 'heic-lightbox-runtime-style';
            styleEl.textContent =
                'dialog.heic-lightbox,.heic-lightbox{position:fixed!important;inset:0!important;width:100vw!important;height:100dvh!important;max-width:none!important;max-height:none!important;margin:0!important;padding:0!important;border:none!important;z-index:2147483647!important;}' +
                'dialog.heic-lightbox::backdrop{background:var(--background-primary)!important;}' +
                'body.heic-lightbox-open>:not(.heic-lightbox){visibility:hidden!important;pointer-events:none!important;}';
            activeDocument.head.appendChild(styleEl);
        }
        activeDocument.body.addClass('heic-lightbox-open');
        activeDocument.body.appendChild(this.root);
        activeDocument.addEventListener('keydown', this.onKeyDown);
        const dialog = this.root as unknown as { showModal?: () => void };
        if (typeof dialog.showModal === 'function') {
            try {
                this.root.addEventListener('cancel', this.onDialogCancel);
                dialog.showModal();
                this.usingModal = true;
            } catch {
                this.usingModal = false;
            }
        }
    }

    upgradeImage(fullUrl: string) {
        if (this.closed) return;
        this.imgEl.src = fullUrl;
    }

    close() {
        if (this.closed) return;
        this.closed = true;
        activeDocument.removeEventListener('keydown', this.onKeyDown);
        activeDocument.body.removeClass('heic-lightbox-open');
        if (this.usingModal) {
            this.root.removeEventListener('cancel', this.onDialogCancel);
            const dialog = this.root as unknown as { close?: () => void };
            try {
                dialog.close?.();
            } catch {
                // Ignore if already closed.
            }
            this.usingModal = false;
        }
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
        const isMobile = Platform.isMobile || activeDocument.body.classList.contains('is-mobile');
        if (isMobile) {
            // Obsidian Mobile renders its top header icons natively above the WebView.
            // Position our toolbar cleanly below that native top bar and centered horizontally
            // so it never overlaps Obsidian's top-left/top-right icons or bottom floating buttons.
            bar.setCssStyles({
                position: 'absolute',
                top: 'calc(max(var(--safe-area-inset-top, 0px), env(safe-area-inset-top, 0px), 44px) + 64px)',
                left: '50%',
                transform: 'translateX(-50%)',
                display: 'flex',
                gap: '10px',
                zIndex: '1'
            });
        } else {
            bar.setCssStyles({
                position: 'absolute',
                top: 'calc(env(safe-area-inset-top, 0px) + 12px)',
                right: '12px',
                display: 'flex',
                gap: '8px',
                zIndex: '1'
            });
        }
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
        if (this.scale >= LIGHTBOX_ZOOM_TRIGGER && this.onNeedFullRes) {
            this.onNeedFullRes();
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
