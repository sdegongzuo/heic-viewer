// Web Worker for non-blocking WebAssembly HEIC decoding + OffscreenCanvas WebP encoding.
// Bundled by esbuild as an inline IIFE string inside main.js so the plugin stays a single file.

export {};

// eslint-disable-next-line @typescript-eslint/no-var-requires
const libheif = require('libheif-js/wasm-bundle');

interface OffscreenCanvas2DContext {
    imageSmoothingEnabled: boolean;
    imageSmoothingQuality: 'low' | 'medium' | 'high';
    putImageData(imageData: ImageData, dx: number, dy: number): void;
    drawImage(image: unknown, dx: number, dy: number, dw: number, dh: number): void;
}

interface OffscreenCanvasLike {
    getContext(contextId: '2d'): OffscreenCanvas2DContext | null;
    convertToBlob(options?: { type?: string; quality?: number }): Promise<Blob>;
}

interface OffscreenCanvasCtor {
    new (width: number, height: number): OffscreenCanvasLike;
}

interface DecodeRequest {
    id: number;
    buffer: ArrayBuffer;
    maxDimension: number; // 0 = full resolution
}

interface DecodeSuccessBlob {
    id: number;
    ok: true;
    kind: 'blob';
    blob: Blob;
    width: number;
    height: number;
    downscaled: boolean;
}

interface DecodeSuccessRgba {
    id: number;
    ok: true;
    kind: 'rgba';
    rgba: ArrayBuffer;
    width: number;
    height: number;
    downscaled: boolean;
}

interface DecodeFailure {
    id: number;
    ok: false;
    error: string;
}

type DecodeResponse = DecodeSuccessBlob | DecodeSuccessRgba | DecodeFailure;

// Reuse one HeifDecoder per worker; libheif-js frees the previous context on each decode().
const decoder = new libheif.HeifDecoder();

async function encodeInWorker(
    rgba: Uint8ClampedArray,
    srcW: number,
    srcH: number,
    maxDimension: number
): Promise<{ blob: Blob; downscaled: boolean } | null> {
    const OffscreenCtor = (globalThis as unknown as { OffscreenCanvas?: OffscreenCanvasCtor }).OffscreenCanvas;
    if (typeof OffscreenCtor === 'undefined' || typeof ImageData === 'undefined') {
        return null;
    }

    let targetW = srcW;
    let targetH = srcH;
    if (maxDimension > 0 && Math.max(srcW, srcH) > maxDimension) {
        const ratio = maxDimension / Math.max(srcW, srcH);
        targetW = Math.max(1, Math.round(srcW * ratio));
        targetH = Math.max(1, Math.round(srcH * ratio));
    }
    const downscaled = targetW !== srcW || targetH !== srcH;

    const srcCanvas = new OffscreenCtor(srcW, srcH);
    const srcCtx = srcCanvas.getContext('2d');
    if (!srcCtx) return null;
    srcCtx.putImageData(new ImageData(rgba, srcW, srcH), 0, 0);

    let outCanvas: OffscreenCanvasLike = srcCanvas;
    if (downscaled) {
        outCanvas = new OffscreenCtor(targetW, targetH);
        const outCtx = outCanvas.getContext('2d');
        if (!outCtx) return null;
        outCtx.imageSmoothingEnabled = true;
        outCtx.imageSmoothingQuality = 'high';
        outCtx.drawImage(srcCanvas, 0, 0, targetW, targetH);
    }

    try {
        const webp = await outCanvas.convertToBlob({ type: 'image/webp', quality: 0.88 });
        if (webp && webp.size > 0) {
            return { blob: webp, downscaled };
        }
    } catch {
        // Fallback to PNG below.
    }

    try {
        const png = await outCanvas.convertToBlob({ type: 'image/png' });
        if (png && png.size > 0) {
            return { blob: png, downscaled };
        }
    } catch {
        // Let main thread encode.
    }

    return null;
}

async function handleDecode(req: DecodeRequest): Promise<void> {
    const images = decoder.decode(new Uint8Array(req.buffer));
    if (!images || images.length === 0) {
        throw new Error('no image found in file');
    }

    const image = images[0];
    try {
        const width: number = image.get_width();
        const height: number = image.get_height();
        const pixelBytes = new Uint8ClampedArray(width * height * 4);

        const displayTarget = { data: pixelBytes, width, height };
        await new Promise<void>((resolve, reject) => {
            image.display(displayTarget, (result: unknown) => {
                if (!result) return reject(new Error('decode failed'));
                resolve();
            });
        });

        const encoded = await encodeInWorker(pixelBytes, width, height, req.maxDimension);
        if (encoded) {
            const msg: DecodeResponse = {
                id: req.id,
                ok: true,
                kind: 'blob',
                blob: encoded.blob,
                width,
                height,
                downscaled: encoded.downscaled
            };
            (self as unknown as Worker).postMessage(msg);
            return;
        }

        const msg: DecodeResponse = {
            id: req.id,
            ok: true,
            kind: 'rgba',
            rgba: pixelBytes.buffer,
            width,
            height,
            downscaled: false
        };
        (self as unknown as Worker).postMessage(msg, [pixelBytes.buffer]);
    } finally {
        for (const img of images) {
            if (img && typeof img.free === 'function') {
                img.free();
            }
        }
    }
}

self.addEventListener('message', (event: MessageEvent<DecodeRequest>) => {
    const req = event.data;
    handleDecode(req).catch((err: unknown) => {
        const msg: DecodeResponse = {
            id: req.id,
            ok: false,
            error: err instanceof Error ? err.message : String(err)
        };
        (self as unknown as Worker).postMessage(msg);
    });
});
