// Web Worker for fast WebAssembly HEIC decoding.
// - Shares a pre-compiled WebAssembly.Module sent from the main thread (zero per-worker WASM compile).
// - Uses libheif low-level C API directly (skips HeifImage.display() setTimeout & extra copies).
// - Supports:
//   1. Fast metadata inspection (dimensions, alpha, thumbnail, grid tiling).
//   2. Embedded thumbnail extraction (instant preview / small embeds).
//   3. Parallel grid-tile slice decoding straight into a downscaled OffscreenCanvas -> transferable ImageBitmap.
//   4. Whole-image decoding via createImageBitmap resize (no full-size intermediate canvas) -> transferable ImageBitmap.

export {};

// eslint-disable-next-line @typescript-eslint/no-var-requires
const createLibheif = require('libheif-js/libheif-wasm/libheif.js');

interface EmbindHandle {
    $$: { ptr: number };
}

interface LibheifChannel {
    id: number;
    width: number;
    height: number;
    stride: number;
    data: Uint8Array;
}

interface LibheifDecodeResult {
    code?: number;
    image?: unknown;
    channels?: LibheifChannel[];
}

interface LibheifModule {
    HEAPU8: Uint8Array;
    HEAP32: Int32Array;
    HEAPU32: Uint32Array;
    _malloc(size: number): number;
    _free(ptr: number): void;
    heif_context_alloc(): unknown;
    heif_context_free(ctx: unknown): void;
    heif_context_read_from_memory(ctx: unknown, data: Uint8Array): unknown;
    heif_js_context_get_primary_image_handle(ctx: unknown): EmbindHandle;
    heif_image_handle_release(handle: unknown): void;
    heif_image_handle_get_width(handle: unknown): number;
    heif_image_handle_get_height(handle: unknown): number;
    heif_js_decode_image2(handle: unknown, colorspace: unknown, chroma: unknown): LibheifDecodeResult;
    heif_image_release(image: unknown): void;
    heif_colorspace: { heif_colorspace_RGB: unknown };
    heif_chroma: { heif_chroma_interleaved_RGBA: unknown };
    heif_channel: { heif_channel_interleaved: number };
    _heif_image_handle_has_alpha_channel(handlePtr: number): number;
    _heif_image_handle_get_number_of_thumbnails(handlePtr: number): number;
    _heif_image_handle_get_list_of_thumbnail_IDs(handlePtr: number, idsPtr: number, count: number): number;
    _heif_image_handle_get_thumbnail(errPtr: number, handlePtr: number, thumbId: number, outHandlePtr: number): void;
    _heif_image_handle_get_width(handlePtr: number): number;
    _heif_image_handle_get_height(handlePtr: number): number;
    _heif_image_handle_release(handlePtr: number): void;
    _heif_image_handle_get_image_tiling(errPtr: number, handlePtr: number, processTransforms: number, outTilingPtr: number): void;
    _heif_image_handle_decode_image_tile(
        errPtr: number,
        handlePtr: number,
        outImgPtr: number,
        colorspace: number,
        chroma: number,
        optionsPtr: number,
        tileX: number,
        tileY: number
    ): void;
    _heif_decode_image(
        errPtr: number,
        handlePtr: number,
        outImgPtr: number,
        colorspace: number,
        chroma: number,
        optionsPtr: number
    ): void;
    _heif_image_get_width(imgPtr: number, channel: number): number;
    _heif_image_get_height(imgPtr: number, channel: number): number;
    _heif_image_get_plane_readonly(imgPtr: number, channel: number, outStridePtr: number): number;
    _heif_image_release(imgPtr: number): void;
}

interface OffscreenCanvas2DContext {
    imageSmoothingEnabled: boolean;
    imageSmoothingQuality: 'low' | 'medium' | 'high';
    putImageData(imageData: ImageData, dx: number, dy: number): void;
    drawImage(image: unknown, dx: number, dy: number, dw: number, dh: number): void;
    drawImage(
        image: unknown,
        sx: number,
        sy: number,
        sw: number,
        sh: number,
        dx: number,
        dy: number,
        dw: number,
        dh: number
    ): void;
}

interface OffscreenCanvasLike {
    width: number;
    height: number;
    getContext(contextId: '2d'): OffscreenCanvas2DContext | null;
    convertToBlob?(options?: { type?: string; quality?: number }): Promise<Blob>;
    transferToImageBitmap?(): ImageBitmap;
}

interface OffscreenCanvasCtor {
    new (width: number, height: number): OffscreenCanvasLike;
}

function getOffscreenCanvasCtor(): OffscreenCanvasCtor | undefined {
    return (globalThis as unknown as { OffscreenCanvas?: OffscreenCanvasCtor }).OffscreenCanvas;
}

interface TilingInfo {
    numCols: number;
    numRows: number;
    tileW: number;
    tileH: number;
    imgW: number;
    imgH: number;
}

type WorkerRequest =
    | { type: 'init'; wasmModule?: WebAssembly.Module; wasmBytes?: ArrayBuffer }
    | { type: 'inspect'; id: number; buffer: ArrayBuffer }
    | { type: 'decodeThumbnail'; id: number; buffer: ArrayBuffer; maxDimension: number }
    | {
        type: 'decodeTileSlice';
        id: number;
        buffer: ArrayBuffer;
        rowStart: number;
        rowEnd: number;
        numCols: number;
        tileW: number;
        tileH: number;
        imgW: number;
        imgH: number;
        targetW: number;
        targetH: number;
        dstY: number;
        sliceH: number;
      }
    | { type: 'decodeFull'; id: number; buffer: ArrayBuffer; maxDimension: number; hasAlphaHint?: boolean };

const HEIF_COLORSPACE_RGB = 1;
const HEIF_CHROMA_INTERLEAVED_RGBA = 11;
const HEIF_CHANNEL_INTERLEAVED = 10;

let libheif: LibheifModule | null = null;

function initLibheif(wasmModule?: WebAssembly.Module, wasmBytes?: ArrayBuffer): LibheifModule {
    if (libheif) return libheif;

    if (wasmModule) {
        libheif = createLibheif({
            instantiateWasm(
                imports: WebAssembly.Imports,
                successCallback: (instance: WebAssembly.Instance, mod?: WebAssembly.Module) => void
            ) {
                const instance = new WebAssembly.Instance(wasmModule, imports);
                successCallback(instance, wasmModule);
                return instance.exports;
            }
        }) as LibheifModule;
    } else if (wasmBytes) {
        libheif = createLibheif({ wasmBinary: new Uint8Array(wasmBytes) }) as LibheifModule;
    } else {
        throw new Error('WASM module not provided');
    }

    return libheif;
}

function requireLibheif(): LibheifModule {
    if (!libheif) throw new Error('HEIC worker not initialized');
    return libheif;
}

function readPlaneRgba(m: LibheifModule, imgPtr: number): { rgba: Uint8ClampedArray; width: number; height: number } {
    const width = m._heif_image_get_width(imgPtr, HEIF_CHANNEL_INTERLEAVED);
    const height = m._heif_image_get_height(imgPtr, HEIF_CHANNEL_INTERLEAVED);
    const stridePtr = m._malloc(4);
    try {
        const planePtr = m._heif_image_get_plane_readonly(imgPtr, HEIF_CHANNEL_INTERLEAVED, stridePtr);
        const stride = m.HEAP32[stridePtr >> 2];
        if (!planePtr || width <= 0 || height <= 0) {
            throw new Error('failed to read decoded pixel plane');
        }
        const rowBytes = width * 4;
        const rgba = new Uint8ClampedArray(rowBytes * height);
        if (stride === rowBytes) {
            rgba.set(m.HEAPU8.subarray(planePtr, planePtr + rowBytes * height));
        } else {
            for (let y = 0; y < height; y++) {
                const srcOff = planePtr + y * stride;
                rgba.set(m.HEAPU8.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
            }
        }
        return { rgba, width, height };
    } finally {
        m._free(stridePtr);
    }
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

async function rgbaToOutput(
    rgba: Uint8ClampedArray,
    srcW: number,
    srcH: number,
    maxDimension: number,
    hasAlpha: boolean
): Promise<
    | { kind: 'bitmap'; bitmap: ImageBitmap; width: number; height: number; downscaled: boolean }
    | { kind: 'blob'; blob: Blob; width: number; height: number; downscaled: boolean }
    | { kind: 'rgba'; rgba: ArrayBuffer; width: number; height: number; downscaled: boolean }
> {
    const { targetW, targetH, downscaled } = computeTargetSize(srcW, srcH, maxDimension);

    // Fastest path: createImageBitmap with built-in resize avoids allocating a full-size source OffscreenCanvas
    // and avoids WebP/JPEG encode+decode on first paint.
    if (typeof createImageBitmap === 'function' && typeof ImageData !== 'undefined') {
        try {
            const imgData = new ImageData(rgba, srcW, srcH);
            const bitmap = downscaled
                ? await createImageBitmap(imgData, {
                    resizeWidth: targetW,
                    resizeHeight: targetH,
                    resizeQuality: 'medium'
                })
                : await createImageBitmap(imgData);
            return { kind: 'bitmap', bitmap, width: targetW, height: targetH, downscaled };
        } catch {
            // Fall through to OffscreenCanvas encoding.
        }
    }

    // Fallback: OffscreenCanvas encode (JPEG for opaque photos is 2-4x faster than WebP).
    const OffscreenCtor = getOffscreenCanvasCtor();
    if (typeof OffscreenCtor !== 'undefined' && typeof ImageData !== 'undefined') {
        const srcCanvas = new OffscreenCtor(srcW, srcH);
        const srcCtx = srcCanvas.getContext('2d');
        if (srcCtx) {
            srcCtx.putImageData(new ImageData(rgba, srcW, srcH), 0, 0);
            let outCanvas: OffscreenCanvasLike = srcCanvas;
            if (downscaled) {
                outCanvas = new OffscreenCtor(targetW, targetH);
                const outCtx = outCanvas.getContext('2d');
                if (outCtx) {
                    outCtx.imageSmoothingEnabled = true;
                    outCtx.imageSmoothingQuality = 'medium';
                    outCtx.drawImage(srcCanvas, 0, 0, targetW, targetH);
                }
            }

            if (typeof outCanvas.transferToImageBitmap === 'function') {
                try {
                    const bitmap = outCanvas.transferToImageBitmap();
                    return { kind: 'bitmap', bitmap, width: targetW, height: targetH, downscaled };
                } catch {
                    // Fall through to blob.
                }
            }

            if (typeof outCanvas.convertToBlob === 'function') {
                const mime = hasAlpha ? 'image/webp' : 'image/jpeg';
                const quality = hasAlpha ? 0.88 : 0.89;
                try {
                    const blob = await outCanvas.convertToBlob({ type: mime, quality });
                    if (blob && blob.size > 0) {
                        return { kind: 'blob', blob, width: targetW, height: targetH, downscaled };
                    }
                } catch {
                    // Fall through to PNG.
                }
                try {
                    const png = await outCanvas.convertToBlob({ type: 'image/png' });
                    if (png && png.size > 0) {
                        return { kind: 'blob', blob: png, width: targetW, height: targetH, downscaled };
                    }
                } catch {
                    // Fall through to raw RGBA.
                }
            }
        }
    }

    return { kind: 'rgba', rgba: rgba.buffer, width: srcW, height: srcH, downscaled: false };
}

function inspectBuffer(m: LibheifModule, buffer: ArrayBuffer) {
    const ctx = m.heif_context_alloc();
    try {
        m.heif_context_read_from_memory(ctx, new Uint8Array(buffer));
        const handle = m.heif_js_context_get_primary_image_handle(ctx);
        if (!handle || !handle.$$ || !handle.$$.ptr) {
            throw new Error('no primary image found in file');
        }
        try {
            const hPtr = handle.$$.ptr;
            const width = m.heif_image_handle_get_width(handle);
            const height = m.heif_image_handle_get_height(handle);
            const hasAlpha = m._heif_image_handle_has_alpha_channel(hPtr) !== 0;

            let thumbW = 0;
            let thumbH = 0;
            const nThumb = m._heif_image_handle_get_number_of_thumbnails(hPtr);
            if (nThumb > 0) {
                const idPtr = m._malloc(4);
                const errPtr = m._malloc(16);
                const thumbHandleOutPtr = m._malloc(4);
                try {
                    const got = m._heif_image_handle_get_list_of_thumbnail_IDs(hPtr, idPtr, 1);
                    if (got > 0) {
                        const thumbId = m.HEAPU32[idPtr >> 2];
                        m._heif_image_handle_get_thumbnail(errPtr, hPtr, thumbId, thumbHandleOutPtr);
                        const errCode = m.HEAP32[errPtr >> 2];
                        const thumbPtr = m.HEAPU32[thumbHandleOutPtr >> 2];
                        if (errCode === 0 && thumbPtr) {
                            thumbW = m._heif_image_handle_get_width(thumbPtr);
                            thumbH = m._heif_image_handle_get_height(thumbPtr);
                            m._heif_image_handle_release(thumbPtr);
                        }
                    }
                } finally {
                    m._free(idPtr);
                    m._free(errPtr);
                    m._free(thumbHandleOutPtr);
                }
            }

            let tiling: TilingInfo | null = null;
            const tilingPtr = m._malloc(64);
            const errPtr = m._malloc(16);
            try {
                m.HEAPU8.fill(0, tilingPtr, tilingPtr + 64);
                m._heif_image_handle_get_image_tiling(errPtr, hPtr, 1, tilingPtr);
                const errCode = m.HEAP32[errPtr >> 2];
                if (errCode === 0) {
                    const base = tilingPtr >> 2;
                    const numCols = m.HEAP32[base + 1];
                    const numRows = m.HEAP32[base + 2];
                    const tileW = m.HEAP32[base + 3];
                    const tileH = m.HEAP32[base + 4];
                    const imgW = m.HEAP32[base + 5];
                    const imgH = m.HEAP32[base + 6];
                    if (numCols * numRows >= 4 && tileW > 0 && tileH > 0 && imgW > 0 && imgH > 0) {
                        tiling = { numCols, numRows, tileW, tileH, imgW, imgH };
                    }
                }
            } finally {
                m._free(tilingPtr);
                m._free(errPtr);
            }

            return { width, height, hasAlpha, hasThumbnail: thumbW > 0 && thumbH > 0, thumbW, thumbH, tiling };
        } finally {
            m.heif_image_handle_release(handle);
        }
    } finally {
        m.heif_context_free(ctx);
    }
}

async function handleDecodeThumbnail(m: LibheifModule, id: number, buffer: ArrayBuffer, maxDimension: number) {
    const ctx = m.heif_context_alloc();
    try {
        m.heif_context_read_from_memory(ctx, new Uint8Array(buffer));
        const handle = m.heif_js_context_get_primary_image_handle(ctx);
        if (!handle || !handle.$$ || !handle.$$.ptr) {
            throw new Error('no primary image found');
        }
        try {
            const hPtr = handle.$$.ptr;
            const idPtr = m._malloc(4);
            const errPtr = m._malloc(16);
            const thumbHandleOutPtr = m._malloc(4);
            const imgOutPtr = m._malloc(4);
            let thumbPtr = 0;
            let imgPtr = 0;
            try {
                const got = m._heif_image_handle_get_list_of_thumbnail_IDs(hPtr, idPtr, 1);
                if (got <= 0) throw new Error('no thumbnail');
                const thumbId = m.HEAPU32[idPtr >> 2];
                m._heif_image_handle_get_thumbnail(errPtr, hPtr, thumbId, thumbHandleOutPtr);
                if (m.HEAP32[errPtr >> 2] !== 0) throw new Error('thumbnail handle failed');
                thumbPtr = m.HEAPU32[thumbHandleOutPtr >> 2];
                if (!thumbPtr) throw new Error('empty thumbnail handle');

                const hasAlpha = m._heif_image_handle_has_alpha_channel(thumbPtr) !== 0;
                m._heif_decode_image(errPtr, thumbPtr, imgOutPtr, HEIF_COLORSPACE_RGB, HEIF_CHROMA_INTERLEAVED_RGBA, 0);
                if (m.HEAP32[errPtr >> 2] !== 0) throw new Error('thumbnail decode failed');
                imgPtr = m.HEAPU32[imgOutPtr >> 2];
                if (!imgPtr) throw new Error('empty thumbnail image');

                const { rgba, width, height } = readPlaneRgba(m, imgPtr);
                const out = await rgbaToOutput(rgba, width, height, maxDimension, hasAlpha);
                if (out.kind === 'bitmap') {
                    (self as unknown as Worker).postMessage(
                        { id, ok: true, kind: 'bitmap', bitmap: out.bitmap, width: out.width, height: out.height, downscaled: true, hasAlpha },
                        [out.bitmap]
                    );
                } else if (out.kind === 'blob') {
                    (self as unknown as Worker).postMessage(
                        { id, ok: true, kind: 'blob', blob: out.blob, width: out.width, height: out.height, downscaled: true, hasAlpha }
                    );
                } else {
                    (self as unknown as Worker).postMessage(
                        { id, ok: true, kind: 'rgba', rgba: out.rgba, width: out.width, height: out.height, downscaled: true, hasAlpha },
                        [out.rgba]
                    );
                }
            } finally {
                if (imgPtr) m._heif_image_release(imgPtr);
                if (thumbPtr) m._heif_image_handle_release(thumbPtr);
                m._free(idPtr);
                m._free(errPtr);
                m._free(thumbHandleOutPtr);
                m._free(imgOutPtr);
            }
        } finally {
            m.heif_image_handle_release(handle);
        }
    } finally {
        m.heif_context_free(ctx);
    }
}

async function handleDecodeTileSlice(
    m: LibheifModule,
    req: Extract<WorkerRequest, { type: 'decodeTileSlice' }>
) {
    const OffscreenCtor = getOffscreenCanvasCtor();
    if (typeof OffscreenCtor === 'undefined' || typeof ImageData === 'undefined') {
        throw new Error('OffscreenCanvas unavailable for tile decoding');
    }

    const { rowStart, rowEnd, numCols, tileW, tileH, imgW, imgH, targetW, targetH, dstY, sliceH } = req;
    const scaleX = targetW / imgW;
    const scaleY = targetH / imgH;

    const sliceCanvas = new OffscreenCtor(targetW, sliceH);
    const sliceCtx = sliceCanvas.getContext('2d');
    if (!sliceCtx) throw new Error('no 2d context for slice canvas');
    sliceCtx.imageSmoothingEnabled = true;
    sliceCtx.imageSmoothingQuality = 'medium';

    // Reusable 1-tile canvas (typically 512x512 = 1MB) avoids allocating a full 294MB source buffer.
    let tileCanvas = new OffscreenCtor(tileW, tileH);
    let tileCtx = tileCanvas.getContext('2d');
    if (!tileCtx) throw new Error('no 2d context for tile canvas');

    const ctx = m.heif_context_alloc();
    try {
        m.heif_context_read_from_memory(ctx, new Uint8Array(req.buffer));
        const handle = m.heif_js_context_get_primary_image_handle(ctx);
        if (!handle || !handle.$$ || !handle.$$.ptr) {
            throw new Error('no primary image found');
        }
        try {
            const hPtr = handle.$$.ptr;
            const errPtr = m._malloc(16);
            const imgOutPtr = m._malloc(4);
            try {
                for (let ty = rowStart; ty < rowEnd; ty++) {
                    const srcY0 = ty * tileH;
                    const validH = Math.min(tileH, imgH - srcY0);
                    if (validH <= 0) continue;

                    const dy0 = Math.floor(srcY0 * scaleY - dstY);
                    const dy1 = Math.ceil((srcY0 + validH) * scaleY - dstY);
                    const dh = Math.max(1, dy1 - dy0);

                    for (let tx = 0; tx < numCols; tx++) {
                        const srcX0 = tx * tileW;
                        const validW = Math.min(tileW, imgW - srcX0);
                        if (validW <= 0) continue;

                        m._heif_image_handle_decode_image_tile(
                            errPtr,
                            hPtr,
                            imgOutPtr,
                            HEIF_COLORSPACE_RGB,
                            HEIF_CHROMA_INTERLEAVED_RGBA,
                            0,
                            tx,
                            ty
                        );
                        if (m.HEAP32[errPtr >> 2] !== 0) {
                            throw new Error(`tile (${tx},${ty}) decode failed`);
                        }
                        const imgPtr = m.HEAPU32[imgOutPtr >> 2];
                        if (!imgPtr) throw new Error(`tile (${tx},${ty}) returned null image`);

                        try {
                            const { rgba, width: tw, height: th } = readPlaneRgba(m, imgPtr);
                            if (tileCanvas.width !== tw || tileCanvas.height !== th) {
                                tileCanvas = new OffscreenCtor(tw, th);
                                tileCtx = tileCanvas.getContext('2d');
                                if (!tileCtx) throw new Error('no 2d context for resized tile canvas');
                            }
                            tileCtx.putImageData(new ImageData(rgba, tw, th), 0, 0);

                            const drawW = Math.min(validW, tw);
                            const drawH = Math.min(validH, th);
                            const dx0 = Math.floor(srcX0 * scaleX);
                            const dx1 = Math.ceil((srcX0 + validW) * scaleX);
                            const dw = Math.max(1, dx1 - dx0);

                            sliceCtx.drawImage(tileCanvas, 0, 0, drawW, drawH, dx0, dy0, dw, dh);
                        } finally {
                            m._heif_image_release(imgPtr);
                        }
                    }
                }
            } finally {
                m._free(errPtr);
                m._free(imgOutPtr);
            }
        } finally {
            m.heif_image_handle_release(handle);
        }
    } finally {
        m.heif_context_free(ctx);
    }

    if (typeof sliceCanvas.transferToImageBitmap !== 'function') {
        throw new Error('transferToImageBitmap unavailable for tile decoding');
    }
    const bitmap = sliceCanvas.transferToImageBitmap();
    (self as unknown as Worker).postMessage(
        { id: req.id, ok: true, kind: 'tileSlice', bitmap, dstY, sliceH },
        [bitmap]
    );
}

async function handleDecodeFull(
    m: LibheifModule,
    req: Extract<WorkerRequest, { type: 'decodeFull' }>
) {
    const ctx = m.heif_context_alloc();
    try {
        m.heif_context_read_from_memory(ctx, new Uint8Array(req.buffer));
        const handle = m.heif_js_context_get_primary_image_handle(ctx);
        if (!handle || !handle.$$ || !handle.$$.ptr) {
            throw new Error('no primary image found in file');
        }
        try {
            const hPtr = handle.$$.ptr;
            const hasAlpha = req.hasAlphaHint ?? (m._heif_image_handle_has_alpha_channel(hPtr) !== 0);

            // Direct synchronous C decode (skips HeifImage.display() setTimeout(0) and extra copy).
            const errPtr = m._malloc(16);
            const imgOutPtr = m._malloc(4);
            let imgPtr = 0;
            try {
                m._heif_decode_image(errPtr, hPtr, imgOutPtr, HEIF_COLORSPACE_RGB, HEIF_CHROMA_INTERLEAVED_RGBA, 0);
                if (m.HEAP32[errPtr >> 2] !== 0) {
                    throw new Error(`decode failed (code ${m.HEAP32[errPtr >> 2]})`);
                }
                imgPtr = m.HEAPU32[imgOutPtr >> 2];
                if (!imgPtr) throw new Error('decoded image is null');

                const { rgba, width, height } = readPlaneRgba(m, imgPtr);
                const out = await rgbaToOutput(rgba, width, height, req.maxDimension, hasAlpha);
                if (out.kind === 'bitmap') {
                    (self as unknown as Worker).postMessage(
                        { id: req.id, ok: true, kind: 'bitmap', bitmap: out.bitmap, width: out.width, height: out.height, downscaled: out.downscaled, hasAlpha },
                        [out.bitmap]
                    );
                } else if (out.kind === 'blob') {
                    (self as unknown as Worker).postMessage(
                        { id: req.id, ok: true, kind: 'blob', blob: out.blob, width: out.width, height: out.height, downscaled: out.downscaled, hasAlpha }
                    );
                } else {
                    (self as unknown as Worker).postMessage(
                        { id: req.id, ok: true, kind: 'rgba', rgba: out.rgba, width: out.width, height: out.height, downscaled: out.downscaled, hasAlpha },
                        [out.rgba]
                    );
                }
            } finally {
                if (imgPtr) m._heif_image_release(imgPtr);
                m._free(errPtr);
                m._free(imgOutPtr);
            }
        } finally {
            m.heif_image_handle_release(handle);
        }
    } finally {
        m.heif_context_free(ctx);
    }
}

self.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
    const req = event.data;

    if (req.type === 'init') {
        try {
            initLibheif(req.wasmModule, req.wasmBytes);
            (self as unknown as Worker).postMessage({ type: 'ready', ok: true });
        } catch (err: unknown) {
            (self as unknown as Worker).postMessage({
                type: 'ready',
                ok: false,
                error: err instanceof Error ? err.message : String(err)
            });
        }
        return;
    }

    (async () => {
        const m = requireLibheif();
        if (req.type === 'inspect') {
            const info = inspectBuffer(m, req.buffer);
            (self as unknown as Worker).postMessage({ id: req.id, ok: true, kind: 'inspect', ...info });
        } else if (req.type === 'decodeThumbnail') {
            await handleDecodeThumbnail(m, req.id, req.buffer, req.maxDimension);
        } else if (req.type === 'decodeTileSlice') {
            await handleDecodeTileSlice(m, req);
        } else if (req.type === 'decodeFull') {
            await handleDecodeFull(m, req);
        }
    })().catch((err: unknown) => {
        (self as unknown as Worker).postMessage({
            id: req.id,
            ok: false,
            error: err instanceof Error ? err.message : String(err)
        });
    });
});
