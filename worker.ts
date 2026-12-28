// Web Worker for fast WebAssembly HEIC decoding.
// - Shares a pre-compiled WebAssembly.Module sent from the main thread (zero per-worker WASM compile).
// - Caches the last parsed heif_context/handle per worker so 1-row work-stealing slices incur zero
//   redundant buffer copies or container re-parsing.
// - Reuses WASM scratch pointers & pixel buffers across tiles (zero per-tile GC churn).
// - Uses WASM YCbCr 4:2:0 output + WebGL2 GPU YUV->RGB & bilinear resize shader for 8-bit opaque
//   tiled photos (eliminates CPU color conversion and uploads directly from WASM HEAPU8).
// - Supports off-main-thread idle JPEG/WebP encoding from transferable ImageBitmap.

export {};

// eslint-disable-next-line @typescript-eslint/no-var-requires
const createLibheif = require('libheif-js/libheif-wasm/libheif.js');

interface EmbindHandle {
    $$: { ptr: number };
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
    _heif_image_handle_has_alpha_channel(handlePtr: number): number;
    _heif_image_handle_get_luma_bits_per_pixel?(handlePtr: number): number;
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
    _heif_image_get_bits_per_pixel?(imgPtr: number, channel: number): number;
    _heif_image_get_nclx_color_profile?(errPtr: number, imgPtr: number, outNclxPtr: number): void;
    _heif_nclx_color_profile_free?(nclxPtr: number): void;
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
    getContext(contextId: '2d', options?: Record<string, unknown>): OffscreenCanvas2DContext | null;
    getContext(contextId: 'webgl2', options?: Record<string, unknown>): WebGL2RenderingContext | null;
    convertToBlob?(options?: { type?: string; quality?: number }): Promise<Blob>;
    transferToImageBitmap?(): ImageBitmap;
}

function getOffscreen2D(canvas: OffscreenCanvasLike, colorSpace?: 'srgb' | 'display-p3'): OffscreenCanvas2DContext | null {
    if (colorSpace === 'display-p3') {
        try {
            const p3 = canvas.getContext('2d', { colorSpace: 'display-p3' });
            if (p3) return p3;
        } catch {
            // Fall back to default sRGB context.
        }
    }
    return canvas.getContext('2d');
}

/* ---- Lightweight LUT-based HDR (PQ / HLG) -> SDR tone mapping ------------ */

let pqEotfLut: Float32Array | null = null;
let hlgEotfLut: Float32Array | null = null;
let linearToSrgbLut: Uint8Array | null = null;

function ensureHdrLuts() {
    if (pqEotfLut && hlgEotfLut && linearToSrgbLut) return;

    // SMPTE ST 2084 PQ EOTF -> linear luminance normalized to SDR diffuse white (203 nits = 1.0).
    pqEotfLut = new Float32Array(256);
    const m1 = 2610 / 16384;
    const m2 = (2523 / 4096) * 128;
    const c1 = 3424 / 4096;
    const c2 = (2413 / 4096) * 32;
    const c3 = (2392 / 4096) * 32;
    for (let i = 0; i < 256; i++) {
        const v = i / 255;
        const vp = Math.pow(v, 1 / m2);
        const num = Math.max(0, vp - c1);
        const den = c2 - c3 * vp;
        const lin = den > 1e-7 ? Math.pow(num / den, 1 / m1) : 1;
        pqEotfLut[i] = (lin * 10000) / 203;
    }

    // ARIB STD-B67 HLG inverse OETF -> linear scene light [0..1].
    hlgEotfLut = new Float32Array(256);
    const a = 0.17883277;
    const b = 1 - 4 * a;
    const c = 0.5 - a * Math.log(4 * a);
    for (let i = 0; i < 256; i++) {
        const e = i / 255;
        hlgEotfLut[i] = e <= 0.5
            ? (e * e) / 3
            : (Math.exp((e - c) / a) + b) / 12;
    }

    // Linear [0..1] -> 8-bit sRGB OETF LUT (4096 entries).
    linearToSrgbLut = new Uint8Array(4096);
    for (let i = 0; i < 4096; i++) {
        const x = i / 4095;
        const s = x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
        linearToSrgbLut[i] = Math.max(0, Math.min(255, Math.round(s * 255)));
    }
}

function applyHdrToneMapInPlace(rgba: Uint8ClampedArray, transfer: 'none' | 'pq' | 'hlg' | undefined) {
    if (!transfer || transfer === 'none') return;
    ensureHdrLuts();
    const srgb = linearToSrgbLut!;
    const len = rgba.length;

    if (transfer === 'pq') {
        const eotf = pqEotfLut!;
        // Extended Reinhard with 800-nit soft peak (4.0x 203-nit SDR white), preserving hue via luminance scaling.
        const invPeakSq = 1 / (4.0 * 4.0);
        for (let i = 0; i < len; i += 4) {
            const lr = eotf[rgba[i]];
            const lg = eotf[rgba[i + 1]];
            const lb = eotf[rgba[i + 2]];
            const y = 0.2627 * lr + 0.6780 * lg + 0.0593 * lb;
            if (y <= 1e-6) {
                rgba[i] = 0;
                rgba[i + 1] = 0;
                rgba[i + 2] = 0;
                continue;
            }
            const mappedY = (y * (1 + y * invPeakSq)) / (1 + y);
            const scale = mappedY / y;
            const r = lr * scale;
            const g = lg * scale;
            const b = lb * scale;
            rgba[i] = srgb[r >= 1 ? 4095 : (r * 4095 + 0.5) | 0];
            rgba[i + 1] = srgb[g >= 1 ? 4095 : (g * 4095 + 0.5) | 0];
            rgba[i + 2] = srgb[b >= 1 ? 4095 : (b * 4095 + 0.5) | 0];
        }
        return;
    }

    // HLG -> SDR: apply HLG OOTF (gamma 1.2) + gentle highlight rolloff.
    const eotf = hlgEotfLut!;
    for (let i = 0; i < len; i += 4) {
        const lr = eotf[rgba[i]];
        const lg = eotf[rgba[i + 1]];
        const lb = eotf[rgba[i + 2]];
        const y = 0.2627 * lr + 0.6780 * lg + 0.0593 * lb;
        if (y <= 1e-6) {
            rgba[i] = 0;
            rgba[i + 1] = 0;
            rgba[i + 2] = 0;
            continue;
        }
        const yDisp = Math.pow(y, 0.2); // multiplies linear RGB by Y^0.2 -> total Y^1.2 OOTF
        const scale = yDisp / (1 + 0.15 * y * yDisp);
        const r = lr * scale;
        const g = lg * scale;
        const b = lb * scale;
        rgba[i] = srgb[r >= 1 ? 4095 : (r * 4095 + 0.5) | 0];
        rgba[i + 1] = srgb[g >= 1 ? 4095 : (g * 4095 + 0.5) | 0];
        rgba[i + 2] = srgb[b >= 1 ? 4095 : (b * 4095 + 0.5) | 0];
    }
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
    | { type: 'releaseFile'; fileKey?: string }
    | { type: 'inspect'; id: number; fileKey: string; buffer?: ArrayBuffer }
    | { type: 'decodeThumbnail'; id: number; fileKey: string; buffer?: ArrayBuffer; maxDimension: number }
    | {
        type: 'decodeTileSlice';
        id: number;
        fileKey: string;
        buffer?: ArrayBuffer;
        hasAlpha: boolean;
        lumaBits: number;
        hdrTransfer?: 'none' | 'pq' | 'hlg';
        colorSpace?: 'srgb' | 'display-p3';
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
    | {
        type: 'decodeFull';
        id: number;
        fileKey: string;
        buffer?: ArrayBuffer;
        maxDimension: number;
        hasAlphaHint?: boolean;
        hdrTransfer?: 'none' | 'pq' | 'hlg';
        colorSpace?: 'srgb' | 'display-p3';
      }
    | { type: 'encodeBitmap'; id: number; bitmap: ImageBitmap; hasAlpha: boolean };

const HEIF_COLORSPACE_YCBCR = 0;
const HEIF_COLORSPACE_RGB = 1;
const HEIF_CHROMA_420 = 1;
const HEIF_CHROMA_INTERLEAVED_RGBA = 11;
const HEIF_CHANNEL_Y = 0;
const HEIF_CHANNEL_CB = 1;
const HEIF_CHANNEL_CR = 2;
const HEIF_CHANNEL_INTERLEAVED = 10;

let libheif: LibheifModule | null = null;

// Persistent WASM scratch pointers (allocated once per worker, zero per-tile malloc/free).
interface ScratchPtrs {
    errPtr: number;
    imgOutPtr: number;
    stridePtr: number;
    nclxOutPtr: number;
    idPtr: number;
    thumbHandleOutPtr: number;
    tilingPtr: number;
}
let scratch: ScratchPtrs | null = null;

function getScratch(m: LibheifModule): ScratchPtrs {
    if (!scratch) {
        scratch = {
            errPtr: m._malloc(16),
            imgOutPtr: m._malloc(4),
            stridePtr: m._malloc(4),
            nclxOutPtr: m._malloc(4),
            idPtr: m._malloc(4),
            thumbHandleOutPtr: m._malloc(4),
            tilingPtr: m._malloc(64)
        };
    }
    return scratch;
}

// Worker-side cached heif_context + primary handle (avoids re-copying & re-parsing for row slices).
interface CachedFileContext {
    key: string;
    ctx: unknown;
    handle: EmbindHandle;
    hPtr: number;
}
let cachedFile: CachedFileContext | null = null;
let cacheEvictTimer: ReturnType<typeof setTimeout> | null = null;
const CACHE_IDLE_EVICT_MS = 8000;

function releaseCachedFile(m: LibheifModule) {
    if (cacheEvictTimer !== null) {
        clearTimeout(cacheEvictTimer);
        cacheEvictTimer = null;
    }
    if (!cachedFile) return;
    const old = cachedFile;
    cachedFile = null;
    try {
        m.heif_image_handle_release(old.handle);
    } catch {
        // Ignore cleanup error.
    }
    try {
        m.heif_context_free(old.ctx);
    } catch {
        // Ignore cleanup error.
    }
}

function touchCacheEvictTimer(m: LibheifModule) {
    if (cacheEvictTimer !== null) clearTimeout(cacheEvictTimer);
    cacheEvictTimer = setTimeout(() => {
        cacheEvictTimer = null;
        const evictedKey = cachedFile?.key;
        releaseCachedFile(m);
        if (evictedKey) {
            (self as unknown as Worker).postMessage({ type: 'cacheEvicted', fileKey: evictedKey });
        }
    }, CACHE_IDLE_EVICT_MS);
}

function getOrOpenFile(m: LibheifModule, fileKey: string, buffer?: ArrayBuffer): CachedFileContext {
    if (cachedFile && cachedFile.key === fileKey) {
        touchCacheEvictTimer(m);
        return cachedFile;
    }
    if (!buffer) {
        throw new Error(`HEIC worker cache miss for ${fileKey}`);
    }
    releaseCachedFile(m);
    const ctx = m.heif_context_alloc();
    try {
        m.heif_context_read_from_memory(ctx, new Uint8Array(buffer));
        const handle = m.heif_js_context_get_primary_image_handle(ctx);
        if (!handle || !handle.$$ || !handle.$$.ptr) {
            throw new Error('no primary image found in file');
        }
        cachedFile = { key: fileKey, ctx, handle, hPtr: handle.$$.ptr };
        touchCacheEvictTimer(m);
        return cachedFile;
    } catch (err) {
        try {
            m.heif_context_free(ctx);
        } catch {
            // Ignore.
        }
        throw err;
    }
}

// Reusable RGBA buffer for tile 2D-canvas fallback (avoids 1MB allocation per tile).
let reusableTileRgba: Uint8ClampedArray | null = null;
let reusableTileCanvas: OffscreenCanvasLike | null = null;
let reusableTileCtx: OffscreenCanvas2DContext | null = null;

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

function readPlaneRgba(
    m: LibheifModule,
    imgPtr: number,
    reuseBuffer = false
): { rgba: Uint8ClampedArray; width: number; height: number } {
    const s = getScratch(m);
    const width = m._heif_image_get_width(imgPtr, HEIF_CHANNEL_INTERLEAVED);
    const height = m._heif_image_get_height(imgPtr, HEIF_CHANNEL_INTERLEAVED);
    const planePtr = m._heif_image_get_plane_readonly(imgPtr, HEIF_CHANNEL_INTERLEAVED, s.stridePtr);
    const stride = m.HEAP32[s.stridePtr >> 2];
    if (!planePtr || width <= 0 || height <= 0) {
        throw new Error('failed to read decoded pixel plane');
    }
    const rowBytes = width * 4;
    const totalBytes = rowBytes * height;
    let rgba: Uint8ClampedArray;
    if (reuseBuffer) {
        if (!reusableTileRgba || reusableTileRgba.length !== totalBytes) {
            reusableTileRgba = new Uint8ClampedArray(totalBytes);
        }
        rgba = reusableTileRgba;
    } else {
        rgba = new Uint8ClampedArray(totalBytes);
    }

    if (stride === rowBytes) {
        rgba.set(m.HEAPU8.subarray(planePtr, planePtr + totalBytes));
    } else {
        for (let y = 0; y < height; y++) {
            const srcOff = planePtr + y * stride;
            rgba.set(m.HEAPU8.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
        }
    }
    return { rgba, width, height };
}

/* ========================================================================== *
 *  WebGL2 GPU YUV420 -> RGB + bilinear resize renderer (zero JS plane copy)  *
 * ========================================================================== */

const YUV_VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0),
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0)
);
const vec2 UV[4] = vec2[4](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 1.0)
);
out vec2 vUv;
void main() {
    gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
    vUv = UV[gl_VertexID];
}
`;

const YUV_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D uY;
uniform sampler2D uCb;
uniform sampler2D uCr;
uniform vec4 uYBounds;   // minU, minV, maxU, maxV
uniform vec4 uCBounds;   // minU, minV, maxU, maxV
uniform int uMatrix;     // 1 = BT.709, 9 = BT.2020, other = BT.601
uniform int uFullRange;  // 1 = full range, 0 = limited range
in vec2 vUv;
out vec4 fragColor;
void main() {
    vec2 uvY = mix(uYBounds.xy, uYBounds.zw, vUv);
    vec2 uvC = mix(uCBounds.xy, uCBounds.zw, vUv);
    float yRaw = texture(uY, uvY).r;
    float cbRaw = texture(uCb, uvC).r;
    float crRaw = texture(uCr, uvC).r;

    float y;
    float cb;
    float cr;
    if (uFullRange != 0) {
        y = yRaw;
        cb = cbRaw - 0.5019607843;
        cr = crRaw - 0.5019607843;
    } else {
        y = (yRaw - 0.062745098) * 1.1643835616;
        cb = (cbRaw - 0.5019607843) * 1.1383928571;
        cr = (crRaw - 0.5019607843) * 1.1383928571;
    }

    vec3 rgb;
    if (uMatrix == 1) {
        rgb = vec3(
            y + 1.5748 * cr,
            y - 0.18732427 * cb - 0.46812427 * cr,
            y + 1.8556 * cb
        );
    } else if (uMatrix == 9) {
        rgb = vec3(
            y + 1.4746 * cr,
            y - 0.16455313 * cb - 0.57135313 * cr,
            y + 1.8814 * cb
        );
    } else {
        rgb = vec3(
            y + 1.402 * cr,
            y - 0.344136286 * cb - 0.714136286 * cr,
            y + 1.772 * cb
        );
    }
    fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
`;

class WebGL2YuvTileRenderer {
    readonly canvas: OffscreenCanvasLike;
    private gl: WebGL2RenderingContext;
    private program: WebGLProgram;
    private texY: WebGLTexture;
    private texCb: WebGLTexture;
    private texCr: WebGLTexture;
    private uYBounds: WebGLUniformLocation | null;
    private uCBounds: WebGLUniformLocation | null;
    private uMatrix: WebGLUniformLocation | null;
    private uFullRange: WebGLUniformLocation | null;
    private yTexW = 0;
    private yTexH = 0;
    private cTexW = 0;
    private cTexH = 0;

    constructor(canvas: OffscreenCanvasLike, gl: WebGL2RenderingContext) {
        this.canvas = canvas;
        this.gl = gl;

        const vs = this.compileShader(gl.VERTEX_SHADER, YUV_VERT_SRC);
        const fs = this.compileShader(gl.FRAGMENT_SHADER, YUV_FRAG_SRC);
        const prog = gl.createProgram();
        if (!prog) throw new Error('WebGL2 createProgram failed');
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
            const info = gl.getProgramInfoLog(prog);
            gl.deleteProgram(prog);
            throw new Error(`WebGL2 link failed: ${info}`);
        }
        this.program = prog;

        gl.useProgram(prog);
        gl.uniform1i(gl.getUniformLocation(prog, 'uY'), 0);
        gl.uniform1i(gl.getUniformLocation(prog, 'uCb'), 1);
        gl.uniform1i(gl.getUniformLocation(prog, 'uCr'), 2);
        this.uYBounds = gl.getUniformLocation(prog, 'uYBounds');
        this.uCBounds = gl.getUniformLocation(prog, 'uCBounds');
        this.uMatrix = gl.getUniformLocation(prog, 'uMatrix');
        this.uFullRange = gl.getUniformLocation(prog, 'uFullRange');

        this.texY = this.createR8Texture(0);
        this.texCb = this.createR8Texture(1);
        this.texCr = this.createR8Texture(2);
    }

    private compileShader(type: number, source: string): WebGLShader {
        const gl = this.gl;
        const sh = gl.createShader(type);
        if (!sh) throw new Error('WebGL2 createShader failed');
        gl.shaderSource(sh, source);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
            const info = gl.getShaderInfoLog(sh);
            gl.deleteShader(sh);
            throw new Error(`WebGL2 shader compile failed: ${info}`);
        }
        return sh;
    }

    private createR8Texture(unit: number): WebGLTexture {
        const gl = this.gl;
        gl.activeTexture(gl.TEXTURE0 + unit);
        const tex = gl.createTexture();
        if (!tex) throw new Error('WebGL2 createTexture failed');
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return tex;
    }

    beginSlice(targetW: number, sliceH: number) {
        if (this.canvas.width !== targetW || this.canvas.height !== sliceH) {
            this.canvas.width = targetW;
            this.canvas.height = sliceH;
        }
        const gl = this.gl;
        gl.useProgram(this.program);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    }

    drawYuvTile(
        heap: Uint8Array,
        yPtr: number, yStride: number, yW: number, yH: number,
        cbPtr: number, cbStride: number,
        crPtr: number, crStride: number,
        cW: number, cH: number,
        drawW: number, drawH: number,
        dx0: number, dy0: number, dw: number, dh: number,
        sliceH: number,
        matrix: number,
        fullRange: number
    ) {
        const gl = this.gl;

        // Upload Y plane directly from WASM HEAPU8 (zero JS copy).
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.texY);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, yStride);
        if (this.yTexW !== yW || this.yTexH !== yH) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, yW, yH, 0, gl.RED, gl.UNSIGNED_BYTE, heap, yPtr);
            this.yTexW = yW;
            this.yTexH = yH;
        } else {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, yW, yH, gl.RED, gl.UNSIGNED_BYTE, heap, yPtr);
        }

        // Upload Cb & Cr planes directly from WASM HEAPU8.
        const cSizeChanged = this.cTexW !== cW || this.cTexH !== cH;
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.texCb);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, cbStride);
        if (cSizeChanged) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, cW, cH, 0, gl.RED, gl.UNSIGNED_BYTE, heap, cbPtr);
        } else {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cW, cH, gl.RED, gl.UNSIGNED_BYTE, heap, cbPtr);
        }

        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.texCr);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, crStride);
        if (cSizeChanged) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, cW, cH, 0, gl.RED, gl.UNSIGNED_BYTE, heap, crPtr);
            this.cTexW = cW;
            this.cTexH = cH;
        } else {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cW, cH, gl.RED, gl.UNSIGNED_BYTE, heap, crPtr);
        }

        // Half-texel inset inside validW x validH prevents linear filter bleeding from edge tile padding.
        const yMinU = 0.5 / yW;
        const yMinV = 0.5 / yH;
        const yMaxU = Math.max(yMinU, (drawW - 0.5) / yW);
        const yMaxV = Math.max(yMinV, (drawH - 0.5) / yH);

        const cDrawW = drawW * (cW / yW);
        const cDrawH = drawH * (cH / yH);
        const cMinU = 0.5 / cW;
        const cMinV = 0.5 / cH;
        const cMaxU = Math.max(cMinU, (cDrawW - 0.5) / cW);
        const cMaxV = Math.max(cMinV, (cDrawH - 0.5) / cH);

        gl.uniform4f(this.uYBounds, yMinU, yMinV, yMaxU, yMaxV);
        gl.uniform4f(this.uCBounds, cMinU, cMinV, cMaxU, cMaxV);
        gl.uniform1i(this.uMatrix, matrix);
        gl.uniform1i(this.uFullRange, fullRange);

        // WebGL viewport origin is bottom-left; flip dy0 from top-left 2D coords.
        const glY = sliceH - (dy0 + dh);
        gl.viewport(dx0, glY, dw, dh);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    finishSlice(): ImageBitmap {
        if (typeof this.canvas.transferToImageBitmap !== 'function') {
            throw new Error('transferToImageBitmap unavailable on WebGL2 OffscreenCanvas');
        }
        return this.canvas.transferToImageBitmap();
    }
}

let yuvRenderer: WebGL2YuvTileRenderer | null | undefined = undefined;

function getYuvRenderer(): WebGL2YuvTileRenderer | null {
    if (yuvRenderer !== undefined) return yuvRenderer;
    try {
        const OffscreenCtor = getOffscreenCanvasCtor();
        if (typeof OffscreenCtor === 'undefined') {
            yuvRenderer = null;
            return null;
        }
        const canvas = new OffscreenCtor(1, 1);
        if (typeof canvas.transferToImageBitmap !== 'function') {
            yuvRenderer = null;
            return null;
        }
        const gl = canvas.getContext('webgl2', {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            premultipliedAlpha: false,
            preserveDrawingBuffer: false
        });
        if (!gl) {
            yuvRenderer = null;
            return null;
        }
        yuvRenderer = new WebGL2YuvTileRenderer(canvas, gl);
    } catch {
        yuvRenderer = null;
    }
    return yuvRenderer;
}

function readNclxInfo(m: LibheifModule, imgPtr: number): { matrix: number; fullRange: number } {
    const s = getScratch(m);
    if (typeof m._heif_image_get_nclx_color_profile === 'function' && typeof m._heif_nclx_color_profile_free === 'function') {
        m._heif_image_get_nclx_color_profile(s.errPtr, imgPtr, s.nclxOutPtr);
        if (m.HEAP32[s.errPtr >> 2] === 0) {
            const nclxPtr = m.HEAPU32[s.nclxOutPtr >> 2];
            if (nclxPtr) {
                const matrix = m.HEAP32[(nclxPtr + 12) >> 2];
                const fullRange = m.HEAPU8[nclxPtr + 16];
                m._heif_nclx_color_profile_free(nclxPtr);
                return { matrix, fullRange };
            }
        }
    }
    // Libheif default when NCLX is absent: BT.601 full-range (JPEG/HEIC photos).
    return { matrix: 6, fullRange: 1 };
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

function inspectFile(m: LibheifModule, fileKey: string, buffer?: ArrayBuffer) {
    const file = getOrOpenFile(m, fileKey, buffer);
    const s = getScratch(m);
    const hPtr = file.hPtr;

    const width = m.heif_image_handle_get_width(file.handle);
    const height = m.heif_image_handle_get_height(file.handle);
    const hasAlpha = m._heif_image_handle_has_alpha_channel(hPtr) !== 0;
    const lumaBits = typeof m._heif_image_handle_get_luma_bits_per_pixel === 'function'
        ? m._heif_image_handle_get_luma_bits_per_pixel(hPtr)
        : 8;

    let thumbW = 0;
    let thumbH = 0;
    const nThumb = m._heif_image_handle_get_number_of_thumbnails(hPtr);
    if (nThumb > 0) {
        const got = m._heif_image_handle_get_list_of_thumbnail_IDs(hPtr, s.idPtr, 1);
        if (got > 0) {
            const thumbId = m.HEAPU32[s.idPtr >> 2];
            m._heif_image_handle_get_thumbnail(s.errPtr, hPtr, thumbId, s.thumbHandleOutPtr);
            const errCode = m.HEAP32[s.errPtr >> 2];
            const thumbPtr = m.HEAPU32[s.thumbHandleOutPtr >> 2];
            if (errCode === 0 && thumbPtr) {
                thumbW = m._heif_image_handle_get_width(thumbPtr);
                thumbH = m._heif_image_handle_get_height(thumbPtr);
                m._heif_image_handle_release(thumbPtr);
            }
        }
    }

    let tiling: TilingInfo | null = null;
    m.HEAPU8.fill(0, s.tilingPtr, s.tilingPtr + 64);
    m._heif_image_handle_get_image_tiling(s.errPtr, hPtr, 1, s.tilingPtr);
    if (m.HEAP32[s.errPtr >> 2] === 0) {
        const base = s.tilingPtr >> 2;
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

    return { width, height, hasAlpha, lumaBits, hasThumbnail: thumbW > 0 && thumbH > 0, thumbW, thumbH, tiling };
}

async function handleDecodeThumbnail(
    m: LibheifModule,
    id: number,
    fileKey: string,
    buffer: ArrayBuffer | undefined,
    maxDimension: number
) {
    const file = getOrOpenFile(m, fileKey, buffer);
    const s = getScratch(m);
    const hPtr = file.hPtr;

    let thumbPtr = 0;
    let imgPtr = 0;
    try {
        const got = m._heif_image_handle_get_list_of_thumbnail_IDs(hPtr, s.idPtr, 1);
        if (got <= 0) throw new Error('no thumbnail');
        const thumbId = m.HEAPU32[s.idPtr >> 2];
        m._heif_image_handle_get_thumbnail(s.errPtr, hPtr, thumbId, s.thumbHandleOutPtr);
        if (m.HEAP32[s.errPtr >> 2] !== 0) throw new Error('thumbnail handle failed');
        thumbPtr = m.HEAPU32[s.thumbHandleOutPtr >> 2];
        if (!thumbPtr) throw new Error('empty thumbnail handle');

        const hasAlpha = m._heif_image_handle_has_alpha_channel(thumbPtr) !== 0;
        m._heif_decode_image(s.errPtr, thumbPtr, s.imgOutPtr, HEIF_COLORSPACE_RGB, HEIF_CHROMA_INTERLEAVED_RGBA, 0);
        if (m.HEAP32[s.errPtr >> 2] !== 0) throw new Error('thumbnail decode failed');
        imgPtr = m.HEAPU32[s.imgOutPtr >> 2];
        if (!imgPtr) throw new Error('empty thumbnail image');

        const { rgba, width, height } = readPlaneRgba(m, imgPtr, false);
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
    }
}

function decodeTileSliceWebGL2(
    m: LibheifModule,
    hPtr: number,
    req: Extract<WorkerRequest, { type: 'decodeTileSlice' }>,
    renderer: WebGL2YuvTileRenderer
): ImageBitmap | null {
    const s = getScratch(m);
    const { rowStart, rowEnd, numCols, tileW, tileH, imgW, imgH, targetW, targetH, dstY, sliceH } = req;
    const scaleX = targetW / imgW;
    const scaleY = targetH / imgH;

    renderer.beginSlice(targetW, sliceH);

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
                s.errPtr,
                hPtr,
                s.imgOutPtr,
                HEIF_COLORSPACE_YCBCR,
                HEIF_CHROMA_420,
                0,
                tx,
                ty
            );
            if (m.HEAP32[s.errPtr >> 2] !== 0) {
                return null;
            }
            const imgPtr = m.HEAPU32[s.imgOutPtr >> 2];
            if (!imgPtr) return null;

            try {
                if (typeof m._heif_image_get_bits_per_pixel === 'function') {
                    const bpp = m._heif_image_get_bits_per_pixel(imgPtr, HEIF_CHANNEL_Y);
                    if (bpp !== 8) return null;
                }

                const yW = m._heif_image_get_width(imgPtr, HEIF_CHANNEL_Y);
                const yH = m._heif_image_get_height(imgPtr, HEIF_CHANNEL_Y);
                const cW = m._heif_image_get_width(imgPtr, HEIF_CHANNEL_CB);
                const cH = m._heif_image_get_height(imgPtr, HEIF_CHANNEL_CB);
                if (yW <= 0 || yH <= 0 || cW <= 0 || cH <= 0) return null;

                const yPtr = m._heif_image_get_plane_readonly(imgPtr, HEIF_CHANNEL_Y, s.stridePtr);
                const yStride = m.HEAP32[s.stridePtr >> 2];
                const cbPtr = m._heif_image_get_plane_readonly(imgPtr, HEIF_CHANNEL_CB, s.stridePtr);
                const cbStride = m.HEAP32[s.stridePtr >> 2];
                const crPtr = m._heif_image_get_plane_readonly(imgPtr, HEIF_CHANNEL_CR, s.stridePtr);
                const crStride = m.HEAP32[s.stridePtr >> 2];
                if (!yPtr || !cbPtr || !crPtr) return null;

                const { matrix, fullRange } = readNclxInfo(m, imgPtr);

                const drawW = Math.min(validW, yW);
                const drawH = Math.min(validH, yH);
                const dx0 = Math.floor(srcX0 * scaleX);
                const dx1 = Math.ceil((srcX0 + validW) * scaleX);
                const dw = Math.max(1, dx1 - dx0);

                renderer.drawYuvTile(
                    m.HEAPU8,
                    yPtr, yStride, yW, yH,
                    cbPtr, cbStride,
                    crPtr, crStride,
                    cW, cH,
                    drawW, drawH,
                    dx0, dy0, dw, dh,
                    sliceH,
                    matrix,
                    fullRange
                );
            } finally {
                m._heif_image_release(imgPtr);
            }
        }
    }

    return renderer.finishSlice();
}

async function handleDecodeTileSlice(
    m: LibheifModule,
    req: Extract<WorkerRequest, { type: 'decodeTileSlice' }>
) {
    const OffscreenCtor = getOffscreenCanvasCtor();
    if (typeof OffscreenCtor === 'undefined' || typeof ImageData === 'undefined') {
        throw new Error('OffscreenCanvas unavailable for tile decoding');
    }

    const file = getOrOpenFile(m, req.fileKey, req.buffer);
    const hPtr = file.hPtr;

    // Fast path: 8-bit opaque non-HDR tiled images use WASM YCbCr 4:2:0 + WebGL2 GPU YUV->RGB + resize.
    if (!req.hasAlpha && req.lumaBits === 8 && (!req.hdrTransfer || req.hdrTransfer === 'none')) {
        const renderer = getYuvRenderer();
        if (renderer) {
            try {
                const bitmap = decodeTileSliceWebGL2(m, hPtr, req, renderer);
                if (bitmap) {
                    (self as unknown as Worker).postMessage(
                        { id: req.id, ok: true, kind: 'tileSlice', bitmap, dstY: req.dstY, sliceH: req.sliceH },
                        [bitmap]
                    );
                    return;
                }
            } catch {
                // Fall back to 2D Canvas RGBA path cleanly.
            }
        }
    }

    // Fallback path: 2D Canvas RGBA tile decoding with reusable tile canvas & reusable pixel buffer.
    const s = getScratch(m);
    const { rowStart, rowEnd, numCols, tileW, tileH, imgW, imgH, targetW, targetH, dstY, sliceH } = req;
    const scaleX = targetW / imgW;
    const scaleY = targetH / imgH;

    const sliceCanvas = new OffscreenCtor(targetW, sliceH);
    const sliceCtx = getOffscreen2D(sliceCanvas, req.colorSpace);
    if (!sliceCtx) throw new Error('no 2d context for slice canvas');
    sliceCtx.imageSmoothingEnabled = true;
    sliceCtx.imageSmoothingQuality = 'medium';

    if (!reusableTileCanvas || reusableTileCanvas.width !== tileW || reusableTileCanvas.height !== tileH) {
        reusableTileCanvas = new OffscreenCtor(tileW, tileH);
        reusableTileCtx = getOffscreen2D(reusableTileCanvas, req.colorSpace);
    }
    if (!reusableTileCtx) throw new Error('no 2d context for tile canvas');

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
                s.errPtr,
                hPtr,
                s.imgOutPtr,
                HEIF_COLORSPACE_RGB,
                HEIF_CHROMA_INTERLEAVED_RGBA,
                0,
                tx,
                ty
            );
            if (m.HEAP32[s.errPtr >> 2] !== 0) {
                throw new Error(`tile (${tx},${ty}) decode failed`);
            }
            const imgPtr = m.HEAPU32[s.imgOutPtr >> 2];
            if (!imgPtr) throw new Error(`tile (${tx},${ty}) returned null image`);

            try {
                const { rgba, width: tw, height: th } = readPlaneRgba(m, imgPtr, true);
                applyHdrToneMapInPlace(rgba, req.hdrTransfer);
                if (reusableTileCanvas.width !== tw || reusableTileCanvas.height !== th) {
                    reusableTileCanvas = new OffscreenCtor(tw, th);
                    reusableTileCtx = getOffscreen2D(reusableTileCanvas, req.colorSpace);
                    if (!reusableTileCtx) throw new Error('no 2d context for resized tile canvas');
                }
                reusableTileCtx.putImageData(new ImageData(rgba, tw, th), 0, 0);

                const drawW = Math.min(validW, tw);
                const drawH = Math.min(validH, th);
                const dx0 = Math.floor(srcX0 * scaleX);
                const dx1 = Math.ceil((srcX0 + validW) * scaleX);
                const dw = Math.max(1, dx1 - dx0);

                sliceCtx.drawImage(reusableTileCanvas, 0, 0, drawW, drawH, dx0, dy0, dw, dh);
            } finally {
                m._heif_image_release(imgPtr);
            }
        }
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
    const file = getOrOpenFile(m, req.fileKey, req.buffer);
    const s = getScratch(m);
    const hPtr = file.hPtr;
    const hasAlpha = req.hasAlphaHint ?? (m._heif_image_handle_has_alpha_channel(hPtr) !== 0);

    let imgPtr = 0;
    try {
        m._heif_decode_image(s.errPtr, hPtr, s.imgOutPtr, HEIF_COLORSPACE_RGB, HEIF_CHROMA_INTERLEAVED_RGBA, 0);
        if (m.HEAP32[s.errPtr >> 2] !== 0) {
            throw new Error(`decode failed (code ${m.HEAP32[s.errPtr >> 2]})`);
        }
        imgPtr = m.HEAPU32[s.imgOutPtr >> 2];
        if (!imgPtr) throw new Error('decoded image is null');

        const { rgba, width, height } = readPlaneRgba(m, imgPtr, false);
        applyHdrToneMapInPlace(rgba, req.hdrTransfer);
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
    }
}

async function handleEncodeBitmap(req: Extract<WorkerRequest, { type: 'encodeBitmap' }>) {
    const { id, bitmap, hasAlpha } = req;
    try {
        const OffscreenCtor = getOffscreenCanvasCtor();
        if (typeof OffscreenCtor === 'undefined') {
            throw new Error('OffscreenCanvas unavailable');
        }
        const canvas = new OffscreenCtor(bitmap.width, bitmap.height);
        const ctx = canvas.getContext('2d');
        if (!ctx || typeof canvas.convertToBlob !== 'function') {
            throw new Error('OffscreenCanvas convertToBlob unavailable');
        }
        ctx.drawImage(bitmap, 0, 0, bitmap.width, bitmap.height);
        bitmap.close();

        const mime = hasAlpha ? 'image/webp' : 'image/jpeg';
        const quality = hasAlpha ? 0.88 : 0.89;
        let blob: Blob | null = null;
        try {
            blob = await canvas.convertToBlob({ type: mime, quality });
        } catch {
            blob = null;
        }
        if (!blob || blob.size === 0) {
            blob = await canvas.convertToBlob({ type: 'image/png' });
        }
        if (!blob || blob.size === 0) {
            throw new Error('worker blob encoding failed');
        }
        (self as unknown as Worker).postMessage({ id, ok: true, kind: 'encodedBlob', blob });
    } catch (err) {
        try {
            bitmap.close();
        } catch {
            // Ignore.
        }
        throw err;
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

    if (req.type === 'releaseFile') {
        if (libheif && (!req.fileKey || cachedFile?.key === req.fileKey)) {
            releaseCachedFile(libheif);
        }
        return;
    }

    (async () => {
        if (req.type === 'encodeBitmap') {
            await handleEncodeBitmap(req);
            return;
        }
        const m = requireLibheif();
        if (req.type === 'inspect') {
            const info = inspectFile(m, req.fileKey, req.buffer);
            (self as unknown as Worker).postMessage({ id: req.id, ok: true, kind: 'inspect', ...info });
        } else if (req.type === 'decodeThumbnail') {
            await handleDecodeThumbnail(m, req.id, req.fileKey, req.buffer, req.maxDimension);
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
