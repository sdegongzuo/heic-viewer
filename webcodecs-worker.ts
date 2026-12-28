// Lightweight WebCodecs HEIC hardware-decoding worker (zero WASM).
// Runs ISOBMFF parsing, pooled multi-VideoDecoder tile sharding, and OffscreenCanvas compositing
// completely off the main UI thread, transferring a single final ImageBitmap back for atomic display.

import {
    Canvas2DContextLike,
    WebCodecsHeicDecoder,
    parseHeicForWebCodecs
} from './webcodecs-heic';

interface DecodeRequest {
    type: 'decode';
    id: number;
    buffer: ArrayBuffer;
    maxDimension: number;
}

interface CancelRequest {
    type: 'cancel';
    id: number;
}

interface DisposeRequest {
    type: 'dispose';
}

type WorkerRequest = DecodeRequest | CancelRequest | DisposeRequest;

interface WorkerScopeLike {
    onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
    postMessage(message: unknown, transfer?: Transferable[]): void;
}

const ctxSelf: WorkerScopeLike = self as unknown as WorkerScopeLike;
const decoder = new WebCodecsHeicDecoder(3);
const cancelledIds = new Set<number>();

function computeTargetSize(
    srcW: number,
    srcH: number,
    maxDimension: number
): { targetW: number; targetH: number; downscaled: boolean } {
    if (maxDimension > 0 && Math.max(srcW, srcH) > maxDimension) {
        const ratio = maxDimension / Math.max(srcW, srcH);
        const targetW = Math.max(1, Math.round(srcW * ratio));
        const targetH = Math.max(1, Math.round(srcH * ratio));
        return { targetW, targetH, downscaled: targetW !== srcW || targetH !== srcH };
    }
    return { targetW: srcW, targetH: srcH, downscaled: false };
}

ctxSelf.onmessage = async (event: MessageEvent<WorkerRequest>) => {
    const req = event.data;
    if (!req) return;

    if (req.type === 'cancel') {
        cancelledIds.add(req.id);
        return;
    }

    if (req.type === 'dispose') {
        decoder.dispose();
        cancelledIds.clear();
        return;
    }

    if (req.type !== 'decode') return;

    const { id, buffer, maxDimension } = req;

    try {
        if (!decoder.isAvailable() || typeof OffscreenCanvas === 'undefined') {
            ctxSelf.postMessage({ id, ok: false, workerUnsupported: true });
            return;
        }

        if (cancelledIds.has(id)) {
            cancelledIds.delete(id);
            ctxSelf.postMessage({ id, ok: false, cancelled: true });
            return;
        }

        const parsed = parseHeicForWebCodecs(buffer);
        if (!parsed) {
            ctxSelf.postMessage({ id, ok: false, unsupported: true });
            return;
        }

        if (!(await decoder.isConfigSupported(parsed))) {
            ctxSelf.postMessage({ id, ok: false, unsupported: true });
            return;
        }

        if (cancelledIds.has(id)) {
            cancelledIds.delete(id);
            ctxSelf.postMessage({ id, ok: false, cancelled: true });
            return;
        }

        const { targetW, targetH, downscaled } = computeTargetSize(
            parsed.displayWidth,
            parsed.displayHeight,
            maxDimension
        );

        const canvas = new OffscreenCanvas(targetW, targetH);
        let ctx: Canvas2DContextLike | null = null;
        if (parsed.colorSpace === 'display-p3') {
            try {
                ctx = (canvas as unknown as {
                    getContext(id: '2d', opts?: { colorSpace?: string }): Canvas2DContextLike | null;
                }).getContext('2d', { colorSpace: 'display-p3' });
            } catch {
                ctx = null;
            }
        }
        if (!ctx) {
            ctx = canvas.getContext('2d') as unknown as Canvas2DContextLike | null;
        }
        if (!ctx) {
            ctxSelf.postMessage({ id, ok: false, workerUnsupported: true });
            return;
        }

        const ok = await decoder.decodeToCanvas(
            buffer,
            parsed,
            ctx,
            targetW,
            targetH,
            () => cancelledIds.has(id)
        );

        if (cancelledIds.has(id)) {
            cancelledIds.delete(id);
            ctxSelf.postMessage({ id, ok: false, cancelled: true });
            return;
        }

        if (!ok) {
            ctxSelf.postMessage({ id, ok: false, unsupported: true });
            return;
        }

        const bitmap = canvas.transferToImageBitmap();
        ctxSelf.postMessage(
            { id, ok: true, bitmap, width: targetW, height: targetH, downscaled, colorSpace: parsed.colorSpace },
            [bitmap]
        );
    } catch (err) {
        cancelledIds.delete(id);
        ctxSelf.postMessage({
            id,
            ok: false,
            error: err instanceof Error ? err.message : String(err)
        });
    }
};
