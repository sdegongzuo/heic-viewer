// Lightweight ISOBMFF (HEIF/HEIC) container parser + WebCodecs VideoDecoder hardware path.
// - Parses pitm, iinf/infe, iref (dimg/auxl), iloc (file + idat), iprp/ipco/ipma (hvcC, ispe, irot, imir, auxC).
// - Feeds single-image or grid tiles directly into WebCodecs VideoDecoder (prefer-hardware).
// - Draws VideoFrames straight onto the target <canvas> with rotation/mirror transforms and immediately closes frames.
// - Limits concurrent hardware decoder instances to avoid exhausting mobile MediaCodec slots.
// - Any unsupported feature (alpha, non-HEVC, missing WebCodecs, decoder error) returns null / false
//   so the caller seamlessly falls back to the SIMD128 WASM + WebGL2 pipeline.

export interface HeicTileLocation {
    itemId: number;
    extents: Array<{ offset: number; length: number }>;
    constructionMethod: number; // 0 = file offset, 1 = idat offset
}

export type HeicColorSpace = 'srgb' | 'display-p3';
export type HeicHdrTransfer = 'none' | 'pq' | 'hlg';

export interface ExifJpegPreview {
    jpeg: Uint8Array;
    thumbWidth: number;
    thumbHeight: number;
    displayWidth: number;
    displayHeight: number;
    rotationCCW: 0 | 90 | 180 | 270;
    mirrorAxis: null | 0 | 1;
}

export interface ParsedHeicThumbnail {
    rawWidth: number;
    rawHeight: number;
    displayWidth: number;
    displayHeight: number;
    rotationCCW: 0 | 90 | 180 | 270;
    mirrorAxis: null | 0 | 1;
    hvcc: Uint8Array;
    codec: string;
    loc: HeicTileLocation;
}

export interface ParsedHeicWebCodecs {
    isGrid: boolean;
    cols: number;
    rows: number;
    rawWidth: number;      // Pre-transform image width
    rawHeight: number;     // Pre-transform image height
    displayWidth: number;  // Post-transform display width
    displayHeight: number; // Post-transform display height
    tileWidth: number;
    tileHeight: number;
    rotationCCW: 0 | 90 | 180 | 270; // HEIF irot is counter-clockwise
    mirrorAxis: null | 0 | 1;        // HEIF imir: 0 = top-bottom (horizontal mirror axis), 1 = left-right (vertical mirror axis)
    hvcc: Uint8Array;
    codec: string;
    lumaBits: number;
    colorSpace: HeicColorSpace;
    hdrTransfer: HeicHdrTransfer;
    tiles: HeicTileLocation[];
    thumbnail: ParsedHeicThumbnail | null;
    idatOffset: number;
    idatLength: number;
}

interface BoxHeader {
    type: string;
    start: number;
    dataStart: number;
    end: number;
}

function readFourCC(bytes: Uint8Array, offset: number): string {
    return String.fromCharCode(
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3]
    );
}

function readUIntBE(view: DataView, offset: number, size: number): number {
    if (size === 0) return 0;
    if (size === 1) return view.getUint8(offset);
    if (size === 2) return view.getUint16(offset, false);
    if (size === 4) return view.getUint32(offset, false);
    if (size === 8) {
        const hi = view.getUint32(offset, false);
        const lo = view.getUint32(offset + 4, false);
        return hi * 4294967296 + lo;
    }
    let val = 0;
    for (let i = 0; i < size; i++) {
        val = val * 256 + view.getUint8(offset + i);
    }
    return val;
}

function iterateBoxes(bytes: Uint8Array, view: DataView, start: number, end: number): BoxHeader[] {
    const boxes: BoxHeader[] = [];
    let pos = start;
    while (pos + 8 <= end) {
        let size = view.getUint32(pos, false);
        const type = readFourCC(bytes, pos + 4);
        let headerSize = 8;
        if (size === 1) {
            if (pos + 16 > end) break;
            size = readUIntBE(view, pos + 8, 8);
            headerSize = 16;
        } else if (size === 0) {
            size = end - pos;
        }
        if (size < headerSize || pos + size > end) break;
        boxes.push({
            type,
            start: pos,
            dataStart: pos + headerSize,
            end: pos + size
        });
        pos += size;
    }
    return boxes;
}

function reverseBits32(val: number): number {
    let out = 0;
    for (let i = 0; i < 32; i++) {
        out = (out << 1) | ((val >>> i) & 1);
    }
    return out >>> 0;
}

/**
 * Builds an RFC 6381 / MP4RA HEVC codec string from a raw hvcC box payload
 * (e.g. "hvc1.1.6.L93.B0" or 10-bit "hvc1.2.4.L120.B0").
 */
export function buildHevcCodecString(hvcc: Uint8Array): string | null {
    if (hvcc.length < 23) return null;
    const generalByte = hvcc[1];
    const profileSpace = (generalByte >> 6) & 0x03;
    const tierFlag = (generalByte >> 5) & 0x01;
    const profileIdc = generalByte & 0x1f;

    const spacePrefix = profileSpace === 1 ? 'A' : profileSpace === 2 ? 'B' : profileSpace === 3 ? 'C' : '';
    const compatRaw =
        ((hvcc[2] << 24) | (hvcc[3] << 16) | (hvcc[4] << 8) | hvcc[5]) >>> 0;
    const compatReversed = reverseBits32(compatRaw);
    const compatHex = compatReversed.toString(16).toUpperCase();

    const tierChar = tierFlag ? 'H' : 'L';
    const levelIdc = hvcc[12];

    const constraints: number[] = [];
    for (let i = 6; i < 12; i++) {
        constraints.push(hvcc[i]);
    }
    // Trim trailing zero constraint bytes (keep at least 1 byte if all zero? RFC 6381 allows omitting all-zero,
    // keeping ".B0" / ".90" etc. when non-zero, or omitting if all 0).
    while (constraints.length > 0 && constraints[constraints.length - 1] === 0) {
        constraints.pop();
    }
    const constraintStr = constraints.length > 0
        ? '.' + constraints.map(b => b.toString(16).toUpperCase()).join('.')
        : '';

    return `hvc1.${spacePrefix}${profileIdc}.${compatHex}.${tierChar}${levelIdc}${constraintStr}`;
}

interface ItemProperty {
    type: string;
    ispe?: { width: number; height: number };
    hvcc?: Uint8Array;
    irot?: 0 | 90 | 180 | 270;
    imir?: 0 | 1;
    auxType?: string;
    hasClap?: boolean;
    colorSpace?: HeicColorSpace;
    hdrTransfer?: HeicHdrTransfer;
}

function iccBytesLookLikeP3(bytes: Uint8Array, start: number, end: number): boolean {
    // Fast ASCII scan in ICC profile header/desc tag for "P3" (e.g. "Display P3", "DCI-P3", "D65P3").
    const limit = Math.min(end, start + 4096);
    for (let i = start; i + 1 < limit; i++) {
        if (bytes[i] === 0x50 && bytes[i + 1] === 0x33) { // 'P', '3'
            return true;
        }
    }
    return false;
}

export function parseHeicForWebCodecs(buffer: ArrayBuffer): ParsedHeicWebCodecs | null {
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    if (bytes.length < 32) return null;

    const topBoxes = iterateBoxes(bytes, view, 0, bytes.length);
    const metaBox = topBoxes.find(b => b.type === 'meta');
    if (!metaBox || metaBox.dataStart + 4 > metaBox.end) return null;

    // meta is a FullBox: skip 4-byte version + flags.
    const metaChildren = iterateBoxes(bytes, view, metaBox.dataStart + 4, metaBox.end);

    let primaryItemId = -1;
    const itemTypes = new Map<number, string>();
    const dimgRefs = new Map<number, number[]>();
    const auxlTargets = new Map<number, number[]>(); // fromAuxItemId -> targetItemIds
    const thmbTargets = new Map<number, number[]>(); // fromThumbItemId -> targetItemIds
    const ilocMap = new Map<number, HeicTileLocation>();
    const properties: ItemProperty[] = []; // 1-based via properties[idx - 1]
    const itemPropIndices = new Map<number, number[]>();
    let idatOffset = 0;
    let idatLength = 0;

    for (const box of metaChildren) {
        if (box.type === 'pitm') {
            if (box.dataStart + 6 > box.end) continue;
            const version = bytes[box.dataStart];
            primaryItemId = version === 0
                ? view.getUint16(box.dataStart + 4, false)
                : view.getUint32(box.dataStart + 4, false);
        } else if (box.type === 'idat') {
            idatOffset = box.dataStart;
            idatLength = box.end - box.dataStart;
        } else if (box.type === 'iinf') {
            if (box.dataStart + 6 > box.end) continue;
            const version = bytes[box.dataStart];
            const entryStart = box.dataStart + (version === 0 ? 6 : 8);
            const infeBoxes = iterateBoxes(bytes, view, entryStart, box.end);
            for (const infe of infeBoxes) {
                if (infe.type !== 'infe' || infe.dataStart + 12 > infe.end) continue;
                const infeVer = bytes[infe.dataStart];
                if (infeVer === 2) {
                    const itemId = view.getUint16(infe.dataStart + 4, false);
                    const itemType = readFourCC(bytes, infe.dataStart + 8);
                    itemTypes.set(itemId, itemType);
                } else if (infeVer === 3) {
                    const itemId = view.getUint32(infe.dataStart + 4, false);
                    const itemType = readFourCC(bytes, infe.dataStart + 10);
                    itemTypes.set(itemId, itemType);
                }
            }
        } else if (box.type === 'iref') {
            if (box.dataStart + 4 > box.end) continue;
            const version = bytes[box.dataStart];
            const idSize = version === 0 ? 2 : 4;
            const refBoxes = iterateBoxes(bytes, view, box.dataStart + 4, box.end);
            for (const ref of refBoxes) {
                let p = ref.dataStart;
                if (p + idSize + 2 > ref.end) continue;
                const fromId = readUIntBE(view, p, idSize);
                p += idSize;
                const refCount = view.getUint16(p, false);
                p += 2;
                const toIds: number[] = [];
                for (let i = 0; i < refCount && p + idSize <= ref.end; i++) {
                    toIds.push(readUIntBE(view, p, idSize));
                    p += idSize;
                }
                if (ref.type === 'dimg') {
                    const existing = dimgRefs.get(fromId);
                    if (existing) existing.push(...toIds);
                    else dimgRefs.set(fromId, toIds);
                } else if (ref.type === 'auxl') {
                    const existing = auxlTargets.get(fromId);
                    if (existing) existing.push(...toIds);
                    else auxlTargets.set(fromId, toIds);
                } else if (ref.type === 'thmb') {
                    const existing = thmbTargets.get(fromId);
                    if (existing) existing.push(...toIds);
                    else thmbTargets.set(fromId, toIds);
                }
            }
        } else if (box.type === 'iloc') {
            if (box.dataStart + 8 > box.end) continue;
            const version = bytes[box.dataStart];
            let p = box.dataStart + 4;
            const sizeByte0 = bytes[p++];
            const sizeByte1 = bytes[p++];
            const offsetSize = (sizeByte0 >> 4) & 0x0f;
            const lengthSize = sizeByte0 & 0x0f;
            const baseOffsetSize = (sizeByte1 >> 4) & 0x0f;
            const indexSize = (version === 1 || version === 2) ? (sizeByte1 & 0x0f) : 0;

            const itemCount = version < 2 ? view.getUint16(p, false) : view.getUint32(p, false);
            p += version < 2 ? 2 : 4;

            for (let i = 0; i < itemCount && p < box.end; i++) {
                const itemId = version < 2 ? view.getUint16(p, false) : view.getUint32(p, false);
                p += version < 2 ? 2 : 4;

                let constructionMethod = 0;
                if (version === 1 || version === 2) {
                    const cmWord = view.getUint16(p, false);
                    constructionMethod = cmWord & 0x0f;
                    p += 2;
                }

                // data_reference_index (2 bytes)
                const dataRefIdx = view.getUint16(p, false);
                p += 2;

                const baseOffset = readUIntBE(view, p, baseOffsetSize);
                p += baseOffsetSize;

                const extentCount = view.getUint16(p, false);
                p += 2;

                const extents: Array<{ offset: number; length: number }> = [];
                for (let e = 0; e < extentCount; e++) {
                    if ((version === 1 || version === 2) && indexSize > 0) {
                        p += indexSize;
                    }
                    const extOffset = readUIntBE(view, p, offsetSize);
                    p += offsetSize;
                    const extLength = readUIntBE(view, p, lengthSize);
                    p += lengthSize;
                    extents.push({ offset: baseOffset + extOffset, length: extLength });
                }

                // Only support local file / idat references (dataRefIdx === 0)
                if (dataRefIdx === 0 && (constructionMethod === 0 || constructionMethod === 1)) {
                    ilocMap.set(itemId, { itemId, extents, constructionMethod });
                }
            }
        } else if (box.type === 'iprp') {
            const iprpChildren = iterateBoxes(bytes, view, box.dataStart, box.end);
            for (const sub of iprpChildren) {
                if (sub.type === 'ipco') {
                    const propBoxes = iterateBoxes(bytes, view, sub.dataStart, sub.end);
                    for (const pb of propBoxes) {
                        const prop: ItemProperty = { type: pb.type };
                        if (pb.type === 'ispe' && pb.dataStart + 12 <= pb.end) {
                            prop.ispe = {
                                width: view.getUint32(pb.dataStart + 4, false),
                                height: view.getUint32(pb.dataStart + 8, false)
                            };
                        } else if (pb.type === 'hvcC' && pb.end > pb.dataStart) {
                            prop.hvcc = bytes.slice(pb.dataStart, pb.end);
                        } else if (pb.type === 'irot' && pb.dataStart + 1 <= pb.end) {
                            const angle = ((bytes[pb.dataStart] & 0x03) * 90) as 0 | 90 | 180 | 270;
                            prop.irot = angle;
                        } else if (pb.type === 'imir' && pb.dataStart + 1 <= pb.end) {
                            prop.imir = (bytes[pb.dataStart] & 0x01) as 0 | 1;
                        } else if (pb.type === 'clap') {
                            prop.hasClap = true;
                        } else if (pb.type === 'colr' && pb.dataStart + 4 <= pb.end) {
                            const colrType = readFourCC(bytes, pb.dataStart);
                            if (colrType === 'nclx' && pb.dataStart + 11 <= pb.end) {
                                const primaries = view.getUint16(pb.dataStart + 4, false);
                                const transfer = view.getUint16(pb.dataStart + 6, false);
                                if (primaries === 12 || primaries === 9) {
                                    prop.colorSpace = 'display-p3';
                                }
                                if (transfer === 16) {
                                    prop.hdrTransfer = 'pq';
                                } else if (transfer === 18) {
                                    prop.hdrTransfer = 'hlg';
                                }
                            } else if (colrType === 'rICC' || colrType === 'prof') {
                                if (iccBytesLookLikeP3(bytes, pb.dataStart + 4, pb.end)) {
                                    prop.colorSpace = 'display-p3';
                                }
                            }
                        } else if (pb.type === 'auxC' && pb.dataStart + 4 < pb.end) {
                            let sEnd = pb.dataStart + 4;
                            while (sEnd < pb.end && bytes[sEnd] !== 0) sEnd++;
                            prop.auxType = String.fromCharCode(...bytes.subarray(pb.dataStart + 4, sEnd));
                        }
                        properties.push(prop);
                    }
                } else if (sub.type === 'ipma') {
                    if (sub.dataStart + 8 > sub.end) continue;
                    const version = bytes[sub.dataStart];
                    const flags = (bytes[sub.dataStart + 1] << 16) | (bytes[sub.dataStart + 2] << 8) | bytes[sub.dataStart + 3];
                    const largePropIdx = (flags & 1) !== 0;
                    let p = sub.dataStart + 4;
                    const entryCount = view.getUint32(p, false);
                    p += 4;
                    for (let i = 0; i < entryCount && p < sub.end; i++) {
                        const itemId = version < 1 ? view.getUint16(p, false) : view.getUint32(p, false);
                        p += version < 1 ? 2 : 4;
                        const assocCount = bytes[p++];
                        let arr = itemPropIndices.get(itemId);
                        if (!arr) {
                            arr = [];
                            itemPropIndices.set(itemId, arr);
                        }
                        for (let a = 0; a < assocCount && p < sub.end; a++) {
                            if (largePropIdx) {
                                const w = view.getUint16(p, false);
                                p += 2;
                                arr.push(w & 0x7fff);
                            } else {
                                const b = bytes[p++];
                                arr.push(b & 0x7f);
                            }
                        }
                    }
                }
            }
        }
    }

    if (primaryItemId < 0) return null;

    // Check for alpha auxiliary channel referencing primaryItemId -> fall back to WASM for alpha compositing.
    for (const [auxId, targets] of auxlTargets.entries()) {
        if (!targets.includes(primaryItemId)) continue;
        const propIdxs = itemPropIndices.get(auxId) || [];
        for (const idx of propIdxs) {
            const prop = properties[idx - 1];
            if (prop?.auxType && prop.auxType.toLowerCase().includes('alpha')) {
                return null;
            }
        }
    }

    const getPropsFor = (itemId: number): ItemProperty[] => {
        const idxs = itemPropIndices.get(itemId) || [];
        const out: ItemProperty[] = [];
        for (const idx of idxs) {
            const p = properties[idx - 1];
            if (p) out.push(p);
        }
        return out;
    };

    const primaryProps = getPropsFor(primaryItemId);
    // If primary image has a clean aperture (clap) crop, fall back to WASM to preserve exact crop geometry.
    if (primaryProps.some(p => p.hasClap)) return null;

    let rotationCCW: 0 | 90 | 180 | 270 = 0;
    let mirrorAxis: null | 0 | 1 = null;
    let primaryIspe: { width: number; height: number } | undefined;
    let primaryHvcc: Uint8Array | undefined;
    let colorSpace: HeicColorSpace = 'srgb';
    let hdrTransfer: HeicHdrTransfer = 'none';

    for (const p of primaryProps) {
        if (p.ispe) primaryIspe = p.ispe;
        if (p.hvcc) primaryHvcc = p.hvcc;
        if (p.irot !== undefined) rotationCCW = p.irot;
        if (p.imir !== undefined) mirrorAxis = p.imir;
        if (p.colorSpace) colorSpace = p.colorSpace;
        if (p.hdrTransfer) hdrTransfer = p.hdrTransfer;
    }

    const primaryType = itemTypes.get(primaryItemId);

    const readItemPayload = (loc: HeicTileLocation): Uint8Array | null => {
        let total = 0;
        for (const ext of loc.extents) total += ext.length;
        if (total <= 0) return null;
        if (loc.extents.length === 1) {
            const base = loc.constructionMethod === 1 ? idatOffset : 0;
            const start = base + loc.extents[0].offset;
            const end = start + loc.extents[0].length;
            if (start < 0 || end > bytes.length) return null;
            return bytes.subarray(start, end);
        }
        const out = new Uint8Array(total);
        let dst = 0;
        const base = loc.constructionMethod === 1 ? idatOffset : 0;
        for (const ext of loc.extents) {
            const start = base + ext.offset;
            const end = start + ext.length;
            if (start < 0 || end > bytes.length) return null;
            out.set(bytes.subarray(start, end), dst);
            dst += ext.length;
        }
        return out;
    };

    let isGrid = false;
    let cols = 1;
    let rows = 1;
    let rawWidth = primaryIspe?.width ?? 0;
    let rawHeight = primaryIspe?.height ?? 0;
    let tileWidth = rawWidth;
    let tileHeight = rawHeight;
    let hvcc: Uint8Array | undefined = primaryHvcc;
    const tiles: HeicTileLocation[] = [];

    if (primaryType === 'grid') {
        isGrid = true;
        const gridLoc = ilocMap.get(primaryItemId);
        if (!gridLoc) return null;
        const gridBytes = readItemPayload(gridLoc);
        if (!gridBytes || gridBytes.length < 8) return null;
        const gridVer = gridBytes[0];
        if (gridVer !== 0) return null;
        const gridFlags = gridBytes[1];
        rows = gridBytes[2] + 1;
        cols = gridBytes[3] + 1;
        const gView = new DataView(gridBytes.buffer, gridBytes.byteOffset, gridBytes.byteLength);
        if ((gridFlags & 1) === 0) {
            rawWidth = gView.getUint16(4, false);
            rawHeight = gView.getUint16(6, false);
        } else {
            if (gridBytes.length < 12) return null;
            rawWidth = gView.getUint32(4, false);
            rawHeight = gView.getUint32(8, false);
        }

        const tileIds = dimgRefs.get(primaryItemId);
        if (!tileIds || tileIds.length !== rows * cols) return null;

        // Verify all tiles are hvc1 and share the same hvcC & dimensions.
        let firstHvcc: Uint8Array | undefined;
        let firstW = 0;
        let firstH = 0;

        for (let i = 0; i < tileIds.length; i++) {
            const tid = tileIds[i];
            if (itemTypes.get(tid) !== 'hvc1') return null;
            const loc = ilocMap.get(tid);
            if (!loc || loc.extents.length === 0) return null;
            const base = loc.constructionMethod === 1 ? idatOffset : 0;
            for (const ext of loc.extents) {
                if (ext.length <= 0 || base + ext.offset < 0 || base + ext.offset + ext.length > bytes.length) {
                    return null;
                }
            }

            const tProps = getPropsFor(tid);
            const tHvcc = tProps.find(p => p.hvcc)?.hvcc;
            const tIspe = tProps.find(p => p.ispe)?.ispe;
            if (!tHvcc || !tIspe) return null;

            if (i === 0) {
                firstHvcc = tHvcc;
                firstW = tIspe.width;
                firstH = tIspe.height;
                for (const tp of tProps) {
                    if (colorSpace === 'srgb' && tp.colorSpace) colorSpace = tp.colorSpace;
                    if (hdrTransfer === 'none' && tp.hdrTransfer) hdrTransfer = tp.hdrTransfer;
                }
            } else {
                if (tIspe.width !== firstW || tIspe.height !== firstH) return null;
                if (tHvcc.length !== firstHvcc!.length) return null;
            }
            tiles.push(loc);
        }

        if (!firstHvcc || firstW <= 0 || firstH <= 0) return null;
        hvcc = firstHvcc;
        tileWidth = firstW;
        tileHeight = firstH;
    } else if (primaryType === 'hvc1') {
        const loc = ilocMap.get(primaryItemId);
        if (!loc || loc.extents.length === 0 || !hvcc || rawWidth <= 0 || rawHeight <= 0) return null;
        const base = loc.constructionMethod === 1 ? idatOffset : 0;
        for (const ext of loc.extents) {
            if (ext.length <= 0 || base + ext.offset < 0 || base + ext.offset + ext.length > bytes.length) {
                return null;
            }
        }
        tiles.push(loc);
    } else {
        return null;
    }

    if (!hvcc || rawWidth <= 0 || rawHeight <= 0 || tileWidth <= 0 || tileHeight <= 0) return null;

    const codec = buildHevcCodecString(hvcc);
    if (!codec) return null;

    // ISO/IEC 14496-15 HEVCDecoderConfigurationRecord byte 17 low 3 bits = bitDepthLumaMinus8.
    const lumaBits = hvcc.length > 17 ? (hvcc[17] & 0x07) + 8 : 8;

    const swapDims = rotationCCW === 90 || rotationCCW === 270;
    const displayWidth = swapDims ? rawHeight : rawWidth;
    const displayHeight = swapDims ? rawWidth : rawHeight;

    // Parse optional single-tile embedded HEVC thumbnail (thmb) for instant ~20ms progressive preview.
    let thumbnail: ParsedHeicThumbnail | null = null;
    for (const [thumbId, targets] of thmbTargets.entries()) {
        if (!targets.includes(primaryItemId)) continue;
        if (itemTypes.get(thumbId) !== 'hvc1') continue;
        const tLoc = ilocMap.get(thumbId);
        if (!tLoc || tLoc.extents.length === 0) continue;
        const tBase = tLoc.constructionMethod === 1 ? idatOffset : 0;
        let tValid = true;
        for (const ext of tLoc.extents) {
            if (ext.length <= 0 || tBase + ext.offset < 0 || tBase + ext.offset + ext.length > bytes.length) {
                tValid = false;
                break;
            }
        }
        if (!tValid) continue;
        const tProps = getPropsFor(thumbId);
        let tIspe: { width: number; height: number } | undefined;
        let tHvcc: Uint8Array | undefined;
        let tRot: 0 | 90 | 180 | 270 = 0;
        let tMir: null | 0 | 1 = null;
        for (const tp of tProps) {
            if (tp.ispe) tIspe = tp.ispe;
            if (tp.hvcc) tHvcc = tp.hvcc;
            if (tp.irot !== undefined) tRot = tp.irot;
            if (tp.imir !== undefined) tMir = tp.imir;
        }
        if (!tIspe || !tHvcc || tIspe.width <= 0 || tIspe.height <= 0) continue;
        const tCodec = buildHevcCodecString(tHvcc);
        if (!tCodec) continue;
        const tSwap = tRot === 90 || tRot === 270;
        thumbnail = {
            rawWidth: tIspe.width,
            rawHeight: tIspe.height,
            displayWidth: tSwap ? tIspe.height : tIspe.width,
            displayHeight: tSwap ? tIspe.width : tIspe.height,
            rotationCCW: tRot,
            mirrorAxis: tMir,
            hvcc: tHvcc,
            codec: tCodec,
            loc: tLoc
        };
        break;
    }

    return {
        isGrid,
        cols,
        rows,
        rawWidth,
        rawHeight,
        displayWidth,
        displayHeight,
        tileWidth,
        tileHeight,
        rotationCCW,
        mirrorAxis,
        hvcc,
        codec,
        lumaBits,
        colorSpace,
        hdrTransfer,
        tiles,
        thumbnail,
        idatOffset,
        idatLength
    };
}

/**
 * Extracts an embedded JPEG thumbnail from a HEIC file's Exif item (commonly present in
 * Android/realme/OPPO/Xiaomi/camera HEICs right inside the first 32-128KB of the file).
 * Works on BOTH a full ArrayBuffer and a 128KB head-only prefix buffer.
 */
export function extractExifJpegThumbnail(buffer: ArrayBuffer): ExifJpegPreview | null {
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    if (bytes.length < 32) return null;

    // Walk top-level boxes; stop gracefully if mdat is truncated (head-only prefix read).
    let metaBox: BoxHeader | null = null;
    let pos = 0;
    while (pos + 8 <= bytes.length) {
        let size = view.getUint32(pos, false);
        const type = readFourCC(bytes, pos + 4);
        let headerSize = 8;
        if (size === 1) {
            if (pos + 16 > bytes.length) break;
            size = readUIntBE(view, pos + 8, 8);
            headerSize = 16;
        } else if (size === 0) {
            size = bytes.length - pos;
        }
        if (size < headerSize || pos + size > bytes.length) break;
        if (type === 'meta') {
            metaBox = { type, start: pos, dataStart: pos + headerSize, end: pos + size };
            break;
        }
        pos += size;
    }
    if (!metaBox || metaBox.dataStart + 4 > metaBox.end) return null;

    const metaChildren = iterateBoxes(bytes, view, metaBox.dataStart + 4, metaBox.end);
    let primaryItemId = -1;
    const exifItemIds: number[] = [];
    const ilocMap = new Map<number, HeicTileLocation>();
    const properties: ItemProperty[] = [];
    const itemPropIndices = new Map<number, number[]>();
    let idatOffset = 0;

    for (const box of metaChildren) {
        if (box.type === 'pitm') {
            if (box.dataStart + 6 > box.end) continue;
            const version = bytes[box.dataStart];
            primaryItemId = version === 0
                ? view.getUint16(box.dataStart + 4, false)
                : view.getUint32(box.dataStart + 4, false);
        } else if (box.type === 'idat') {
            idatOffset = box.dataStart;
        } else if (box.type === 'iinf') {
            if (box.dataStart + 6 > box.end) continue;
            const version = bytes[box.dataStart];
            const entryStart = box.dataStart + (version === 0 ? 6 : 8);
            const infeBoxes = iterateBoxes(bytes, view, entryStart, box.end);
            for (const infe of infeBoxes) {
                if (infe.type !== 'infe' || infe.dataStart + 12 > infe.end) continue;
                const infeVer = bytes[infe.dataStart];
                if (infeVer === 2) {
                    const itemId = view.getUint16(infe.dataStart + 4, false);
                    if (readFourCC(bytes, infe.dataStart + 8) === 'Exif') exifItemIds.push(itemId);
                } else if (infeVer === 3) {
                    const itemId = view.getUint32(infe.dataStart + 4, false);
                    if (readFourCC(bytes, infe.dataStart + 10) === 'Exif') exifItemIds.push(itemId);
                }
            }
        } else if (box.type === 'iloc') {
            if (box.dataStart + 8 > box.end) continue;
            const version = bytes[box.dataStart];
            let p = box.dataStart + 4;
            const sizeByte0 = bytes[p++];
            const sizeByte1 = bytes[p++];
            const offsetSize = (sizeByte0 >> 4) & 0x0f;
            const lengthSize = sizeByte0 & 0x0f;
            const baseOffsetSize = (sizeByte1 >> 4) & 0x0f;
            const indexSize = (version === 1 || version === 2) ? (sizeByte1 & 0x0f) : 0;
            const itemCount = version < 2 ? view.getUint16(p, false) : view.getUint32(p, false);
            p += version < 2 ? 2 : 4;

            for (let i = 0; i < itemCount && p < box.end; i++) {
                const itemId = version < 2 ? view.getUint16(p, false) : view.getUint32(p, false);
                p += version < 2 ? 2 : 4;
                let constructionMethod = 0;
                if (version === 1 || version === 2) {
                    constructionMethod = view.getUint16(p, false) & 0x0f;
                    p += 2;
                }
                const dataRefIdx = view.getUint16(p, false);
                p += 2;
                const baseOffset = readUIntBE(view, p, baseOffsetSize);
                p += baseOffsetSize;
                const extentCount = view.getUint16(p, false);
                p += 2;
                const extents: Array<{ offset: number; length: number }> = [];
                for (let e = 0; e < extentCount; e++) {
                    if ((version === 1 || version === 2) && indexSize > 0) p += indexSize;
                    const extOffset = readUIntBE(view, p, offsetSize);
                    p += offsetSize;
                    const extLength = readUIntBE(view, p, lengthSize);
                    p += lengthSize;
                    extents.push({ offset: baseOffset + extOffset, length: extLength });
                }
                if (dataRefIdx === 0 && (constructionMethod === 0 || constructionMethod === 1)) {
                    ilocMap.set(itemId, { itemId, extents, constructionMethod });
                }
            }
        } else if (box.type === 'iprp') {
            const iprpChildren = iterateBoxes(bytes, view, box.dataStart, box.end);
            for (const sub of iprpChildren) {
                if (sub.type === 'ipco') {
                    for (const pb of iterateBoxes(bytes, view, sub.dataStart, sub.end)) {
                        const prop: ItemProperty = { type: pb.type };
                        if (pb.type === 'ispe' && pb.dataStart + 12 <= pb.end) {
                            prop.ispe = {
                                width: view.getUint32(pb.dataStart + 4, false),
                                height: view.getUint32(pb.dataStart + 8, false)
                            };
                        } else if (pb.type === 'irot' && pb.dataStart + 1 <= pb.end) {
                            prop.irot = ((bytes[pb.dataStart] & 0x03) * 90) as 0 | 90 | 180 | 270;
                        } else if (pb.type === 'imir' && pb.dataStart + 1 <= pb.end) {
                            prop.imir = (bytes[pb.dataStart] & 0x01) as 0 | 1;
                        }
                        properties.push(prop);
                    }
                } else if (sub.type === 'ipma') {
                    if (sub.dataStart + 8 > sub.end) continue;
                    const version = bytes[sub.dataStart];
                    const flags = (bytes[sub.dataStart + 1] << 16) | (bytes[sub.dataStart + 2] << 8) | bytes[sub.dataStart + 3];
                    const largePropIdx = (flags & 1) !== 0;
                    let p = sub.dataStart + 4;
                    const entryCount = view.getUint32(p, false);
                    p += 4;
                    for (let i = 0; i < entryCount && p < sub.end; i++) {
                        const itemId = version < 1 ? view.getUint16(p, false) : view.getUint32(p, false);
                        p += version < 1 ? 2 : 4;
                        const assocCount = bytes[p++];
                        let arr = itemPropIndices.get(itemId);
                        if (!arr) {
                            arr = [];
                            itemPropIndices.set(itemId, arr);
                        }
                        for (let a = 0; a < assocCount && p < sub.end; a++) {
                            if (largePropIdx) {
                                arr.push(view.getUint16(p, false) & 0x7fff);
                                p += 2;
                            } else {
                                arr.push(bytes[p++] & 0x7f);
                            }
                        }
                    }
                }
            }
        }
    }

    if (exifItemIds.length === 0) return null;

    let rawWidth = 0;
    let rawHeight = 0;
    let rotationCCW: 0 | 90 | 180 | 270 = 0;
    let mirrorAxis: null | 0 | 1 = null;
    if (primaryItemId >= 0) {
        for (const idx of itemPropIndices.get(primaryItemId) || []) {
            const p = properties[idx - 1];
            if (!p) continue;
            if (p.ispe) {
                rawWidth = p.ispe.width;
                rawHeight = p.ispe.height;
            }
            if (p.irot !== undefined) rotationCCW = p.irot;
            if (p.imir !== undefined) mirrorAxis = p.imir;
        }
    }
    const swapDims = rotationCCW === 90 || rotationCCW === 270;
    const displayWidth = swapDims ? rawHeight : rawWidth;
    const displayHeight = swapDims ? rawWidth : rawHeight;

    for (const exifId of exifItemIds) {
        const loc = ilocMap.get(exifId);
        if (!loc || loc.extents.length === 0) continue;
        const base = loc.constructionMethod === 1 ? idatOffset : 0;
        let total = 0;
        let valid = true;
        for (const ext of loc.extents) {
            if (ext.length <= 0 || base + ext.offset < 0 || base + ext.offset + ext.length > bytes.length) {
                valid = false;
                break;
            }
            total += ext.length;
        }
        if (!valid || total < 64) continue;

        let payload: Uint8Array;
        if (loc.extents.length === 1) {
            const start = base + loc.extents[0].offset;
            payload = bytes.subarray(start, start + loc.extents[0].length);
        } else {
            payload = new Uint8Array(total);
            let dst = 0;
            for (const ext of loc.extents) {
                const start = base + ext.offset;
                payload.set(bytes.subarray(start, start + ext.length), dst);
                dst += ext.length;
            }
        }

        // Locate embedded JPEG (SOI = FF D8 FF) inside Exif IFD1 payload and walk segments to exact EOI (FF D9).
        for (let i = 0; i + 4 < payload.length; i++) {
            if (payload[i] !== 0xff || payload[i + 1] !== 0xd8 || payload[i + 2] !== 0xff) continue;
            const nextM = payload[i + 3];
            if (nextM !== 0xe0 && nextM !== 0xe1 && nextM !== 0xdb && nextM !== 0xc0 && nextM !== 0xc4 && nextM !== 0xfe) {
                continue;
            }
            let thumbW = 0;
            let thumbH = 0;
            let q = i + 2;
            let eoi = -1;
            while (q + 4 <= payload.length) {
                if (payload[q] !== 0xff) break;
                while (q < payload.length && payload[q] === 0xff) q++;
                if (q >= payload.length) break;
                const marker = payload[q++];
                if (marker === 0xd9) {
                    eoi = q;
                    break;
                }
                if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
                if (q + 2 > payload.length) break;
                const segLen = (payload[q] << 8) | payload[q + 1];
                if (segLen < 2 || q + segLen > payload.length) break;
                if ((marker === 0xc0 || marker === 0xc2) && segLen >= 7) {
                    thumbH = (payload[q + 3] << 8) | payload[q + 4];
                    thumbW = (payload[q + 5] << 8) | payload[q + 6];
                }
                q += segLen;
                if (marker === 0xda) {
                    // Entropy-coded scan data: advance to unstuffed FF D9 (skipping FF 00 and RST0..7).
                    while (q + 1 < payload.length) {
                        if (payload[q] === 0xff) {
                            const m2 = payload[q + 1];
                            if (m2 === 0xd9) {
                                eoi = q + 2;
                                break;
                            }
                            if (m2 === 0x00 || (m2 >= 0xd0 && m2 <= 0xd7) || m2 === 0xff) {
                                q += 2;
                                continue;
                            }
                            // Another marker inside/after scan
                            break;
                        }
                        q++;
                    }
                    break;
                }
            }
            if (eoi > i + 64 && thumbW > 0 && thumbH > 0) {
                return {
                    jpeg: payload.slice(i, eoi),
                    thumbWidth: thumbW,
                    thumbHeight: thumbH,
                    displayWidth,
                    displayHeight,
                    rotationCCW,
                    mirrorAxis
                };
            }
        }
    }

    return null;
}

/* ========================================================================== *
 *  WebCodecs Hardware Decoder (reusable VideoDecoder pool + tile sharding)   *
 * ========================================================================== */

interface WebCodecsVideoFrame {
    timestamp: number;
    codedWidth: number;
    codedHeight: number;
    displayWidth: number;
    displayHeight: number;
    close(): void;
}

interface WebCodecsVideoDecoder {
    readonly state: string;
    readonly decodeQueueSize: number;
    ondequeue: (() => void) | null;
    configure(config: Record<string, unknown>): void;
    decode(chunk: unknown): void;
    flush(): Promise<void>;
    reset?(): void;
    close(): void;
}

interface WebCodecsVideoDecoderCtor {
    new (init: {
        output: (frame: WebCodecsVideoFrame) => void;
        error: (err: Error) => void;
    }): WebCodecsVideoDecoder;
    isConfigSupported(config: Record<string, unknown>): Promise<{ supported?: boolean }>;
}

interface WebCodecsEncodedVideoChunkCtor {
    new (init: {
        type: 'key' | 'delta';
        timestamp: number;
        data: BufferSource;
    }): unknown;
}

export interface Canvas2DContextLike {
    imageSmoothingEnabled: boolean;
    imageSmoothingQuality?: ImageSmoothingQuality;
    save(): void;
    restore(): void;
    translate(x: number, y: number): void;
    scale(x: number, y: number): void;
    rotate(angle: number): void;
    drawImage(
        image: CanvasImageSource,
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

function getWebCodecsCtors(): {
    VideoDecoder: WebCodecsVideoDecoderCtor;
    EncodedVideoChunk: WebCodecsEncodedVideoChunkCtor;
} | null {
    const g = globalThis as unknown as {
        VideoDecoder?: WebCodecsVideoDecoderCtor;
        EncodedVideoChunk?: WebCodecsEncodedVideoChunkCtor;
    };
    if (typeof g.VideoDecoder === 'function' && typeof g.EncodedVideoChunk === 'function') {
        return { VideoDecoder: g.VideoDecoder, EncodedVideoChunk: g.EncodedVideoChunk };
    }
    return null;
}

function sameBytes(a: Uint8Array | null, b: Uint8Array): boolean {
    if (!a || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
}

function extractTileData(bytes: Uint8Array, idatOffset: number, loc: HeicTileLocation): Uint8Array {
    const base = loc.constructionMethod === 1 ? idatOffset : 0;
    if (loc.extents.length === 1) {
        const start = base + loc.extents[0].offset;
        return bytes.subarray(start, start + loc.extents[0].length);
    }
    let total = 0;
    for (const ext of loc.extents) total += ext.length;
    const out = new Uint8Array(total);
    let dst = 0;
    for (const ext of loc.extents) {
        const start = base + ext.offset;
        out.set(bytes.subarray(start, start + ext.length), dst);
        dst += ext.length;
    }
    return out;
}

/**
 * Applies HEIF irot (counter-clockwise) + imir transform to a 2D canvas context
 * in integer destination pixel space [0..postRotW, 0..postRotH].
 *
 * Scaling is performed per-tile using integer Math.floor/Math.ceil destination rectangles
 * (instead of fractional ctx.scale) to completely eliminate sub-pixel anti-aliasing seams
 * between adjacent grid tiles.
 */
function applyHeifTransform(
    ctx: Canvas2DContextLike,
    rotationCCW: 0 | 90 | 180 | 270,
    mirrorAxis: null | 0 | 1,
    targetW: number,
    targetH: number
): { postRotW: number; postRotH: number } {
    const swap = rotationCCW === 90 || rotationCCW === 270;
    const postRotW = swap ? targetH : targetW;
    const postRotH = swap ? targetW : targetH;

    if (rotationCCW === 0 && mirrorAxis === null) {
        return { postRotW, postRotH };
    }

    ctx.translate(targetW / 2, targetH / 2);

    if (mirrorAxis === 0) {
        // Horizontal axis -> top-to-bottom flip
        ctx.scale(1, -1);
    } else if (mirrorAxis === 1) {
        // Vertical axis -> left-to-right flip
        ctx.scale(-1, 1);
    }

    if (rotationCCW !== 0) {
        // Canvas rotate() is clockwise; HEIF irot is counter-clockwise.
        ctx.rotate((-rotationCCW * Math.PI) / 180);
    }

    ctx.translate(-postRotW / 2, -postRotH / 2);
    return { postRotW, postRotH };
}

interface PooledDecoderSlot {
    decoder: WebCodecsVideoDecoder;
    configKey: string | null;
    hvcc: Uint8Array | null;
    busy: boolean;
    idleTimer: ReturnType<typeof setTimeout> | null;
    onOutput: ((frame: WebCodecsVideoFrame) => void) | null;
    onError: ((err: Error) => void) | null;
}

const DECODER_IDLE_EVICT_MS = 10000;
const MAX_INFLIGHT_PER_DECODER = 24;

export class WebCodecsHeicDecoder {
    private supportCache = new Map<string, Promise<string | null>>();
    private pool: PooledDecoderSlot[] = [];
    private waiters: Array<() => void> = [];
    private activeDecodes = 0;
    private readonly maxPoolSize: number;

    constructor(maxPoolSize = 4) {
        this.maxPoolSize = Math.max(1, maxPoolSize);
    }

    isAvailable(): boolean {
        return getWebCodecsCtors() !== null;
    }

    dispose() {
        for (const slot of this.pool) {
            if (slot.idleTimer !== null) {
                clearTimeout(slot.idleTimer);
                slot.idleTimer = null;
            }
            slot.onOutput = null;
            slot.onError = null;
            if (slot.decoder.state !== 'closed') {
                try {
                    slot.decoder.close();
                } catch {
                    // Ignore close error.
                }
            }
        }
        this.pool = [];
        this.waiters = [];
    }

    private resolveSupportedCodec(parsed: ParsedHeicWebCodecs): Promise<string | null> {
        const ctors = getWebCodecsCtors();
        if (!ctors) return Promise.resolve(null);

        const cacheKey = `${parsed.codec}:${parsed.tileWidth}x${parsed.tileHeight}`;
        let cached = this.supportCache.get(cacheKey);
        if (!cached) {
            cached = (async () => {
                const candidates = [parsed.codec];
                // Some mobile MediaCodec profiles reject High Tier (.H) in isConfigSupported
                // even when Main Tier (.L) decodes 512x512 tiles identically with the same hvcC.
                if (parsed.codec.includes('.H')) {
                    candidates.push(parsed.codec.replace('.H', '.L'));
                }
                for (const codec of candidates) {
                    try {
                        const res = await ctors.VideoDecoder.isConfigSupported({
                            codec,
                            codedWidth: parsed.tileWidth,
                            codedHeight: parsed.tileHeight,
                            description: parsed.hvcc,
                            hardwareAcceleration: 'prefer-hardware'
                        });
                        if (res?.supported) return codec;
                    } catch {
                        // Try next candidate.
                    }
                }
                return null;
            })();
            this.supportCache.set(cacheKey, cached);
        }
        return cached;
    }

    async isConfigSupported(parsed: ParsedHeicWebCodecs): Promise<boolean> {
        return (await this.resolveSupportedCodec(parsed)) !== null;
    }

    /**
     * Decodes the single-tile embedded thumbnail (thmb) onto a target canvas in ~15-30ms
     * for instant progressive preview while full-resolution tiles decode in parallel.
     */
    async decodeThumbnailToCanvas(
        buffer: ArrayBuffer,
        parsed: ParsedHeicWebCodecs,
        ctx: Canvas2DContextLike,
        targetW: number,
        targetH: number,
        isCancelled: () => boolean
    ): Promise<boolean> {
        const thumb = parsed.thumbnail;
        if (!thumb) return false;
        const ctors = getWebCodecsCtors();
        if (!ctors || isCancelled()) return false;

        const candidates = [thumb.codec];
        if (thumb.codec.includes('.H')) candidates.push(thumb.codec.replace('.H', '.L'));
        let supportedCodec: string | null = null;
        for (const codec of candidates) {
            try {
                const res = await ctors.VideoDecoder.isConfigSupported({
                    codec,
                    codedWidth: thumb.rawWidth,
                    codedHeight: thumb.rawHeight,
                    description: thumb.hvcc,
                    hardwareAcceleration: 'prefer-hardware'
                });
                if (res?.supported) {
                    supportedCodec = codec;
                    break;
                }
            } catch {
                // Try next candidate.
            }
        }
        if (!supportedCodec || isCancelled()) return false;

        const bytes = new Uint8Array(buffer);
        let decoder: WebCodecsVideoDecoder | null = null;
        let drawn = false;
        let decodeError: Error | null = null;

        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'medium';
        const { postRotW, postRotH } = applyHeifTransform(
            ctx,
            thumb.rotationCCW,
            thumb.mirrorAxis,
            targetW,
            targetH
        );

        try {
            decoder = new ctors.VideoDecoder({
                output: (frame: WebCodecsVideoFrame) => {
                    try {
                        if (!drawn && !isCancelled()) {
                            ctx.drawImage(
                                frame as unknown as CanvasImageSource,
                                0,
                                0,
                                thumb.rawWidth,
                                thumb.rawHeight,
                                0,
                                0,
                                postRotW,
                                postRotH
                            );
                            drawn = true;
                        }
                    } finally {
                        frame.close();
                    }
                },
                error: (err: Error) => {
                    decodeError = err instanceof Error ? err : new Error(String(err));
                }
            });

            decoder.configure({
                codec: supportedCodec,
                codedWidth: thumb.rawWidth,
                codedHeight: thumb.rawHeight,
                description: thumb.hvcc,
                hardwareAcceleration: 'prefer-hardware',
                optimizeForLatency: true
            });

            const tileData = extractTileData(bytes, parsed.idatOffset, thumb.loc);
            decoder.decode(new ctors.EncodedVideoChunk({
                type: 'key',
                timestamp: 0,
                data: tileData
            }));

            await Promise.race([
                decoder.flush(),
                new Promise<never>((_, reject) => setTimeout(() => reject(new Error('thmb flush timeout')), 4000))
            ]);
            if (decodeError) return false;
            return drawn;
        } catch {
            return false;
        } finally {
            ctx.restore();
            if (decoder && decoder.state !== 'closed') {
                try {
                    decoder.close();
                } catch {
                    // Ignore.
                }
            }
        }
    }

    private createPooledSlot(ctors: { VideoDecoder: WebCodecsVideoDecoderCtor }): PooledDecoderSlot {
        const slot: PooledDecoderSlot = {
            decoder: null as unknown as WebCodecsVideoDecoder,
            configKey: null,
            hvcc: null,
            busy: true,
            idleTimer: null,
            onOutput: null,
            onError: null
        };
        slot.decoder = new ctors.VideoDecoder({
            output: (frame: WebCodecsVideoFrame) => {
                if (slot.onOutput) {
                    slot.onOutput(frame);
                } else {
                    frame.close();
                }
            },
            error: (err: Error) => {
                const error = err instanceof Error ? err : new Error(String(err));
                if (slot.onError) {
                    slot.onError(error);
                }
            }
        });
        this.pool.push(slot);
        return slot;
    }

    private tryTakeAvailableSlot(
        ctors: { VideoDecoder: WebCodecsVideoDecoderCtor },
        configKey: string,
        hvcc: Uint8Array
    ): PooledDecoderSlot | null {
        // First: only reuse an idle slot configured with the EXACT same codec/dimensions/hvcC.
        // Reconfiguring an existing Android MediaCodec VideoDecoder with a different hvcC/size
        // can leave green YUV surface artifacts on edge/bottom tiles.
        const exact = this.pool.find(
            s => !s.busy && s.decoder.state !== 'closed' && s.configKey === configKey && sameBytes(s.hvcc, hvcc)
        );
        if (exact) {
            if (exact.idleTimer !== null) {
                clearTimeout(exact.idleTimer);
                exact.idleTimer = null;
            }
            exact.busy = true;
            return exact;
        }
        // Second: if pool is at capacity, evict an idle mismatched slot cleanly before creating a fresh one.
        if (this.pool.length >= this.maxPoolSize) {
            const mismatched = this.pool.find(s => !s.busy);
            if (!mismatched) return null;
            if (mismatched.idleTimer !== null) {
                clearTimeout(mismatched.idleTimer);
                mismatched.idleTimer = null;
            }
            this.pool = this.pool.filter(s => s !== mismatched);
            if (mismatched.decoder.state !== 'closed') {
                try {
                    mismatched.decoder.close();
                } catch {
                    // Ignore close error.
                }
            }
        }
        // Third: create a clean fresh slot.
        if (this.pool.length < this.maxPoolSize) {
            return this.createPooledSlot(ctors);
        }
        return null;
    }

    private async acquireSlots(
        ctors: { VideoDecoder: WebCodecsVideoDecoderCtor },
        desiredCount: number,
        configKey: string,
        hvcc: Uint8Array,
        isCancelled: () => boolean
    ): Promise<PooledDecoderSlot[]> {
        const count = Math.max(1, Math.min(desiredCount, this.maxPoolSize));
        // Wait until at least 1 slot is available.
        let first = this.tryTakeAvailableSlot(ctors, configKey, hvcc);
        while (!first) {
            if (isCancelled()) return [];
            await new Promise<void>(resolve => {
                this.waiters.push(resolve);
            });
            if (isCancelled()) return [];
            first = this.tryTakeAvailableSlot(ctors, configKey, hvcc);
        }

        const acquired: PooledDecoderSlot[] = [first];
        // Greedily grab additional free slots for parallel tile sharding without blocking/deadlocking.
        while (acquired.length < count) {
            const extra = this.tryTakeAvailableSlot(ctors, configKey, hvcc);
            if (!extra) break;
            acquired.push(extra);
        }
        return acquired;
    }

    private releaseSlot(slot: PooledDecoderSlot, healthy: boolean) {
        slot.onOutput = null;
        slot.onError = null;
        if (slot.idleTimer !== null) {
            clearTimeout(slot.idleTimer);
            slot.idleTimer = null;
        }

        if (!healthy || slot.decoder.state === 'closed') {
            this.pool = this.pool.filter(s => s !== slot);
            if (slot.decoder.state !== 'closed') {
                try {
                    slot.decoder.close();
                } catch {
                    // Ignore close error.
                }
            }
        } else {
            slot.busy = false;
            slot.idleTimer = setTimeout(() => {
                if (!slot.busy) {
                    this.pool = this.pool.filter(s => s !== slot);
                    if (slot.decoder.state !== 'closed') {
                        try {
                            slot.decoder.close();
                        } catch {
                            // Ignore close error.
                        }
                    }
                }
            }, DECODER_IDLE_EVICT_MS);
        }

        const next = this.waiters.shift();
        if (next) next();
    }

    /**
     * Hardware-decodes a parsed HEIC directly onto the target 2D canvas (HTMLCanvasElement or OffscreenCanvas).
     * Uses pooled VideoDecoder instances and parallel tile sharding (2-3 decoders) for large tiled photos.
     * Returns true on full success; throws on decoder failure
     * (caller should fall back to WASM on non-cancellation errors).
     */
    async decodeToCanvas(
        buffer: ArrayBuffer,
        parsed: ParsedHeicWebCodecs,
        ctx: Canvas2DContextLike,
        targetW: number,
        targetH: number,
        isCancelled: () => boolean,
        onFirstFrame?: () => void
    ): Promise<boolean> {
        const ctors = getWebCodecsCtors();
        if (!ctors) return false;
        const supportedCodec = await this.resolveSupportedCodec(parsed);
        if (!supportedCodec) return false;
        if (isCancelled()) return false;

        const configKey = `${supportedCodec}:${parsed.tileWidth}x${parsed.tileHeight}`;
        // Never monopolize the decoder pool:
        // - When multiple images are decoding concurrently (or waiting), give each image 1 dedicated decoder
        //   so 2-4 photos appear in parallel instead of strictly one after another.
        // - When a single large photo is decoding alone, allow up to 2 parallel decoders (leaving spare slots
        //   immediately available if a second photo arrives mid-decode).
        this.activeDecodes++;
        // Give each large photo up to 2 parallel decoders out of the 4-slot pool so 2 photos on screen
        // both get 2x parallelism simultaneously without leaving the 4th slot idle.
        const desiredShards = (this.waiters.length === 0 && parsed.tiles.length >= 64)
            ? Math.min(2, Math.max(1, Math.floor(this.maxPoolSize / 2)))
            : 1;
        const slots = await this.acquireSlots(ctors, desiredShards, configKey, parsed.hvcc, isCancelled);
        if (slots.length === 0) {
            this.activeDecodes = Math.max(0, this.activeDecodes - 1);
            return false;
        }

        if (isCancelled()) {
            this.activeDecodes = Math.max(0, this.activeDecodes - 1);
            for (const slot of slots) this.releaseSlot(slot, true);
            return false;
        }

        const bytes = new Uint8Array(buffer);
        let firstFrameFired = false;
        let decodedFrames = 0;

        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'medium';
        const { postRotW, postRotH } = applyHeifTransform(
            ctx,
            parsed.rotationCCW,
            parsed.mirrorAxis,
            targetW,
            targetH
        );
        const scaleX = postRotW / parsed.rawWidth;
        const scaleY = postRotH / parsed.rawHeight;

        const drawFrame = (frame: WebCodecsVideoFrame) => {
            try {
                const tileIdx = frame.timestamp;
                if (tileIdx >= 0 && tileIdx < parsed.tiles.length) {
                    const ty = Math.floor(tileIdx / parsed.cols);
                    const tx = tileIdx % parsed.cols;
                    const srcX0 = tx * parsed.tileWidth;
                    const srcY0 = ty * parsed.tileHeight;
                    const validW = Math.min(parsed.tileWidth, parsed.rawWidth - srcX0);
                    const validH = Math.min(parsed.tileHeight, parsed.rawHeight - srcY0);
                    if (validW > 0 && validH > 0) {
                        // Snap destination rects to integer pixels so adjacent tiles never leave sub-pixel seams.
                        const dx0 = Math.floor(srcX0 * scaleX);
                        const dy0 = Math.floor(srcY0 * scaleY);
                        const dx1 = tx === parsed.cols - 1
                            ? postRotW
                            : Math.ceil((srcX0 + validW) * scaleX);
                        const dy1 = ty === parsed.rows - 1
                            ? postRotH
                            : Math.ceil((srcY0 + validH) * scaleY);
                        ctx.drawImage(
                            frame as unknown as CanvasImageSource,
                            0,
                            0,
                            validW,
                            validH,
                            dx0,
                            dy0,
                            Math.max(1, dx1 - dx0),
                            Math.max(1, dy1 - dy0)
                        );
                    }
                    decodedFrames++;
                    if (!firstFrameFired) {
                        firstFrameFired = true;
                        onFirstFrame?.();
                    }
                }
            } finally {
                frame.close();
            }
        };

        const shardCount = slots.length;
        const runShard = async (slot: PooledDecoderSlot, shardIdx: number): Promise<boolean> => {
            let shardError: Error | null = null;
            let healthy = false;

            slot.onOutput = drawFrame;
            slot.onError = (err: Error) => {
                shardError = err;
            };

            try {
                if (
                    slot.decoder.state === 'unconfigured' ||
                    slot.configKey !== configKey ||
                    !sameBytes(slot.hvcc, parsed.hvcc)
                ) {
                    slot.decoder.configure({
                        codec: supportedCodec,
                        codedWidth: parsed.tileWidth,
                        codedHeight: parsed.tileHeight,
                        description: parsed.hvcc,
                        hardwareAcceleration: 'prefer-hardware',
                        optimizeForLatency: true
                    });
                    slot.configKey = configKey;
                    slot.hvcc = parsed.hvcc.slice();
                }

                // Interleaved sharding balances complex vs uniform regions across hardware decoders.
                for (let i = shardIdx; i < parsed.tiles.length; i += shardCount) {
                    if (shardError) throw shardError;
                    if (isCancelled()) return false;

                    while (slot.decoder.decodeQueueSize >= MAX_INFLIGHT_PER_DECODER) {
                        if (shardError) throw shardError;
                        if (isCancelled()) return false;
                        await new Promise<void>(resolve => {
                            let done = false;
                            const finish = () => {
                                if (done) return;
                                done = true;
                                slot.decoder.ondequeue = null;
                                resolve();
                            };
                            slot.decoder.ondequeue = finish;
                            setTimeout(finish, 8);
                        });
                    }

                    const tileData = extractTileData(bytes, parsed.idatOffset, parsed.tiles[i]);
                    const chunk = new ctors.EncodedVideoChunk({
                        type: 'key',
                        timestamp: i,
                        data: tileData
                    });
                    slot.decoder.decode(chunk);
                }

                // Guard flush() with a timeout so a stalled hardware driver falls back cleanly to WASM.
                await Promise.race([
                    slot.decoder.flush(),
                    new Promise<never>((_, reject) =>
                        setTimeout(() => reject(new Error('WebCodecs flush timeout')), 15000)
                    )
                ]);
                if (shardError) throw shardError;
                healthy = slot.decoder.state === 'configured';
                return true;
            } finally {
                slot.decoder.ondequeue = null;
                this.releaseSlot(slot, healthy);
            }
        };

        try {
            const results = await Promise.all(slots.map((slot, idx) => runShard(slot, idx)));
            if (results.some(r => !r)) return false;
            return decodedFrames === parsed.tiles.length;
        } finally {
            this.activeDecodes = Math.max(0, this.activeDecodes - 1);
            ctx.restore();
        }
    }
}
