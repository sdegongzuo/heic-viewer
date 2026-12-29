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
    getImageData?(sx: number, sy: number, sw: number, sh: number): unknown;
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

// Keep at most 2 live VideoFrames in flight across MediaCodec + GPU/AImageReader at any
// time, strictly below Chromium Android ImageReaderGLOwner's max_images = 3 limit so
// AImageReader never returns AMEDIA_IMGREADER_MAX_IMAGES_ACQUIRED (frozen/repeated tiles).
const MAX_GPU_INFLIGHT = 2;
// Allow a 3rd prefill chunk ONLY if a decoder has not produced its very first frame after
// 20ms (for codecs that buffer 2 frames before emitting frame 0); steady state stays <= 2.
const MAX_INITIAL_PREFILL = 3;
const INITIAL_PREFILL_UNLOCK_MS = 20;
const FENCE_POLL_FALLBACK_MS = 25;

// Zero-clamp macrotask yielder (MessageChannel avoids Chromium's 4ms nested setTimeout clamp)
// so non-blocking WebGL2 fenceSync checks observe GPU IPC completions in sub-millisecond time.
let sharedMacrotaskChannel: MessageChannel | null = null;
const macrotaskQueue: Array<() => void> = [];

function yieldMacrotask(): Promise<void> {
    return new Promise(resolve => {
        if (typeof MessageChannel === 'function') {
            if (!sharedMacrotaskChannel) {
                sharedMacrotaskChannel = new MessageChannel();
                sharedMacrotaskChannel.port1.onmessage = () => {
                    const cb = macrotaskQueue.shift();
                    if (cb) cb();
                };
            }
            macrotaskQueue.push(resolve);
            sharedMacrotaskChannel.port2.postMessage(null);
        } else {
            setTimeout(resolve, 0);
        }
    });
}

/**
 * Maps a normalized pre-transform image coordinate (px, py in [0, 1], Y-down)
 * through HEIF irot (CCW) then imir into WebGL NDC ([-1, 1], Y-up).
 */
export function heifNormalizedToNdc(
    px: number,
    py: number,
    rotationCCW: 0 | 90 | 180 | 270,
    mirrorAxis: null | 0 | 1
): [number, number] {
    const cx = px * 2 - 1;
    const cy = py * 2 - 1;
    let rx: number;
    let ry: number;
    if (rotationCCW === 90) {
        rx = cy;
        ry = -cx;
    } else if (rotationCCW === 180) {
        rx = -cx;
        ry = -cy;
    } else if (rotationCCW === 270) {
        rx = -cy;
        ry = cx;
    } else {
        rx = cx;
        ry = cy;
    }
    if (mirrorAxis === 0) {
        ry = -ry;
    } else if (mirrorAxis === 1) {
        rx = -rx;
    }
    return [rx, -ry];
}

interface WebGLTileTarget {
    fbo: WebGLFramebuffer;
    tex: WebGLTexture;
    width: number;
    height: number;
}

/**
 * Shared single-context WebGL2 GPU tile compositor for WebCodecs VideoFrames.
 *
 * Why WebGL2 instead of direct Canvas2D drawImage(VideoFrame) on Android:
 * Chromium Canvas2D defers drawImage(VideoFrame) in cc::PaintOpBuffer without
 * synchronously updating the VideoFrame's release SyncToken (Chromium #579043455).
 * Closing VideoFrames before Canvas2D flushes causes Android MediaCodec to
 * recycle/zero AHardwareBuffers mid-draw (bright green RGB(0,136,0) blocks), while
 * repeated ctx.getImageData() flushes trigger Chromium's DisableAcceleration CPU
 * software fallback after 2 readbacks.
 *
 * WebGL2 gl.texImage2D(..., videoFrame) executes a GPU copy immediately on the
 * command stream and synchronously calls VideoFrame::UpdateReleaseSyncToken, so
 * frame.close() is 100% GPU-fence-safe with zero CPU readbacks and zero stalls.
 */
class WebGLTileCompositor {
    private canvas: HTMLCanvasElement | OffscreenCanvas | null = null;
    private gl: WebGL2RenderingContext | null = null;
    private program: WebGLProgram | null = null;
    private vbo: WebGLBuffer | null = null;
    private tileTex: WebGLTexture | null = null;
    private uUvMaxLoc: WebGLUniformLocation | null = null;
    private quadData = new Float32Array(24);
    private fullQuadData = new Float32Array([
        -1, -1, 0, 0,
         1, -1, 1, 0,
        -1,  1, 0, 1,
        -1,  1, 0, 1,
         1, -1, 1, 0,
         1,  1, 1, 1
    ]);
    private maxTexSize = 0;
    private verifiedUpload = false;
    private broken = false;

    private ensureInit(): WebGL2RenderingContext | null {
        if (this.broken) return null;
        if (this.gl && !this.gl.isContextLost()) return this.gl;

        this.dispose();
        try {
            let canvas: HTMLCanvasElement | OffscreenCanvas;
            if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
                canvas = document.createElement('canvas');
                canvas.width = 1;
                canvas.height = 1;
            } else if (typeof OffscreenCanvas !== 'undefined') {
                canvas = new OffscreenCanvas(1, 1);
            } else {
                this.broken = true;
                return null;
            }

            const gl = canvas.getContext('webgl2', {
                alpha: false,
                antialias: false,
                depth: false,
                stencil: false,
                premultipliedAlpha: false,
                preserveDrawingBuffer: false,
                powerPreference: 'high-performance'
            }) as WebGL2RenderingContext | null;
            if (!gl) {
                this.broken = true;
                return null;
            }

            const vsSrc = `#version 300 es
in vec2 a_pos;
in vec2 a_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
    v_uv = a_uv;
}`;
            const fsSrc = `#version 300 es
precision mediump float;
uniform sampler2D u_tex;
uniform vec2 u_uvMax;
in vec2 v_uv;
out vec4 outColor;
void main() {
    outColor = texture(u_tex, clamp(v_uv, vec2(0.0), u_uvMax));
}`;

            const compile = (type: number, src: string): WebGLShader | null => {
                const s = gl.createShader(type);
                if (!s) return null;
                gl.shaderSource(s, src);
                gl.compileShader(s);
                if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
                    gl.deleteShader(s);
                    return null;
                }
                return s;
            };
            const vs = compile(gl.VERTEX_SHADER, vsSrc);
            const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
            if (!vs || !fs) {
                if (vs) gl.deleteShader(vs);
                if (fs) gl.deleteShader(fs);
                this.broken = true;
                return null;
            }

            const prog = gl.createProgram();
            if (!prog) {
                gl.deleteShader(vs);
                gl.deleteShader(fs);
                this.broken = true;
                return null;
            }
            gl.attachShader(prog, vs);
            gl.attachShader(prog, fs);
            gl.linkProgram(prog);
            gl.deleteShader(vs);
            gl.deleteShader(fs);
            if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
                gl.deleteProgram(prog);
                this.broken = true;
                return null;
            }

            const vbo = gl.createBuffer();
            const tileTex = gl.createTexture();
            if (!vbo || !tileTex) {
                if (vbo) gl.deleteBuffer(vbo);
                if (tileTex) gl.deleteTexture(tileTex);
                gl.deleteProgram(prog);
                this.broken = true;
                return null;
            }

            gl.useProgram(prog);
            gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
            gl.bufferData(gl.ARRAY_BUFFER, this.quadData.byteLength, gl.DYNAMIC_DRAW);

            const posLoc = gl.getAttribLocation(prog, 'a_pos');
            const uvLoc = gl.getAttribLocation(prog, 'a_uv');
            gl.enableVertexAttribArray(posLoc);
            gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 16, 0);
            gl.enableVertexAttribArray(uvLoc);
            gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 16, 8);

            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, tileTex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

            const texLoc = gl.getUniformLocation(prog, 'u_tex');
            if (texLoc) gl.uniform1i(texLoc, 0);

            this.uUvMaxLoc = gl.getUniformLocation(prog, 'u_uvMax');
            this.maxTexSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
            this.canvas = canvas;
            this.gl = gl;
            this.program = prog;
            this.vbo = vbo;
            this.tileTex = tileTex;
            return gl;
        } catch {
            this.broken = true;
            this.dispose();
            return null;
        }
    }

    private applyColorSpace(gl: WebGL2RenderingContext, colorSpace: HeicColorSpace) {
        const cs = colorSpace === 'display-p3' ? 'display-p3' : 'srgb';
        try {
            const extGl = gl as unknown as { unpackColorSpace?: string; drawingBufferColorSpace?: string };
            if ('unpackColorSpace' in extGl && extGl.unpackColorSpace !== cs) {
                extGl.unpackColorSpace = cs;
            }
            if ('drawingBufferColorSpace' in extGl && extGl.drawingBufferColorSpace !== cs) {
                extGl.drawingBufferColorSpace = cs;
            }
        } catch {
            // Keep default color space if browser does not support display-p3 in WebGL2.
        }
    }

    createTarget(width: number, height: number): WebGLTileTarget | null {
        const gl = this.ensureInit();
        if (!gl || width <= 0 || height <= 0 || width > this.maxTexSize || height > this.maxTexSize) {
            return null;
        }
        const tex = gl.createTexture();
        const fbo = gl.createFramebuffer();
        if (!tex || !fbo) {
            if (tex) gl.deleteTexture(tex);
            if (fbo) gl.deleteFramebuffer(fbo);
            return null;
        }
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (status !== gl.FRAMEBUFFER_COMPLETE) {
            gl.deleteFramebuffer(fbo);
            gl.deleteTexture(tex);
            return null;
        }
        return { fbo, tex, width, height };
    }

    drawVideoFrameTile(
        target: WebGLTileTarget,
        frame: WebCodecsVideoFrame,
        colorSpace: HeicColorSpace,
        validW: number,
        validH: number,
        px0: number,
        py0: number,
        px1: number,
        py1: number,
        rotationCCW: 0 | 90 | 180 | 270,
        mirrorAxis: null | 0 | 1
    ): { ok: boolean; sync: WebGLSync | null } {
        const gl = this.gl;
        if (!gl || !this.program || !this.vbo || !this.tileTex || this.broken || gl.isContextLost()) {
            return { ok: false, sync: null };
        }

        this.applyColorSpace(gl, colorSpace);
        gl.useProgram(this.program);
        gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
        gl.viewport(0, 0, target.width, target.height);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.tileTex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
        try {
            gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                frame as unknown as TexImageSource
            );
        } catch {
            this.broken = true;
            return { ok: false, sync: null };
        }

        if (!this.verifiedUpload) {
            const err = gl.getError();
            if (err !== gl.NO_ERROR) {
                this.broken = true;
                return { ok: false, sync: null };
            }
            this.verifiedUpload = true;
        }

        const texW = frame.displayWidth > 0 ? frame.displayWidth : Math.max(1, validW);
        const texH = frame.displayHeight > 0 ? frame.displayHeight : Math.max(1, validH);
        const uMax = Math.min(1, validW / texW);
        const vMax = Math.min(1, validH / texH);
        const uClamp = Math.max(0, Math.min(1, (validW - 0.5) / texW));
        const vClamp = Math.max(0, Math.min(1, (validH - 0.5) / texH));

        const [xTL, yTL] = heifNormalizedToNdc(px0, py0, rotationCCW, mirrorAxis);
        const [xTR, yTR] = heifNormalizedToNdc(px1, py0, rotationCCW, mirrorAxis);
        const [xBL, yBL] = heifNormalizedToNdc(px0, py1, rotationCCW, mirrorAxis);
        const [xBR, yBR] = heifNormalizedToNdc(px1, py1, rotationCCW, mirrorAxis);

        const q = this.quadData;
        q[0] = xTL; q[1] = yTL; q[2] = 0;    q[3] = 0;
        q[4] = xTR; q[5] = yTR; q[6] = uMax; q[7] = 0;
        q[8] = xBL; q[9] = yBL; q[10] = 0;   q[11] = vMax;

        q[12] = xBL; q[13] = yBL; q[14] = 0;    q[15] = vMax;
        q[16] = xTR; q[17] = yTR; q[18] = uMax; q[19] = 0;
        q[20] = xBR; q[21] = yBR; q[22] = uMax; q[23] = vMax;

        gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, q);
        if (this.uUvMaxLoc) gl.uniform2f(this.uUvMaxLoc, uClamp, vClamp);
        gl.drawArrays(gl.TRIANGLES, 0, 6);

        // Insert a GPU completion fence and immediately flush the WebGL command buffer to the
        // GPU process so texImage2D + drawArrays execute right away and VideoFrame.close() is
        // deferred until the GPU signals completion (keeping AImageReader < max_images = 3).
        const sync = typeof gl.fenceSync === 'function'
            ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
            : null;
        gl.flush();
        return { ok: true, sync };
    }

    isSyncSignaled(sync: WebGLSync | null): boolean {
        if (!sync) return true;
        const gl = this.gl;
        if (!gl || gl.isContextLost()) return true;
        if (typeof gl.clientWaitSync === 'function') {
            const status = gl.clientWaitSync(sync, 0, 0);
            return status !== gl.TIMEOUT_EXPIRED;
        }
        if (typeof gl.getSyncParameter === 'function') {
            return gl.getSyncParameter(sync, gl.SYNC_STATUS) === gl.SIGNALED;
        }
        return true;
    }

    deleteSync(sync: WebGLSync | null) {
        if (!sync || !this.gl || this.gl.isContextLost()) return;
        try {
            this.gl.deleteSync?.(sync);
        } catch {
            // Ignore cleanup errors.
        }
    }

    finish() {
        if (!this.gl || this.gl.isContextLost()) return;
        try {
            this.gl.finish();
        } catch {
            // Ignore finish errors.
        }
    }

    hasError(): boolean {
        if (!this.gl || this.gl.isContextLost()) return true;
        return this.gl.getError() !== this.gl.NO_ERROR;
    }

    presentToCanvas2D(
        target: WebGLTileTarget,
        ctx: Canvas2DContextLike,
        colorSpace: HeicColorSpace
    ): boolean {
        const gl = this.gl;
        if (!gl || !this.canvas || !this.program || !this.vbo || this.broken || gl.isContextLost()) {
            return false;
        }
        if (this.canvas.width !== target.width || this.canvas.height !== target.height) {
            this.canvas.width = target.width;
            this.canvas.height = target.height;
        }
        this.applyColorSpace(gl, colorSpace);
        gl.useProgram(this.program);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, target.width, target.height);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, target.tex);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.fullQuadData);
        if (this.uUvMaxLoc) gl.uniform2f(this.uUvMaxLoc, 1, 1);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.flush();

        ctx.drawImage(
            this.canvas as unknown as CanvasImageSource,
            0,
            0,
            target.width,
            target.height,
            0,
            0,
            target.width,
            target.height
        );
        // Single 1x1 readback commits the blit onto ctx before the shared WebGL canvas is resized
        // by another concurrent photo. Because 1 < Chromium's DisableAcceleration threshold (2),
        // the destination 2D canvas stays 100% GPU-accelerated.
        try {
            ctx.getImageData?.(0, 0, 1, 1);
        } catch {
            // Ignore readback error.
        }
        return true;
    }

    destroyTarget(target: WebGLTileTarget | null) {
        if (!target || !this.gl || this.gl.isContextLost()) return;
        this.gl.deleteFramebuffer(target.fbo);
        this.gl.deleteTexture(target.tex);
    }

    dispose() {
        if (this.gl) {
            try {
                if (this.tileTex) this.gl.deleteTexture(this.tileTex);
                if (this.vbo) this.gl.deleteBuffer(this.vbo);
                if (this.program) this.gl.deleteProgram(this.program);
            } catch {
                // Ignore cleanup errors.
            }
        }
        this.gl = null;
        this.canvas = null;
        this.program = null;
        this.vbo = null;
        this.tileTex = null;
        this.uUvMaxLoc = null;
        this.verifiedUpload = false;
    }
}

export class WebCodecsHeicDecoder {
    private supportCache = new Map<string, Promise<string | null>>();
    private activeCount = 0;
    private waiters: Array<() => void> = [];
    private readonly maxConcurrent: number;
    private glCompositor = new WebGLTileCompositor();

    constructor(maxConcurrent = 3) {
        this.maxConcurrent = Math.max(1, maxConcurrent);
    }

    isAvailable(): boolean {
        return getWebCodecsCtors() !== null;
    }

    dispose() {
        this.waiters = [];
        this.activeCount = 0;
        this.glCompositor.dispose();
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

    private acquire(): Promise<void> {
        if (this.activeCount < this.maxConcurrent) {
            this.activeCount++;
            return Promise.resolve();
        }
        return new Promise(resolve => {
            this.waiters.push(() => {
                this.activeCount++;
                resolve();
            });
        });
    }

    private release() {
        this.activeCount = Math.max(0, this.activeCount - 1);
        const next = this.waiters.shift();
        if (next) next();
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
            let pendingThumbFrame: WebCodecsVideoFrame | null = null;
            decoder = new ctors.VideoDecoder({
                output: (frame: WebCodecsVideoFrame) => {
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
                        pendingThumbFrame = frame;
                    } else {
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

            let thmbTimer: ReturnType<typeof setTimeout> | undefined;
            try {
                await Promise.race([
                    decoder.flush(),
                    new Promise<never>((_, reject) => {
                        thmbTimer = setTimeout(() => reject(new Error('thmb flush timeout')), 4000);
                    })
                ]);
            } finally {
                if (thmbTimer !== undefined) clearTimeout(thmbTimer);
            }
            if (pendingThumbFrame) {
                try {
                    ctx.getImageData?.(0, 0, 1, 1);
                } catch {
                    // Ignore readback error.
                }
                (pendingThumbFrame as WebCodecsVideoFrame).close();
                pendingThumbFrame = null;
            }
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

    /**
     * Hardware-decodes a parsed HEIC directly onto the target 2D canvas (HTMLCanvasElement or OffscreenCanvas).
     *
     * Primary path (8-bit SDR with WebGL2):
     *   Uploads each decoded VideoFrame via gl.texImage2D(..., frame) into an FBO on a shared WebGL2
     *   context and immediately closes the VideoFrame. Chromium's WebGL VideoFrame upload executes
     *   the GPU copy in command-stream order and synchronously calls VideoFrame::UpdateReleaseSyncToken,
     *   eliminating Android MediaCodec green-block AHardwareBuffer races with zero CPU stalls and zero
     *   Canvas2D DisableAcceleration software fallback.
     *
     * Fallback path (10-bit HDR or when WebGL2 is unavailable):
     *   Detaches each VideoFrame via createImageBitmap(frame, ..., { resizeWidth, resizeHeight }) before
     *   calling frame.close(), draws the resized ImageBitmaps onto ctx, then commits once at the end.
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

        await this.acquire();
        if (isCancelled()) {
            this.release();
            return false;
        }

        try {
            // Try zero-stall WebGL2 GPU tile compositing for SDR photos first.
            if (parsed.hdrTransfer === 'none') {
                const glTarget = this.glCompositor.createTarget(targetW, targetH);
                if (glTarget) {
                    try {
                        const glOk = await this.decodeWithWebGL2(
                            ctors,
                            supportedCodec,
                            buffer,
                            parsed,
                            glTarget,
                            ctx,
                            targetW,
                            targetH,
                            isCancelled,
                            onFirstFrame
                        );
                        if (glOk || isCancelled()) {
                            return glOk;
                        }
                    } finally {
                        this.glCompositor.destroyTarget(glTarget);
                    }
                }
            }

            // Fallback path: HDR or WebGL2 unavailable/rejected VideoFrame upload.
            return await this.decodeWithBitmapFallback(
                ctors,
                supportedCodec,
                buffer,
                parsed,
                ctx,
                targetW,
                targetH,
                isCancelled,
                onFirstFrame
            );
        } finally {
            this.release();
        }
    }

    private async decodeWithWebGL2(
        ctors: { VideoDecoder: WebCodecsVideoDecoderCtor; EncodedVideoChunk: WebCodecsEncodedVideoChunkCtor },
        supportedCodec: string,
        buffer: ArrayBuffer,
        parsed: ParsedHeicWebCodecs,
        glTarget: WebGLTileTarget,
        ctx: Canvas2DContextLike,
        targetW: number,
        targetH: number,
        isCancelled: () => boolean,
        onFirstFrame?: () => void
    ): Promise<boolean> {
        const bytes = new Uint8Array(buffer);
        const swap = parsed.rotationCCW === 90 || parsed.rotationCCW === 270;
        const postRotW = swap ? targetH : targetW;
        const postRotH = swap ? targetW : targetH;
        const scaleX = postRotW / parsed.rawWidth;
        const scaleY = postRotH / parsed.rawHeight;

        let decoder: WebCodecsVideoDecoder | null = null;
        let firstFrameFired = false;
        let decodeError: Error | null = null;
        let glFailed = false;
        let decodedFrames = 0;

        // Frames currently being sampled/drawn on the GPU. Each VideoFrame stays alive until
        // its WebGL2 fenceSync signals completion, then closes to release its AImageReader slot.
        // Keeping inFlightGpu.length + decodeQueueSize <= 2 (strictly below Chromium Android's
        // ImageReaderGLOwner max_images = 3) makes AMEDIA_IMGREADER_MAX_IMAGES_ACQUIRED
        // (repeated/frozen bottom tiles) mathematically impossible without CPU stalls.
        const inFlightGpu: Array<{ frame: WebCodecsVideoFrame; sync: WebGLSync | null }> = [];

        const closeInFlightItem = (item: { frame: WebCodecsVideoFrame; sync: WebGLSync | null }) => {
            this.glCompositor.deleteSync(item.sync);
            try {
                item.frame.close();
            } catch {
                // Ignore close error.
            }
        };

        const drainInFlightGpu = (forceFinish = false) => {
            if (inFlightGpu.length === 0) return;
            if (forceFinish) {
                this.glCompositor.finish();
                while (inFlightGpu.length > 0) {
                    closeInFlightItem(inFlightGpu.shift()!);
                }
                return;
            }
            while (inFlightGpu.length > 0 && this.glCompositor.isSyncSignaled(inFlightGpu[0].sync)) {
                closeInFlightItem(inFlightGpu.shift()!);
            }
        };

        const waitForOldestFence = async (targetLen: number) => {
            const startedAt = Date.now();
            while (inFlightGpu.length > targetLen) {
                drainInFlightGpu(false);
                if (inFlightGpu.length <= targetLen) return;
                if (decodeError || glFailed || isCancelled()) return;
                if (Date.now() - startedAt >= FENCE_POLL_FALLBACK_MS) {
                    drainInFlightGpu(true);
                    return;
                }
                await yieldMacrotask();
            }
        };

        try {
            decoder = new ctors.VideoDecoder({
                output: (frame: WebCodecsVideoFrame) => {
                    if (glFailed || isCancelled()) {
                        try { frame.close(); } catch { /* ignore */ }
                        return;
                    }
                    const tileIdx = frame.timestamp;
                    if (tileIdx < 0 || tileIdx >= parsed.tiles.length) {
                        try { frame.close(); } catch { /* ignore */ }
                        return;
                    }

                    // Release any GPU-completed frames first. If MediaCodec delivered a burst of
                    // frames within one macrotask and 2 frames are still pending on GPU, finish
                    // them before uploading frame #3 so AImageReader never reaches max_images = 3.
                    drainInFlightGpu(false);
                    if (inFlightGpu.length >= MAX_GPU_INFLIGHT) {
                        drainInFlightGpu(true);
                    }

                    const ty = Math.floor(tileIdx / parsed.cols);
                    const tx = tileIdx % parsed.cols;
                    const srcX0 = tx * parsed.tileWidth;
                    const srcY0 = ty * parsed.tileHeight;
                    const validW = Math.min(parsed.tileWidth, parsed.rawWidth - srcX0);
                    const validH = Math.min(parsed.tileHeight, parsed.rawHeight - srcY0);
                    if (validW > 0 && validH > 0) {
                        const dx0 = Math.floor(srcX0 * scaleX);
                        const dy0 = Math.floor(srcY0 * scaleY);
                        const dx1 = tx === parsed.cols - 1
                            ? postRotW
                            : Math.ceil((srcX0 + validW) * scaleX);
                        const dy1 = ty === parsed.rows - 1
                            ? postRotH
                            : Math.ceil((srcY0 + validH) * scaleY);
                        const res = this.glCompositor.drawVideoFrameTile(
                            glTarget,
                            frame,
                            parsed.colorSpace,
                            validW,
                            validH,
                            dx0 / postRotW,
                            dy0 / postRotH,
                            Math.max(dx0 + 1, dx1) / postRotW,
                            Math.max(dy0 + 1, dy1) / postRotH,
                            parsed.rotationCCW,
                            parsed.mirrorAxis
                        );
                        if (!res.ok) {
                            glFailed = true;
                            try { frame.close(); } catch { /* ignore */ }
                            return;
                        }
                        if (res.sync) {
                            inFlightGpu.push({ frame, sync: res.sync });
                        } else {
                            this.glCompositor.finish();
                            try { frame.close(); } catch { /* ignore */ }
                        }
                    } else {
                        try { frame.close(); } catch { /* ignore */ }
                    }
                    decodedFrames++;
                    if (!firstFrameFired) {
                        firstFrameFired = true;
                        onFirstFrame?.();
                    }
                },
                error: (err: Error) => {
                    decodeError = err instanceof Error ? err : new Error(String(err));
                }
            });

            decoder.configure({
                codec: supportedCodec,
                codedWidth: parsed.tileWidth,
                codedHeight: parsed.tileHeight,
                description: parsed.hvcc,
                hardwareAcceleration: 'prefer-hardware',
                optimizeForLatency: true
            });

            for (let i = 0; i < parsed.tiles.length; i++) {
                if (decodeError) throw decodeError;
                if (glFailed || isCancelled()) return false;

                drainInFlightGpu(false);

                // Strictly enforce decodeQueueSize + inFlightGpu.length <= MAX_GPU_INFLIGHT (2)
                // so MediaCodec + AImageReader can never hold 3 live frames simultaneously.
                // Only if the very first frame hasn't arrived after INITIAL_PREFILL_UNLOCK_MS
                // do we allow a 3rd prefill chunk (deadlock guard for high-reorder decoders).
                let waitStart = 0;
                let prefillCap = MAX_GPU_INFLIGHT;
                while (
                    inFlightGpu.length >= MAX_GPU_INFLIGHT ||
                    decoder.decodeQueueSize + inFlightGpu.length >= prefillCap
                ) {
                    if (decodeError) throw decodeError;
                    if (glFailed || isCancelled()) return false;

                    if (inFlightGpu.length > 0) {
                        if (waitStart === 0) waitStart = Date.now();
                        if (Date.now() - waitStart >= FENCE_POLL_FALLBACK_MS) {
                            drainInFlightGpu(true);
                            waitStart = 0;
                            continue;
                        }
                        await yieldMacrotask();
                        drainInFlightGpu(false);
                    } else {
                        if (waitStart === 0) waitStart = Date.now();
                        if (
                            decodedFrames === 0 &&
                            prefillCap < MAX_INITIAL_PREFILL &&
                            Date.now() - waitStart >= INITIAL_PREFILL_UNLOCK_MS
                        ) {
                            prefillCap = MAX_INITIAL_PREFILL;
                            continue;
                        }
                        await new Promise<void>(resolve => {
                            let done = false;
                            const finish = () => {
                                if (done) return;
                                done = true;
                                if (decoder) decoder.ondequeue = null;
                                resolve();
                            };
                            if (decoder) decoder.ondequeue = finish;
                            setTimeout(finish, 8);
                        });
                        drainInFlightGpu(false);
                    }
                }

                const tileData = extractTileData(bytes, parsed.idatOffset, parsed.tiles[i]);
                decoder.decode(new ctors.EncodedVideoChunk({
                    type: 'key',
                    timestamp: i,
                    data: tileData
                }));
            }

            let flushTimer: ReturnType<typeof setTimeout> | undefined;
            try {
                await Promise.race([
                    decoder.flush(),
                    new Promise<never>((_, reject) => {
                        flushTimer = setTimeout(() => reject(new Error('WebCodecs flush timeout')), 15000);
                    })
                ]);
            } finally {
                if (flushTimer !== undefined) clearTimeout(flushTimer);
            }

            // Ensure all remaining 0..2 GPU tile draws have completed and released their
            // VideoFrames before presenting the FBO and closing the decoder.
            await waitForOldestFence(0);
            drainInFlightGpu(true);

            if (decodeError) throw decodeError;
            if (glFailed || isCancelled() || decodedFrames !== parsed.tiles.length) return false;
            if (this.glCompositor.hasError()) return false;

            return this.glCompositor.presentToCanvas2D(glTarget, ctx, parsed.colorSpace);
        } finally {
            drainInFlightGpu(true);
            if (decoder && decoder.state !== 'closed') {
                try {
                    decoder.close();
                } catch {
                    // Ignore close error.
                }
            }
        }
    }

    private async decodeWithBitmapFallback(
        ctors: { VideoDecoder: WebCodecsVideoDecoderCtor; EncodedVideoChunk: WebCodecsEncodedVideoChunkCtor },
        supportedCodec: string,
        buffer: ArrayBuffer,
        parsed: ParsedHeicWebCodecs,
        ctx: Canvas2DContextLike,
        targetW: number,
        targetH: number,
        isCancelled: () => boolean,
        onFirstFrame?: () => void
    ): Promise<boolean> {
        const bytes = new Uint8Array(buffer);
        const canBitmap = typeof createImageBitmap === 'function';
        let decoder: WebCodecsVideoDecoder | null = null;
        let firstFrameFired = false;
        let decodeError: Error | null = null;
        let bitmapFailed = false;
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

        const pendingBitmaps: Promise<void>[] = [];
        let activeBitmapCopies = 0;
        let bitmapWake: (() => void) | null = null;
        const drawnBitmaps: ImageBitmap[] = [];
        const fallbackFrames: WebCodecsVideoFrame[] = [];

        const releaseDrawnBitmaps = () => {
            if (drawnBitmaps.length > 0) {
                try {
                    ctx.getImageData?.(0, 0, 1, 1);
                } catch {
                    // Ignore readback error.
                }
                while (drawnBitmaps.length > 0) {
                    try {
                        drawnBitmaps.pop()!.close();
                    } catch {
                        // Ignore.
                    }
                }
            }
            if (fallbackFrames.length > 0) {
                try {
                    ctx.getImageData?.(0, 0, 1, 1);
                } catch {
                    // Ignore readback error.
                }
                while (fallbackFrames.length > 0) {
                    try {
                        fallbackFrames.pop()!.close();
                    } catch {
                        // Ignore.
                    }
                }
            }
        };

        try {
            decoder = new ctors.VideoDecoder({
                output: (frame: WebCodecsVideoFrame) => {
                    const tileIdx = frame.timestamp;
                    if (tileIdx >= 0 && tileIdx < parsed.tiles.length && !isCancelled()) {
                        const ty = Math.floor(tileIdx / parsed.cols);
                        const tx = tileIdx % parsed.cols;
                        const srcX0 = tx * parsed.tileWidth;
                        const srcY0 = ty * parsed.tileHeight;
                        const validW = Math.min(parsed.tileWidth, parsed.rawWidth - srcX0);
                        const validH = Math.min(parsed.tileHeight, parsed.rawHeight - srcY0);
                        if (validW > 0 && validH > 0) {
                            const dx0 = Math.floor(srcX0 * scaleX);
                            const dy0 = Math.floor(srcY0 * scaleY);
                            const dx1 = tx === parsed.cols - 1
                                ? postRotW
                                : Math.ceil((srcX0 + validW) * scaleX);
                            const dy1 = ty === parsed.rows - 1
                                ? postRotH
                                : Math.ceil((srcY0 + validH) * scaleY);
                            const dw = Math.max(1, dx1 - dx0);
                            const dh = Math.max(1, dy1 - dy0);

                            if (canBitmap) {
                                activeBitmapCopies++;
                                const task = createImageBitmap(
                                    frame as unknown as ImageBitmapSource,
                                    0,
                                    0,
                                    validW,
                                    validH,
                                    { resizeWidth: dw, resizeHeight: dh, resizeQuality: 'medium' }
                                ).then(bmp => {
                                    try { frame.close(); } catch { /* ignore */ }
                                    activeBitmapCopies = Math.max(0, activeBitmapCopies - 1);
                                    if (bitmapWake) {
                                        const wake = bitmapWake;
                                        bitmapWake = null;
                                        wake();
                                    }
                                    if (isCancelled()) {
                                        bmp.close();
                                        return;
                                    }
                                    ctx.drawImage(
                                        bmp as unknown as CanvasImageSource,
                                        0,
                                        0,
                                        dw,
                                        dh,
                                        dx0,
                                        dy0,
                                        dw,
                                        dh
                                    );
                                    drawnBitmaps.push(bmp);
                                }).catch(() => {
                                    try { frame.close(); } catch { /* ignore */ }
                                    activeBitmapCopies = Math.max(0, activeBitmapCopies - 1);
                                    if (bitmapWake) {
                                        const wake = bitmapWake;
                                        bitmapWake = null;
                                        wake();
                                    }
                                    bitmapFailed = true;
                                });
                                pendingBitmaps.push(task);
                            } else {
                                ctx.drawImage(
                                    frame as unknown as CanvasImageSource,
                                    0,
                                    0,
                                    validW,
                                    validH,
                                    dx0,
                                    dy0,
                                    dw,
                                    dh
                                );
                                fallbackFrames.push(frame);
                                if (fallbackFrames.length >= 2) {
                                    try { ctx.getImageData?.(0, 0, 1, 1); } catch { /* ignore */ }
                                    while (fallbackFrames.length > 0) {
                                        try { fallbackFrames.pop()!.close(); } catch { /* ignore */ }
                                    }
                                }
                            }
                        } else {
                            frame.close();
                        }
                        decodedFrames++;
                        if (!firstFrameFired) {
                            firstFrameFired = true;
                            onFirstFrame?.();
                        }
                    } else {
                        frame.close();
                    }
                },
                error: (err: Error) => {
                    decodeError = err instanceof Error ? err : new Error(String(err));
                }
            });

            decoder.configure({
                codec: supportedCodec,
                codedWidth: parsed.tileWidth,
                codedHeight: parsed.tileHeight,
                description: parsed.hvcc,
                hardwareAcceleration: 'prefer-hardware',
                optimizeForLatency: true
            });

            for (let i = 0; i < parsed.tiles.length; i++) {
                if (decodeError) throw decodeError;
                if (bitmapFailed || isCancelled()) return false;

                let bitmapWaitStart = 0;
                let bitmapPrefillCap = MAX_GPU_INFLIGHT;
                while (
                    activeBitmapCopies >= MAX_GPU_INFLIGHT ||
                    decoder.decodeQueueSize + activeBitmapCopies >= bitmapPrefillCap
                ) {
                    if (decodeError) throw decodeError;
                    if (bitmapFailed || isCancelled()) return false;
                    if (activeBitmapCopies === 0) {
                        if (bitmapWaitStart === 0) bitmapWaitStart = Date.now();
                        if (
                            decodedFrames === 0 &&
                            bitmapPrefillCap < MAX_INITIAL_PREFILL &&
                            Date.now() - bitmapWaitStart >= INITIAL_PREFILL_UNLOCK_MS
                        ) {
                            bitmapPrefillCap = MAX_INITIAL_PREFILL;
                            continue;
                        }
                    }
                    await new Promise<void>(resolve => {
                        let done = false;
                        const finish = () => {
                            if (done) return;
                            done = true;
                            if (decoder) decoder.ondequeue = null;
                            if (bitmapWake === finish) bitmapWake = null;
                            resolve();
                        };
                        if (decoder) decoder.ondequeue = finish;
                        bitmapWake = finish;
                        setTimeout(finish, 8);
                    });
                }

                const tileData = extractTileData(bytes, parsed.idatOffset, parsed.tiles[i]);
                decoder.decode(new ctors.EncodedVideoChunk({
                    type: 'key',
                    timestamp: i,
                    data: tileData
                }));
            }

            let flushTimer: ReturnType<typeof setTimeout> | undefined;
            try {
                await Promise.race([
                    decoder.flush(),
                    new Promise<never>((_, reject) => {
                        flushTimer = setTimeout(() => reject(new Error('WebCodecs flush timeout')), 15000);
                    })
                ]);
            } finally {
                if (flushTimer !== undefined) clearTimeout(flushTimer);
            }
            if (pendingBitmaps.length > 0) {
                await Promise.all(pendingBitmaps);
            }
            releaseDrawnBitmaps();
            if (decodeError) throw decodeError;
            if (bitmapFailed) return false;
            return decodedFrames === parsed.tiles.length;
        } finally {
            releaseDrawnBitmaps();
            ctx.restore();
            if (decoder && decoder.state !== 'closed') {
                try {
                    decoder.close();
                } catch {
                    // Ignore close error.
                }
            }
        }
    }
}
