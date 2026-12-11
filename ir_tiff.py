"""Fast 16-bit RGB TIFF writer.

OpenCV's TIFF writer uses LZW, which on 16-bit photos makes files *bigger* than
no compression at all (about 84 MB for a D90 photo vs 74 MB raw) and takes over
a second. This writes Deflate with the horizontal-difference predictor instead
(about 63 MB), compressing strips on several threads (zlib releases the GIL).
Deflate + predictor 2 is baseline-compatible: Photoshop, GIMP, Darktable,
Lightroom, Affinity, libtiff and OpenCV all read it.
"""
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROWS_PER_STRIP = 32


def _workers():
    return max(1, min(8, os.cpu_count() or 2))


def write_rgb16(path, rgb, level=4, workers=None):
    """Write an (h, w, 3) uint16 RGB array (or (h, w) grey) as a little-endian TIFF."""
    a = np.asarray(rgb)
    if a.dtype != np.uint16:
        raise ValueError("write_rgb16 needs uint16 data")
    if a.ndim == 2:
        a = a[..., None]
    h, w, spp = a.shape
    rows = ROWS_PER_STRIP

    def strip(y):
        s = a[y:y + rows]
        d = np.empty(s.shape, "<u2")
        d[:, 0] = s[:, 0]
        np.subtract(s[:, 1:], s[:, :-1], out=d[:, 1:], dtype=np.uint16, casting="unsafe")
        return zlib.compress(d.tobytes(), level)

    starts = list(range(0, h, rows))
    n = workers or _workers()
    if n > 1 and len(starts) > 1:
        with ThreadPoolExecutor(n, thread_name_prefix="tiff") as ex:
            strips = list(ex.map(strip, starts))
    else:
        strips = [strip(y) for y in starts]

    # layout: header | strips | bits-per-sample array | offsets | counts | IFD
    tags = []
    out = bytearray(b"II*\x00\x00\x00\x00\x00")      # IFD offset filled in below
    offsets = []
    for s in strips:
        offsets.append(len(out))
        out += s
        if len(out) % 2:
            out += b"\x00"

    def extra(data):
        if len(out) % 2:
            out.extend(b"\x00")
        pos = len(out)
        out.extend(data)
        return pos
    counts = [len(s) for s in strips]
    nst = len(strips)
    bps_pos = extra(struct.pack(f"<{spp}H", *([16] * spp))) if spp > 2 else None
    off_pos = extra(struct.pack(f"<{nst}I", *offsets)) if nst > 1 else None
    cnt_pos = extra(struct.pack(f"<{nst}I", *counts)) if nst > 1 else None
    SHORT, LONG = 3, 4
    tags.append((256, LONG, 1, w))                    # ImageWidth
    tags.append((257, LONG, 1, h))                    # ImageLength
    tags.append((258, SHORT, spp, bps_pos if bps_pos is not None else 16))   # BitsPerSample
    tags.append((259, SHORT, 1, 8))                   # Compression: Deflate
    tags.append((262, SHORT, 1, 2 if spp >= 3 else 1))   # Photometric: RGB / black is zero
    tags.append((273, LONG, nst, off_pos if off_pos is not None else offsets[0]))   # StripOffsets
    tags.append((277, SHORT, 1, spp))                 # SamplesPerPixel
    tags.append((278, LONG, 1, rows))                 # RowsPerStrip
    tags.append((279, LONG, nst, cnt_pos if cnt_pos is not None else counts[0]))    # StripByteCounts
    tags.append((284, SHORT, 1, 1))                   # PlanarConfiguration: contiguous
    tags.append((317, SHORT, 1, 2))                   # Predictor: horizontal differencing
    if len(out) % 2:
        out += b"\x00"
    ifd = len(out)
    out += struct.pack("<H", len(tags))
    for tag, typ, count, val in tags:
        if typ == SHORT and count == 1:
            out += struct.pack("<HHIHH", tag, typ, count, val, 0)
        else:
            out += struct.pack("<HHII", tag, typ, count, val)
    out += struct.pack("<I", 0)
    struct.pack_into("<I", out, 4, ifd)
    with open(path, "wb") as f:
        f.write(out)
    return path
