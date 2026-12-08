#!/usr/bin/env python3
"""Pack the hero's brain-surface point clouds for download.

Reads   brain/shell-hd.bin, brain/shell-lite.bin   (written by tools/build_shell.py)
Writes  brain/shell-hd.pack, brain/shell-lite.pack  (what the page loads; about half the size)

The .bin files store each point as int16 xyz (MNI mm x100), int8 normal x127 and a uint8 luminance:
10 bytes a point that barely compress. The .pack holds the same points, gzipped, as:

  positions   quantised to 0.05 mm (far below a screen pixel). Each point splits into a coarse lattice
              cell (the size of build_shell.py's lattice) and a residual inside it. Points are sorted by
              cell; the cells are stored as varint differences of their linear index, the residuals as
              three uint8 planes.
  normals     unchanged int8 values, stored as byte differences from the previous point (mod 256).
  luminance   unchanged.

Layout before gzip (little endian):
  'RRB1' | uint32 n | uint32 cellBytes | int32 origin[3] | uint32 dims[3] | uint16 cell | uint16 unitsPerMm
  cell varints (cellBytes) | residual x, y, z (n each) | normal deltas x, y, z (n each) | luminance (n)

The page decodes it with the browser's DecompressionStream and falls back to the .bin files without it.

Needs numpy.   python3 tools/pack_shell.py
"""
import gzip
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BRAIN = os.path.join(HERE, "..", "brain")
UNITS = 20                                   # 0.05 mm
FILES = {"shell-hd": 0.8, "shell-lite": 1.25}  # lattice spacing in mm, as in build_shell.py


def varints(values):
    out = bytearray()
    for v in values.tolist():
        while v >= 128:
            out.append((v & 127) | 128)
            v >>= 7
        out.append(v)
    return bytes(out)


for stem, cell_mm in FILES.items():
    raw = open(os.path.join(BRAIN, stem + ".bin"), "rb").read()
    n = int(np.frombuffer(raw[:4], np.uint32)[0])
    pos = np.frombuffer(raw, np.int16, n * 3, 4).reshape(-1, 3).astype(np.int64)
    nrm = np.frombuffer(raw, np.uint8, n * 3, 4 + n * 6).reshape(-1, 3)
    lum = np.frombuffer(raw, np.uint8, n, 4 + n * 9)

    q = np.round(pos * UNITS / 100).astype(np.int64)
    cell = int(round(cell_mm * UNITS))
    c = np.floor_divide(q, cell)
    r = q - c * cell
    origin = c.min(0)
    c -= origin
    dims = c.max(0) + 1
    lin = (c[:, 2] * dims[1] + c[:, 1]) * dims[0] + c[:, 0]
    order = np.lexsort((r[:, 0], lin))
    lin, r, nrm, lum = lin[order], r[order], nrm[order], lum[order]

    cells = varints(np.diff(np.concatenate([[0], lin])))
    dn = (np.diff(np.vstack([np.zeros((1, 3), np.int64), nrm.astype(np.int64)]), axis=0) & 255).astype(np.uint8)
    body = b"".join([
        b"RRB1",
        struct.pack("<II3i3IHH", n, len(cells), *origin.tolist(), *dims.tolist(), cell, UNITS),
        cells,
        np.ascontiguousarray(r.T).astype(np.uint8).tobytes(),
        np.ascontiguousarray(dn.T).tobytes(),
        lum.tobytes(),
    ])
    packed = gzip.compress(body, 9, mtime=0)
    open(os.path.join(BRAIN, stem + ".pack"), "wb").write(packed)

    # check: decode exactly as the page does and compare with the source
    b = gzip.decompress(packed)
    n2, nb = struct.unpack_from("<II", b, 4)
    o = np.array(struct.unpack_from("<3i", b, 12))
    d = np.array(struct.unpack_from("<3I", b, 24))
    cs, u = struct.unpack_from("<HH", b, 36)
    p = 40
    vals, v, s = [], 0, 0
    for byte in b[p:p + nb]:
        v |= (byte & 127) << s
        s += 7
        if byte < 128:
            vals.append(v)
            v, s = 0, 0
    li = np.cumsum(vals)
    p += nb
    rr = np.frombuffer(b, np.uint8, 3 * n2, p).reshape(3, -1).T.astype(np.int64)
    p += 3 * n2
    nd = np.frombuffer(b, np.uint8, 3 * n2, p).reshape(3, -1).T.astype(np.int64)
    p += 3 * n2
    lu = np.frombuffer(b, np.uint8, n2, p)
    cc = np.stack([li % d[0], (li // d[0]) % d[1], li // (d[0] * d[1])], 1) + o
    mm = (cc * cs + rr) / u
    nn = (np.cumsum(nd, 0) & 255).astype(np.uint8)
    err = np.abs(mm - pos[order] / 100).max()
    assert err <= 0.5 / UNITS + 0.006, err
    assert (nn == nrm).all() and (lu == lum).all()
    print(f"{stem}.pack: {n} points, {len(raw)} -> {len(packed)} bytes "
          f"({len(packed) / len(raw):.0%}); max position change {err * 1000:.0f} µm")
