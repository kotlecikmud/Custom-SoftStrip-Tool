"""
---ABOUT---

Module:  softstrip.core
Author:  Filip Pawłowski
Contact: filippawlowski2012@gmail.com

Cauzin Softstrip engine: encoder, decoder and distortion test bench. No GUI and no
console code lives here - the command line (softstrip.cli) and the PySide6 interface
(softstrip.gui) are thin front-ends over the functions below.

Requires: Python 3.9+, numpy, Pillow (opencv-python and pypdfium2 are optional helpers).

High-level API used by the front-ends:

    run_encode(EncodeOptions, log, progress, cancelled)  -> EncodeResult
    decode_paths(paths, log, progress, cancelled)        -> (sequences, messages)
    verify_paths(paths, progress, cancelled)             -> [VerifyRow]
    write_decoded(sequences, outdir)                     -> [written paths]
    run_selfcheck / run_pagetest / run_interop / run_stress

FORMAT (as implemented here)
----------------------------
A strip, top to bottom:

  1. Horizontal sync   28 scan steps (0.0635 mm each) tall. The number of black runs
                       along it is 2n-4, which tells the reader n = nibbles per row.
  2. Vertical sync     >= 56 scan steps of ordinary rows that all carry one byte: the row
                       height in 1/16 scan steps. (Tells the reader how tall a row is.)
  3. Data rows         4n bits (n/2 bytes) per row, bytes LSB first, running on across rows.

One row, in bit cells (cell = bit width), w = 8n + 14 cells:

  | start bar | space | checker | L parity | 4n data dibits | R parity | space | rack  |
  |    2      |   1   |    2    |    2     |      8n        |    2     |   2   | 2..3  |

  * dibit: black|white = 0, white|black = 1 (the other two patterns are illegal, which
    makes every dibit self-clocking and lets a reader detect bad cells).
  * checker flips every row, the rack is 2 or 3 cells wide in step with it: together
    they give the reader a row clock on both sides of the strip.
  * L parity = XOR of the odd data dibits (0-based), R parity = XOR of the even ones.

Byte stream of a strip:
  00 00 00 | length(2, LE) | checksum | strip id(6) | seq | type | sw-expansion(2) |
  [first strip: os type, nfiles, per file: ctype, ostype, len(3), name, 00/FF, 00] | data
  length = bytes from the checksum to the end; checksum = add-with-carry of everything
  after it, two's complement; seq bit 7 = "more strips follow".

Decoder design (what makes it tolerant of paper scans)
------------------------------------------------------
No hard-coded scale. Everything is measured from the strip itself:
  tilt        dominant gradient direction mod 90 degrees, then rotate once
  nibbles     horizontal sync run count; cell pitch from a least-squares fit of its edges
  x position  start-bar edge tracked per pixel row (follows residual tilt, shear, curl)
  cell pitch  start-bar edge to rack edge per row (follows anisotropic scale, keystone)
  rows        the checkerboard flips at EVERY row boundary, so zero crossings of
              (cell4 - cell3) are the row boundaries; the rack gives the right side.
              Boundaries are tracked individually, so row-pitch drift is followed
              and a missed/spurious crossing is repaired by pitch interpolation.
  cells       box-averaged on the measured grid (parallelogram per row), dibit decided
              by left-vs-right contrast.
  errors      per-row parity; failing rows are re-sampled on a small grid of offsets,
              then the least-certain dibit of the failing parity group is flipped
              (the same correction the original reader applied). The strip checksum has
              the final say - nothing is accepted on a guess.
"""

from . import __version__  # noqa: F401  (re-exported for convenience)

import hashlib
import base64
import io
import math
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

PDF_RENDER_DPI = 600           # resolution for PDF pages that are not a single scanned image
Image.MAX_IMAGE_PIXELS = None  # 1200 dpi A4 scans exceed Pillow's default bomb limit

# --------------------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------------------
SCAN_MM = 0.0635                      # reader scan step
HSYNC_MM = 28 * SCAN_MM               # horizontal sync height
VSYNC_MM = 56 * SCAN_MM               # minimum vertical sync height
MIN_NIBBLES, MAX_NIBBLES = 4, 12      # reader range (decoder accepts up to 16)
MIN_BIT_MM, MIN_ROW_MM = 0.15, 0.25   # smallest bit the patents / reader specify
MAX_BIT_MM, MAX_ROW_MM = 0.46, 1.00
MIN_STRIP_MM = 15.0                   # shorter strips are padded so pages can be segmented
HEADER_LEN = 16                       # bytes from 00 00 00 through software expansion
PAGES_MM = {"A3": (297, 420), "A4": (210, 297), "A5": (148, 210), "B5": (176, 250),
            "Letter": (215.9, 279.4), "Legal": (215.9, 355.6)}


class StripError(ValueError):
    """Invalid input to the encoder or a structurally invalid strip."""


class StripDecodeError(StripError):
    """The image could not be decoded into a valid strip."""


class Cancelled(Exception):
    """Raised inside a long-running job when the caller's cancel flag is set."""


def _noop(*_a, **_k):
    return None


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise Cancelled()


# --------------------------------------------------------------------------------------
# byte layer
# --------------------------------------------------------------------------------------
def checksum(data: bytes) -> int:
    """Add with carry (end-around), then two's complement."""
    c = 0
    for b in data:
        c = ((c & 0xFF) + b + (c >> 8)) & 0x1FF
    return (0x100 - ((c & 0xFF) + (c >> 8))) & 0xFF


@dataclass
class File:
    name: str
    data: bytes
    cauzin_type: int = 0x00
    os_filetype: int = 0x00
    execute: bool = False


@dataclass
class StripInfo:
    strip_id: bytes
    seq: int
    more: bool
    strip_type: int
    body: bytes
    raw: bytes = b""
    legacy_checksum: bool = False


def _directory(files, os_type):
    d = bytearray([os_type, len(files)])
    for f in files:
        if not f.name.isascii() or any(ord(c) < 32 for c in f.name):
            raise StripError(f"file name {f.name!r} must be printable ASCII")
        if len(f.data) >= 1 << 24:
            raise StripError("file too large (3-byte length)")
        d += bytes([f.cauzin_type, f.os_filetype]) + len(f.data).to_bytes(3, "little")
        d += f.name.encode("ascii") + bytes([0xFF if f.execute else 0x00, 0x00])
    return bytes(d)


def build_payloads(files, strip_id="STRIP", capacity=1024, os_type=0x00):
    """Split files into strip payloads (each <= capacity bytes)."""
    if not 1 <= len(files) <= 255:
        raise StripError("need 1..255 files")
    if not strip_id.isascii():
        raise StripError("strip id must be ASCII")
    sid = strip_id.encode("ascii")[:6].ljust(6)
    dirent = _directory(files, os_type)
    data = b"".join(f.data for f in files)
    room = capacity - HEADER_LEN
    first = room - len(dirent)
    if first < 0:
        raise StripError(f"file directory ({len(dirent)} B) does not fit on the first strip")
    chunks = [data[:first]] + [data[i:i + room] for i in range(first, len(data), room)]
    if len(chunks) > 127:
        raise StripError(f"{len(chunks)} strips needed, maximum is 127")
    out = []
    for seq, chunk in enumerate(chunks, 1):
        more = 0x80 if seq < len(chunks) else 0
        tail = sid + bytes([seq | more, 0, 0, 0]) + (dirent if seq == 1 else b"") + chunk
        out.append(bytes(3) + (len(tail) + 1).to_bytes(2, "little") + bytes([checksum(tail)]) + tail)
    return out


def _legacy_payload_structure_is_valid(tail: bytes) -> bool:
    """Strict structural fallback for early Softstrip payloads with a different checksum.

    A checksum mismatch alone is never enough: the ordinary file directory must parse,
    every filename must be printable, and the declared file sizes must consume the
    payload exactly. This is deliberately limited to plain (uncompressed) data strips.
    """
    if len(tail) < 10 or tail[7] != 0 or tail[6] & 0x7F == 0:
        return False
    body = tail[10:]
    if tail[8] & 0x80:
        if len(body) < 2:
            return False
        body = body[:-2]
    try:
        _os_type, entries, data_offset = _parse_entries(body)
        if not entries or not 0 <= data_offset <= len(body):
            return False
        # _parse_entries decodes names as Latin-1; require conservative ASCII names
        # and an exact match between directory lengths and remaining data bytes.
        for f, size in entries:
            if not f.name or not f.name.isascii() or any(ord(ch) < 32 for ch in f.name):
                return False
            if size < 0:
                return False
        return sum(size for _f, size in entries) == len(body) - data_offset
    except (IndexError, ValueError, UnicodeError, StripError):
        return False


def parse_payload(p: bytes, allow_legacy: bool = True) -> StripInfo:
    if len(p) < HEADER_LEN or p[:3] != bytes(3):
        raise StripError("bad data sync")
    length = int.from_bytes(p[3:5], "little")
    tail = p[6:5 + length]
    if len(tail) != length - 1 or len(tail) < 10:
        raise StripError("strip truncated")
    checksum_ok = checksum(tail) == p[5]
    legacy_ok = False
    if not checksum_ok:
        legacy_ok = bool(allow_legacy and _legacy_payload_structure_is_valid(tail))
        if not legacy_ok:
            raise StripError("checksum mismatch")
    body = tail[10:]
    if tail[8] & 0x80:           # optional CRC flag (algorithm never published): drop 2 bytes
        body = body[:-2]
    return StripInfo(tail[:6], tail[6] & 0x7F, bool(tail[6] & 0x80), tail[7], body,
                     legacy_checksum=legacy_ok)


def assemble(infos):
    """Strips of ONE sequence (any order) -> (os_type, [File])."""
    strips = sorted(infos, key=lambda s: s.seq)
    if not strips or strips[0].seq != 1:
        raise StripError("strip #1 (with the directory) is missing")
    for a, b in zip(strips, strips[1:]):
        if b.strip_id != a.strip_id:
            raise StripError("strip ids differ inside a sequence")
        if b.seq != a.seq + 1:
            raise StripError(f"strip sequence gap {a.seq} -> {b.seq}")
    if strips[-1].more:
        raise StripError("last strip says more strips follow (missing strips)")
    if any(s.strip_type for s in strips):
        raise StripError("special strip types (key / compressed) are not supported")
    d = strips[0].body
    os_type, entries, pos = _parse_entries(d)
    blob = d[pos:] + b"".join(s.body for s in strips[1:])
    return os_type, _slice_files(entries, blob)


def _parse_entries(d):
    """Parse a file directory: -> (os_type, [(File without data, size)], offset of the first data byte)."""
    try:
        os_type, pos, entries = d[0], 2, []
        for _ in range(d[1]):
            ctype, ftype, size = d[pos], d[pos + 1], int.from_bytes(d[pos + 2:pos + 5], "little")
            end = pos + 5
            while d[end] not in (0, 0xFF):
                end += 1
            entries.append((File(d[pos + 5:end].decode("latin-1"), b"", ctype, ftype, d[end] == 0xFF), size))
            pos = end + 2 + d[end + 1]
    except IndexError:
        raise StripError("directory runs past the end of the first strip") from None
    return os_type, entries, pos


def _slice_files(entries, blob):
    if len(blob) < sum(sz for _, sz in entries):
        raise StripError("data short (missing strips?)")
    files, pos = [], 0
    for f, sz in entries:
        f.data = blob[pos:pos + sz]
        pos += sz
        files.append(f)
    return files


# --------------------------------------------------------------------------------------
# optional container: compression (deflate / LZMA2) and password encryption (AES-256-GCM)
# --------------------------------------------------------------------------------------
# When compression or a password is requested, the whole job (file directory + data) is wrapped
# into ONE file called PACKAGE.SSZ, so the strips are still ordinary Softstrips. The decoder
# recognises it by the file name AND the magic bytes at the start of the data.
#
#   "SSZ" 01 | flags | [log2(scrypt N) salt(16) nonce(12)  if encrypted] | payload
#   flags    bits 0-1 compression (0 none, 1 raw deflate, 2 raw LZMA2)   bit 2 encrypted
#   payload  = crc32(inner) LE + compress(inner)            (then AES-256-GCM sealed when encrypted;
#                                                            header bytes are authenticated)
#   inner    = file directory + file data (same layout as a plain job)
#   key      = scrypt(NFKC(password), salt, N=2^log2N, r=8, p=1)
PKG_NAME = "PACKAGE.SSZ"
PKG_MAGIC = b"SSZ\x01"
COMPRESSIONS = ("none", "deflate", "lzma", "auto")
MAX_UNPACKED = 1 << 28                      # refuse to inflate more than 256 MiB (decompression bombs)
_SCRYPT_LOG2N, _SCRYPT_MAX_LOG2N = 15, 17


class PasswordRequired(StripError):
    """The data is encrypted and no password was given."""


class WrongPassword(StripError):
    """The password does not open the data (or the data is damaged)."""


def _lzma_filters():
    import lzma
    return [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


def _compress(data, method):
    import lzma
    import zlib
    if method == 1:
        c = zlib.compressobj(9, zlib.DEFLATED, -15)
        return c.compress(data) + c.flush()
    if method == 2:
        return lzma.compress(data, format=lzma.FORMAT_RAW, filters=_lzma_filters())
    return data


def _decompress(data, method):
    import lzma
    import zlib
    try:
        if method == 1:
            out = zlib.decompressobj(-15).decompress(data, MAX_UNPACKED + 1)
        elif method == 2:
            out = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=_lzma_filters()).decompress(
                data, max_length=MAX_UNPACKED + 1)
        else:
            out = data
    except (zlib.error, lzma.LZMAError) as e:
        raise StripError(f"compressed data is damaged ({e})") from None
    if len(out) > MAX_UNPACKED:
        raise StripError("unpacked data is implausibly large")
    return out


def _derive_key(password, salt, log2n):
    import hashlib
    import unicodedata
    pw = unicodedata.normalize("NFKC", password).encode("utf-8")
    return hashlib.scrypt(pw, salt=salt, n=1 << log2n, r=8, p=1, dklen=32, maxmem=256 * 1024 * 1024)


def _aesgcm(key):
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise StripError("encryption needs the 'cryptography' package:  pip install cryptography") from None
    return AESGCM(key)


def pack_files(files, os_type=0, compression="none", password=None):
    """Wrap files into the single PACKAGE.SSZ file. Returns (File, info dict)."""
    import os as _os
    import zlib
    if compression not in COMPRESSIONS:
        raise StripError(f"unknown compression {compression!r} (use {', '.join(COMPRESSIONS)})")
    inner = _directory(files, os_type) + b"".join(f.data for f in files)
    crc = zlib.crc32(inner).to_bytes(4, "little")
    candidates = {"none": 0, "deflate": 1, "lzma": 2}
    if compression == "auto":
        wanted = [0, 1, 2]
    else:
        wanted = [candidates[compression]]
        if wanted[0] != 0:
            wanted.append(0)                    # fall back to "stored" if it does not help
    best = min(((_compress(inner, m), m) for m in wanted), key=lambda t: len(t[0]))
    body, method = crc + best[0], best[1]
    flags = method | (4 if password else 0)
    header = PKG_MAGIC + bytes([flags])
    if password:
        salt, nonce = _os.urandom(16), _os.urandom(12)
        header += bytes([_SCRYPT_LOG2N]) + salt + nonce
        body = _aesgcm(_derive_key(password, salt, _SCRYPT_LOG2N)).encrypt(nonce, body, header)
    blob = header + body
    info = dict(method=("none", "deflate", "lzma")[method], encrypted=bool(password),
                inner=len(inner), packed=len(blob))
    return File(PKG_NAME, blob), info


def is_package(files):
    return len(files) == 1 and files[0].name == PKG_NAME and files[0].data[:4] == PKG_MAGIC


def package_is_encrypted(blob):
    return len(blob) > 4 and bool(blob[4] & 4)


def unpack_package(blob, password=None):
    """PACKAGE.SSZ contents -> (os_type, [File])."""
    import zlib
    if blob[:4] != PKG_MAGIC or len(blob) < 5:
        raise StripError("not a Softstrip package")
    flags = blob[4]
    method = flags & 3
    if method > 2 or flags & 0xF8:
        raise StripError("package uses features this version does not know")
    if flags & 4:
        if not password:
            raise PasswordRequired("this data is encrypted - a password is required")
        if len(blob) < 5 + 1 + 16 + 12 + 16 + 4:
            raise StripError("encrypted package is truncated")
        log2n = blob[5]
        if not 10 <= log2n <= _SCRYPT_MAX_LOG2N:
            raise StripError("unsupported key-derivation setting")
        header = blob[:34]
        salt, nonce, sealed = blob[6:22], blob[22:34], blob[34:]
        try:
            body = _aesgcm(_derive_key(password, salt, log2n)).decrypt(nonce, sealed, header)
        except StripError:
            raise
        except Exception:                                   # noqa: BLE001 - InvalidTag
            raise WrongPassword("wrong password, or the data is damaged") from None
    else:
        body = blob[5:]
    if len(body) < 4:
        raise StripError("package is truncated")
    inner = _decompress(body[4:], method)
    if zlib.crc32(inner).to_bytes(4, "little") != body[:4]:
        raise StripError("package checksum mismatch (damaged data)")
    os_type, entries, pos = _parse_entries(inner)
    return os_type, _slice_files(entries, inner[pos:])


def sequences_need_password(seqs):
    return any(is_package(files) and package_is_encrypted(files[0].data) for _os, files in seqs)


def unpack_sequences(seqs, password=None, log=None):
    """Unwrap PACKAGE.SSZ sequences (plain sequences pass through). Raises PasswordRequired / WrongPassword."""
    log = log or _noop
    out = []
    for os_type, files in seqs:
        if is_package(files):
            blob = files[0].data
            enc = package_is_encrypted(blob)
            os_type, files = unpack_package(blob, password)
            log(f"unpacked {'encrypted ' if enc else ''}package: {len(files)} file(s)")
        out.append((os_type, files))
    return out


# --------------------------------------------------------------------------------------
# geometry + renderer
# --------------------------------------------------------------------------------------
def to_bits(data):
    a = np.frombuffer(bytes(data), np.uint8)
    return ((a[:, None] >> np.arange(8)) & 1).astype(np.uint8).ravel()   # LSB first


def to_bytes(bits):
    bits = np.asarray(bits, np.uint8)
    bits = bits[: len(bits) // 8 * 8].reshape(-1, 8)
    return (bits << np.arange(8)).sum(1).astype(np.uint8).tobytes()


def hsync_cells(n):
    w = 8 * n + 14
    r = np.zeros(w, bool)
    r[0:2] = r[4:10] = r[w - 12:w - 6] = r[w - 4:w - 2] = True
    for i in range(n - 4):
        r[12 + 4 * i:14 + 4 * i] = True
        r[w - 16 - 4 * i:w - 14 - 4 * i] = True
    return r


def data_rows_cells(bits, first_row_index, n):
    """bits: (R, 4n) -> boolean cell matrix (R, 8n+14), True = ink."""
    R = bits.shape[0]
    w = 8 * n + 14
    cells = np.zeros((R, w), bool)
    k = (np.arange(R) + first_row_index) % 2
    cells[:, 0:2] = True
    cells[:, 3] = k == 0
    cells[:, 4] = k == 1
    lp = bits[:, 1::2].sum(1) & 1
    rp = bits[:, 0::2].sum(1) & 1
    dib = np.concatenate([lp[:, None], bits, rp[:, None]], axis=1).astype(bool)   # (R, 4n+2)
    cells[:, 5:5 + 2 * dib.shape[1]:2] = ~dib
    cells[:, 6:6 + 2 * dib.shape[1]:2] = dib
    cells[:, w - 3:w - 1] = True
    cells[:, w - 1] = cells[:, 4]
    return cells


def height_code(row_mm):
    code = round(row_mm / SCAN_MM * 16)
    if not 0 < code <= 0xFF:
        raise StripError(f"row height {row_mm:.3f} mm is outside the vertical sync range")
    return code


class Layout:
    """Physical strip geometry in whole device pixels (no resampling when printed 1:1)."""

    def __init__(self, nibbles=10, dpi=600, cell_px=4, row_px=6):
        if not MIN_NIBBLES <= nibbles <= 16:
            raise StripError("nibbles must be 4..16")
        if min(dpi, cell_px, row_px) <= 0:
            raise StripError("dpi, cell and row size must be positive")
        self.n, self.dpi, self.cell_px, self.row_px = nibbles, dpi, cell_px, row_px
        self.mm = 25.4 / dpi
        self.cell_mm, self.row_mm = cell_px * self.mm, row_px * self.mm
        self.hsync_px = math.ceil(HSYNC_MM / self.mm)
        self.vsync_rows = math.ceil(VSYNC_MM / self.row_mm)
        self.code = height_code(self.row_mm)
        self.bpr = 4 * nibbles
        self.w_cells = 8 * nibbles + 14

    @property
    def width_mm(self):
        return self.w_cells * self.cell_mm

    def warnings(self):
        w = []
        if self.n > MAX_NIBBLES:
            w.append(f"{self.n} nibbles/row exceeds the original reader's maximum of {MAX_NIBBLES}")
        if self.cell_mm < MIN_BIT_MM or self.row_mm < MIN_ROW_MM:
            w.append(f"bit {self.cell_mm:.3f}x{self.row_mm:.3f} mm is below the specified "
                     f"minimum {MIN_BIT_MM}x{MIN_ROW_MM} mm")
        if self.cell_mm > MAX_BIT_MM or self.row_mm > MAX_ROW_MM:
            w.append("bit is larger than the original reader accepts")
        if not 15.7 <= self.width_mm <= 17.0:
            w.append(f"strip width {self.width_mm:.1f} mm differs from Cauzin's 15.7-17.0 mm")
        return w

    def capacity(self, max_len_mm):
        rows = int((max_len_mm - self.hsync_px * self.mm) / self.row_mm) - self.vsync_rows
        return max(0, rows * self.n // 2)

    def data_row_count(self, payload_len):
        need_min = math.ceil((MIN_STRIP_MM - self.hsync_px * self.mm) / self.row_mm) - self.vsync_rows
        return max(math.ceil(payload_len * 8 / self.bpr), need_min)

    def render(self, payload, margin_px=16, seed=0):
        bits = to_bits(payload)
        rows = self.data_row_count(len(payload))
        fill = np.random.default_rng(seed).integers(0, 2, rows * self.bpr - len(bits), dtype=np.uint8)
        bits = np.concatenate([bits, fill]).reshape(rows, self.bpr)
        vbits = np.tile(to_bits([self.code] * ((self.n + 1) // 2))[: self.bpr], (self.vsync_rows, 1))
        cells = data_rows_cells(np.vstack([vbits, bits]), 0, self.n)
        px = np.vstack([np.repeat(hsync_cells(self.n)[None], self.hsync_px, 0),
                        np.repeat(cells, self.row_px, 0)])
        px = np.repeat(px, self.cell_px, 1)
        px = np.pad(px, margin_px)
        return Image.fromarray(~px)          # mode '1': True = white


def verify_strip_image(img, layout: Layout, margin_px=16):
    """Strict structural check of an *ideal* (undistorted) rendering, by reading pixels back
    on the known grid and testing every format rule. Returns the parsed StripInfo."""
    a = ~np.asarray(img.convert("1"))[margin_px:-margin_px or None, margin_px:-margin_px or None]
    n, w, cp, rp = layout.n, layout.w_cells, layout.cell_px, layout.row_px
    problems = []
    if a.shape[1] != w * cp:
        raise StripError(f"strip is {a.shape[1]} px wide, expected {w * cp}")
    hs = a[layout.hsync_px // 2, cp // 2::cp]
    runs = int(np.sum(hs[1:] & ~hs[:-1]) + hs[0])
    if runs != 2 * n - 4:
        problems.append(f"hsync has {runs} black runs, expected {2 * n - 4}")
    if not np.array_equal(hs, hsync_cells(n)):
        problems.append("hsync pattern differs from the template")
    body = a[layout.hsync_px:]
    nrows = body.shape[0] // rp
    if body.shape[0] % rp:
        problems.append("data area height is not a whole number of rows")
    c = body[rp // 2::rp, cp // 2::cp][:nrows]
    for k in range(nrows):
        r = c[k]
        if not (r[0] and r[1] and not r[2]):
            problems.append(f"row {k}: start bar/space wrong")
        if r[3] == r[4] or r[3] != (k % 2 == 0):
            problems.append(f"row {k}: checkerboard wrong")
        if not (r[w - 3] and r[w - 2] and not r[w - 5] and not r[w - 4]) or r[w - 1] != r[4]:
            problems.append(f"row {k}: rack wrong")
        pairs = r[5:5 + 2 * (4 * n + 2)].reshape(-1, 2)
        if np.any(pairs[:, 0] == pairs[:, 1]):
            problems.append(f"row {k}: illegal dibit")
            continue
        d = pairs[:, 1].astype(np.uint8)
        if d[0] != (d[2:-1:2].sum() & 1) or d[-1] != (d[1:-1:2].sum() & 1):
            problems.append(f"row {k}: parity wrong")
        if len(problems) > 10:
            break
    if not problems:
        d = np.array([[1 if c[k, 6 + 2 * j] else 0 for j in range(1, 4 * n + 1)] for k in range(nrows)], np.uint8)
        want = to_bits([layout.code] * ((n + 1) // 2))[:4 * n]
        if not all(np.array_equal(d[k], want) for k in range(layout.vsync_rows)):
            problems.append("vertical sync rows do not repeat the row-height code")
        stream = to_bytes(d[layout.vsync_rows:].ravel())
        try:
            info = parse_payload(stream)
        except StripError as e:
            problems.append(f"byte stream: {e}")
    if problems:
        raise StripError("; ".join(problems[:6]))
    return info


# --------------------------------------------------------------------------------------
# image analysis primitives
# --------------------------------------------------------------------------------------
def _otsu(g):
    h, _ = np.histogram(np.clip(g, 0, 255).astype(np.uint8), 256, (0, 256))
    h = h.astype(np.float64)
    tot = h.sum()
    if tot == 0:
        return 128.0
    cum, cumx = np.cumsum(h), np.cumsum(h * np.arange(256))
    w0, w1 = cum, tot - cum
    with np.errstate(divide="ignore", invalid="ignore"):
        m0, m1 = cumx / w0, (cumx[-1] - cumx) / w1
        var = w0 * w1 * (m0 - m1) ** 2
    var = np.nan_to_num(var)
    # ties (e.g. a pure 0/255 image: every threshold between them is equally good): take the middle
    return float(np.flatnonzero(var >= var.max() * (1 - 1e-9)).mean())


class _Box:
    """Exact box means at fractional pixel-edge coordinates via an integral image."""

    def __init__(self, a):
        self.H, self.W = a.shape
        self.I = np.zeros((self.H + 1, self.W + 1))
        self.I[1:, 1:] = a.astype(np.float64).cumsum(0).cumsum(1)

    def _at(self, x, y):
        x = np.clip(x, 0, self.W)
        y = np.clip(y, 0, self.H)
        x0 = np.minimum(np.floor(x).astype(np.intp), self.W - 1)
        y0 = np.minimum(np.floor(y).astype(np.intp), self.H - 1)
        fx, fy = x - x0, y - y0
        I = self.I
        return (I[y0, x0] * (1 - fx) * (1 - fy) + I[y0, x0 + 1] * fx * (1 - fy)
                + I[y0 + 1, x0] * (1 - fx) * fy + I[y0 + 1, x0 + 1] * fx * fy)

    def mean(self, x0, y0, x1, y1):
        x0, y0, x1, y1 = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (x0, y0, x1, y1)))
        s = self._at(x1, y1) - self._at(x0, y1) - self._at(x1, y0) + self._at(x0, y0)
        return s / np.maximum((x1 - x0) * (y1 - y0), 1e-9)


def _runs(mask):
    """(start, end) index pairs of True runs, end exclusive."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _longest_run(mask, bridge):
    runs = _runs(mask)
    if not runs:
        return None
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= bridge:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return max(merged, key=lambda r: r[1] - r[0])


def _cell_estimate(ink):
    """Most common black run length along rows ~ cell width in pixels."""
    rows = ink[:: max(1, ink.shape[0] // 300)]
    pad = np.pad(rows.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(pad, axis=1)
    s, e = np.argwhere(d == 1), np.argwhere(d == -1)
    if len(s) == 0:
        return 0.0
    lens = (e[:, 1] - s[:, 1])
    lens = lens[(lens >= 2) & (lens <= 80)]
    if lens.size == 0:
        return 0.0
    return float(np.bincount(lens).argmax())


def _tilt_once(a):
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    m2 = gx * gx + gy * gy
    z = (m2 * np.exp(4j * np.arctan2(gy, gx))).sum()
    return 0.0 if abs(z) < 1e-9 else float(np.degrees(np.angle(z)) / 4.0)


def estimate_tilt(g, white=None):
    """Degrees to pass to PIL's rotate() so axis-aligned edges become horizontal/vertical.

    Dominant gradient direction modulo 90 degrees (a strip is all right angles). One pass of this
    estimator has a ~12% gain error, so it is iterated on a (downsampled) working copy until the
    residual is negligible; the caller rotates the full-size image once by the returned total."""
    g = np.asarray(g)
    f = int(math.ceil(max(g.shape) / 1800))
    if f > 1:
        h, w = g.shape[0] // f * f, g.shape[1] // f * f
        a = g[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3), dtype=np.float32)
    else:
        a = g.astype(np.float32)
    fill = float(np.percentile(a, 95)) if white is None else white
    total = 0.0
    for _ in range(4):
        step = _tilt_once(_rotate(a, total, fill))
        total += step
        if abs(step) < 0.01:
            break
    return total


def _rotate(g, deg, fill):
    if abs(deg) < 5e-3:
        return g
    im = Image.fromarray(np.ascontiguousarray(g, np.float32), mode="F")
    im = im.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=float(fill))
    return np.asarray(im, np.float32)


def _smooth(a, med, avg):
    """NaN-aware median + moving average with edge handling."""
    a = np.asarray(a, np.float64).copy()
    ok = np.isfinite(a)
    if ok.sum() < 3:
        return a
    idx = np.arange(len(a))
    a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
    def run(v, k, f):
        k = max(1, k | 1)
        if k == 1:
            return v
        p = np.pad(v, k // 2, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(p, k)
        return f(win, axis=1)
    return run(run(a, med, np.median), avg, np.mean)


def _edge_pass(box, ys, pred, polarity, win_px, half_h, step=0.5):
    """Vectorised: sub-pixel x of the edge crossing 0.5 nearest to pred[i] for every ys[i]."""
    rel = np.arange(-win_px, win_px + 1e-9, step)
    xs = pred[:, None] + rel[None, :]
    v = box.mean(xs - 0.75, ys[:, None] - half_h, xs + 0.75, ys[:, None] + half_h)
    if polarity < 0:
        cond = (v[:, :-1] > 0.5) & (v[:, 1:] <= 0.5)
    else:
        cond = (v[:, :-1] < 0.5) & (v[:, 1:] >= 0.5)
    xc = xs[:, :-1] + step * (v[:, :-1] - 0.5) / (v[:, :-1] - v[:, 1:] + 1e-12)
    dist = np.where(cond, np.abs(xc - pred[:, None]), np.inf)
    j = np.argmin(dist, axis=1)
    out = xc[np.arange(len(ys)), j]
    out[~np.isfinite(dist[np.arange(len(ys)), j])] = np.nan
    return out


def _track_edge(box, ys, x_start, polarity, win_px, half_h=1.0, stride=4):
    """Sub-pixel x of a vertical edge (crossing 0.5 in the normalised image) for every y.
    polarity -1: paper->ink (value falls); +1: ink->paper.
    Coarse sequential tracking every `stride` rows (robust to tilt), then one dense vectorised
    refinement around the interpolated path."""
    ys = np.asarray(ys, np.float64)
    idx = np.arange(0, len(ys), stride)
    cur, coarse = x_start, np.full(len(idx), np.nan)
    for k, i in enumerate(idx):
        r = _edge_pass(box, ys[i:i + 1], np.array([cur]), polarity, win_px, half_h * stride / 2 + 0.5)[0]
        if np.isfinite(r):
            cur = coarse[k] = r
    ok = np.isfinite(coarse)
    if ok.sum() < 2:
        return np.full(len(ys), np.nan)
    pred = np.interp(ys, ys[idx][ok], coarse[ok])
    return _edge_pass(box, ys, pred, polarity, max(1.5, 0.6 * win_px), half_h)


def _crossings(y, d, thr, hyst):
    """Zero crossings of d-thr with hysteresis; y = sample positions."""
    s = d - thr
    out, state, last_old = [], 0, -1
    for i, v in enumerate(s):
        new = 1 if v > hyst else (-1 if v < -hyst else 0)
        if state and s[i] * state > 0:
            last_old = i
        if new == 0:
            continue
        if state == 0:
            state, last_old = new, i
            continue
        if new != state:
            j = last_old
            if j < 0 or j + 1 >= len(s):
                j = max(0, i - 1)
            den = s[j + 1] - s[j]
            t = 0.5 if abs(den) < 1e-12 else -s[j] / den
            out.append(y[j] + float(np.clip(t, 0, 1)) * (y[j + 1] - y[j]))
            state, last_old = new, i
    return out


def _regularize(c):
    """Turn raw crossings into one boundary per row: fill missed ones, drop spurious ones."""
    if len(c) < 3:
        return list(c)
    P = float(np.median(np.diff(c)))
    out = [c[0]]
    for v in c[1:]:
        g = v - out[-1]
        m = int(round(g / P))
        if m < 1:
            continue
        for q in range(1, m):
            out.append(out[-1] + g / m)
        out.append(v)
        if m == 1:
            P = 0.8 * P + 0.2 * g
    return out


def _band_end(blk):
    """Row index where rows stop resembling the first rows (None if never)."""
    ref = blk[1:4].mean(0)
    ref = ref - ref.mean()
    rz = blk - blk.mean(1, keepdims=True)
    corr = (rz @ ref) / (np.linalg.norm(rz, axis=1) * np.linalg.norm(ref) + 1e-9)
    corr = np.convolve(corr, np.ones(3) / 3, mode="same")
    drop = np.flatnonzero(corr[4:] < 0.8)
    return None if drop.size == 0 else float(drop[0] + 4)


@dataclass
class StripRead:
    payload: bytes
    nibbles: int
    rows: int
    bad_rows: int = 0         # rows that failed parity at first sampling
    unrepaired_rows: int = 0
    code: int = 0
    cell_px: float = 0.0
    row_px: float = 0.0
    notes: list = field(default_factory=list)
    trace: object = None      # StripTrace, only when the caller asked for it (decode_image(trace=True))


# --------------------------------------------------------------------------------------
# reading trace: what the decoder saw, for the live strip view in the GUI
# --------------------------------------------------------------------------------------
# Cell states of a dibit ("bit") as the decoder left it:
ST_OK, ST_REPAIRED, ST_BAD = 0, 1, 2     # parity fine / fixed by parity or checksum repair / still failing


@dataclass
class Section:
    """A named stretch of the strip's byte stream (bit offsets s0 .. s1, end exclusive)."""
    kind: str        # header title dir dirname name file data crc pad  (+ hsync / vsync, which are not stream bits)
    label: str
    s0: int = 0
    s1: int = 0


class StripTrace:
    """Geometry and per-bit result of ONE decoded strip, in the pixels of `gray` (a display copy of the
    upright strip). Row r, dibit j (j = 0 left parity, 1..4n data, 4n+1 right parity) occupies the quad
    x = xb[r, j] .. xb[r, j+1], between the row boundaries (top*, bot*) which are straight lines from the
    left to the right edge of the strip."""

    def __init__(self, gray, n, nrows, k0, xb, topL, botL, topR, botR, xl_ref, xr_ref, state, hsync, payload,
                 total_bits):
        self.gray, self.n, self.nrows, self.k0 = gray, n, nrows, k0
        self.J = 4 * n + 2
        self.B = 4 * n                                  # data bits per row
        self.xb, self.state = xb, state
        self.topL, self.botL, self.topR, self.botR = topL, botL, topR, botR
        self.xl_ref, self.xr_ref = xl_ref, xr_ref
        self.hsync = hsync                              # 4 corner points of the horizontal sync band
        self.payload = payload
        self.total_bits = total_bits                    # data bits in all rows below the vertical sync
        self.sections = []
        self.rev = 0                                    # bumped whenever the sections change
        self.label = ""                                 # where the strip came from (file / page)
        self.strip_id, self.seq = "", 0

    # ---- geometry --------------------------------------------------------------------------
    def _y(self, r, x, bottom):
        a, b = (self.botL[r], self.botR[r]) if bottom else (self.topL[r], self.topR[r])
        f = (x - self.xl_ref[r]) / max(1e-6, self.xr_ref[r] - self.xl_ref[r])
        return a + (b - a) * f

    def pt(self, r, jb, bottom):
        """Corner of row r at dibit boundary jb (0 .. J) -> (x, y)."""
        x = float(self.xb[r, jb])
        return x, float(self._y(r, x, bottom))

    def cell_poly(self, r, ja, jb=None):
        """Quad around dibits ja..jb (inclusive) of row r: TL, TR, BR, BL."""
        jb = ja if jb is None else jb
        return [self.pt(r, ja, False), self.pt(r, jb + 1, False), self.pt(r, jb + 1, True), self.pt(r, ja, True)]

    def stream_cell(self, s):
        """Stream bit offset -> (row, dibit index)."""
        return self.k0 + s // self.B, 1 + s % self.B

    def section_span(self, sec):
        """(first, last) linear cell index (row * J + j), inclusive, of a section; None if it is empty."""
        J = self.J
        if sec.kind == "vsync":
            return (0, self.k0 * J - 1) if self.k0 > 0 else None
        if sec.s1 <= sec.s0:
            return None
        r0, j0 = self.stream_cell(sec.s0)
        r1, j1 = self.stream_cell(sec.s1 - 1)
        if r0 >= self.nrows:
            return None
        r1 = min(r1, self.nrows - 1)
        return r0 * J + j0, r1 * J + j1

    def section_polygon(self, sec):
        """Outline (list of (x, y)) of the area a section covers: first row from its first bit, whole rows
        in between, last row up to its last bit. Parity dibits at the row ends are included when the row
        is covered up to that end."""
        span = self.section_span(sec)
        if span is None:
            return []
        J = self.J
        (r0, j0), (r1, j1) = divmod(span[0], J), divmod(span[1], J)
        ja = 0 if j0 <= 1 else j0
        jz = J - 1 if j1 >= J - 2 else j1
        if r0 == r1:
            return self.cell_poly(r0, ja, jz)
        right = [self.pt(r0, J, False)] + [self.pt(r, J, False) for r in range(r0 + 1, r1)]
        right += [self.pt(r1, J, False), self.pt(r1, jz + 1, False), self.pt(r1, jz + 1, True)]
        left = [self.pt(r1, 0, True)] + [self.pt(r, 0, True) for r in range(r1 - 1, r0, -1)]
        left += [self.pt(r0, 0, True), self.pt(r0, ja, True), self.pt(r0, ja, False)]
        # right side runs down along the row tops, left side runs up along the row bottoms
        return right + left

    # ---- sections --------------------------------------------------------------------------
    def set_sections(self, job=None):
        """(Re)compute the sections; True when they changed."""
        job = {} if job is None else job
        secs = strip_sections(self.payload, job, self.total_bits)
        self.strip_id = job.get("last_id", self.strip_id)
        self.seq = job.get("last_seq", self.seq)
        if self.k0 > 0:                                  # rows that only carry the row-height byte
            secs.insert(0, Section("vsync", "v-sync"))
        if secs == self.sections:
            return False
        self.sections = secs
        self.rev += 1
        return True

    def corners(self):
        """Per-dibit corner coordinates (x0, x1, yTop0, yTop1, yBot0, yBot1), each (nrows, J); cached."""
        if getattr(self, "_corners", None) is None:
            x0, x1 = self.xb[:, :-1], self.xb[:, 1:]
            span = np.maximum(1e-6, self.xr_ref - self.xl_ref)[:, None]
            f0, f1 = (x0 - self.xl_ref[:, None]) / span, (x1 - self.xl_ref[:, None]) / span
            dt, db = (self.topR - self.topL)[:, None], (self.botR - self.botL)[:, None]
            self._corners = (x0, x1, self.topL[:, None] + dt * f0, self.topL[:, None] + dt * f1,
                             self.botL[:, None] + db * f0, self.botL[:, None] + db * f1)
        return self._corners


def _dir_walk(d):
    """Walk a file directory; yield-style list of (kind, label, start, end) body-relative spans,
    plus [(name, size)] and the offset where the file data begins. Raises IndexError when truncated."""
    spans, entries = [], []
    count, pos = d[1], 2
    spans.append(("dir", "dir", 0, 2))
    for _ in range(count):
        size = int.from_bytes(d[pos + 2:pos + 5], "little")
        spans.append(("dir", "dir", pos, pos + 5))
        s = pos + 5
        e = s
        while d[e] not in (0, 0xFF):
            e += 1
        name = d[s:e].decode("latin-1")
        cut = name.rfind("/")
        if cut >= 0:
            spans.append(("dirname", f"folder: {name[:cut + 1]}", s, s + cut + 1))
        spans.append(("name", f"name: {name[cut + 1:]}", s + cut + 1, e))
        end = e + 2 + d[e + 1]
        spans.append(("dir", "dir", e, end))
        entries.append((name, size))
        pos = end
    return spans, entries, pos


def strip_sections(payload, job, total_bits):
    """Named sections (header, title, directory, names, files, padding ...) of one strip's byte stream.

    `job` is a dict shared by the strips of one job and updated here: it remembers the file list (from
    strip 1) and how many data bytes every strip holds, so that strips read in any order get their file
    areas as soon as everything needed is known; until then the data is just labelled 'data'."""
    if len(payload) < HEADER_LEN:
        return []
    length = int.from_bytes(payload[3:5], "little")
    end = min(len(payload), 5 + length)
    sid = payload[6:12].decode("latin-1").strip()
    seq = payload[12] & 0x7F
    crc = bool(payload[14] & 0x80)
    body_end = end - 2 if crc else end
    job["last_id"], job["last_seq"] = sid, seq
    out = [("header", "header", 0, 6), ("title", f"title: {sid}", 6, 12),
           ("header", f"header · strip {seq}", 12, HEADER_LEN)]
    lens = job.setdefault("lens", {})
    entries = job.get("entries")
    data0, data_off = HEADER_LEN, None
    if seq == 1:
        try:
            spans, entries, rel = _dir_walk(payload[HEADER_LEN:body_end])
        except IndexError:
            spans, entries, rel = [], None, None
        if entries is not None:
            job["entries"] = entries
            for kind, label, a, b in spans:
                if out and out[-1][0] == kind == "dir" and out[-1][3] == HEADER_LEN + a:
                    out[-1] = (kind, label, out[-1][2], HEADER_LEN + b)       # merge neighbouring dir bytes
                else:
                    out.append((kind, label, HEADER_LEN + a, HEADER_LEN + b))
            data0, data_off = HEADER_LEN + rel, 0
        else:
            out.append(("dir", "dir (damaged)", HEADER_LEN, body_end))
            data0 = body_end
        lens[1] = max(0, body_end - data0)
    else:
        lens[seq] = max(0, body_end - HEADER_LEN)
        if entries is not None and all(k in lens for k in range(1, seq)):
            data_off = sum(lens[k] for k in range(1, seq))
    if data0 < body_end:
        if entries is None or data_off is None:
            out.append(("data", "data", data0, body_end))
        else:
            pos, off = data0, 0
            for name, size in entries:
                a, b = max(off, data_off), min(off + size, data_off + (body_end - data0))
                if size and a < b:
                    first, last = off >= data_off, off + size <= data_off + (body_end - data0)
                    label = f"file: {name.rsplit('/', 1)[-1]}"
                    label = ("◂ " if not first else "") + label + (" ▸" if not last else "")
                    out.append(("file", label, data0 + (a - data_off), data0 + (b - data_off)))
                off += size
            tail = data0 + max(0, min(sum(sz for _n, sz in entries) - data_off, body_end - data0))
            if tail < body_end:
                out.append(("data", "data", tail, body_end))
    if crc:
        out.append(("crc", "crc", body_end, end))
    out = [Section(k, lab, 8 * a, 8 * b) for k, lab, a, b in out if b > a]
    if total_bits > 8 * end:
        out.append(Section("pad", "padding", 8 * end, total_bits))
    return out


_OFFSETS = sorted(((dx, dy, ds) for dx in (0, -0.12, 0.12, -0.25, 0.25, -0.38, 0.38)
                   for dy in (0, -0.12, 0.12) for ds in (0, -0.012, 0.012)),
                  key=lambda t: abs(t[0]) + abs(t[1]) + 10 * abs(t[2]))



def _checksum_repair(q, bits0, ok0, n, k0, length, topk=5, max_groups=160):
    """Last resort when parity-repair leaves a wrong checksum (ink spread can make the single
    least-certain dibit of a failing parity group the wrong one). Every failing parity group may be
    fixed by flipping its parity bit or one of its dibits; the strip checksum (ones'-complement sum, so
    a flipped bit changes it by +-2^b mod 255) decides which combination is consistent, and among
    those the one overriding the least evidence wins. Returns the payload or None."""
    J, conf = 4 * n + 2, np.abs(q)
    d0 = bits0[:, 1:-1]
    groups = []
    for r in np.flatnonzero(~ok0):
        row, dd = bits0[r], bits0[r, 1:-1]
        for side in (0, 1):
            if side == 0:
                bad = row[0] != (dd[1::2].sum() & 1)
                cand = [0] + [1 + c for c in range(1, 4 * n, 2)]
            else:
                bad = row[-1] != (dd[0::2].sum() & 1)
                cand = [J - 1] + [1 + c for c in range(0, 4 * n, 2)]
            if not bad:
                continue
            pb = cand[0]
            cand = sorted(cand, key=lambda i: conf[r, i])[:topk]
            if pb not in cand:
                cand.append(pb)
            opts = []
            for i in cand:
                delta = 0
                if i not in (0, J - 1) and r >= k0:
                    byte, b = divmod((r - k0) * 4 * n + (i - 1), 8)[0], ((r - k0) * 4 * n + (i - 1)) % 8
                    if 5 <= byte < 5 + length:
                        delta = ((1 if bits0[r, i] == 0 else -1) * (1 << b)) % 255
                opts.append((float(conf[r, i]), delta, (int(r), int(i))))
            groups.append(opts)
    if not groups or len(groups) > max_groups:
        return None
    st = to_bytes(d0[k0:].ravel())[:5 + length]
    s = 0
    for b in st[6:]:
        s = ((s & 0xFF) + b + (s >> 8)) & 0x1FF
    res = ((s & 0xFF) + (s >> 8) + st[5]) % 255
    dp = {res: (0.0, [])}
    for opts in groups:
        nd = {}
        for rs, (cost, ch) in dp.items():
            for c, dl, pos in opts:
                r2, c2 = (rs + dl) % 255, cost + c
                if r2 not in nd or c2 < nd[r2][0]:
                    nd[r2] = (c2, ch + [pos])
        dp = nd
    best = dp.get(1)                         # a valid strip has (sum + checksum byte) == 256 == 1 (mod 255)
    if best is None or best[0] > 0.5 * len(groups):
        return None
    fixed = bits0.copy()
    for r, i in best[1]:
        fixed[r, i] ^= 1
    p = to_bytes(fixed[:, 1:-1][k0:].ravel())[:5 + length]
    return p if (len(p) == 5 + length and checksum(p[6:]) == p[5]) else None

def _make_trace(g, pad, n, nrows, k0, rowA, rowp, base_dx, topL, botL, topR, botR, xl_ref, xr_ref, hs_poly,
                state, payload):
    """Pack what the decoder measured into a StripTrace (coordinates converted to the pixels of a cropped,
    possibly down-scaled copy of `g`, which is what the GUI draws)."""
    J = 4 * n + 2
    xb = rowA[:, None] + (np.concatenate([base_dx, base_dx[:, -1:]], 1) + 5 + 2 * np.arange(J + 1)[None, :]) \
        * rowp[:, None]
    ys_all = np.concatenate([topL, botL, topR, botR] + [np.array([p[1] for p in hs_poly])])
    xs_all = np.concatenate([xb.ravel(), np.array([p[0] for p in hs_poly])])
    H, W = g.shape
    x0 = int(max(0, math.floor(xs_all.min() - pad - 14)))
    x1 = int(min(W, math.ceil(xs_all.max() - pad + 14)))
    y0 = int(max(0, math.floor(ys_all.min() - pad - 14)))
    y1 = int(min(H, math.ceil(ys_all.max() - pad + 14)))
    crop = np.clip(g[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    f = 1.0 / max(1, int(float(np.median(rowp)) // 3))            # keep >= 3 px per cell on screen
    if f < 1.0:
        im = Image.fromarray(crop).resize((max(1, round(crop.shape[1] * f)), max(1, round(crop.shape[0] * f))),
                                          Image.BOX)
        f = im.size[0] / crop.shape[1]
        crop = np.asarray(im)

    def X(v):
        return ((np.asarray(v, np.float64) - pad - x0) * f).astype(np.float32)

    def Y(v):
        return ((np.asarray(v, np.float64) - pad - y0) * f).astype(np.float32)

    hs = [(float(X(x)), float(Y(y))) for x, y in hs_poly]
    return StripTrace(crop, n, nrows, k0, X(xb), Y(topL), Y(botL), Y(topR), Y(botR), X(xl_ref), X(xr_ref),
                      state, hs, payload, (nrows - k0) * 4 * n)


def _decode_upright(gray, refine=True, extra_rows=0, trace=False, raw_on_checksum_error=False):
    """Decode one strip from an (almost) upright greyscale array. Raises StripDecodeError.
    trace=True attaches a StripTrace (what was read where) to the result for the live view."""
    g = np.asarray(gray, np.float32)
    t = _otsu(g)
    hi, lo = g[g > t], g[g <= t]
    if hi.size < 50 or lo.size < 50:
        raise StripDecodeError("no ink / no paper in image")
    wm, bm = float(hi.mean()), float(lo.mean())
    if wm - bm < 25:
        raise StripDecodeError("contrast too low")
    nrm = np.pad((g - bm) / (wm - bm), 12, constant_values=1.0)
    box = _Box(nrm)
    ink = nrm < 0.5

    # ---- locate the strip -------------------------------------------------------------
    cellest = _cell_estimate(ink)
    if cellest < 2:
        raise StripDecodeError("cannot estimate cell size")
    bridge = int(5 * cellest)
    rowprof = ink.sum(1)
    if rowprof.max() == 0:
        raise StripDecodeError("empty")
    ry = _longest_run(rowprof > 0.12 * np.percentile(rowprof[rowprof > 0], 90), bridge)
    ys, ye = ry
    colprof = ink[ys:ye].sum(0)
    rx = _longest_run(colprof > 0.12 * np.percentile(colprof[colprof > 0], 90), bridge)
    xs, xe = rx
    H = ye - ys
    if H < 12 or xe - xs < 20:
        raise StripDecodeError("strip too small")

    # start bar: leftmost run of columns that are ink in (almost) every row
    cp = ink[ys:ye, xs:min(xe, xs + int(12 * cellest) + 8)].sum(0)
    bar = None
    for frac in (0.85, 0.65, 0.45):
        r = _runs(cp >= frac * H)
        if r:
            bar = r[0]
            break
    if bar is None:
        raise StripDecodeError("start bar not found")
    # the strip's true vertical extent is the run of rows in which the start bar is inked: text
    # printed just above/below the strip (labels, captions) must not be mistaken for its top
    b0c, b1c = xs + bar[0], xs + bar[1]
    bw_ = max(2, b1c - b0c)
    inner = ink[:, max(0, b0c - bw_ // 2): b1c + bw_ // 2]   # bar +- half its width: tolerates curl/tilt
    vr = _longest_run(inner.mean(1) > 0.35, int(2 * cellest) + 1)
    if vr is None or vr[1] - vr[0] < 12:
        raise StripDecodeError("start bar not found")
    ys, ye = int(vr[0]), int(vr[1])
    H = ye - ys

    # sub-pixel bar edges from the grey-level column profile of the TOP band only (residual tilt
    # has not accumulated there; binary widths are too coarse at 4 px/cell)
    c0 = max(0, xs - 3)
    c1 = min(nrm.shape[1], xs + bar[1] + int(2 * cellest) + 6)
    top = min(ye, ys + max(8, int(30 * cellest)))
    m = nrm[ys:top, c0:c1].mean(0)

    def cross(i, falling):
        a, b = m[i - 1], m[i]
        return c0 + (i - 1) + 0.5 + (a - 0.5) / (a - b + 1e-12) if falling else \
            c0 + (i - 1) + 0.5 + (0.5 - a) / (b - a + 1e-12)

    fi = np.flatnonzero((m[:-1] >= 0.5) & (m[1:] < 0.5))
    if fi.size == 0 or fi[0] + 1 >= len(m):
        raise StripDecodeError("start bar not found")
    xl = cross(fi[0] + 1, True)
    ri = np.flatnonzero((m[:-1] < 0.5) & (m[1:] >= 0.5))
    ri = ri[ri > fi[0]]
    if ri.size == 0:
        raise StripDecodeError("start bar not found")
    xr_ = cross(ri[0] + 1, False)
    A0 = float(xl)
    p0 = max(1.5, (xr_ - xl) / 2.0)

    # ---- start-bar edge per pixel row ----------------------------------------------------
    yy = np.arange(ys, ye) + 0.5
    A_raw = _track_edge(box, yy, A0, -1, max(2.5, 1.5 * p0))
    if np.isfinite(A_raw).mean() < 0.6:
        raise StripDecodeError("start bar edge lost")
    A = _smooth(A_raw, 9, 9)
    if refine:                      # measure residual tilt from the bar edge and re-rotate once
        okm = np.isfinite(A_raw)
        slope = np.polyfit(yy[okm], A_raw[okm], 1)[0]
        phi = -math.degrees(math.atan(slope))
        if abs(phi) > 0.012:
            return _decode_upright(_rotate(g, phi, wm), refine=False, extra_rows=extra_rows, trace=trace, raw_on_checksum_error=raw_on_checksum_error)

    def Aat(y):
        return np.interp(y, yy, A)

    # ---- first row boundary (end of horizontal sync) ----------------------------------------
    def dL_signal(pp):
        x3, x4 = A + 3.5 * pp, A + 4.5 * pp
        hw = 0.3 * pp
        v3 = box.mean(x3 - hw, yy - 0.5, x3 + hw, yy + 0.5)
        v4 = box.mean(x4 - hw, yy - 0.5, x4 + hw, yy + 0.5)
        return v4 - v3

    # End of the horizontal-sync band, found WITHOUT knowing the cell pitch (which is still only a
    # rough estimate here): every pixel row of the band is identical, so the band ends where a row
    # stops correlating with the rows at the very top of the strip.
    lim = min(H // 2, 600)
    if lim < 10:
        raise StripDecodeError("horizontal sync not found")
    yl = np.arange(ys, ys + lim) + 0.5
    # only the left ~11 cells (start bar, gap, wide block): there a slanted band edge moves < 1 px
    xsm = np.interp(yl, yy, A)[:, None] + np.arange(-1.0, 11.0 * p0, 1.0)[None, :]
    # rows are aligned on the tracked bar edge first, so shear / residual tilt cannot decorrelate them
    blk = box.mean(xsm - 0.5, yl[:, None] - 0.5, xsm + 0.5, yl[:, None] + 0.5)
    ref = blk[1:4].mean(0)
    ref = ref - ref.mean()
    rz = blk - blk.mean(1, keepdims=True)
    corr = (rz @ ref) / (np.linalg.norm(rz, axis=1) * np.linalg.norm(ref) + 1e-9)
    corr = np.convolve(corr, np.ones(3) / 3, mode="same")
    drop = np.flatnonzero(corr[4:] < 0.8)
    if drop.size == 0:
        raise StripDecodeError("horizontal sync not found")
    hs_h = float(drop[0] + 4)
    b0 = ys + hs_h
    if hs_h < 5:
        raise StripDecodeError("horizontal sync not found")

    # ---- row slant (paper shear / feed skew) -------------------------------------------------
    # The strip's TOP edge is unique (the row pattern itself is periodic) and independent of the
    # slant direction: compare where ink first appears in a window at the left-hand end with one at
    # the right-hand end. Only ink presence matters, so the rough pitch is good enough here.
    Wpx = float(xe - A0)
    up = min(ys, int(0.04 * Wpx) + 3)                      # supports ~2.3 deg; stays inside label clearance
    yl2 = np.arange(ys - up, ys + lim) + 0.5
    Ay2 = np.interp(yl2, yy, A)[:, None]

    def top_edge(urel):
        xw = Ay2 + urel[None, :]
        m = box.mean(xw - 0.5, yl2[:, None] - 0.5, xw + 0.5, yl2[:, None] + 0.5).mean(1)
        i = np.flatnonzero(m < 0.75)
        if i.size == 0 or i[0] == 0:
            return None
        k = i[0]
        return float(yl2[k - 1] + (m[k - 1] - 0.75) / (m[k - 1] - m[k] + 1e-12))

    tl = top_edge(np.arange(-1.0, 11.0 * p0, 1.0))
    tr = top_edge(Wpx + np.arange(-13.0 * p0, -2.0 * p0, 1.0))
    slope = (tr - tl) / max(1.0, Wpx - 12.5 * p0) if (tl is not None and tr is not None) else 0.0
    if abs(slope) * Wpx > 0.4 * lim:
        slope = 0.0

    # ---- horizontal sync -> nibbles and cell pitch -------------------------------------------
    band = np.arange(ys + 0.2 * hs_h, ys + 0.8 * hs_h)
    band = band[band + 0.5 < b0] if band.size else band
    if band.size == 0:
        band = np.array([ys + hs_h / 2.0])
    u = np.arange(-3.0, (xe - xs) + 3.0, 0.5)
    yb = band + 0.5
    xs_ = np.interp(yb, yy, A)[:, None] + u[None, :]
    ys_ = yb[:, None] + slope * u[None, :]                   # sample along the slanted rows
    prof = box.mean(xs_ - 0.5, ys_ - 0.5, xs_ + 0.5, ys_ + 0.5).mean(0)
    edges = []
    for s_, e_ in _runs(prof < 0.5):
        if s_ == 0 or e_ >= len(u):
            continue
        for i, kind in ((s_, "s"), (e_, "e")):
            a_, b_ = prof[i - 1], prof[i]
            edges.append(u[i - 1] + 0.5 * (a_ - 0.5) / (a_ - b_ + 1e-12))
    R = len(edges) // 2
    if len(edges) % 2 or R < 4 or R % 2:
        raise StripDecodeError(f"horizontal sync unreadable ({len(edges)} edges)")
    n = (R + 4) // 2
    if not MIN_NIBBLES <= n <= 16:
        raise StripDecodeError(f"nibble count {n} out of range")
    hc = hsync_cells(n)
    tpl = []
    for s_, e_ in _runs(hc):
        tpl += [s_, e_]
    tpl = np.array(tpl, float)
    meas = np.array(edges)
    sl, ic = np.polyfit(tpl, meas, 1)
    rms = float(np.sqrt(np.mean((meas - (ic + sl * tpl)) ** 2))) / sl
    if rms > 0.55:
        raise StripDecodeError(f"horizontal sync does not match a {n}-nibble template (rms {rms:.2f} cells)")
    p0 = float(sl)
    w = 8 * n + 14
    delta0 = slope * (w - 4.5) * p0       # slant between the two row-clock columns (left cell 4, right rack)
    # ---- pitch per row from rack edge ------------------------------------------------------------
    dL = dL_signal(p0)
    amp = np.percentile(dL, 90) - np.percentile(dL, 10)
    thrL = 0.5 * (np.percentile(dL, 90) + np.percentile(dL, 10))
    cL = _regularize(_crossings(yy, dL, thrL, 0.2 * amp))
    if len(cL) < 3:
        raise StripDecodeError("no row clock (checkerboard) found")
    b0 = cL[0]
    sel = yy > b0
    B_raw = np.full(len(yy), np.nan)
    if sel.sum() > 3:
        B_raw[sel] = _track_edge(box, yy[sel], Aat(yy[sel][0]) + (w - 3) * p0, -1, max(2.5, 1.5 * p0))
    notes = []
    if np.isfinite(B_raw[sel]).mean() < 0.5:
        pit = np.full(len(yy), p0)
        notes.append("rack edge lost: constant pitch assumed")
    else:
        pit = _smooth((_smooth(B_raw, 9, 9) - A) / (w - 3), 31, 31)
        pit = np.where(np.abs(pit / p0 - 1) > 0.25, p0, pit)

    def pat(y):
        return np.interp(y, yy, pit)

    # right-hand row clock: rack cell (w-1) is ink on odd rows only. With shear the right-hand end of
    # the last rows lies BELOW the strip's left-hand end, so search that much further down.
    P0 = float(np.median(np.diff(cL))) if len(cL) > 2 else 10.0
    yyR = np.arange(int(ys), min(box.H - 1, int(ye + max(0.0, delta0) + 3 * P0))) + 0.5
    pR = np.interp(yyR, yy, pit)
    xr = np.interp(yyR, yy, A) + (w - 0.5) * pR
    vR = box.mean(xr - 0.3 * pR, yyR - 0.5, xr + 0.3 * pR, yyR + 0.5)
    selR = yyR > b0 + min(0.0, delta0)
    ampR = np.percentile(vR[selR], 90) - np.percentile(vR[selR], 10)
    thrR = 0.5 * (np.percentile(vR[selR], 90) + np.percentile(vR[selR], 10))
    crR = _crossings(yyR[selR], vR[selR], thrR, 0.2 * ampR) if ampR > 0.2 else []
    cR = _regularize(crR)

    if extra_rows:                      # the strip's last row(s) lie beyond the bar run: extend at the measured pitch
        Pt = float(np.median(np.diff(cL[-200:]))) if len(cL) > 3 else P0
        cL = list(cL) + [cL[-1] + Pt * (i + 1) for i in range(extra_rows)]
        ye = int(min(box.H - 1, ye + round(Pt * extra_rows)))
    nrows = len(cL)
    ybot = float(ye)
    last_gap = ybot - cL[-1]
    P_est = float(np.median(np.diff(cL))) if nrows > 2 else last_gap
    if not 0.5 * P_est <= last_gap <= 1.5 * P_est:
        ybot = cL[-1] + P_est
    bL = np.array(cL + [ybot])
    bR = np.full(len(bL), np.nan)
    bR[0] = b0 + delta0
    cRa = np.asarray(cR, float)
    if cRa.size:
        # Per-row nearest match (tolerates a missed or spurious crossing), but the expected slant is
        # not a constant: on a real print/photo it changes along the strip (bowed paper, perspective),
        # so it starts at the value measured from the unique top edge and then follows each accepted
        # match.
        s_prev = delta0
        for k in range(1, nrows):
            tgt = bL[k] + s_prev
            j = int(np.argmin(np.abs(cRa - tgt)))
            if abs(cRa[j] - tgt) < 0.45 * P_est:
                bR[k] = cRa[j]
                s_prev = 0.7 * s_prev + 0.3 * (cRa[j] - bL[k])
    good = np.isfinite(bR[:nrows])
    if good.mean() >= 0.8:
        idx = np.arange(nrows)
        offs = np.interp(idx, idx[good], (bR[:nrows] - bL[:nrows])[good])
        bR[:nrows] = bL[:nrows] + offs
        bR[nrows] = ybot + offs[-1]
    else:
        notes.append("right row clock unreliable: parallel rows assumed")
        bR = bL + delta0
    topL, botL, topR, botR = bL[:-1], bL[1:], bR[:-1], bR[1:]
    cenL, cenR = (topL + botL) / 2, (topR + botR) / 2
    rowh = ((botL - topL) + (botR - topR)) / 2
    cmid = (cenL + cenR) / 2
    rowA, rowp = Aat(cmid), pat(cmid)
    xl_ref, xr_ref = rowA + 4.0 * rowp, rowA + (w - 0.5) * rowp
    J = 4 * n + 2
    jj = np.arange(J)

    base_dx = np.zeros((nrows, J))          # local self-clocking correction, filled in below

    def sample(rows, dx=0.0, dy=0.0, ds=0.0):
        A_, p_ = rowA[rows, None], rowp[rows, None] * (1 + ds)
        xL = A_ + (dx + base_dx[rows]) * p_ + (5 + 2 * jj[None, :] + 0.5) * p_
        xRr = xL + p_
        frac = (xL - xl_ref[rows, None]) / (xr_ref[rows, None] - xl_ref[rows, None])
        yc = cenL[rows, None] + (cenR[rows, None] - cenL[rows, None]) * frac + dy * rowh[rows, None]
        hw_, hh_ = 0.3 * p_, 0.3 * rowh[rows, None]
        vl = box.mean(xL - hw_, yc - hh_, xL + hw_, yc + hh_)
        vr = box.mean(xRr - hw_, yc - hh_, xRr + hw_, yc + hh_)
        return vl - vr

    def parity_ok(bits):
        d = bits[:, 1:-1]
        return (bits[:, 0] == (d[:, 1::2].sum(1) & 1)) & (bits[:, -1] == (d[:, 0::2].sum(1) & 1))

    allrows = np.arange(nrows)
    q = sample(allrows)
    bits = (q > 0).astype(np.uint8)
    ok = parity_ok(bits)
    bad0 = int((~ok).sum())

    # Local self-clocking. Real prints/photos bend the paper, so the cell grid is not a straight
    # line between the start bar and the rack. Every dibit has its own mandatory transition, so for
    # each dibit find the horizontal offset that maximises its contrast, then smooth those offsets
    # over neighbouring dibits and rows (the distortion is smooth) and sample again.
    if True:
        best_state = (q, ok, np.zeros_like(base_dx))
        for it in range(3):
            O = np.linspace(-0.8 if it == 0 else -0.4, 0.8 if it == 0 else 0.4, 17)
            C = np.abs(np.stack([sample(allrows, o) for o in O]))                  # (len(O), R, J)
            cmax = C.max(0)
            wgt = np.maximum(C - 0.85 * cmax[None], 0)                            # plateau centroid, not argmax
            off = (O[:, None, None] * wgt).sum(0) / np.maximum(wgt.sum(0), 1e-9)
            w2 = cmax ** 2
            num, den = np.zeros_like(off), np.zeros_like(off)
            padr, padc = 2, 4
            po = np.pad(off * w2, ((padr, padr), (padc, padc)), mode="edge")
            pw = np.pad(w2, ((padr, padr), (padc, padc)), mode="edge")
            for dr in range(2 * padr + 1):
                for dc in range(2 * padc + 1):
                    num += po[dr:dr + nrows, dc:dc + J]
                    den += pw[dr:dr + nrows, dc:dc + J]
            base_dx[:] = base_dx + num / np.maximum(den, 1e-9)
            q2 = sample(allrows)
            ok2 = parity_ok((q2 > 0).astype(np.uint8))
            if ok2.sum() > best_state[1].sum() or (ok2.sum() == best_state[1].sum() and np.abs(q2).mean() > np.abs(best_state[0]).mean()):
                best_state = (q2, ok2, base_dx.copy())
            else:
                break
        q, ok, bd = best_state
        base_dx[:] = bd
        bits = (q > 0).astype(np.uint8)
    bad0 = int((~ok).sum())

    # repair (maximum likelihood): for every failing row consider (a) flipping the least certain
    # dibit of each failing parity group - what the original reader did - and (b) re-sampling the
    # row at small offsets. Of all parity-valid candidates keep the one that overrides the LEAST
    # nominal evidence (sum of |contrast| of the dibits it changes). Choosing by contrast alone
    # would let a shifted sample "fix" parity by corrupting a different dibit.
    pre_bits, pre_ok, pre_q = bits.copy(), ok.copy(), q.copy()
    fail = np.flatnonzero(~ok)
    if fail.size:
        qn, bn = q[fail], bits[fail].copy()
        conf = np.abs(qn)
        best_cost = np.full(fail.size, np.inf)
        best_bits = bn.copy()
        for fi in range(fail.size):
            row, cost = bn[fi].copy(), 0.0
            d = row[1:-1]
            if row[0] != (d[1::2].sum() & 1):
                cand = np.concatenate([[0], 1 + np.arange(1, 4 * n, 2)])
                i = cand[np.argmin(conf[fi][cand])]
                row[i] ^= 1
                cost += conf[fi][i]
            if row[-1] != (d[0::2].sum() & 1):
                cand = np.concatenate([[J - 1], 1 + np.arange(0, 4 * n, 2)])
                i = cand[np.argmin(conf[fi][cand])]
                row[i] ^= 1
                cost += conf[fi][i]
            best_cost[fi], best_bits[fi] = cost, row
        for off in _OFFSETS[1:]:
            bb = (sample(fail, *off) > 0).astype(np.uint8)
            good = parity_ok(bb)
            cost = (conf * (bb != bn)).sum(1)
            take = good & (cost < best_cost)
            best_cost[take] = cost[take]
            best_bits[take] = bb[take]
        bits[fail] = best_bits
    ok = parity_ok(bits)
    data = bits[:, 1:-1]

    # ---- bytes -------------------------------------------------------------------------------
    first_bytes = np.array([int(to_bytes(data[k, :8])[0]) for k in range(nrows)])
    zeros = np.flatnonzero(first_bytes == 0)
    if zeros.size == 0 or zeros[0] == 0:
        raise StripDecodeError("start of data (00 00 00) not found")
    k0 = int(zeros[0])
    code = int(np.bincount(first_bytes[:k0]).argmax())
    stream = to_bytes(data[k0:].ravel())
    if len(stream) < 6 or stream[:3] != bytes(3):
        raise StripDecodeError("data sync bytes are not 00 00 00")
    length = int.from_bytes(stream[3:5], "little")
    if len(stream) < 5 + length:
        short_rows = -(-(5 + length - len(stream)) // max(1, n // 2))
        if extra_rows == 0 and 1 <= short_rows <= 3 and length < 65000:
            return _decode_upright(gray, refine=refine, extra_rows=short_rows, trace=trace, raw_on_checksum_error=raw_on_checksum_error)
        raise StripDecodeError(f"strip truncated: needs {5 + length} bytes, read {len(stream)}")
    payload = stream[:5 + length]
    if checksum(payload[6:]) != payload[5]:
        alt = _checksum_repair(pre_q, pre_bits, pre_ok, n, k0, length)
        if alt is None:
            # Raw mode deliberately preserves the first-pass bytes even when the
            # historical checksum does not match. No guessed/corrected bytes are substituted.
            if raw_on_checksum_error:
                notes.append(f"RAW DUMP: checksum mismatch (stored={payload[5]:02X}, calculated={checksum(payload[6:]):02X}); original bytes preserved")
            else:
                raise StripDecodeError(f"checksum mismatch ({int((~ok).sum())} parity-failed rows)")
        else:
            payload = alt
            notes.append("checksum-guided repair")
    tr = None
    if trace:
        state = np.zeros((nrows, J), np.uint8)
        state[~pre_ok] = ST_REPAIRED                    # parity failed at first sampling, fixed by repair
        state[~ok] = ST_BAD
        last = min(nrows - 1, k0 + (8 * len(payload) - 1) // (4 * n))
        state[k0:last + 1][~ok[k0:last + 1]] = ST_REPAIRED       # inside the payload the checksum has confirmed it
        xa, wpx = float(A[0]), w * float(rowp[0])
        hs_poly = [(xa, float(ys)), (xa + wpx, float(ys) + slope * wpx),
                   (xa + wpx, float(bR[0])), (xa, float(bL[0]))]
        tr = _make_trace(g, 12, n, nrows, k0, rowA, rowp, base_dx, topL, botL, topR, botR, xl_ref, xr_ref,
                         hs_poly, state, bytes(payload))
        tr.set_sections({})
    return StripRead(payload, n, nrows, bad0, int((~ok).sum()), code, float(np.median(rowp)),
                     float(np.median(rowh)), notes, tr)


# --------------------------------------------------------------------------------------
# strip finding / orientation / top-level decode
# --------------------------------------------------------------------------------------
def _split_page(gr):
    """Segment an upright greyscale page into candidate strip crops."""
    t = _otsu(gr)
    ink = gr < t
    cellest = _cell_estimate(ink)
    if cellest < 2:
        return []
    gap = max(3, int(6 * cellest))
    col = ink.sum(0)
    if col.max() == 0:
        return []
    mask = col > 0.1 * np.percentile(col[col > 0], 90)
    segs, cur = [], None
    for s, e in _runs(mask):
        if cur and s - cur[1] <= gap:
            cur[1] = e
        else:
            if cur:
                segs.append(cur)
            cur = [s, e]
    if cur:
        segs.append(cur)
    crops = []
    for xs, xe in segs:
        if xe - xs < 12 * cellest:
            continue
        sub = ink[:, xs:xe]
        row = sub.sum(1)
        m2 = row > 0.1 * np.percentile(row[row > 0], 90)
        prev = None
        for s, e in _runs(m2):
            if prev and s - prev[1] <= gap:
                prev[1] = e
            else:
                if prev and prev[1] - prev[0] >= 12 * cellest:
                    crops.append((xs, xe, prev[0], prev[1]))
                prev = [s, e]
        if prev and prev[1] - prev[0] >= 12 * cellest:
            crops.append((xs, xe, prev[0], prev[1]))
    return crops


def _stage(e):
    m = str(e)
    return 3 if ("checksum" in m or "truncated" in m or "data sync" in m or "start of data" in m) else \
        2 if ("row clock" in m or "horizontal sync" in m or "nibble" in m) else 1


def _unbow(g, blk=150, deg=6):
    """Straighten a slow lateral bow of a long strip (scanner feed / paper curl) that a single
    global tilt correction cannot remove. `g` is an upright strip (start bar on the left).
    Returns the straightened float32 array, or None if the bar cannot be followed."""
    import cv2
    g = np.asarray(g, np.float32)
    H, W = g.shape
    if H < 4 * blk:
        return None
    ink = g < _otsu(g)
    ys_, cx_ = [], []
    for y0 in range(0, H - blk, blk // 2):
        cp = ink[y0:y0 + blk, :max(8, int(W * 0.25))].mean(0)
        idx = np.flatnonzero(cp > 0.8)
        if idx.size == 0:
            continue
        run = [idx[0]]
        for i in idx[1:]:
            if i != run[-1] + 1:
                break
            run.append(i)
        ys_.append(y0 + blk / 2.0)
        cx_.append(float(np.mean(run)))
    if len(ys_) < deg + 3:
        return None
    ys_, cx_ = np.array(ys_), np.array(cx_)
    keep = np.ones(len(ys_), bool)
    for _ in range(4):
        p = np.polyfit(ys_[keep], cx_[keep], deg)
        r = cx_ - np.polyval(p, ys_)
        sd = max(1.0, 1.4826 * float(np.median(np.abs(r[keep]))))
        keep = np.abs(r) < 3 * sd
        if keep.sum() < deg + 3:
            return None
    yy = np.arange(H)
    shift = np.polyval(p, yy) - np.polyval(p, H / 2.0)
    if np.abs(shift).max() < 1.0:
        return None
    mapx = (np.arange(W)[None, :] + shift[:, None]).astype(np.float32)
    mapy = np.repeat(yy[:, None], W, 1).astype(np.float32)
    return cv2.remap(g, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _try_orientations(crop, order=(0, 180, 90, 270), trace=False, raw_on_checksum_error=False):
    best = None
    for rot in order:
        c = np.rot90(crop, rot // 90) if rot else crop
        try:
            return _decode_upright(np.ascontiguousarray(c), trace=trace, raw_on_checksum_error=raw_on_checksum_error)
        except StripDecodeError as e:
            err = e
        except (IndexError, ValueError, FloatingPointError) as e:     # malformed geometry
            err = StripDecodeError(f"internal: {e}")
        try:                                  # long strips: retry with the lateral bow removed
            cu = _unbow(c)
            if cu is not None:
                return _decode_upright(np.ascontiguousarray(cu), trace=trace, raw_on_checksum_error=raw_on_checksum_error)
        except (StripDecodeError, IndexError, ValueError, FloatingPointError, ImportError):
            pass
        if best is None or _stage(err) > _stage(best):
            best = err
    raise best or StripDecodeError("no strip")


def _rotate8(g8, deg, fill):
    """Rotate a uint8 page (kept 8-bit: an A4 scan at 600 dpi is 35 Mpx)."""
    if abs(deg) < 5e-3:
        return g8
    im = Image.fromarray(np.ascontiguousarray(g8)).rotate(deg, resample=Image.BICUBIC, expand=True,
                                                          fillcolor=int(fill))
    return np.asarray(im)


def _upright_page(img):
    """Greyscale page, padded and rotated upright (tilt removed)."""
    g = np.asarray(img.convert("L"))
    sub = g[:: max(1, g.shape[0] // 500), :: max(1, g.shape[1] // 500)]
    white = int(np.percentile(sub, 95))
    g = np.pad(g, 8, constant_values=white)
    return _rotate8(g, estimate_tilt(g), white)


def _page_crops(gr):
    """(rotation, [crop boxes]) of the first page rotation (0 / 90) that holds strip-like objects."""
    for page_rot in (0, 90):
        gp = np.rot90(gr) if page_rot else gr
        crops = _split_page(gp)
        if crops:
            return page_rot, crops
    return 0, []


def count_strips(img):
    """How many strips a page appears to hold (segmentation only, nothing is decoded) - used to build
    the progress map before decoding. A page without recognisable strips counts as 1: the decoder
    still tries the whole image."""
    try:
        return max(1, len(_page_crops(_upright_page(img))[1]))
    except (StripError, ValueError, IndexError):
        return 1


def decode_image(img, trace=False, step=None, raw_on_checksum_error=False):
    """Decode every strip found in a PIL image: one strip, or a whole scanned page with many
    strips (any mix of columns / stacked strips; page or single strips may be rotated).
    trace=True: every StripRead carries a StripTrace for the live view.
    step(k) is called before the k-th (0-based) strip of the page is attempted."""
    gr = _upright_page(img)
    reads, last_err = [], None
    for page_rot in (0, 90):
        gp = np.rot90(gr) if page_rot else gr
        for k, (xs, xe, ys, ye) in enumerate(_split_page(gp)):
            if step is not None:
                step(k)
            m = 6
            crop = gp[max(0, ys - m):ye + m, max(0, xs - m):xe + m].astype(np.float32)
            try:
                reads.append(_try_orientations(crop, trace=trace, raw_on_checksum_error=raw_on_checksum_error))
            except StripDecodeError as e:
                last_err = e
        if reads:
            break
    if not reads:           # segmentation can fail on very damaged strips: try the whole image
        if step is not None:
            step(0)
        try:
            reads.append(_try_orientations(gr.astype(np.float32), trace=trace, raw_on_checksum_error=raw_on_checksum_error))
        except StripDecodeError as e:
            raise last_err or e
    return reads


def _pdf_pages_pymupdf(path):
    """Return a page generator, or None when PyMuPDF is not installed."""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError:
            return None
    return _iter_pymupdf(path, fitz)


def _iter_pymupdf(path, fitz):
    doc = fitz.open(path)
    if getattr(doc, "needs_pass", False):
        raise StripError(f"{path}: the PDF is password protected")
    for i, page in enumerate(doc, 1):
        im = None
        imgs = page.get_images(full=True)
        if len(imgs) == 1:                 # scanner PDFs hold one full-page image: use it untouched
            try:
                im = Image.open(io.BytesIO(doc.extract_image(imgs[0][0])["image"]))
                im.load()
            except Exception:              # noqa: BLE001 - fall back to rendering
                im = None
        if im is None:
            pix = page.get_pixmap(dpi=PDF_RENDER_DPI, colorspace=fitz.csGRAY)
            im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        yield f"{path}[page {i}]", im


def _pdf_pages_pdfium(path):
    """Return a page generator, or None when pypdfium2 is not installed."""
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_raw
    except ImportError:
        return None
    return _iter_pdfium(path, pdfium, pdfium_raw)


def _iter_pdfium(path, pdfium, pdfium_raw):
    try:
        doc = pdfium.PdfDocument(path)
    except Exception as e:                 # noqa: BLE001 - bad file / password
        raise StripError(f"{path}: cannot open PDF ({e})") from None
    for i in range(len(doc)):
        page = doc[i]
        im = None
        try:
            objs = list(page.get_objects())
            imgs = [o for o in objs if o.type == pdfium_raw.FPDF_PAGEOBJ_IMAGE]
            if len(imgs) == 1:             # one full-page scan: use the embedded image untouched
                try:
                    im = imgs[0].get_bitmap(render=False).to_pil()
                    im.load()
                except Exception:          # noqa: BLE001 - fall back to rendering
                    im = None
            if im is None:
                im = page.render(scale=PDF_RENDER_DPI / 72.0, grayscale=True).to_pil()
        finally:
            page.close()
        yield f"{path}[page {i + 1}]", im


def _pdf_pages_pypdf(path):
    """Return a page generator, or None when pypdf is not installed."""
    try:
        import pypdf
    except ImportError:
        return None
    return _iter_pypdf(path, pypdf)


def _iter_pypdf(path, pypdf):
    try:
        reader = pypdf.PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise StripError(f"{path}: the PDF is password protected")
        n = len(reader.pages)
    except StripError:
        raise
    except Exception as e:                 # noqa: BLE001
        raise StripError(f"{path}: cannot open PDF ({e})") from None
    for i in range(n):
        try:
            images = list(reader.pages[i].images)
        except Exception as e:             # noqa: BLE001
            raise StripError(f"{path}[page {i + 1}]: cannot extract the scan ({e})") from None
        if not images:                      # blank / text-only page: nothing to read, go on
            continue
        for k, img in enumerate(images, 1):
            im = img.image
            im.load()
            yield (f"{path}[page {i + 1}]" if len(images) == 1 else f"{path}[page {i + 1}, image {k}]"), im


HEIF_EXTS = (".heic", ".heif")
_heif_ok = None


def _register_heif():
    """Make Pillow able to open HEIC/HEIF (iPhone photos) when 'pillow-heif' is installed."""
    global _heif_ok
    if _heif_ok is None:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _heif_ok = True
        except Exception:                      # noqa: BLE001 - not installed / broken build
            _heif_ok = False
    return _heif_ok


def load_images(path):
    """Yield (label, PIL image) for an image file or for every page of a (multi-page) PDF.
    HEIC / HEIF (needs pillow-heif) is read like any other image.
    PDF backends, first one installed wins: PyMuPDF, pypdfium2 (pip install pypdfium2), pypdf
    (embedded scans only; pages without a scanned image are skipped). A page that is one scanned image is taken at its native resolution,
    any other page is rendered at PDF_RENDER_DPI."""
    ext = os.path.splitext(path)[1].lower()
    if ext != ".pdf":
        heif = _register_heif()
        try:
            im = Image.open(path)
        except OSError as e:
            if ext in HEIF_EXTS and not heif:
                raise StripError(f"{path}: reading HEIC/HEIF images needs the 'pillow-heif' package:  "
                                 "pip install pillow-heif") from None
            raise StripError(f"{path}: cannot open image ({e})") from None
        with im:
            n = getattr(im, "n_frames", 1) if ext in HEIF_EXTS else 1     # HEIC may hold several images
            for k in range(n):
                if n > 1:
                    im.seek(k)
                im.load()
                yield (path if n == 1 else f"{path}[image {k + 1}]"), im.copy()
        return
    for backend in (_pdf_pages_pymupdf, _pdf_pages_pdfium, _pdf_pages_pypdf):
        gen = backend(path)
        if gen is not None:
            yield from gen
            return
    raise StripError("reading PDFs needs a PDF library: pip install pypdfium2   "
                     "(or pymupdf); or export the pages as PNG/TIFF")


def decode_paths(paths, log=None, progress=None, cancelled=None, on_strip=None, raw_dump_dir=None, strict_parity=False):
    """Decode images / PDFs -> list of sequences, each (os_type, [File]); plus messages.
    Strips of one job may be spread over any number of pages and files, in any order.

    log(str)                    called for every message as soon as it is produced
    progress(done, total, text) phase 1: once per file while the strips are counted (total = file count);
                                phase 2: before every strip, total = strips counted in phase 1, so the bar
                                advances one step per strip; `text` is the complete message
    cancelled() -> bool         polled between pages; raises Cancelled when true
    on_strip(event, trace)      live view: event "strip" for every strip as soon as it is read (a StripTrace
                                with its header / title / directory sections), and "update" for strips whose
                                sections became more precise once the whole job was read (e.g. file areas
                                of strips that were read before strip 1)"""
    infos, msgs, found = [], [], 0
    jobs, traces = {}, []
    raw_index = 0

    def save_raw(label, read):
        nonlocal raw_index
        if not raw_dump_dir or not any(n.startswith("RAW DUMP:") for n in read.notes):
            return
        os.makedirs(raw_dump_dir, exist_ok=True)
        raw_index += 1
        stem = f"raw_{raw_index:03d}"
        data = bytes(read.payload)
        report = [
            f"Source: {label}", f"Bytes: {len(data)}",
            f"Nibbles: {read.nibbles}", f"Rows: {read.rows}",
            f"Parity-failed rows: {read.bad_rows}",
            f"Stored checksum: {data[5]:02X}" if len(data) > 5 else "Stored checksum: unavailable",
            f"Calculated checksum: {checksum(data[6:]):02X}" if len(data) > 6 else "Calculated checksum: unavailable",
            "Notes:", *[f"  {n}" for n in read.notes],
            "", "HEX:", data.hex(" "),
        ]
        with open(os.path.join(raw_dump_dir, stem + ".bin"), "wb") as f: f.write(data)
        with open(os.path.join(raw_dump_dir, stem + ".hex"), "w", encoding="ascii") as f: f.write(data.hex(" ") + "\n")
        with open(os.path.join(raw_dump_dir, stem + "_report.txt"), "w", encoding="utf-8") as f: f.write("\n".join(report) + "\n")
        say(f"{label}: raw bytes saved to {os.path.join(raw_dump_dir, stem + '.bin')} ({len(data)} bytes; checksum not validated)")
    log = log or _noop
    progress = progress or _noop

    def say(m):
        msgs.append(m)
        log(m)

    # ---- phase 1: progress map. Every page is segmented (nothing decoded) to count its strips, so the
    # progress bar in phase 2 can advance one step per strip instead of one per file.
    plan = {}                                    # (path, page number) -> expected strips
    for fi, p in enumerate(paths):
        _check(cancelled)
        progress(fi, len(paths), f"Counting strips in {os.path.basename(p)} ({fi + 1}/{len(paths)})…")
        try:
            for pi, (_label, im) in enumerate(load_images(p)):
                _check(cancelled)
                plan[(p, pi)] = count_strips(im)
        except (StripError, OSError):
            pass                                 # reported properly by phase 2
    total = sum(plan.values())
    if total:
        say(f"Found about {total} strip{'s' if total != 1 else ''} on {len(plan)} page{'s' if len(plan) != 1 else ''} "
            f"in {len(paths)} file{'s' if len(paths) != 1 else ''}.")
    base = 0                                     # strips accounted for so far (progress map position)

    # ---- phase 2: decode, following the map
    for fi, p in enumerate(paths):
        _check(cancelled)
        try:
            for pi, (label, im) in enumerate(load_images(p)):
                _check(cancelled)
                expect = plan.get((p, pi))
                if expect is None:               # page the counting pass could not see: extend the map
                    expect = 1
                    total += 1

                def step(k, label=label, expect=expect, base=base):
                    k = min(k, expect - 1)
                    progress(base + k, total, f"Decoding strip {base + k + 1} of {total} · {os.path.basename(label)}")

                step(0)
                try:
                    reads = decode_image(im, trace=on_strip is not None, step=step, raw_on_checksum_error=True)
                except StripError as e:
                    say(f"{label}: no strip decoded ({e})")
                    base += expect
                    continue
                if len(reads) > expect:          # found more than counted: grow the map
                    total += len(reads) - expect
                    expect = len(reads)
                base += expect
                for r in reads:
                    save_raw(label, r)
                    try:
                        info = parse_payload(r.payload, allow_legacy=True)
                    except StripError as e:
                        say(f"{label}: {e}")
                        continue
                    info.raw = r.payload
                    if r.trace is not None:
                        tr = r.trace
                        tr.label = label
                        tr.set_sections(jobs.setdefault(info.strip_id, {}))
                        traces.append((info.strip_id, tr))
                        on_strip("strip", tr)
                    infos.append(info)
                    found += 1
                    say(f"{label}: strip id={info.strip_id.decode('latin-1').strip()!r} "
                        f"seq={info.seq}  {r.nibbles} nibbles, {r.rows} rows, "
                        f"parity-repaired rows {r.bad_rows}" +
                        (" · legacy checksum accepted after strict structure validation" if info.legacy_checksum else ""))
                if len(reads) > 1:
                    say(f"{label}: {len(reads)} strips on this image")
        except (StripError, OSError) as e:
            say(f"{p}: {e}")
    progress(max(total, 1), max(total, 1), "")
    if on_strip is not None:                     # now every strip of every job is known: refine the sections
        for sid, tr in traces:
            if tr.set_sections(jobs[sid]):
                on_strip("update", tr)
    groups = {}
    for i in infos:
        slot = groups.setdefault(i.strip_id, {})
        if i.seq in slot and slot[i.seq].raw != i.raw:
            say(f"warning: id {i.strip_id!r} strip {i.seq} read twice with different content "
                "(two jobs sharing an id, or a bad read); keeping the first")
            continue
        slot.setdefault(i.seq, i)                   # a strip scanned twice collapses
    seqs = []
    for sid, by_seq in groups.items():
        try:
            seqs.append(assemble(list(by_seq.values())))
        except StripError as e:
            have = sorted(by_seq)
            say(f"sequence {sid.decode('latin-1').strip()!r}: {e} (have strips {have})")
    return seqs, msgs


@dataclass
class VerifyRow:
    label: str                 # file name or "file[page n]"
    ok: bool
    strips: int = 0
    bad_rows: list = field(default_factory=list)   # parity-failed rows per strip (before repair)
    message: str = ""


def verify_paths(paths, progress=None, cancelled=None):
    """Check that every page of every image / PDF decodes (checksum + parity)."""
    progress = progress or _noop
    rows = []
    for fi, p in enumerate(paths):
        _check(cancelled)
        progress(fi, len(paths), os.path.basename(p))
        try:
            for label, im in load_images(p):
                _check(cancelled)
                try:
                    reads = decode_image(im, raw_on_checksum_error=True)
                    infos = [parse_payload(r.payload, allow_legacy=True) for r in reads]
                    notes = [n for r in reads for n in r.notes]
                    if any(info.legacy_checksum for info in infos):
                        notes.append("legacy checksum accepted after strict structure validation")
                    rows.append(VerifyRow(label, True, len(reads), [r.bad_rows for r in reads],
                                          "; ".join(notes)))
                except StripError as e:
                    rows.append(VerifyRow(label, False, 0, [], str(e)))
        except (StripError, OSError) as e:
            rows.append(VerifyRow(p, False, 0, [], str(e)))
    progress(len(paths), len(paths), "")
    return rows


def write_decoded(seqs, outdir, log=None):
    """Write decoded sequences below outdir (sub-directories recreated, nothing overwritten).
    Returns [(path, size)]."""
    log = log or _noop
    os.makedirs(outdir, exist_ok=True)
    written = []
    for _os_type, files in seqs:
        for f in files:
            path = _safe_name(f.name, outdir)
            with open(path, "wb") as fh:
                fh.write(f.data)
            written.append((path, len(f.data)))
            log(f"wrote {path} ({len(f.data)} bytes)")
    return written


def _safe_name(name, outdir):
    """Output path for a stored file name. Sub-directories in the name ('dir/sub/file') are
    recreated under outdir; every component is sanitised, '.'/'..'/empty parts are dropped so a
    strip can never write outside outdir, and an existing file is never overwritten."""
    parts = []
    for comp in name.replace("\\", "/").split("/"):
        comp = "".join(c if c.isalnum() or c in "._-" else "_" for c in comp).strip(".")
        if comp:
            parts.append(comp)
    if not parts:
        parts = ["file"]
    folder = os.path.join(outdir, *parts[:-1])
    os.makedirs(folder, exist_ok=True)
    base = parts[-1]
    path, i = os.path.join(folder, base), 1
    stem, ext = os.path.splitext(base)
    while os.path.exists(path):          # never overwrite
        path = os.path.join(folder, f"{stem}_{i}{ext}")
        i += 1
    return path


# --------------------------------------------------------------------------------------
# encode orchestration
# --------------------------------------------------------------------------------------
def encode_files(files, layout: Layout, strip_id="STRIP", max_len_mm=240.0, os_type=0):
    cap = layout.capacity(max_len_mm)
    if cap <= HEADER_LEN + 8:
        raise StripError("max strip length leaves no room for data")
    payloads = build_payloads(files, strip_id, min(cap, 65000), os_type)
    return payloads


def render_strips(payloads, layout: Layout, margin_px=16):
    return [layout.render(p, margin_px) for p in payloads]


def page_size_mm(page):
    if page in PAGES_MM:
        return PAGES_MM[page]
    try:
        pw, ph = (float(v) for v in str(page).lower().split("x"))
        return pw, ph
    except ValueError:
        raise StripError(f"unknown page size {page!r} (A3 A4 A5 B5 Letter Legal or WxH in mm)") from None


LABEL_MM = 5.0


def layout_pages(strips, layout: Layout, page="A4", margin_mm=12.0, gap_mm=5.0, labels=None):
    """Pack strips onto pages at true size. Strips fill a column top to bottom (several short
    strips stack in one column), then the next column, then the next page. Returns PIL '1' pages
    whose pixel size matches the paper at the layout's dpi."""
    from PIL import ImageDraw, ImageFont
    pw, ph = page_size_mm(page)
    mmpx = layout.mm
    W, H = round(pw / mmpx), round(ph / mmpx)
    mg, gp = round(margin_mm / mmpx), round(gap_mm / mmpx)
    lab = round(LABEL_MM / mmpx) if labels else 0
    pages, notes = [], []                  # notes[page] = [(x, y, text, max_width)]
    cur = None
    x = y = colw = 0
    for i, s in enumerate(strips):
        a = np.asarray(s.convert("1"))
        ink = ~a
        rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
        a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        h, w = a.shape
        if h + lab > H - 2 * mg or w > W - 2 * mg:
            raise StripError("strip does not fit on the page; use a smaller --max-length (or --fill)")
        if cur is not None and y + h + lab > H - mg:       # column full -> next column
            x += colw + gp
            y, colw = mg, 0
            if x + w > W - mg:
                cur = None
        if cur is None:
            cur = np.ones((H, W), bool)
            pages.append(cur)
            notes.append([])
            x = y = mg
            colw = 0
        if labels:
            notes[-1].append((x, y, labels[i], w))
        cur[y + lab:y + lab + h, x:x + w] = a
        y += h + lab + gp
        colw = max(colw, w)
    out = []
    for arr, nl in zip(pages, notes):
        im = Image.fromarray(arr)
        if nl:
            d = ImageDraw.Draw(im)
            size = max(8, int(lab * 0.62))
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:
                font = ImageFont.load_default()
            for lx, ly, text, mw in nl:
                while len(text) > 1 and d.textlength(text, font=font) > mw:
                    text = text[:-1]
                d.text((lx, ly + lab // 8), text, fill=0, font=font)
        out.append(im)
    return out


def save_pdf(pages, path, dpi):
    """Ready-to-print PDF: one 1-bit (CCITT G4) image per page at its native resolution, page size
    = pixels / dpi, so a viewer's 'actual size' prints every bit at its designed size."""
    pages[0].save(path, "PDF", resolution=float(dpi), save_all=True, append_images=pages[1:])


def to_text(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") + b"\x1a"


# --------------------------------------------------------------------------------------
# scan simulator (distortion test bench)
# --------------------------------------------------------------------------------------
def _gauss_kernel(sigma):
    if sigma < 0.05:
        return np.array([1.0])
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def _blur_axis(a, sigma, axis):
    k = _gauss_kernel(sigma)
    if len(k) == 1:
        return a
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(a, pad, mode="edge")
    n = a.shape[axis]
    out = np.zeros_like(a)
    for i, kv in enumerate(k):
        out += kv * (p[:, i:i + n] if axis == 1 else p[i:i + n])
    return out


def _bilinear(a, x, y):
    H, W = a.shape
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    out = np.zeros(x.shape, np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            out += np.where(ok, a[np.clip(yi, 0, H - 1), np.clip(xi, 0, W - 1)], 0) * wx * wy
    return out


def simulate_scan(img, layout=None, *, scale=(1.0, 1.0), angle=0.0, shear=0.0, keystone=0.0,
                  drift=0.0, curl=0.0, dot_gain=0.0, blur=0.6, noise=0.0, jpeg=None, contrast=1.0,
                  gamma=1.0, gradient=0.0, specks=0.0, margin=30, seed=0):
    """Turn an ideal strip bitmap into something like a scan of a paper print.

    scale     (sx, sy) scanner px per printer px (anisotropic allowed)
    angle     degrees of rotation of the paper in the scanner
    shear     degrees of skew (paper feed not perpendicular)
    keystone  perspective: relative width change over the strip length
    drift     row-pitch error, as a fraction of one row (peak), sinusoidal over the length
    curl      sideways wobble in cells (peak), e.g. paper curling near a spine
    dot_gain  ink spread in source pixels (negative = ink loss)
    blur      scanner optics, sigma in OUTPUT pixels
    """
    rng = np.random.default_rng(seed)
    ink = 1.0 - np.asarray(img.convert("L"), np.float32) / 255.0
    Hs, Ws = ink.shape
    cell_px = layout.cell_px if layout else 4
    row_px = layout.row_px if layout else 6
    # dot gain: fractional dilation / erosion
    if dot_gain:
        from PIL import ImageFilter
        im = Image.fromarray((ink * 255).astype(np.uint8))
        steps = int(abs(dot_gain))
        frac = abs(dot_gain) - steps
        f = ImageFilter.MaxFilter if dot_gain > 0 else ImageFilter.MinFilter
        cur = im
        for _ in range(steps):
            cur = cur.filter(f(3))
        nxt = cur.filter(f(3))
        ink = (np.asarray(cur, np.float32) * (1 - frac) + np.asarray(nxt, np.float32) * frac) / 255.0
    sx, sy = scale
    if min(sx, sy) < 1.0:                           # prefilter: scanner integrates over its aperture
        ink = _blur_axis(_blur_axis(ink, 0.45 / sx, 1), 0.45 / sy, 0)
    D, C = drift * row_px, curl * cell_px
    th, sh = math.radians(angle), math.tan(math.radians(shear))
    ca, sa = math.cos(th), math.sin(th)

    def fwd(x, y):                                   # source (centred) -> output (centred)
        yy = y + D * np.sin(math.pi * (y + Hs / 2) / Hs)
        xx = x + C * np.sin(math.pi * (y + Hs / 2) / Hs)
        xx = xx + sh * yy
        xx, yy = xx * sx, yy * sy
        xx = xx / (1 + keystone * (yy / (Hs * sy)))
        return xx * ca - yy * sa, xx * sa + yy * ca

    cx, cy = np.array([-Ws / 2, Ws / 2, -Ws / 2, Ws / 2]), np.array([-Hs / 2, -Hs / 2, Hs / 2, Hs / 2])
    ox, oy = fwd(cx, cy)
    Wo, Ho = int(math.ceil(ox.max() - ox.min())) + 2 * margin, int(math.ceil(oy.max() - oy.min())) + 2 * margin
    ux, uy = np.meshgrid(np.arange(Wo) - Wo / 2 + 0.5, np.arange(Ho) - Ho / 2 + 0.5)
    # inverse
    xr = ux * ca + uy * sa
    yr = -ux * sa + uy * ca
    xr = xr * (1 + keystone * (yr / (Hs * sy)))
    xr, yr = xr / sx, yr / sy
    xr = xr - sh * yr
    y = yr.copy()
    for _ in range(5):
        y = yr - D * np.sin(math.pi * (y + Hs / 2) / Hs)
    x = xr - C * np.sin(math.pi * (y + Hs / 2) / Hs)
    out = _bilinear(ink, (x + (Ws - 1) / 2).astype(np.float32), (y + (Hs - 1) / 2).astype(np.float32))
    if blur > 0:
        out = _blur_axis(_blur_axis(out, blur, 1), blur, 0)
    v = 235.0 - (235.0 - 25.0) * out                 # paper 235, ink 25 (not pure black/white)
    v = 128 + (v - 128) * contrast
    v = 255 * np.clip(v / 255, 0, 1) ** gamma
    if gradient:
        v = v * (1 + gradient * ((np.arange(Wo)[None, :] / Wo - 0.5) * 2 + (np.arange(Ho)[:, None] / Ho - 0.5)) / 2)
    if noise:
        v = v + rng.normal(0, 255 * noise, v.shape)
    if specks:
        k = int(specks * v.size / 1e6)
        py, px = rng.integers(0, Ho, k), rng.integers(0, Wo, k)
        v[py, px] = rng.choice([0, 255], k)
    v = np.clip(v, 0, 255).astype(np.uint8)
    im = Image.fromarray(v)
    if jpeg:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=int(jpeg))
        buf.seek(0)
        im = Image.open(buf).convert("L")
    return im


STRESS_LAYOUTS = [
    dict(nibbles=10, cell_px=4, row_px=6),    # default (0.169 x 0.254 mm @600 dpi)
    dict(nibbles=5, cell_px=8, row_px=14),    # Cauzin STRIPPER-like, odd nibble count
    dict(nibbles=7, cell_px=6, row_px=9),
    dict(nibbles=4, cell_px=5, row_px=8),
    dict(nibbles=12, cell_px=4, row_px=7),
]

STRESS_SCENARIOS = [
    ("clean (identity)", {}),
    ("scale 0.60x", dict(scale=(0.6, 0.6))),
    ("scale 0.75x", dict(scale=(0.75, 0.75))),
    ("scale 0.83x (500 dpi scan of 600 dpi print)", dict(scale=(0.8333, 0.8333))),
    ("scale 1.00x", dict(scale=(1.0, 1.0))),
    ("scale 1.37x", dict(scale=(1.37, 1.37))),
    ("scale 2.00x (1200 dpi scan)", dict(scale=(2.0, 2.0))),
    ("scale 3.17x", dict(scale=(3.17, 3.17))),
    ("anisotropic x1.00 y1.12", dict(scale=(1.0, 1.12))),
    ("anisotropic x0.90 y1.10", dict(scale=(0.9, 1.1))),
    ("anisotropic x1.30 y0.85", dict(scale=(1.3, 0.85))),
    ("rotate +0.5 deg", dict(angle=0.5)),
    ("rotate -1.0 deg", dict(angle=-1.0)),
    ("rotate +2.5 deg", dict(angle=2.5)),
    ("rotate -5 deg", dict(angle=-5.0)),
    ("rotate +10 deg", dict(angle=10.0)),
    ("rotate 90 deg", dict(angle=90.0)),
    ("rotate 180 deg", dict(angle=180.0)),
    ("rotate 270 deg + 1.3 deg", dict(angle=271.3)),
    ("shear 1 deg", dict(shear=1.0)),
    ("keystone 2%", dict(keystone=0.02)),
    ("row-pitch drift 0.4 row", dict(drift=0.4)),
    ("row-pitch drift 0.8 row", dict(drift=0.8)),
    ("curl 1.0 cell", dict(curl=1.0)),
    ("blur 1.0 px", dict(blur=1.0)),
    ("noise 6%", dict(noise=0.06)),
    ("noise 12%", dict(noise=0.12)),
    ("JPEG q40", dict(jpeg=40)),
    ("contrast 45%", dict(contrast=0.45)),
    ("gamma 1.6", dict(gamma=1.6)),
    ("gamma 0.6", dict(gamma=0.6)),
    ("illumination gradient 25%", dict(gradient=0.25)),
    ("dot gain +0.5 px", dict(dot_gain=0.5)),
    ("dot gain -0.5 px (ink loss)", dict(dot_gain=-0.5)),
    ("dust specks (150/Mpx)", dict(specks=150)),
    ("REALISTIC: 0.8 deg, x0.83/y0.86, blur, noise, JPEG, gain, drift, gradient",
     dict(angle=0.8, scale=(0.83, 0.86), blur=0.8, noise=0.05, jpeg=70, dot_gain=0.4,
          drift=0.3, gradient=0.15, keystone=0.004, shear=0.2)),
    ("HARSH: 3 deg, x0.7/y0.75, blur 1, noise 8%, JPEG 50, drift 0.5, curl 0.8",
     dict(angle=3.0, scale=(0.7, 0.75), blur=1.0, noise=0.08, jpeg=50, drift=0.5, curl=0.8,
          dot_gain=0.3, gradient=0.2)),
]


def _random_files(rng, max_size=1400):
    size = int(min(rng.integers(120, 1400), max_size))
    kind = rng.integers(0, 4)
    if kind == 0:
        data = bytes(rng.integers(0, 256, size, dtype=np.uint8))
    elif kind == 1:
        data = bytes(size)                                   # all zero (worst case for clocking)
    elif kind == 2:
        data = b"\xff" * size
    else:
        data = (b"The quick brown fox jumps over the lazy dog. " * 60)[:size]
    return [File("T%03d.BIN" % rng.integers(0, 999), data)]


def run_stress(trials=5, seed=7, quick=False, oracle=True, only=None, out=print):
    rng = np.random.default_rng(seed)
    scenarios = [s for s in STRESS_SCENARIOS if (only is None or only.lower() in s[0].lower())]
    if quick:
        scenarios = [s for i, s in enumerate(scenarios) if i % 2 == 0 or s[0].startswith(("REAL", "HARSH"))]
        trials = min(trials, 3)
    out(f"{'scenario':<78} {'ok':>6}  {'avg px/cell':>11}  {'repairs':>7}")
    tot_ok = tot = 0
    results = []
    for name, par in scenarios:
        ok = 0
        pxc = []
        repairs = 0
        fails = []
        for t in range(trials):
            lay = Layout(**STRESS_LAYOUTS[(t + len(results)) % len(STRESS_LAYOUTS)])
            files = _random_files(rng, lay.capacity(240) - 60)
            payloads = encode_files(files, lay, "TESTID", 240)
            img = lay.render(payloads[0])
            sc = simulate_scan(img, lay, seed=int(rng.integers(1 << 30)), **par)
            pxc.append(lay.cell_px * (par.get("scale", (1, 1))[0]))
            try:
                reads = decode_image(sc)
                good = False
                for r in reads:
                    _, got = assemble([parse_payload(r.payload)])
                    good |= got[0].data == files[0].data and got[0].name == files[0].name
                    repairs += r.bad_rows
                ok += good
                if not good:
                    fails.append("wrong data")
            except StripError as e:
                fails.append(str(e)[:50])
        tot_ok += ok
        tot += trials
        results.append((name, ok, trials))
        out(f"{name:<78} {ok:>2}/{trials:<3}  {np.mean(pxc):>11.2f}  {repairs:>7}" + (f"   <- {fails[0]}" if fails else ""))
    out(f"\nTOTAL {tot_ok}/{tot} strips decoded byte-exactly")
    return results, tot_ok, tot


def run_pagetest(out=print):
    """Multi-strip pages: clean and scanned, packed in stacked columns, with labels, through PDF."""
    rng = np.random.default_rng(21)
    lay = Layout(10, 300, 2, 3)                       # 300 dpi page, same physical 0.169x0.254 mm bit
    files = [File("A.BIN", bytes(rng.integers(0, 256, 9000, dtype=np.uint8))),
             File("B.TXT", bytes(rng.integers(0, 256, 2500, dtype=np.uint8)))]
    pls = encode_files(files, lay, "PAGE01", 70)
    want = [p for p in pls]
    pages = layout_pages(render_strips(pls, lay, 0), lay, "A5", 10, 5, [f"PAGE01 {i + 1}/{len(pls)}" for i in range(len(pls))])
    bad = 0

    def check(name, imgs):
        nonlocal bad
        got = []
        for im in imgs:
            got += [r.payload for r in decode_image(im)]
        good = sorted(got) == sorted(want)
        bad += not good
        out(f"  {'ok  ' if good else 'FAIL'} {name}: {len(got)}/{len(want)} strips on {len(imgs)} page(s)")

    check("clean pages (labels, stacked columns)", pages)
    sc = [simulate_scan(p, lay, scale=(1.6, 1.6), angle=-1.1, blur=0.7, noise=0.04, jpeg=70, dot_gain=0.3,
                        gradient=0.15, drift=0.2, margin=50, seed=i) for i, p in enumerate(pages)]
    check("scanned pages (tilt, 1.6x, JPEG, noise)", sc)
    check("clean pages rotated 90 deg", [p.rotate(90, expand=True) for p in pages])
    check("clean pages rotated 180 deg", [p.rotate(180) for p in pages])
    try:
        import tempfile
        import pymupdf  # noqa: F401
        with tempfile.TemporaryDirectory() as td:
            fn = os.path.join(td, "t.pdf")
            save_pdf(pages, fn, lay.dpi)
            got = []
            for lab, im in load_images(fn):
                got += [r.payload for r in decode_image(im)]
            good = sorted(got) == sorted(want)
            bad += not good
            out(f"  {'ok  ' if good else 'FAIL'} PDF round trip: {len(got)}/{len(want)} strips")
    except ImportError:
        out("  (PyMuPDF not installed: PDF input test skipped)")
    return bad


def run_selfcheck(out=print):
    """Generator validity: every layout renders a strip that passes the strict structural check
    and whose pixel-exact decode returns the original bytes."""
    rng = np.random.default_rng(3)
    bad = 0
    for cfg in STRESS_LAYOUTS + [dict(nibbles=6, cell_px=3, row_px=5), dict(nibbles=9, cell_px=7, row_px=10)]:
        lay = Layout(**cfg)
        for _ in range(3):
            files = _random_files(rng, lay.capacity(240) - 60)
            pl = encode_files(files, lay, "SELF", 240)[0]
            img = lay.render(pl)
            try:
                info = verify_strip_image(img, lay)
                r = decode_image(img)[0]
                assert r.payload == pl and r.bad_rows == 0
                out(f"  ok  {cfg}  {len(pl)} B  {img.size[0]}x{img.size[1]} px")
            except (StripError, AssertionError) as e:
                bad += 1
                out(f"  FAIL {cfg}: {e}")
    # the validator must actually catch corruption (otherwise 'valid' means nothing)
    lay = Layout()
    pl = encode_files([File("N.BIN", bytes(range(200)))], lay, "NEG", 240)[0]
    good_img = lay.render(pl)
    a = np.asarray(good_img.convert("1")).copy()
    m = 16
    def hit(name, mutate):
        b = a.copy()
        mutate(b)
        try:
            verify_strip_image(Image.fromarray(b), lay)
            out(f"  FAIL validator missed: {name}")
            return 1
        except StripError:
            out(f"  ok  validator catches: {name}")
            return 0
    r0 = m + lay.hsync_px + 20 * lay.row_px                       # a data row
    cx = m + 12 * lay.cell_px
    bad += hit("flipped data dibit (parity)", lambda b: b.__setitem__((slice(r0, r0 + lay.row_px), slice(cx, cx + lay.cell_px)), ~b[r0:r0 + lay.row_px, cx:cx + lay.cell_px]))
    bad += hit("start bar cell removed", lambda b: b.__setitem__((slice(r0, r0 + lay.row_px), slice(m, m + lay.cell_px)), True))
    bad += hit("checkerboard not flipping", lambda b: b.__setitem__((slice(r0, r0 + lay.row_px), slice(m + 3 * lay.cell_px, m + 5 * lay.cell_px)), True))
    bad += hit("hsync stripe missing", lambda b: b.__setitem__((slice(m, m + lay.hsync_px), slice(m + 4 * lay.cell_px, m + 10 * lay.cell_px)), True))
    # multi-strip, multi-file round trip
    lay = Layout()
    files = [File("A.TXT", bytes(rng.integers(0, 256, 5000, dtype=np.uint8))),
             File("B.BIN", bytes(rng.integers(0, 256, 3000, dtype=np.uint8)), 1, 2, True)]
    pls = encode_files(files, lay, "MULTI", 60)
    imgs = render_strips(pls, lay)
    infos = [parse_payload(decode_image(i)[0].payload) for i in reversed(imgs)]   # any order
    _, back = assemble(infos)
    good = [(f.name, f.data, f.execute) for f in back] == [(f.name, f.data, f.execute) for f in files]
    out(f"  {'ok ' if good else 'FAIL'} multi-file / {len(imgs)}-strip sequence, strips decoded in reverse order")
    bad += not good
    # compression / encryption container
    text = (b"Softstrip container test line. " * 400) + bytes(rng.integers(0, 256, 300, dtype=np.uint8))
    src = [File("DIR/A.TXT", text), File("B.BIN", bytes(range(256)) * 3)]
    for comp, pw in (("none", None), ("deflate", None), ("lzma", None), ("auto", None), ("none", "pässword"),
                     ("lzma", "s3cret")):
        try:
            pkg, info = pack_files(src, 0, comp, pw)
            lay = Layout()
            pls = encode_files([pkg], lay, "PKG", 240)
            infos = [parse_payload(decode_image(lay.render(p))[0].payload) for p in pls]
            _, files_back = assemble(infos)
            _, back = unpack_package(files_back[0].data, pw)
            good = [(f.name, f.data) for f in back] == [(f.name, f.data) for f in src]
            out(f"  {'ok ' if good else 'FAIL'} container {comp}{' + password' if pw else ''}: "
                f"{sum(len(f.data) for f in src)} -> {info['packed']} B on {len(pls)} strip(s)")
            bad += not good
        except StripError as e:
            out(f"  FAIL container {comp}: {e}")
            bad += 1
    pkg, _ = pack_files(src, 0, "deflate", "right")
    for pw, exc in ((None, PasswordRequired), ("wrong", WrongPassword)):
        try:
            unpack_package(pkg.data, pw)
            out(f"  FAIL container accepted password {pw!r}")
            bad += 1
        except exc:
            out(f"  ok  container rejects password {pw!r}")
    tam = bytearray(pkg.data)
    tam[-3] ^= 1
    try:
        unpack_package(bytes(tam), "right")
        out("  FAIL tampered container was accepted")
        bad += 1
    except WrongPassword:
        out("  ok  container detects tampering")
    return bad


# --------------------------------------------------------------------------------------
# optional interoperability check against an independent implementation (stripgen)
# --------------------------------------------------------------------------------------
def run_interop(out=print):
    try:
        from softstrip import format as ofmt, image as oimg
    except ImportError:
        out("  (independent decoder 'stripgen' not installed: pip install git+https://github.com/Lumenman/stripgen)")
        return None
    rng = np.random.default_rng(11)
    bad = 0
    for cfg in STRESS_LAYOUTS:
        lay = Layout(**cfg)
        files = _random_files(rng, lay.capacity(240) - 60)
        mine = encode_files(files, lay, "INTEROP", 240)[0]
        img = lay.render(mine)
        try:
            theirs, _info = oimg.read(img)
            ok1 = bytes(theirs)[:len(mine)] == mine
        except Exception as e:                     # noqa: BLE001
            ok1, theirs = False, repr(e)
        # reverse: their encoder -> my decoder
        og = oimg.Geometry(nibbles=cfg["nibbles"], dpi=600, cell_px=cfg["cell_px"], row_px=cfg["row_px"])
        of = [ofmt.File("X.BIN", files[0].data)]
        op = ofmt.build(of, "INTEROP", og.capacity(240))[0]
        try:
            r = decode_image(og.render(op))[0]
            ok2 = r.payload == op
        except StripError as e:
            ok2 = False
        out(f"  mine->stripgen {'ok ' if ok1 else 'FAIL'}   stripgen->mine {'ok ' if ok2 else 'FAIL'}   {cfg}")
        bad += (not ok1) + (not ok2)
    return bad


# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------
# input collection + encode job (shared by the CLI and the GUI)
# --------------------------------------------------------------------------------------
def _ascii_name(name):
    """Printable-ASCII version of a stored name (strip format limitation); '/' is kept."""
    import unicodedata
    out = []
    for c in name:
        if c.isascii() and ord(c) >= 32:
            out.append(c)
            continue
        base = unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode("ascii")
        out.append(base if base else "_")
    return "".join(out)


def collect_inputs(paths, log=None):
    """Expand files and directories into [(disk_path, stored_name)].
    A directory is walked recursively (sorted, symlinked dirs are not followed); stored names
    are '<dir name>/<relative path>' with '/' separators, so decoding rebuilds the tree."""
    log = log or _noop
    items, seen = [], set()
    for p in paths:
        p = p.strip('"\'')
        if os.path.isdir(p):
            top = os.path.abspath(p)
            root = os.path.basename(top.rstrip("/\\")) or "root"
            n0 = len(items)
            for cur, dirs, names in os.walk(top):
                dirs.sort()
                for n in sorted(names):
                    full = os.path.join(cur, n)
                    if not os.path.isfile(full):
                        continue
                    rel = os.path.relpath(full, top).replace(os.sep, "/")
                    items.append((full, f"{root}/{rel}"))
            if len(items) == n0:
                log(f"warning: directory {p!r} contains no files")
        elif os.path.isfile(p):
            items.append((p, os.path.basename(p)))
        else:
            raise StripError(f"no such file or directory: {p!r}")
    out = []
    for full, name in items:
        key = os.path.abspath(full)
        if key in seen:
            continue
        seen.add(key)
        out.append((full, name))
    return out


@dataclass
class EncodeOptions:
    paths: list                       # files and/or directories
    output: str = "softstrip"         # output path WITHOUT extension
    fmt: str = "png"                  # png | pdf | both
    page: str = None                  # A3/A4/A5/B5/Letter/Legal/WxH, None = loose strips (png only)
    nibbles: int = 10
    dpi: int = 600
    cell: int = 4
    row: int = 6
    max_length: float = 240.0         # longest strip in mm
    strip_id: str = None              # None = derived from the content
    os_type: int = 0
    execute: bool = False
    text: bool = False                # CRLF + ^Z
    upper: bool = False
    fill: bool = False
    labels: bool = False
    margin: float = 12.0
    gap: float = 5.0
    verify: bool = False
    compression: str = "none"        # none | deflate | lzma | auto
    password: str = None              # encrypt with AES-256-GCM when set


@dataclass
class EncodeResult:
    outputs: list                     # files written
    strip_id: str
    strips: int
    pages: int                        # 0 when strips are saved loose
    n_files: int
    n_bytes: int                      # input bytes
    strip_bytes: int                  # bytes carried by the strips (payload incl. headers)
    width_mm: float
    cell_mm: float
    row_mm: float
    page: str = None
    previews: list = field(default_factory=list)   # PIL 'L' thumbnails (pages, or strips if loose)
    warnings: list = field(default_factory=list)
    compression: str = "none"         # method actually used
    encrypted: bool = False
    packed_bytes: int = 0             # size of the single package file (0 = no package)


def make_preview(im, max_side=1400):
    """Downscaled 8-bit grey copy of a 1-bit page / strip for on-screen preview (box filter)."""
    w, h = im.size
    k = max(1, math.ceil(max(w, h) / max_side))
    g = im.convert("L")
    if k > 1:
        g = g.reduce(k)
    return g


def run_encode(o: EncodeOptions, log=None, progress=None, cancelled=None) -> EncodeResult:
    """Everything `encode` does, minus argument parsing and printing.

    log(str)                    human readable messages (same wording as the CLI prints)
    progress(done, total, text) coarse progress through the stages below
    cancelled() -> bool         polled between stages / strips; raises Cancelled when true"""
    log = log or _noop
    progress = progress or _noop
    if o.fmt not in ("png", "pdf", "both"):
        raise StripError(f"unknown output format {o.fmt!r}")
    lay = Layout(o.nibbles, o.dpi, o.cell, o.row)
    warnings = lay.warnings()
    for w in warnings:
        log(f"warning: {w}")
    want_pdf = o.fmt in ("pdf", "both")
    page = o.page or ("A4" if want_pdf else None)
    if o.page:
        page_size_mm(o.page)          # validate early

    # stages: read, build, [verify], render, [layout], save
    total = 4 + (1 if o.verify else 0) + (1 if page else 0)
    step = 0

    def stage(text):
        nonlocal step
        _check(cancelled)
        progress(step, total, text)
        step += 1

    stage("Reading input files")
    files = []
    for p, name in collect_inputs(o.paths, log):
        _check(cancelled)
        with open(p, "rb") as fh:
            data = fh.read()
        if o.text:
            data = to_text(data)
        if o.upper:
            name = name.upper()
        ascii_name = _ascii_name(name)
        if ascii_name != name:
            log(f"note: file name {name!r} stored as {ascii_name!r} (strips hold printable ASCII only)")
        files.append(File(ascii_name, data, execute=o.execute))
    if not files:
        raise StripError("nothing to encode: no files found")
    n_bytes = sum(len(f.data) for f in files)
    n_files = len(files)
    log(f"{n_files} file(s), {n_bytes} bytes to encode")
    used_method, packed = "none", 0
    if o.compression != "none" or o.password:
        pkg, info = pack_files(files, o.os_type, o.compression, o.password)
        used_method, packed = info["method"], info["packed"]
        if o.compression != "none":
            if used_method == "none":
                log(f"compression ({o.compression}) does not shrink this data - stored uncompressed")
            else:
                log(f"compressed {info['inner']} -> {packed} bytes with {used_method} "
                    f"({100 * packed / max(1, info['inner']):.0f} %)")
        if o.password:
            log("encrypted with AES-256-GCM (key derived with scrypt)")
        files = [pkg]
    strip_id = o.strip_id or base64.b32encode(hashlib.sha1(
        b"".join(f.name.encode() + f.data for f in files)).digest())[:6].decode()

    max_len = o.max_length
    if o.fill and page:
        pw, ph = page_size_mm(page)
        max_len = ph - 2 * o.margin - (LABEL_MM if o.labels else 0)
        log(f"--fill: strips up to {max_len:.0f} mm so a column uses the full page height")
    if max_len > 228.6:
        log("note: strips longer than ~9 in (228.6 mm) do not fit the original hardware reader's "
            "window; scanner/software decoding is unaffected")
    if page and o.gap < 3:
        log("warning: gaps under 3 mm make strips on a tilted scan hard to separate")

    stage("Building strips")
    # Keep a normal job as one sequence whenever it fits. If the generator's
    # 127-strip / 255-entry limits are exceeded, split the input into independent
    # sequences. Each sequence carries one file chunk and therefore has its own
    # directory/header and strip id; the decoder can process them in any order.
    payload_groups = []
    group_ids = []
    split_required = len(files) > 255
    if not split_required:
        try:
            payload_groups = [encode_files(files, lay, strip_id, max_len, o.os_type)]
            group_ids = [strip_id]
        except StripError as exc:
            if "maximum is 127" not in str(exc) and "need 1..255 files" not in str(exc):
                raise
            split_required = True

    if split_required and (used_method != "none" or o.password):
        raise StripError("automatic chunk splitting currently requires compression=none and no password; "
                         "encode the original file without package compression/encryption")
    if split_required:
        capacity = min(lay.capacity(max_len), 65000)
        room = capacity - HEADER_LEN
        if room <= 8:
            raise StripError("max strip length leaves no room for data")
        payload_groups, group_ids = [], []
        part_no = 0
        for original in files:
            # One-file directory entry size; reserve it on the first strip.
            dir_size = len(_directory([File(original.name, b"", original.cauzin_type,
                                             original.os_filetype, original.execute)], o.os_type))
            first_room = room - dir_size
            if first_room <= 0:
                raise StripError(f"file name {original.name!r} does not fit in the first strip")
            # Leave room for the ".partNNN" suffix added to split-file names.
            max_chunk = first_room + 126 * room - 32
            data = original.data
            pieces = [data[i:i + max_chunk] for i in range(0, len(data), max_chunk)] or [b""]
            for piece_index, piece in enumerate(pieces, 1):
                part_no += 1
                if len(pieces) > 1:
                    stem, ext = os.path.splitext(original.name)
                    stored_name = f"{stem}.part{piece_index:03d}{ext}"
                else:
                    stored_name = original.name
                chunk_file = File(stored_name, piece, original.cauzin_type,
                                  original.os_filetype, original.execute)
                # Six-character deterministic IDs keep independently decoded
                # chunks from being merged into one sequence.
                gid = base64.b32encode(hashlib.sha1(
                    f"{strip_id}:{part_no}:{stored_name}".encode("ascii", "replace")
                ).digest())[:6].decode("ascii")
                group = encode_files([chunk_file], lay, gid, max_len, o.os_type)
                if len(group) > 127:
                    raise StripError("internal chunk sizing error: generated more than 127 strips")
                payload_groups.append(group)
                group_ids.append(gid)
        log(f"split into {len(payload_groups)} independent sequence(s), each at most 127 strips")
    payloads = [payload for group in payload_groups for payload in group]
    strip_labels = []
    for gid, group in zip(group_ids, payload_groups):
        strip_labels.extend([f"{gid} {i}/{len(group)}" for i in range(1, len(group) + 1)])

    if o.verify:
        stage("Verifying strips")
        for im_ in render_strips(payloads, lay):
            _check(cancelled)
            verify_strip_image(im_, lay)
        log("verify: all strips pass the structural check")

    stage("Rendering strips")
    labels = strip_labels if o.labels else None
    outs, previews, n_pages = [], [], 0
    out_dir = os.path.dirname(os.path.abspath(o.output))
    os.makedirs(out_dir, exist_ok=True)

    if page:
        imgs = render_strips(payloads, lay, 0)
        stage("Laying out pages")
        pages = layout_pages(imgs, lay, page, o.margin, o.gap, labels)
        n_pages = len(pages)
        stage("Saving")
        if o.fmt in ("png", "both"):
            for i, pg in enumerate(pages, 1):
                _check(cancelled)
                fn = f"{o.output}.png" if len(pages) == 1 else f"{o.output}-page{i}.png"
                pg.save(fn, dpi=(lay.dpi, lay.dpi))
                outs.append(fn)
        if want_pdf:
            _check(cancelled)
            fn = f"{o.output}.pdf"
            save_pdf(pages, fn, lay.dpi)
            outs.append(fn)
        previews = [make_preview(pg) for pg in pages]
        log(f"{len(payloads)} strip(s) on {len(pages)} {page} page(s)")
    else:
        imgs = render_strips(payloads, lay)
        stage("Saving")
        for i, im_ in enumerate(imgs, 1):
            _check(cancelled)
            fn = f"{o.output}.png" if len(payloads) == 1 else f"{o.output}-{i}.png"
            im_.save(fn, dpi=(lay.dpi, lay.dpi))
            outs.append(fn)
        previews = [make_preview(im_) for im_ in imgs[:24]]
    progress(total, total, "Done")
    log(f"{len(group_ids)} sequence(s), {len(payloads)} strip(s) total, "
        f"{sum(len(p) for p in payloads)} bytes on strips, "
        f"strip width {lay.width_mm:.1f} mm, bit {lay.cell_mm:.3f} x {lay.row_mm:.3f} mm")
    log("PRINT AT 100% / 'ACTUAL SIZE' (never 'fit to page'): " + ", ".join(outs))
    return EncodeResult(outs, strip_id, len(payloads), n_pages, n_files, n_bytes,
                        sum(len(p) for p in payloads), lay.width_mm, lay.cell_mm, lay.row_mm,
                        page, previews, warnings, used_method, bool(o.password), packed)
