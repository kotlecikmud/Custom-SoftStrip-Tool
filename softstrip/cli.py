"""Command line front-end (the original interactive menu and sub-commands).

    python main.py encode a.bin b.txt -o out [--page A4]
    python main.py encode my_folder -o out --format pdf     whole directory, recursive, to PDF
    python main.py decode scan1.png scan2.png -d outdir/
    python main.py verify out-1.png      structural check of a generated strip
    python main.py stress [--quick]      distortion / scale test battery
    python main.py cli                   interactive text menu
"""

import argparse
import getpass
import os
import sys
import time

from . import __version__
from .core import (COMPRESSIONS, EncodeOptions, PasswordRequired, StripError, WrongPassword, decode_paths,
                   run_encode, run_interop, run_pagetest, run_selfcheck, run_stress, unpack_sequences,
                   verify_paths, write_decoded)


def _cmd_encode(a):
    opts = EncodeOptions(
        paths=a.files, output=a.output, fmt=a.format, page=a.page, nibbles=a.nibbles, dpi=a.dpi,
        cell=a.cell, row=a.row, max_length=a.max_length, strip_id=a.id, os_type=a.os,
        execute=a.exec, text=a.text, upper=a.upper, fill=a.fill, labels=a.labels,
        margin=a.margin, gap=a.gap, verify=a.verify, compression=a.compress,
        password=a.password if a.password is not None else _ask_new_password(a))
    run_encode(opts, log=print)


def _ask_new_password(a):
    if not a.ask_password:
        return None
    pw = getpass.getpass("password: ")
    if pw != getpass.getpass("repeat password: "):
        raise StripError("passwords do not match")
    return pw or None


def _cmd_decode(a):
    seqs, msgs = decode_paths(a.images, log=print)
    if not seqs:
        print("nothing decoded")
        return 1
    pw = a.password
    while True:
        try:
            seqs = unpack_sequences(seqs, pw, log=print)
            break
        except (PasswordRequired, WrongPassword) as e:
            print("error:", e)
            if not sys.stdin.isatty():
                return 1
            pw = getpass.getpass("password (empty to give up): ")
            if not pw:
                return 1
    write_decoded(seqs, a.dir, log=print)
    return 0


def _cmd_verify(a):
    bad = 0
    for r in verify_paths(a.images):
        if r.ok:
            print(f"{r.label}: decodes, {r.strips} strip(s), parity-failed rows {r.bad_rows}")
        else:
            print(f"{r.label}: FAIL {r.message}")
            bad += 1
    return bad


def _cmd_stress(a):
    print("== generator validity ==")
    bad = run_selfcheck()
    print("\n== multi-strip pages ==")
    bad += run_pagetest()
    print("\n== independent decoder interop ==")
    run_interop()
    print("\n== distortion battery ==")
    t0 = time.time()
    _, ok, tot = run_stress(a.trials, a.seed, a.quick, only=a.only)
    print(f"({time.time() - t0:.0f} s)")
    return 0 if (bad == 0 and ok == tot) else 1


def build_parser():
    ap = argparse.ArgumentParser(description=f"Cauzin Softstrip tool v{__version__}")
    sp = ap.add_subparsers(dest="cmd")
    e = sp.add_parser("encode", help="files -> strip image(s)")
    e.add_argument("files", nargs="+", metavar="PATH",
                   help="files and/or directories (directories are encoded recursively)")
    e.add_argument("-o", "--output", default="softstrip")
    e.add_argument("--nibbles", type=int, default=10, help="nibbles per row, 4..12 (default 10)")
    e.add_argument("--dpi", type=int, default=600)
    e.add_argument("--cell", type=int, default=4, help="bit width in device px (default 4)")
    e.add_argument("--row", type=int, default=6, help="bit height in device px (default 6)")
    e.add_argument("--max-length", type=float, default=240.0, help="longest strip in mm")
    e.add_argument("--id", default=None, help="strip id, max 6 chars (default: derived from the files, "
                   "so different jobs never share an id)")
    e.add_argument("--os", type=lambda v: int(v, 0), default=0, help="OS type code")
    e.add_argument("--exec", action="store_true", help="mark files executable")
    e.add_argument("--text", action="store_true", help="CRLF line ends + ^Z (Cauzin generic text)")
    e.add_argument("--upper", action="store_true", help="upper-case file names")
    e.add_argument("--page", help="A3/A4/A5/B5/Letter/Legal or WxH mm: pack strips onto pages "
                   "(columns, short strips stack)")
    e.add_argument("--fill", action="store_true", help="with a page: make strips as long as the page allows")
    e.add_argument("--labels", action="store_true", help="print 'id n/total' above every strip")
    e.add_argument("--margin", type=float, default=12.0)
    e.add_argument("--gap", type=float, default=5.0)
    e.add_argument("--format", choices=["png", "pdf", "both"], default="png",
                   help="pdf = ready-to-print PDF at true size (A4 unless --page given)")
    e.add_argument("--verify", action="store_true", help="run the structural check on every strip")
    e.add_argument("--compress", choices=COMPRESSIONS, default="none",
                   help="pack the data first: deflate (ZIP-like), lzma (smallest) or auto (best of all)")
    e.add_argument("--password", default=None, help="encrypt with AES-256-GCM (visible in shell history; "
                   "prefer --ask-password)")
    e.add_argument("--ask-password", action="store_true", help="prompt for an encryption password")
    d = sp.add_parser("decode", help="scans -> files")
    d.add_argument("images", nargs="+")
    d.add_argument("-d", "--dir", default="decoded")
    d.add_argument("--password", default=None, help="password for encrypted strips (asked for when needed)")
    v = sp.add_parser("verify", help="check that images decode (checksum + parity)")
    v.add_argument("images", nargs="+")
    sp.add_parser("cli", help="interactive text menu")
    sp.add_parser("gui", help="graphical interface (default)")
    s = sp.add_parser("stress", help="validity + distortion/scale test battery")
    s.add_argument("--quick", action="store_true")
    s.add_argument("--trials", type=int, default=5)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--only", help="run scenarios whose name contains this text")
    return ap


def _split_paths(line):
    """Split a typed list of paths; keeps paths that contain spaces ("quoted" or unquoted)."""
    import shlex
    line = line.strip()
    if not line:
        return []
    if os.path.exists(line.strip('"\'')):
        return [line.strip('"\'')]
    try:
        parts = shlex.split(line, posix=False)
    except ValueError:
        parts = line.split()
    parts = [x.strip('"\'') for x in parts]
    if all(os.path.exists(x) for x in parts):
        return parts
    # greedily glue neighbouring words back together until they form an existing file
    out, i = [], 0
    words = line.split()
    while i < len(words):
        for j in range(len(words), i, -1):
            cand = " ".join(words[i:j]).strip('"\'')
            if os.path.exists(cand):
                out.append(cand)
                i = j
                break
        else:
            out.append(words[i].strip('"\''))
            i += 1
    return out


def interactive():
    print(f"Custom Softstrip Tool - v{__version__}")
    while True:
        choice = input("choose: encode/decode/verify/stress/exit >>> ").strip().lower()
        try:
            if choice == "encode":
                p = _split_paths(input("input file(s) and/or directories (paths with spaces are OK) >>> "))
                fmt = input("output format png/pdf/both [png] >>> ").strip().lower() or "png"
                if fmt not in ("png", "pdf", "both"):
                    print("unknown format, using png")
                    fmt = "png"
                comp = input("compression none/deflate/lzma/auto [none] >>> ").strip().lower() or "none"
                if comp not in COMPRESSIONS:
                    print("unknown compression, using none")
                    comp = "none"
                extra = ["--ask-password"] if input("encrypt with a password? y/N >>> ").strip().lower() == "y" else []
                _cmd_encode(build_parser().parse_args(["encode", *p, "-o", "softstrip", "--verify",
                                                       "--format", fmt, "--compress", comp, *extra]))
            elif choice == "decode":
                p = _split_paths(input("scan image path(s) >>> "))
                _cmd_decode(build_parser().parse_args(["decode", *p]))
            elif choice == "verify":
                p = _split_paths(input("image path(s) >>> "))
                _cmd_verify(build_parser().parse_args(["verify", *p]))
            elif choice == "stress":
                _cmd_stress(build_parser().parse_args(["stress", "--quick"]))
            elif choice in ("exit", "quit", "q"):
                return 0
        except (StripError, OSError) as e:
            print("error:", e)


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd in (None, "cli"):
        return interactive()
    if a.cmd == "gui":
        from .gui.app import run
        return run()
    try:
        return {"encode": _cmd_encode, "decode": _cmd_decode, "verify": _cmd_verify,
                "stress": _cmd_stress}[a.cmd](a) or 0
    except (StripError, OSError) as e:
        print("error:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
