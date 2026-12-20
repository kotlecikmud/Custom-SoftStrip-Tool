# Custom-SoftStrip-Tool

## Desktop app (PySide6, v02.02.00.00)

```
pip install -r requirements.txt
python main.py          # opens the graphical interface (or run.bat on Windows)
```

The window has four pages: **Encode** (drag & drop files/folders, PDF/PNG output, live preview of the printed
pages, optional strip geometry), **Decode** (scans or PDFs -> original files, folder structure restored),
**Verify** (does a scan decode?) and **Self-test** (generator validity, page layout and the distortion battery).
Long jobs run in the background and can be cancelled. All command-line sub-commands below still work
(`python main.py encode ...`, `decode`, `verify`, `stress`, `cli`).

**Compression and encryption (optional).** On the Encode page choose *Deflate* (ZIP-like), *LZMA* (smallest) or
*Best* (tries all, keeps the smallest) to need fewer strips, and/or tick *Encrypt with a password*
(AES-256-GCM, key from scrypt; file names are hidden as well). The data is wrapped into one file `PACKAGE.SSZ`, so the
strips stay ordinary Softstrips; the decoder detects the package from its header, unpacks it automatically and asks for
the password when needed. There is no password recovery. Command line: `--compress none|deflate|lzma|auto`,
`--ask-password` (or `--password`), and `decode ... --password`. Strips made without these options are unchanged and
still readable by other Softstrip software.

**Live strip view (Decode page).** While decoding, the *Strip view* tab shows every strip as it is read: a black box
marks the bit being read, bits read correctly turn green (amber = needed a parity/checksum repair, red = still failing)
and each finished section is outlined and named in the margin: `h-sync`, `v-sync`, `header`, `title` (strip id), `dir`,
`folder`, `name`, `file`, `padding`. A file that continues on another strip is marked with an arrow. The speed is
adjustable, the mini map on the left scrolls the strip, and the arrows browse the strips after decoding.

**Progress map.** Decoding first counts the strips on every page (a quick segmentation pass, nothing is decoded), then the
progress bar advances one step per strip (`Decoding strip 4 of 14 · page.pdf`) instead of one per file.

**HEIC input.** iPhone/camera HEIC and HEIF images can be decoded and verified like any other scan (needs the
`pillow-heif` package, included in `requirements.txt`). Photos work best when the paper is flat and square to the camera;
a flatbed scan is still more reliable.

Project layout: `softstrip/core.py` (engine, no UI), `softstrip/cli.py` (command line), `softstrip/gui/` (PySide6 UI).

---

The attached Python code performs the Softstrip encoder and decoder functions by using a header specifying the length of
the data. It uses the Pillow (PIL) libraries for image handling, NumPy for numerical calculations, and Tkinter to create
a simple graphical interface. This implementation is a proprietary solution intended for private use and combines
encoding and decoding functionalities in one tool.

**Softstrip Encoder**

The code works as follows to encode a text file into a Softstrip image:

* **Step 1:** It calculates the data length and adds it as a 16-bit binary header.
* **Step 2:** It converts the data to a binary stream, combining the length header with the binary representation of the
  data.
* **Step 3:** It encodes the bits into dibits, mapping pairs of bits to grayscale levels representing the Softstrip
  pattern.
    * "00" is white.
    * "01" is light gray.
    * "10" is dark gray.
    * "11" is black.
* **Step 4:** It sets the image width to 200 pixels and calculates the height to accommodate all the dibits.
* **Step 5:** It creates a new grayscale image ("L" mode) with the calculated dimensions, filled with white color.
* **Step 6:** It populates the image with dibits, setting the color of each pixel to the corresponding grayscale level.

**Softstrip Decoder**

To decode a Softstrip image back to the data:

* **Step 1:** It opens the image and converts it to grayscale.
* **Step 2:** It maps the grayscale levels back to dibits and then to a binary stream.
* **Step 3:** It extracts the 16-bit length header from the binary stream and converts it to an integer.
* **Step 4:** It converts the rest of the binary stream (excluding the header) to bytes.
* **Step 5:** It saves the decoded data to an output file.

**Graphical User Interface**

The code includes a simple graphical user interface (GUI) built using Tkinter that allows the user to:

* Select a text file to encode into a Softstrip image.
* Select a Softstrip image to decode into a text file.

The GUI displays success messages upon encoding and decoding.

**Usage**

The user can run the Python script and use the GUI to select a text file to encode or a Softstrip image to decode.
Encoded images are saved with a "_enc.png" suffix, and decoded text files with a "_dec.txt" suffix in the same directory
as the original file.

Mam nadzieję, że to tłumaczenie jest dla Ciebie pomocne! 

---

## Encoding files and directories into a printable PDF (v01.01.00.00)

The tool turns files into Cauzin Softstrip strips (15.9 mm wide, long strips are split into several) and can lay
them out on A4 pages in a ready-to-print PDF.

### Quick start (interactive menu)

1. Start the tool with `run.bat` (or `python main.py`).
2. Choose `encode`.
3. Enter what to encode: one or more files **and/or directories**, separated by spaces. Paths that contain spaces
   work as typed (`Z:\My Documents\keys`), or put them in quotes.
4. Choose the output format: `pdf`, `png` or `both` (default `png`).
5. The tool checks every strip and writes `softstrip.pdf` (and/or `softstrip.png`) into the current folder.
6. **Print at 100% / "Actual size"** - never "Fit to page" or "Shrink to fit". Scaling changes the cell size
   and can make the strips unreadable.

### Command line

```
python main.py encode <files or directories...> -o <name> --format pdf
```

Examples:

```
# one file -> softstrip.pdf (A4)
python main.py encode secret.zip --format pdf

# a whole directory, recursively, to out.pdf
python main.py encode "C:\my project" -o out --format pdf

# mix files and directories, PDF + PNG pages, strips as long as the page allows, labelled "id n/total"
python main.py encode notes.txt keys_dir -o out --format both --fill --labels

# other paper sizes
python main.py encode data.bin --format pdf --page Letter
```

Useful options:

| Option | Meaning |
| --- | --- |
| `--format pdf\|png\|both` | `pdf` = ready-to-print PDF at true size, `png` = one image per strip (or per page with `--page`), `both` = PNG pages and PDF |
| `--page A4` | Paper size: A3, A4, A5, B5, Letter, Legal or `WxH` in mm. PDF output uses A4 unless you set this |
| `--fill` | Make strips as long as the page allows (fewer strips, fewer columns) |
| `--labels` | Print `id n/total` above every strip, so the order is obvious after scanning |
| `--margin`, `--gap` | Page margin and gap between strips in mm (keep the gap at 3 mm or more) |
| `--text` | Convert to CRLF + `^Z` (Cauzin generic text) |
| `--upper` | Store upper-case file names |
| `--verify` | Structural check of every strip before writing (always on in the interactive menu) |
| `-o NAME` | Output name without extension (default `softstrip`) |

Strips longer than ~9 in (228.6 mm) do not fit the original hardware reader's window; software decoding from a
scan is not affected.

### Encoding a directory

Give the path of a directory instead of (or next to) files and everything inside it is encoded, including all
sub-directories:

```
python main.py encode "C:\my project" -o out --format pdf
```

* The folder structure is stored in the file names (`my project/src/main.py`), so decoding recreates the same
  tree under the output folder (`decoded/my project/src/main.py`).
* Names are stored as printable ASCII. Other characters are transliterated or replaced with `_`
  (`zażółć.txt` becomes `zazo_c.txt`); the tool prints a note for every renamed file.
* A normal sequence holds at most **255 files and 127 strips**. If an uncompressed job exceeds either
  generator limit, the encoder automatically creates independent sequences; oversized files are emitted as
  `name.part001.ext`, `name.part002.ext`, etc. Decode all generated strips together. The recovered chunks
  have to be concatenated in part-number order to reconstruct the original file. Automatic chunk splitting
  currently requires compression and password encryption to be disabled. For large directory trees, a ZIP
  archive is still the simplest way to preserve the complete directory as one file.
* Empty directories are not stored, only files. Symbolic links to directories are not followed.
* Data is not compressed. A directory of text or other compressible data becomes much shorter as a `.zip`; for
  already-compressed data (zip, jpg, ...) it makes no difference. Zip with a password if the content is
  sensitive: anyone who has the printed page can decode it.

### Decoding

1. Scan the printed strips (flatbed scanner, **300 dpi or better**; 600-1200 dpi for long strips). Lay the paper flat
   and press it down: curled paper bends the strip, which the decoder can compensate for only up to a point.
   Any orientation and any slight tilt is fine.
2. Choose `decode` and enter the image path(s). All strips of one job must be given together (any order, any
   number of files, one image may hold many strips).
3. The files are written to `decoded/`, with their directory structure restored.

```
python main.py decode scan1.png scan2.png -d decoded
```

#### Decoding from PDF (also multi-page)

Scans can be given as PDF files, with one strip or many per page and any number of pages:

```
python main.py decode scan.pdf -d decoded
python main.py decode part1.pdf part2.pdf extra.png -d decoded
```

* Every page is read; strips from all pages and files are put together by their strip id, in any order. A
  scanner's "multi-page PDF" output works as is, as does the PDF the tool itself writes with `--format pdf`.
* A page that is one scanned image (what scanners produce) is read at the scan's **native resolution**, so
  nothing is lost. Any other page (e.g. a PDF printed from a program) is rendered at 600 dpi
  (`PDF_RENDER_DPI` at the top of `main.py`).
* Blank pages are ignored. Password-protected PDFs are not supported.
* PDF reading needs a PDF library: `pypdfium2` (installed by `setup.bat` / `pip install -r requirements.txt`).
  `PyMuPDF` is used instead if you have it installed. With only `pypdf` available, scanned (image) pages
  can be read but pages that need rendering cannot. Without any of them the tool tells you what to install; you can
  also export the pages as PNG/TIFF.
* Prefer scanning to PDF with lossless or high-quality compression. Heavy JPEG compression or a low scan
  resolution (below 300 dpi) blurs the cells.

### Troubleshooting

* `strip #1 (with the directory) is missing` - one of the strips was not given, or not read. The first strip
  carries the file list; every strip of the job is required.
* `no strip decoded (...)` - rescan flatter, at a higher resolution, without a "scan enhancement" such as
  sharpening or descreening, and make sure the page was printed at 100%.
* Use `verify` on a scan to see whether a strip passes its checksum and parity checks.


## Raw extraction on checksum failure

The Decode page includes **Export raw bytes when checksum validation fails** (enabled by default).
When image geometry and byte extraction succeed but the strip checksum does not, the decoder
preserves the extracted stream without attempting checksum repair and writes files into
`<output folder>/raw_dump/`:

- `raw_NNN.bin`: exact extracted bytes
- `raw_NNN.hex`: hexadecimal dump
- `raw_NNN.txt`: printable-ASCII view (non-printable bytes shown as dots)
- `raw_NNN_report.txt`: source, geometry, parity status, header and checksum diagnostics

Raw dumps are forensic outputs, not validated Softstrip files. The normal decoder remains strict
when the option is disabled. The parity reader continues its existing best-effort parity repair;
the option does not invent or alter bits to make the final checksum pass.


## Raw extraction on checksum failure (v02.02.00.00)

The Decode page enables **Export raw bytes when checksum validation fails** by default. When strip geometry and data sampling succeed but the checksum does not, the decoder preserves the original sampled payload without checksum-guided substitution and writes `raw_dump/raw_NNN.bin`, `raw_NNN.hex`, and `raw_NNN_report.txt` beneath the selected output folder. The report records the source image, byte count, stored/calculated checksum, row/parity diagnostics, and decoder notes. This mode does not certify the bytes as valid; it is intended for forensic inspection of legacy or damaged strips. Existing parity-assisted recovery remains available; raw bytes are the decoder's original payload when checksum-guided repair cannot validate it.


## Automatic legacy decoding (v02.02.00.00)

Early-development strips can contain a structurally valid file directory even when their
checksum byte does not match the current checksum implementation. Decoding now makes a
conservative compatibility attempt automatically: it accepts a checksum-mismatched plain
data strip only when the file directory parses, filenames are printable ASCII, and the sum
of declared file lengths exactly consumes the remaining payload. Invalid or ambiguous
structures are still rejected. The decode log and Verify page identify when this legacy
fallback was used. This is structural compatibility, not proof that the historical checksum
algorithm has been reproduced.
