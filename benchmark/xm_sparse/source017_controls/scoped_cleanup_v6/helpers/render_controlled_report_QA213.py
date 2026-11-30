"""Render all report pages and compare the unchanged 97-page parent pixels."""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfReader
from pdf_assembly_cpu import page_snapshot

BASE_SHA = "e10c5a6a7f105f6bff4973e7ddc5c367e31b8b01f7c38f581dfe7222e39408a4"
POPPLER = Path("C:/Users/skyler.weng/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe")


def identity(path):
    path = Path(path)
    data = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raster(pdf, directory):
    directory.mkdir()
    argv = [str(POPPLER), "-r", "100", "-png", str(pdf), str(directory / "page")]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    (directory / "render-log.json").write_text(json.dumps({"argv": argv, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr}, indent=2) + "\n", encoding="utf-8")
    require(result.returncode == 0, "Poppler failed: " + result.stderr)
    pages = sorted(directory.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    require(len(pages) == len(PdfReader(pdf).pages), "Not every PDF page rendered")
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    require(args.output_dir.is_absolute() and args.output_dir.drive.lower() == "d:", "QA stays on D")
    require(not args.output_dir.exists(), "Fresh QA directory required")
    generation = json.loads(args.generation.read_text(encoding="utf-8"))
    for key in ("base", "pdf"):
        expected = generation[key]
        actual = identity(expected["path"])
        require(all(actual[k] == expected[k] for k in ("bytes", "sha256")), "Changed report input")
    require(generation["base"]["sha256"] == BASE_SHA and generation["base_pages_preserved"] == 97,
            "Wrong original report")
    parent = Path(generation["base"]["path"])
    merged = Path(generation["pdf"]["path"])
    original, final = PdfReader(parent), PdfReader(merged)
    require(len(original.pages) == 97 and len(final.pages) > 97, "Append requires original 97 pages")
    for i in range(97):
        require(page_snapshot(original.pages[i], i + 1) == page_snapshot(final.pages[i], i + 1),
                "Original decoded page changed: " + str(i + 1))
    args.output_dir.mkdir(parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(raster, parent, args.output_dir / "parent")
        b = pool.submit(raster, merged, args.output_dir / "merged")
        parents, finals = a.result(), b.result()
    comparisons = []
    for i in range(97):
        with Image.open(parents[i]) as p, Image.open(finals[i]) as f:
            require(p.size == f.size and ImageChops.difference(p.convert("RGB"), f.convert("RGB")).getbbox() is None,
                    "Original raster pixels changed: " + str(i + 1))
        comparisons.append({"page": i + 1, "parent": identity(parents[i]), "merged": identity(finals[i]),
                            "identical_pixels": True})
    additions = finals[97:]
    contacts = []
    for offset in range(0, len(additions), 6):
        subset = additions[offset:offset + 6]
        contact = Image.new("RGB", (960, 480 * ((len(subset) + 2) // 3)), "#e5e5e5")
        draw = ImageDraw.Draw(contact)
        for local, page in enumerate(subset):
            with Image.open(page) as im:
                im.thumbnail((304, 434))
                x, y = 320 * (local % 3), 480 * (local // 3)
                contact.paste(im, (x + 8, y + 28))
                draw.text((x + 10, y + 8), "Report page " + str(98 + offset + local), fill="black")
        output = args.output_dir / ("addition-contact-" + str(offset // 6 + 1) + ".png")
        contact.save(output)
        contacts.append(identity(output))
    receipt = {"kind": "source017_all_page_raster_QA213", "status": "passed_pixel_preservation_pending_root_visual_review",
        "generation": identity(args.generation), "helper": identity(__file__), "base": identity(parent),
        "pdf": identity(merged), "render_tool": identity(POPPLER), "dpi": 100,
        "all_merged_pages_rendered": len(finals), "original97_decoded_and_pixel_identity": True,
        "comparisons": comparisons, "addition_pages": [identity(p) for p in additions], "contacts": contacts,
        "new_pages_visually_reviewed": False}
    output = args.output_dir / "raster-qa213.json"
    output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "receipt": str(output), "pages": len(finals)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
