"""One contact sheet with a thumbnail of every TF's Calling Cards enrichment histogram, labelled by TF.

Reads the PNGs from figures/cc_enrichment_loglog_panels/ (make them with fig_cc_enrichment_panels.py)
and writes figures/cc_enrichment_contact_sheet.png, alphabetical, 6 columns.

Usage:  uv run scripts/cc_hist_contact_sheet.py
"""

from PIL import Image, ImageDraw, ImageFont

from common import ROOT

SRC = ROOT / "figures" / "cc_enrichment_loglog_panels"
OUT = ROOT / "figures" / "cc_enrichment_contact_sheet.png"
COLS, THUMB_W, LABEL_H, PAD = 6, 400, 34, 8
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def main() -> None:
    files = sorted(SRC.glob("cc_enrichment_hist_*_start_codon_500bp_plain_bin0.2_logy_pow2x.png"))
    tfs = [f.name.split("_")[3] for f in files]
    first = Image.open(files[0])
    thumb_h = round(THUMB_W * first.height / first.width)
    rows = -(-len(files) // COLS)
    cell_w, cell_h = THUMB_W + PAD, thumb_h + LABEL_H + PAD
    sheet = Image.new("RGB", (COLS * cell_w + PAD, rows * cell_h + PAD), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT, 26)
    for i, (f, tf) in enumerate(zip(files, tfs)):
        x, y = PAD + (i % COLS) * cell_w, PAD + (i // COLS) * cell_h
        draw.text((x + 4, y), tf, fill="black", font=font)
        im = Image.open(f).convert("RGB").resize((THUMB_W, thumb_h), Image.LANCZOS)
        sheet.paste(im, (x, y + LABEL_H))
    sheet.save(OUT)
    print(f"{len(files)} TFs -> {OUT} ({sheet.width} x {sheet.height})")


if __name__ == "__main__":
    main()
