"""Trace the slide PNGs in figures/slides/ to vector SVG and PDF in figures/slides/vector/.

    uv run --no-project --with vtracer --with pymupdf --with pillow python scripts/vectorize_figures.py figures/slides figures/slides/vector <tmp dir>

Each PNG is upscaled 3x (Lanczos + light sharpening) before tracing; without it, small text loses letters.
Limit: anti-aliased edges are traced as rings of in-between colour, so edges look soft when zoomed.
Forcing a small flat palette (cfg.palette) makes edges crisp but drops characters (colons) and
shifts colours, so it is not used.
"""
import sys
from pathlib import Path
from PIL import Image, ImageFilter
import vtracer, pymupdf
src, out, tmp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True); tmp.mkdir(parents=True, exist_ok=True)
cfg = vtracer.Config()
cfg.color_precision = 7; cfg.layer_difference = 10; cfg.filter_speckle = 6
cfg.length_threshold = 4.0; cfg.path_precision = 2; cfg.corner_threshold = 60
for png in sorted(src.glob("*.png")):
    im = Image.open(png).convert("RGB")
    big = im.resize((im.width * 3, im.height * 3), Image.LANCZOS).filter(ImageFilter.UnsharpMask(2, 80, 2))
    up = tmp / png.name; big.save(up)
    svg, pdf = out / (png.stem + ".svg"), out / (png.stem + ".pdf")
    cfg.convert_file(str(up), str(svg))
    d = pymupdf.open(str(svg)); pdf.write_bytes(d.convert_to_pdf())
    print(png.name, f"svg {svg.stat().st_size//1024} KB, pdf {pdf.stat().st_size//1024} KB")
