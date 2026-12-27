"""Render an SVG as a browser shows it: headless Chrome, the SVG in an <img> (no scripts, no network loads),
at the width and height the SVG specifies. Set CHROME to the browser binary if it is not found."""
import io
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CANDIDATES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome",
              "google-chrome-stable", "chromium", "chromium-browser"]
SVG = re.compile(r"<svg[\s\S]*</svg>", re.I)  # greedy: an SVG may nest another <svg>
DRAWN = re.compile(r"<(path|rect|circle|ellipse|line|polyline|polygon|text|image|use)\b", re.I)


def chrome():
    for c in [os.environ.get("CHROME")] + CANDIDATES:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    raise SystemExit("Chrome or Chromium not found; set CHROME to its binary")


def chrome_version():
    return subprocess.run([chrome(), "--version"], capture_output=True, text=True).stdout.strip()


def extract_svg(reply):
    m = SVG.search(reply or "")
    return m.group(0) if m else None


def svg_size(svg):
    """Intrinsic pixel size: width/height in px if given, else the viewBox, else the SVG default."""
    tag = re.search(r"<svg\b[^>]*>", svg, re.I).group(0)

    def attr(n):
        m = re.search(rf'\s{n}\s*=\s*["\']([^"\']*)["\']', tag)
        return m.group(1).strip() if m else None
    vb = [float(x) for x in re.split(r"[\s,]+", attr("viewBox") or "") if x] or None
    size = []
    for i, n in enumerate(("width", "height")):
        v = attr(n)
        if v and re.fullmatch(r"[\d.]+(px)?", v):
            size.append(float(v.removesuffix("px")))
        elif vb and len(vb) == 4:
            size.append(vb[2 + i])
        else:
            size.append((300, 150)[i])
    return [max(1, round(x)) for x in size]


def render(svg, png_path):
    from PIL import Image
    w, h = svg_size(svg)
    with tempfile.TemporaryDirectory(prefix="hitp-render-") as tmp:
        tmp = Path(tmp)
        (tmp / "image.svg").write_text(svg)
        (tmp / "page.html").write_text(
            f'<html><body style="margin:0;background:transparent">'
            f'<img src="image.svg" width="{w}" height="{h}" style="display:block"></body></html>')
        shot = tmp / "shot.png"
        subprocess.run([chrome(), "--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                        "--force-device-scale-factor=1", "--default-background-color=00000000",
                        "--allow-file-access-from-files", f"--user-data-dir={tmp / 'profile'}",
                        f"--window-size={w},{h}", f"--screenshot={shot}", f"file://{tmp / 'page.html'}"],
                       capture_output=True, timeout=120, check=True)
        img = Image.open(shot)
        img.load()
    if img.size != (w, h):
        raise RuntimeError(f"chrome screenshot {img.size} != {(w, h)}")
    buf = io.BytesIO()
    img.save(buf, "PNG")  # re-encode so every PNG is packaged the same way
    Path(png_path).write_bytes(buf.getvalue())
    return [w, h]
