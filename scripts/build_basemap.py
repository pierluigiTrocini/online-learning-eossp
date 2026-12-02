"""Build the viewer basemap (viewer/web/static/coast.json) from Natural Earth land polygons.

Natural Earth (https://www.naturalearthdata.com) is in the public domain. The source file is
`ne_110m_land.geojson` from github.com/nvkelso/natural-earth-vector (≈138 KB).

Output: a JSON list of rings, each a list of [lon, lat] rounded to 0.01°, outer rings only.

Usage:
    python -I scripts/build_basemap.py                    # download into a fresh temp dir
    python -I scripts/build_basemap.py --source FILE      # use an already downloaded file
"""

from __future__ import annotations

import argparse
import json
import tempfile
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
OUT = Path(__file__).resolve().parents[1] / "viewer" / "web" / "static" / "coast.json"
MAX_BYTES = 5_000_000


def download(url: str, folder: Path) -> Path:
    dest = folder / "ne_land.geojson"
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URL)
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise SystemExit(f"refusing a file larger than {MAX_BYTES} bytes")
    dest.write_bytes(data)
    return dest


def rings(geojson: dict) -> list[list[list[float]]]:
    """Outer rings of all (Multi)Polygon features, coordinates rounded to 0.01°."""
    out = []
    for f in geojson.get("features", []):
        g = f.get("geometry") or {}
        polys = [g["coordinates"]] if g.get("type") == "Polygon" else g.get("coordinates", []) if g.get("type") == "MultiPolygon" else []
        for poly in polys:
            if poly:
                out.append([[round(float(lon), 2), round(float(lat), 2)] for lon, lat in poly[0]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, help="local GeoJSON (skips the download)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.source:
        src = a.source
    else:
        src = download(URL, Path(tempfile.mkdtemp(prefix="eosol-basemap-")))
        print(f"downloaded {URL} -> {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    rs = rings(data)
    if not rs:
        raise SystemExit("no polygons found in the source file")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rs, separators=(",", ":")), encoding="utf-8")
    print(f"{len(rs)} rings, {sum(len(r) for r in rs)} points -> {a.out} ({a.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
