"""Link previews and search files for snow.immemorized.com, built at publish time.

For every place in ``places.js`` and every ski resort this writes a preview card
(``cards/p/<id>.png``, ``cards/r/<slug>.png``) and the head tags the Worker puts
on ``/?p=<id>`` and ``/?r=<slug>`` (``share/p/<id>.json``, ``share/r/<slug>.json``).
``cards/home.png`` shows the snowiest places.

Card numbers are what the site shows for the same point, rounded as in
``charts.js``: for a place the same packed grid and bilinear sample as
``conus_layer.js``, for a resort its published mid-mountain totals.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

SITE_URL = "https://snow.immemorized.com"
SKI_URL = "https://ski.immemorized.com"
FALLBACK_CARD = Path(__file__).resolve().parent / "serve" / "card-fallback.png"
FONT_DIR = Path(__file__).resolve().parent / "serve" / "fonts"
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# Lead hours of the 1, 3 and 7 day totals on the site's point card.
CARD_LEADS = (24, 72, 168)
_RESORT_WINDOWS = ("24h", "72h", "7d")
_DAY_LABELS = ("1 day", "3 days", "7 days")

CARD_W, CARD_H = 1200, 630
_MARGIN = 72
_PAPER, _INK, _MUTED, _LINE = "#faf9f7", "#1f1f1f", "#666666", "#e3e0dc"
# The map's snowfall scale (SNOW_BINS in conus_layer.js): inches, fill, text.
_SNOW_BINS = (
    (60, "#807dba", "#000000"),
    (48, "#bcbddc", "#000000"),
    (36, "#4d0018", "#ffffff"),
    (30, "#800026", "#ffffff"),
    (24, "#bd0026", "#ffffff"),
    (18, "#e31a1c", "#ffffff"),
    (12, "#fd8d3c", "#000000"),
    (8, "#fed976", "#000000"),
    (6, "#ffff99", "#000000"),
    (4, "#08519c", "#ffffff"),
    (3, "#3182bd", "#000000"),
    (2, "#6baed6", "#000000"),
    (1, "#9ecae1", "#000000"),
    (0.1, "#bdd7e7", "#000000"),
)

_REGIONS = {
    "AB": "Alberta", "AK": "Alaska", "AZ": "Arizona", "BC": "British Columbia", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DC": "District of Columbia", "IA": "Iowa", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "MA": "Massachusetts", "MB": "Manitoba", "MD": "Maryland",
    "ME": "Maine", "MI": "Michigan", "MN": "Minnesota", "MO": "Missouri", "MT": "Montana",
    "NB": "New Brunswick", "NC": "North Carolina", "ND": "North Dakota", "NE": "Nebraska",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NV": "Nevada", "NY": "New York",
    "OH": "Ohio", "ON": "Ontario", "OR": "Oregon", "PA": "Pennsylvania", "QC": "Quebec",
    "RI": "Rhode Island", "SD": "South Dakota", "SK": "Saskatchewan", "TN": "Tennessee", "UT": "Utah",
    "VA": "Virginia", "VT": "Vermont", "WA": "Washington", "WI": "Wisconsin", "WV": "West Virginia",
    "WY": "Wyoming",
}  # fmt: skip
_CANADA = frozenset({"AB", "BC", "MB", "NB", "ON", "QC", "SK"})
_KINDS = {"pass": "Mountain pass", "resort": "Ski resort"}


def load_places(static_dir: Path) -> list[dict[str, Any]]:
    """The place list of ``places.js``, whose array is JSON apart from comment lines."""
    path = Path(static_dir) / "places.js"
    match = re.search(
        r"^export const US_PLACES = (\[\n.*?\n\]);$",
        path.read_text(encoding="utf-8"),
        re.M | re.S,
    )
    if match is None:
        raise ValueError(f"No US_PLACES array in {path}")
    places = json.loads(re.sub(r"^\s*//.*$", "", match.group(1), flags=re.M))
    if not places:
        raise ValueError(f"No places in {path}")
    seen: set[str] = set()
    for place in places:
        if place["id"] in seen or not _ID_RE.fullmatch(place["id"]):
            raise ValueError(
                f"Repeated or unusable place id in {path}: {place['id']!r}"
            )
        seen.add(place["id"])
    return places


def format_snow(inches: float) -> str:
    """``fmtSnow`` of charts.js in inches: 0″, <0.1″, 0.4″, 11″."""
    if inches < 0.005:
        return "0″"
    if inches < 0.1:
        return "<0.1″"
    if inches < 0.95:
        # JavaScript's toFixed rounds an exact half up.
        return f"{Decimal(inches).quantize(Decimal('0.1'), ROUND_HALF_UP)}″"
    return f"{math.floor(inches + 0.5)}″"


def format_range(low: float, high: float) -> str:
    """The low to high range under a total; empty when even the high end is nothing."""
    top = format_snow(high)
    return "" if top == format_snow(0) else f"{format_snow(low)}–{top}"


def pick_grid(manifest: dict[str, Any], lat: float, lon: float) -> str | None:
    """The grid the site samples for a point: a mountain corridor if one covers it (``_pickGrid``)."""
    best, best_score = None, -1.0
    for grid_id, meta in manifest["grids"].items():
        (south, west), (north, east) = meta["bounds"]
        if not (south <= lat <= north and west <= lon <= east):
            continue
        score = (
            meta["width"] * meta["height"] / max(1e-6, (north - south) * (east - west))
        )
        if grid_id != "conus":
            score += 1e9
        if score > best_score:
            best, best_score = grid_id, score
    return best


def sample_points(
    cycle_dir: Path, manifest: dict[str, Any], points: Sequence[tuple[float, float]]
) -> np.ndarray:
    """Snow totals in inches at ``(lat, lon)`` points, shape ``(points, CARD_LEADS, p10 p50 p90)``.

    A point outside every grid is NaN.
    """
    leads = manifest["lead_hours"]
    frames = [
        max((i for i, lead in enumerate(leads) if lead <= want), default=0)
        for want in CARD_LEADS
    ]
    snow_max = float(manifest["snow_max_in"])
    out = np.full((len(points), len(CARD_LEADS), 3), np.nan)

    by_grid: dict[str, list[int]] = defaultdict(list)
    for i, (lat, lon) in enumerate(points):
        grid_id = pick_grid(manifest, lat, lon)
        if grid_id is not None:
            by_grid[grid_id].append(i)

    for grid_id, indices in by_grid.items():
        meta = manifest["grids"][grid_id]
        (south, west), (north, east) = meta["bounds"]
        width, height, n_frames = meta["width"], meta["height"], meta["frames"]
        lat = np.array([points[i][0] for i in indices], dtype=np.float64)
        lon = np.array([points[i][1] for i in indices], dtype=np.float64)
        fx = np.clip((lon - west) / (east - west), 0.0, 1.0) * (width - 1)
        fy = np.clip((north - lat) / (north - south), 0.0, 1.0) * (height - 1)
        x0, y0 = np.floor(fx).astype(np.intp), np.floor(fy).astype(np.intp)
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
        tx, ty = fx - x0, fy - y0

        packed = np.frombuffer(
            gzip.decompress((cycle_dir / grid_id / "snow_qpf.bin.gz").read_bytes()),
            dtype=np.uint8,
        ).reshape((4, n_frames, height, width))
        # Undo the deltas of planar_td_sd_v3 for only the rows the points touch.
        rows, inverse = np.unique(np.concatenate((y0, y1)), return_inverse=True)
        r0, r1 = inverse[: len(indices)], inverse[len(indices) :]
        cube = np.cumsum(
            packed[:3][:, : max(frames) + 1][:, :, rows], axis=3, dtype=np.uint8
        )
        cube = np.cumsum(cube, axis=1, dtype=np.uint8)[:, frames]
        value = snow_max * np.square(cube * (1 / 255))
        sampled = (
            (1 - tx) * (1 - ty) * value[:, :, r0, x0]
            + tx * (1 - ty) * value[:, :, r0, x1]
            + (1 - tx) * ty * value[:, :, r1, x0]
            + tx * ty * value[:, :, r1, x1]
        )
        # Channels are p50, p90, p10.
        out[indices] = sampled[[2, 0, 1]].transpose(2, 1, 0)
    return out


@dataclass(frozen=True)
class _Spot:
    """A place or resort with its sampled totals."""

    kind: str  # "p" or "r"
    id: str
    name: str
    state: str
    label: str | None
    totals: tuple[tuple[float, float, float], ...]  # (p10, p50, p90) per CARD_LEADS

    @property
    def where(self) -> str:
        country = "Canada" if self.state in _CANADA else "USA"
        return f"{_REGIONS.get(self.state, self.state)}, {country}"


@lru_cache(maxsize=None)
def _font(mono: bool, size: int) -> ImageFont.FreeTypeFont:
    name = "JetBrainsMono-Medium.ttf" if mono else "Inter-Medium.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


@lru_cache(maxsize=None)
def _rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """Antialiased rounded rectangle; Pillow only draws hard edges."""
    big = Image.new("L", (width * 4, height * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle(
        (0, 0, width * 4 - 1, height * 4 - 1), radius * 4, fill=255
    )
    return big.resize((width, height), Image.Resampling.LANCZOS)


def _text(
    draw: ImageDraw.ImageDraw, x: float, y: float, text: str, size: int,
    *, fill: str = _INK, mono: bool = False, anchor: str = "ls",
) -> None:  # fmt: skip
    draw.text((x, y), text, font=_font(mono, size), fill=fill, anchor=anchor)


def _fit(text: str, max_width: float, largest: int, smallest: int) -> tuple[str, int]:
    """``text`` and a size at which it fits ``max_width``, shortened at the smallest size."""
    for size in range(largest, smallest - 1, -4):
        if _font(False, size).getlength(text) <= max_width:
            return text, size
    while _font(False, smallest).getlength(f"{text}…") > max_width:
        text = text[:-1].rstrip()
    return f"{text}…", smallest


def _pill(
    card: Image.Image,
    x: int,
    y: int,
    height: int,
    inches: float,
    size: int,
    min_width: int,
) -> int:
    """An amount on its map color; returns the pill's width."""
    label = format_snow(inches)
    fill, ink = next(
        ((f, i) for low, f, i in _SNOW_BINS if inches >= low), (_LINE, _INK)
    )
    width = max(
        min_width, math.ceil(_font(True, size).getlength(label)) + height // 2 * 2
    )
    card.paste(
        fill, (x, y, x + width, y + height), _rounded_mask(width, height, height // 2)
    )
    _text(
        ImageDraw.Draw(card),
        x + width / 2,
        y + height / 2,
        label,
        size,
        fill=ink,
        mono=True,
        anchor="mm",
    )
    return width


def _base_card(site_name: str, date: str, icon_path: Path) -> Image.Image:
    """Paper with the footer every card shares."""
    card = Image.new("RGB", (CARD_W, CARD_H), _PAPER)
    draw = ImageDraw.Draw(card)
    draw.rectangle((_MARGIN, 520, CARD_W - _MARGIN - 1, 521), fill=_LINE)
    with Image.open(icon_path) as icon:
        card.paste(
            icon.convert("RGB").resize((40, 40), Image.Resampling.LANCZOS),
            (_MARGIN, 548),
            _rounded_mask(40, 40, 9),
        )
    _text(draw, 126, 578, site_name, 28)
    _text(draw, CARD_W - _MARGIN, 578, date, 26, fill=_MUTED, anchor="rs")
    return card


def _spot_card(base: Image.Image, spot: _Spot) -> Image.Image:
    card = base.copy()
    draw = ImageDraw.Draw(card)
    name, size = _fit(spot.name, CARD_W - 2 * _MARGIN, 76, 48)
    _text(draw, _MARGIN - 2, 140, name, size)
    _text(
        draw,
        _MARGIN,
        192,
        " · ".join(filter(None, (spot.where, spot.label))),
        30,
        fill=_MUTED,
    )
    _text(draw, _MARGIN, 276, "Expected snow", 30)
    for i, (label, (low, mid, high)) in enumerate(zip(_DAY_LABELS, spot.totals)):
        x = _MARGIN + i * 352
        _text(draw, x, 328, label, 26, fill=_MUTED)
        _pill(card, x, 348, 92, mid, 52, 200)
        _text(draw, x, 488, format_range(low, high), 30, fill=_MUTED, mono=True)
    return card


def _home_card(base: Image.Image, spots: Sequence[_Spot]) -> Image.Image:
    card = base.copy()
    draw = ImageDraw.Draw(card)
    days = CARD_LEADS.index(72)
    top = sorted(
        (
            s
            for s in spots
            if s.kind == "p" and format_snow(s.totals[days][1]) != format_snow(0)
        ),
        key=lambda s: -s.totals[days][1],
    )[:4]
    _text(draw, _MARGIN - 2, 140, "Where will it snow?", 76)
    subtitle = (
        "Most snow expected over 3 days"
        if top
        else "Little or no snow expected over 3 days"
    )
    _text(draw, _MARGIN, 196, subtitle, 30, fill=_MUTED)
    for i, spot in enumerate(top):
        x, y = _MARGIN + (i % 2) * 540, 260 + (i // 2) * 124
        width = _pill(card, x, y, 68, spot.totals[days][1], 34, 124)
        name, size = _fit(spot.name, 540 - width - 40, 32, 26)
        _text(draw, x + width + 20, y + 30, name, size)
        _text(
            draw,
            x + width + 20,
            y + 62,
            _REGIONS.get(spot.state, spot.state),
            22,
            fill=_MUTED,
        )
    return card


def _save(card: Image.Image, path: Path) -> None:
    card.quantize(colors=96, dither=Image.Dither.NONE).save(path, "PNG")


def _draw_spot(job: tuple[Image.Image, _Spot, Path]) -> None:
    base, spot, cards = job
    _save(_spot_card(base, spot), cards / spot.kind / f"{spot.id}.png")


def _draw_cards(cards: Path, base: Image.Image, spots: Sequence[_Spot]) -> None:
    for kind in ("p", "r"):
        (cards / kind).mkdir(parents=True, exist_ok=True)
    _save(_home_card(base, spots), cards / "home.png")
    with ProcessPoolExecutor() as pool:
        list(
            pool.map(_draw_spot, ((base, spot, cards) for spot in spots), chunksize=16)
        )


def _share_tags(
    spot: _Spot, site_name: str, date: str, cycle_id: str, has_card: bool
) -> dict[str, str]:
    """Head tags of ``/?p=<id>`` or ``/?r=<slug>``."""
    one, three, seven = (
        (
            f"{format_snow(mid)} ({format_range(low, high)})"
            if format_range(low, high)
            else format_snow(mid)
        )
        for low, mid, high in spot.totals
    )
    url = f"{SITE_URL}/?{spot.kind}={spot.id}"
    tags = {
        "title": f"{spot.name}, {spot.state} snow forecast | {site_name}",
        "description": (
            f"Expected snow at {spot.name}: {one} in 1 day, {three} in 3 days, "
            f"{seven} in 7 days. Forecast from {date}."
        ),
        "url": url,
        # The ski site has the full page for each resort.
        "canonical": f"{SKI_URL}/resort/{spot.id}" if spot.kind == "r" else url,
    }
    if has_card:
        tags["image"] = f"{SITE_URL}/cards/{spot.kind}/{spot.id}.png?v={cycle_id}"
    return tags


def _resort_totals(cycle_dir: Path, slug: str) -> np.ndarray:
    """A resort's mid-mountain totals, shape ``(CARD_LEADS, p10 p50 p90)``."""
    path = cycle_dir / "resorts" / f"{slug}.json"
    windows = json.loads(path.read_text(encoding="utf-8"))["windows"]
    return np.array(
        [
            [windows[label]["mid"][key] for key in ("p10_in", "p50_in", "p90_in")]
            for label in _RESORT_WINDOWS
        ]
    )


def _spots(
    cycle_dir: Path, manifest: dict[str, Any], places: Sequence[dict[str, Any]]
) -> list[_Spot]:
    resorts = json.loads((cycle_dir / "summary.json").read_text(encoding="utf-8"))
    rows = [("p", p["id"], p, _KINDS.get(p["kind"])) for p in places]
    rows += [("r", r["slug"], r, _KINDS["resort"]) for r in resorts]
    totals = [
        *sample_points(cycle_dir, manifest, [(p["lat"], p["lon"]) for p in places]),
        *(_resort_totals(cycle_dir, r["slug"]) for r in resorts),
    ]
    spots = []
    for (kind, spot_id, row, label), sampled in zip(rows, totals):
        if not _ID_RE.fullmatch(spot_id):
            raise ValueError(f"Unusable resort slug: {spot_id!r}")
        if np.isnan(sampled).any():
            logger.warning("No forecast grid covers %s; it gets no preview", spot_id)
            continue
        spots.append(
            _Spot(
                kind,
                spot_id,
                row["name"],
                row["state"],
                label,
                tuple(map(tuple, sampled.tolist())),
            )
        )
    return spots


def _write_previews(
    out_dir: Path, cycle_dir: Path, static_dir: Path, places: Sequence[dict[str, Any]]
) -> None:
    manifest = json.loads((cycle_dir / "manifest.json").read_text(encoding="utf-8"))
    spots = _spots(cycle_dir, manifest, places)
    index = (static_dir / "index.html").read_text(encoding="utf-8")
    name = re.search(r'<meta property="og:site_name" content="([^"]+)"', index)
    if name is None:
        raise ValueError("index.html has no og:site_name")
    site_name = name.group(1)
    init = datetime.fromisoformat(manifest["init_time_utc"]).astimezone(
        ZoneInfo("America/New_York")
    )
    date = f"{init:%b} {init.day}, {init.hour % 12 or 12} {init:%p} ET"

    cards = out_dir / "cards"
    try:
        _draw_cards(
            cards,
            _base_card(site_name, f"Forecast from {date}", static_dir / "icon-512.png"),
            spots,
        )
        has_cards = True
    except Exception:
        # The forecast matters more than its previews.
        logger.exception("Preview cards failed; publishing without new ones")
        shutil.rmtree(cards, ignore_errors=True)
        has_cards = False

    for kind in ("p", "r"):
        (out_dir / "share" / kind).mkdir(parents=True, exist_ok=True)
    for spot in spots:
        tags = _share_tags(spot, site_name, date, manifest["cycle_id"], has_cards)
        (out_dir / "share" / spot.kind / f"{spot.id}.json").write_text(
            json.dumps(tags, ensure_ascii=False), encoding="utf-8"
        )


def write_share_files(
    out_dir: Path, cycle_dir: Path, static_dir: Path
) -> dict[str, int]:
    """Write the sitemap, preview cards and per-place head tags into the site.

    A broken place list raises. Anything else that goes wrong is logged: the
    site is then published without previews, and ``cards/home.png`` is a plain
    logo card so that no page points at a missing image.
    """
    places = load_places(static_dir)
    urls = [
        f"{SITE_URL}/",
        f"{SITE_URL}/about",
        *(f"{SITE_URL}/?p={p['id']}" for p in places),
    ]
    (out_dir / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{url}</loc></url>\n" for url in urls)
        + "</urlset>\n",
        encoding="utf-8",
    )
    try:
        _write_previews(out_dir, cycle_dir, static_dir, places)
    except Exception:
        logger.exception("Link previews failed; publishing without them")
    home = out_dir / "cards" / "home.png"
    if not home.is_file():
        home.parent.mkdir(exist_ok=True)
        shutil.copy2(FALLBACK_CARD, home)

    written = [
        out_dir / "sitemap.xml",
        *(out_dir / "cards").rglob("*.png"),
        *(out_dir / "share").rglob("*.json"),
    ]
    return {
        path.relative_to(out_dir).as_posix(): path.stat().st_size for path in written
    }
