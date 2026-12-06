"""Static SEO pages: "<Make> <Model> depreciation in Germany", one per popular model, generated
from the data and the model.   uv run python -m autoval.pages"""

from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd

from autoval.data import LISTING_YEAR, PROCESSED, ROOT
from autoval.model import Valuator

SITE = "https://krish2248.github.io/Auto-Valuator/"
TOP = 24
KM_PER_YEAR = 15_000


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def euro(v: float) -> str:
    return f"€{round(v / 100) * 100:,.0f}"


def chart(curve: pd.DataFrame, actual: pd.Series) -> str:
    w, h, left, right, top, bottom = 640, 280, 60, 16, 14, 36
    ymax = float(max(curve.high.max(), actual.max() if len(actual) else 0) * 1.08)
    step = 10 ** np.floor(np.log10(ymax))
    ymax = float(np.ceil(ymax / step) * step)
    years = list(range(2011, LISTING_YEAR + 1))

    def x(y: float) -> float:
        return left + (y - 2011) / (LISTING_YEAR - 2011) * (w - left - right)

    def yv(v: float) -> float:
        return h - bottom - v / ymax * (h - top - bottom)

    grid = "".join(
        f'<line class="axis" x1="{left}" x2="{w - right}" y1="{yv(f * ymax):.1f}" y2="{yv(f * ymax):.1f}"/>'
        f'<text class="axis-lab" x="{left - 8}" y="{yv(f * ymax) + 4:.1f}" text-anchor="end">€{f * ymax / 1000:.0f}k</text>'
        for f in (0, 0.25, 0.5, 0.75, 1)
    )
    xl = "".join(f'<text class="axis-lab" x="{x(y):.1f}" y="{h - 12}" text-anchor="middle">{y}</text>' for y in years if (y - 2011) % 2 == 0)
    band = "M" + "L".join(f"{x(r.year):.1f},{yv(r.high):.1f}" for r in curve.itertuples()) + "L" + "L".join(f"{x(r.year):.1f},{yv(r.low):.1f}" for r in curve[::-1].itertuples()) + "Z"
    line = "M" + "L".join(f"{x(r.year):.1f},{yv(r.likely):.1f}" for r in curve.itertuples())
    dots = "".join(f'<circle class="dep-you" r="5" cx="{x(y):.1f}" cy="{yv(v):.1f}"><title>{y}: median listing {euro(v)}</title></circle>' for y, v in actual.items())
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Price by first-registration year: model estimate with 80% range, and median listing prices">{grid}{xl}<path class="dep-band" d="{band}"/><path class="dep-line" d="{line}"/>{dots}</svg>'


def page(make: str, model: str, g: pd.DataFrame, val: Valuator) -> str:
    hp = int(g.hp.median())
    fuel = g.fuel.mode().iat[0]
    gear = g.gear.mode().iat[0]
    cars = [
        {"make": make, "model": model, "year": y, "mileage": KM_PER_YEAR * max(LISTING_YEAR - y, 0.5), "hp": hp, "fuel": fuel, "gear": gear, "offer": "Used"}
        for y in range(2011, LISTING_YEAR + 1)
    ]
    curve = val.predict(cars).assign(year=[c["year"] for c in cars])
    used = g[g.offer == "Used"]
    actual = used.groupby("year").price.median()
    actual = actual[used.groupby("year").size() >= 5]
    by_year = curve.set_index("year").likely
    one, five, ten = by_year[LISTING_YEAR - 1], by_year[LISTING_YEAR - 5], by_year[LISTING_YEAR - 10]
    name = f"{make} {model}"
    title = f"{name} depreciation in Germany — price by age and mileage"
    desc = f"How fast does a {name} lose value in Germany? Based on {len(g):,} AutoScout24 listings: a 5-year-old {name} with {5 * KM_PER_YEAR:,} km lists at about {euro(five)}, {five / one * 100:.0f}% of a 1-year-old's price."
    q = urlencode({"make": make, "model": model, "year": LISTING_YEAR - 5, "mileage": 5 * KM_PER_YEAR, "hp": hp, "fuel": fuel, "gear": gear, "offer": "Used"})
    rows = "".join(
        f"<tr><td>{r.year}</td><td>{LISTING_YEAR - r.year}</td><td>{KM_PER_YEAR * max(LISTING_YEAR - r.year, 0.5):,.0f}</td><td>{euro(r.low)} – {euro(r.high)}</td><td><b>{euro(r.likely)}</b></td><td>{euro(actual[r.year]) if r.year in actual.index else '—'}</td><td>{int((used.year == r.year).sum())}</td></tr>"
        for r in curve.itertuples()
    )
    e = html.escape
    return f"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title><meta name="description" content="{e(desc)}">
<link rel="canonical" href="{SITE}cars/{slug(name)}/"><link rel="icon" href="../../icon.svg" type="image/svg+xml"><link rel="stylesheet" href="../../style.css">
<script>try{{const t=localStorage.getItem('av:theme');if(t)document.documentElement.dataset.theme=t}}catch{{}}</script>
</head><body>
<header class="top"><a class="brand" href="../../"><img src="../../icon.svg" alt="" width="30" height="30"> Auto-Valuator</a></header>
<main class="wrap">
<section class="intro"><h1>{e(name)} depreciation in Germany</h1>
<p>{e(desc)} After 10 years ({10 * KM_PER_YEAR:,} km) it is about {euro(ten)} — {ten / one * 100:.0f}% of the 1-year-old price.</p>
<p><a class="cta" href="../../?{e(q)}">Value a specific {e(name)} →</a></p></section>
<section class="card"><h2>Price by first-registration year</h2>{chart(curve, actual)}
<p class="muted small">Line and band: model estimate (most likely price and 80% range) for a used {e(name)} with {hp} hp, {e(fuel.lower())}, {e(gear.lower())} gearbox and {KM_PER_YEAR:,} km per year. Dots: median asking price of the actual listings for that year (years with at least 5 listings).</p></section>
<section class="card"><h2>Year by year</h2><div class="tablewrap"><table><thead><tr><th>Year</th><th>Age</th><th>km (assumed)</th><th>80% range</th><th>Most likely</th><th>Median listing</th><th>Listings</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="muted small">2021 AutoScout24 asking prices (Kaggle “Germany Cars Dataset”, CC0) — not sale prices, and before the post-2021 rise in used-car prices. Condition, trim and accident history are not in the data.</p></section>
</main><footer class="foot"><a href="../../">Auto-Valuator</a> · <a href="https://github.com/krish2248/Auto-Valuator">source</a></footer></body></html>
"""


def run() -> None:
    df = pd.read_parquet(PROCESSED)
    val: Valuator = joblib.load(ROOT / "models" / "valuator.joblib")
    counts = df[~df.model.str.endswith("(other)")].groupby(["make", "model"]).size().sort_values(ascending=False).head(TOP)
    urls = [SITE]
    for (make, model), _n in counts.items():
        g = df[(df.make == make) & (df.model == model)]
        d = ROOT / "web" / "cars" / slug(f"{make} {model}")
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(page(make, model, g, val), encoding="utf-8")
        urls.append(f"{SITE}cars/{slug(f'{make} {model}')}/")
    (ROOT / "web" / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "".join(f"<url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n"
    )
    (ROOT / "web" / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE}sitemap.xml\n")
    print(f"wrote {len(urls) - 1} model pages + sitemap")


if __name__ == "__main__":
    run()
