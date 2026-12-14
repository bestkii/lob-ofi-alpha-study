"""Vector artwork shared by the paper and its five stand-alone figures."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

NAVY = "#102D42"
INK = "#18354A"
GREY = "#496273"
LIGHT = "#D0DEE3"
FAINT = "#EDF3F5"
TEAL = "#006B62"
MINT = "#94E1D2"
BLUE = "#295C9E"
RUST = "#A94713"
GOLD = "#FFCE91"
WHITE = "#FFFFFF"
MONO = "Mono"
BODY = "Text"
BOLD = "Bold"
TITLE = "Heading"
WIDTH = 518
HEIGHTS = [197, 193, 192, 181, 194]


def register():
    base = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, file, builtin in (
        (TITLE, "georgiab", "Times-Bold"),
        (BODY, "segoeui", "Helvetica"),
        (BOLD, "segoeuib", "Helvetica-Bold"),
        (MONO, "consola", "Courier"),
    ):
        path = base / f"{file}.ttf"
        if path.is_file():
            fm.registerFont(TTFont(name, str(path)))
        else:
            reference = fm.getFont(builtin)
            fm.registerFont(fm.Font(name, reference.face.name, reference.encoding.name))


class Surface:
    """Top-left point coordinates. Text positions are baseline coordinates."""

    def __init__(self, canvas, height, left=0, top=0):
        self.c = canvas
        self.top = top
        self.left = left
        self.height = height

    def child(self, x, y):
        return Surface(self.c, self.height, self.left + x, self.top + y)

    def x(self, v):
        return self.left + v

    def y(self, v):
        return self.height - self.top - v

    def text(self, x, y, value, size=9, color=INK, font=BODY, align="left", limit=None):
        value = str(value)
        w = fm.stringWidth(value, font, size)
        if limit and w > limit + 0.3:
            raise ValueError(f"Text does not fit ({w:.1f} > {limit:.1f} pt) {value}")
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        offset = {"left": 0, "center": w * 0.5, "right": w}[align]
        self.c.drawString(self.x(x) - offset, self.y(y), value)

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(self.x(x), self.y(y + h), w, h, stroke=0, fill=1)

    def line(self, x, y, u, v, color=LIGHT, width=0.6, dash=()):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.setDash(list(dash))
        self.c.line(self.x(x), self.y(y), self.x(u), self.y(v))
        self.c.setDash()

    def marker(self, x, y, color, other=False, r=2.3):
        self.c.setFillColor(HexColor(WHITE if other else color))
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(1.1)
        if other:
            self.c.rect(self.x(x - r), self.y(y + r), r * 2, r * 2, stroke=1, fill=1)
        else:
            self.c.circle(self.x(x), self.y(y), r, stroke=0, fill=1)

    def key(self, x, y, label, color, other=False):
        self.line(x, y - 3, x + 17, y - 3, color, 1.35, (4, 2) if other else ())
        self.marker(x + 8.5, y - 3, color, other, 2.1)
        self.text(x + 22, y, label, 8, GREY, BOLD)


class Numbers:
    def __init__(self, root):
        aug = root / "august" / "verified"

        def json_data(path):
            return json.loads(path.read_text(encoding="utf8"))

        self.summary = json_data(aug / "study.json")
        run = root / "week2" / "runs" / "b97745654dd79de7"
        self.july = json_data(run / "validation.json")["scores"]
        self.schedule = json_data(root / "diagnostics" / "weekly" / "summary.json")
        with (aug / "execution.csv").open(encoding="utf8", newline="") as file:
            self.trade = [
                r
                for r in csv.DictReader(file)
                if r["rule"] == "fixed"
                and r["direction"] == "symmetric"
                and r["h"] == "1"
            ]

    def score(self, name, h=1, mode="static"):
        (r,) = [
            s
            for s in self.july
            if s["model"] == name and s["mode"] == mode and s["horizon"] == h
        ]
        return r

    def grid(self, asset, amount=10000, delay=200):
        (row,) = [
            s
            for s in self.trade
            if s["symbol"] == asset + "USDT"
            and s["delay"] == str(delay)
            and s["amount"] == str(amount)
        ]
        return row

    def path(self, rule):
        (row,) = [
            r
            for r in self.summary["anchors"]
            if r["symbol"] == "BTCUSDT" and r["h"] == 1 and r["rule"] == rule
        ]
        return row

    def bins(self, asset):
        (row,) = [
            r
            for r in self.summary["forecasts"]
            if r["symbol"] == asset + "USDT" and r["h"] == 1
        ]
        return row["calibration"]

    def refit(self, asset):
        (row,) = [
            r for r in self.schedule if r["symbol"] == asset + "USDT" and r["h"] == 1
        ]
        return row


def ladder(g, d):
    tracks = [
        ("ridge0", "0", "Price + skew", "Ridge"),
        ("ridge1", "1", "+ L1 flow", "Ridge"),
        ("ridge2", "2", "+ depth", "Ridge"),
        ("ridge3", "3", "+ prints*", "Ridge"),
        ("gb4", "4", "Book + prints*", "Tree"),
        ("gb_book", "4", "Book only", "Tree"),
    ]
    left = 151
    g.rect(0, 3, WIDTH, 22, FAINT)
    for x, txt in [(6, "Tier"), (36, "Inputs"), (112, "Fit"), (left, "R² (%)")]:
        g.text(x, 18, txt, 8.2, GREY, BOLD)
    for x, txt in [(384, "R²"), (452, "Gain (pp)"), (511, "HAC t")]:
        g.text(x, 18, txt, 8.2, GREY, BOLD, "right")
    base = d.score("ridge0")["base"]["r2"]
    for i, (key, tier, caption, model) in enumerate(tracks):
        row = d.score(key)
        value = 100 * row["base"]["r2"]
        difference = value - base * 100
        y = 40 + i * 24
        proxy = bool(row["proxy"])
        color = RUST if proxy else (TEAL if key == "gb_book" else BLUE)
        if i == 5:
            g.rect(0, y - 15, WIDTH, 23, "#E2F2EF")
        g.text(12, y, tier, 9, GREY, MONO, "center")
        g.text(36, y, caption, 8.8, color if proxy else INK, BOLD if i == 5 else BODY)
        g.text(112, y, model, 8.6, GREY)
        g.rect(left, y - 7, 184, 6, "#DCE6EA")
        g.rect(left, y - 7, value / 12 * 184, 6, color)
        x0 = left + value / 12 * 184
        if proxy:
            for z in range(left + 3, int(x0) - 3, 6):
                g.line(z, y - 1.5, z + 2.7, y - 6.5, WHITE, 0.8)
        g.text(384, y, f"{value:.3f}", 9, INK, MONO, "right")
        g.text(452, y, f"{difference:+.3f}" if i else "ref.", 9, INK, MONO, "right")
        g.text(
            511,
            y,
            f"{row['vs_static_ridge0_nw_t']:.2f}" if i else "ref.",
            9,
            INK,
            MONO,
            "right",
        )
    g.line(
        left + base * 100 / 12 * 184,
        27,
        left + base * 100 / 12 * 184,
        166,
        NAVY,
        0.7,
        (2, 2),
    )
    g.text(5, 190, "* Striped rows use archived trade timestamps.", 8.2, RUST, BOLD)
    g.text(511, 190, "Highlighted row = frozen study model", 8.2, TEAL, BOLD, "right")


def axes(g, w, labels, levels, top=47, bottom=158, left=28, fmt=lambda n: str(n)):
    right = w - 7
    n = len(labels)
    distance = (right - left) / n

    def px(i):
        return left + distance * (0.5 + i)

    def py(v):
        return bottom - (bottom - top) * (v - levels[0]) / (levels[-1] - levels[0])

    for v in levels:
        g.line(
            left,
            py(v),
            right,
            py(v),
            "#869CAA" if v == 0 else LIGHT,
            0.7 if v == 0 else 0.45,
        )
        g.text(left - 5, py(v) + 2.9, fmt(v), 7.7, GREY, MONO, "right")
    for i, label in enumerate(labels):
        g.text(px(i), bottom + 13, label, 7.8, GREY, BODY, "center", distance + 1)
    return px, py, distance


def series(g, ax, values, color, other=False):
    px, py, _ = ax
    for k in range(1, len(values)):
        g.line(
            px(k - 1),
            py(values[k - 1]),
            px(k),
            py(values[k]),
            color,
            1.5,
            (4, 2) if other else (),
        )
    for k, v in enumerate(values):
        g.marker(px(k), py(v), color, other)


def delay(g, d):
    left, right = g, g.child(267, 0)
    g.line(258, 6, 258, 188, LIGHT)
    left.text(2, 13, "A   /   Forecast R² (%)", 10, INK, BOLD)
    right.text(2, 13, "B   /   Gross return per fill (bp)", 10, INK, BOLD)
    left.key(2, 31, "June fit", TEAL)
    left.key(91, 31, "Weekly refit", BLUE, True)
    right.key(2, 31, "BTC", TEAL)
    right.key(74, 31, "ETH", BLUE, True)
    horizons = (1, 5, 10, 30, 60, 300)
    latencies = (0, 200, 500, 1000, 5000)
    a = axes(left, 251, horizons, [-2, 0, 2, 4, 6, 8, 10])
    b = axes(
        right,
        251,
        latencies,
        [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3],
        left=30,
        fmt=lambda x: f"{x:.1f}",
    )
    for mode, asset, color, other in [
        ("static", "BTC", TEAL, False),
        ("weekly", "ETH", BLUE, True),
    ]:
        values = [d.score("gb_book", h, mode)["base"]["r2"] * 100 for h in horizons]
        series(left, a, values, color, other)
        series(
            right,
            b,
            [float(d.grid(asset, delay=lat)["gross_bps"]) for lat in latencies],
            color,
            other,
        )
    left.text(135, 188, "Prediction horizon (seconds)", 8.2, GREY, BOLD, "center")
    right.text(135, 188, "One-way latency (ms)", 8.2, GREY, BOLD, "center")


def calibration(g, d):
    g.line(258, 4, 258, 189, LIGHT)
    for k, symbol in enumerate(("BTC", "ETH")):
        child = g.child(k * 267, 0)
        bins = d.bins(symbol)
        child.text(3, 13, f"{symbol}   /   Return by signal group (bp)", 9.6, INK, BOLD)
        child.rect(4, 24, 10, 7, TEAL)
        child.text(19, 31, "Realized", 8, GREY, BOLD)
        child.key(67, 31, "Predicted", BLUE)
        child.line(146, 28, 160, 28, RUST, 1.4, (3, 1.8))
        child.text(164, 31, "Half-spread", 8, GREY, BOLD)
        ax = axes(
            child,
            251,
            list(range(1, 11)),
            [-0.5, -0.25, 0, 0.25, 0.5],
            top=47,
            bottom=144,
            left=31,
            fmt=lambda n: f"{n:.2f}",
        )
        x, y, step = ax
        for i, r in enumerate(bins):
            v = r["return_bps"]
            child.rect(
                x(i) - step * 0.31, min(y(v), y(0)), step * 0.62, abs(y(v) - y(0)), TEAL
            )
            if i:
                child.line(
                    x(i - 1),
                    y(bins[i - 1]["half_spread_bps"]),
                    x(i),
                    y(r["half_spread_bps"]),
                    RUST,
                    1.35,
                    (3, 1.8),
                )
        series(child, ax, [r["forecast_bps"] for r in bins], BLUE, False)
        child.text(136, 175, "Low to high forecast", 8.2, GREY, BOLD, "center")
        child.text(
            136,
            189,
            f"Median half-spread by bin: {min(z['half_spread_bps'] for z in bins):.4f} to {max(z['half_spread_bps'] for z in bins):.4f} bp",
            7.6,
            GREY,
            BODY,
            "center",
        )


def waterfall(g, d):
    for k, (rule, label) in enumerate(
        (
            ("fixed", "A   /   Aggressive, both legs"),
            ("quote", "B   /   Passive entry, aggressive exit"),
        )
    ):
        r = d.path(rule)
        child = g.child(k * 267, 0)
        child.text(3, 12, label, 9.7, INK, BOLD)
        child.text(3, 27, f"{r['filled']:,} fills   /   mean bp per fill", 8.3, GREY)
        g.line(258, 5, 258, 177, LIGHT)
        names = ["Mid", "Time", "Book", "Fees", "Net"]
        x, y, _ = axes(
            child, 251, names, [-4, -3, -2, -1, 0, 1], top=39, bottom=142, left=21
        )
        values = [
            r["decision_bps"],
            r["actual_bps"],
            r["gross_bps"],
            r["net_bps"],
            r["net_bps"],
        ]
        for i, v in enumerate(values):
            total = i in [0, 4]
            orig = 0 if total else values[i - 1]
            change = v - orig
            color = NAVY if i == 4 else (TEAL if v >= orig else RUST)
            height = abs(y(v) - y(orig))
            child.rect(x(i) - 11, min(y(orig), y(v)), 22, max(0.8, height), color)
            if i < 4:
                child.line(x(i) + 11, y(v), x(i + 1) - 11, y(v), GREY, 0.7, (2, 1.5))
            label_y = (
                min(y(orig), y(v)) - 4
                if i in (0, 4) and change > 0
                else max(y(orig), y(v)) + 14
            )
            if i in (3, 4):
                label_y = (y(orig) + y(v)) / 2 + 2.5
                child.rect(x(i) - 17, label_y - 9, 34, 12, color)
            else:
                child.rect(x(i) - 14, label_y - 7.5, 28, 9, WHITE)
            child.text(
                x(i),
                label_y,
                f"{change:+.2f}",
                8.1,
                WHITE if i in (3, 4) else INK,
                BOLD,
                "center",
            )
        child.text(
            133,
            175,
            f"Before fees   {r['gross_bps']:+.3f} bp     /     Net   {r['net_bps']:+.3f} bp",
            8.3,
            NAVY,
            BOLD,
            "center",
        )


def scale(g, d):
    sizes = [100, 10000, 50000, 200000]
    left, right = g, g.child(267, 0)
    left.text(2, 13, "A   /   Depth cost (bp per fill)", 9.6, INK, BOLD)
    right.text(2, 13, "B   /   One-second R² (%)", 9.6, INK, BOLD)
    left.key(3, 30, "BTC", TEAL)
    left.key(68, 30, "ETH", BLUE, True)
    g.line(258, 5, 258, 187, LIGHT)
    ax = axes(
        left,
        251,
        ["100", "10,000", "50,000", "200,000"],
        [0, 0.2, 0.4, 0.6, 0.8],
        top=44,
        bottom=153,
        left=28,
        fmt=lambda x: f"{x:.1f}",
    )
    x, y, _ = ax
    for asset, color, other in [("BTC", TEAL, False), ("ETH", BLUE, True)]:
        series(
            left,
            ax,
            [-float(d.grid(asset, q)["depth_change_bps"]) for q in sizes],
            color,
            other,
        )
    left.text(135, 184, "Entry size (USDT)", 8.2, GREY, BOLD, "center")
    right.rect(3, 23, 11, 7, TEAL)
    right.text(18, 30, "Static", 8, GREY, BOLD)
    right.rect(72, 23, 11, 7, BLUE)
    right.line(74, 30, 79, 23, WHITE, 0.8)
    right.text(88, 30, "Weekly", 8, GREY, BOLD)
    x, y, _ = axes(
        right,
        251,
        ["July BTC", "Aug BTC", "Aug ETH"],
        [0, 3, 6, 9, 12],
        top=44,
        bottom=153,
        left=20,
    )
    for i, item in enumerate([None, d.refit("BTC"), d.refit("ETH")]):
        for mode, offset, color in [("static", -14, TEAL), ("weekly", 14, BLUE)]:
            val = (
                item[mode + "_r2"]
                if item
                else d.score("gb_book", mode=mode)["base"]["r2"]
            ) * 100
            xx = x(i) + offset
            right.rect(xx - 10, y(val), 20, y(0) - y(val), color)
            if mode == "weekly":
                y0 = y(0)
                while y0 - 6 > y(val):
                    for u in (xx - 9, xx):
                        right.line(u, y0 - 1, u + 5, y0 - 6, WHITE, 0.55)
                    y0 -= 7
            right.text(xx, y(val) - 4, f"{val:.2f}", 7.7, NAVY, MONO, "center")
    right.text(135, 184, "Evaluation month and asset", 8.2, GREY, BOLD, "center")


FIGURES = (ladder, delay, calibration, waterfall, scale)
