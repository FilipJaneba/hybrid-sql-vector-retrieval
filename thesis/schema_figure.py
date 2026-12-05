"""Figure 3.1 of the thesis: diagram of the database schema (selected columns, crow's-foot notation).

The tables, keys and cardinalities are drawn by hand from sql/01_schema.sql (the script does not parse it).
Coordinates: 1 unit = 0.1 mm, viewBox width 1600 = 16 cm at print.
Text widths are measured from the Georgia TTF metrics (hmtx), so boxes fit their text; the font path is the macOS one.
The PNG in the thesis is this SVG converted at 2000 px width (any SVG renderer, e.g. LibreOffice).

Usage:  python thesis/schema_figure.py
Output: thesis/figures/obr-schema.svg
"""
import struct
from pathlib import Path

OUT = Path(__file__).parent / "figures" / "obr-schema.svg"
FONTS = Path("/System/Library/Fonts/Supplemental")

INK, MUTED, LINE, ACCENT, HEAD = "#222222", "#555555", "#555555", "#2a78d6", "#f2f2f0"
FAMILY = "Georgia, 'Times New Roman', serif"


# ---------- minimal TTF advance-width reader ----------
class Metrics:
    def __init__(self, path: Path):
        data = path.read_bytes()
        num = struct.unpack(">H", data[4:6])[0]
        tables = {}
        for i in range(num):
            tag, _, off, ln = struct.unpack(">4sIII", data[12 + 16 * i: 28 + 16 * i])
            tables[tag.decode()] = (off, ln)
        self.upm = struct.unpack(">H", data[tables["head"][0] + 18: tables["head"][0] + 20])[0]
        nhm = struct.unpack(">H", data[tables["hhea"][0] + 34: tables["hhea"][0] + 36])[0]
        hoff = tables["hmtx"][0]
        self.adv = [struct.unpack(">H", data[hoff + 4 * i: hoff + 4 * i + 2])[0] for i in range(nhm)]
        self.cmap = self._cmap(data, tables["cmap"][0])

    @staticmethod
    def _cmap(data, off):
        n = struct.unpack(">H", data[off + 2: off + 4])[0]
        for i in range(n):
            pid, _eid, sub = struct.unpack(">HHI", data[off + 4 + 8 * i: off + 12 + 8 * i])
            so = off + sub
            if struct.unpack(">H", data[so: so + 2])[0] == 4 and pid in (0, 3):
                segx2 = struct.unpack(">H", data[so + 6: so + 8])[0]
                seg = segx2 // 2
                ends = struct.unpack(f">{seg}H", data[so + 14: so + 14 + segx2])
                starts = struct.unpack(f">{seg}H", data[so + 16 + segx2: so + 16 + 2 * segx2])
                deltas = struct.unpack(f">{seg}h", data[so + 16 + 2 * segx2: so + 16 + 3 * segx2])
                ro_off = so + 16 + 3 * segx2
                ros = struct.unpack(f">{seg}H", data[ro_off: ro_off + segx2])
                m = {}
                for k in range(seg):
                    for c in range(starts[k], ends[k] + 1):
                        if c == 0xFFFF:
                            continue
                        if ros[k] == 0:
                            g = (c + deltas[k]) & 0xFFFF
                        else:
                            a = ro_off + 2 * k + ros[k] + 2 * (c - starts[k])
                            g = struct.unpack(">H", data[a: a + 2])[0]
                            if g:
                                g = (g + deltas[k]) & 0xFFFF
                        m[c] = g
                return m
        raise ValueError("no format-4 cmap")

    def width(self, text: str, size: float) -> float:
        total = 0
        for ch in text:
            g = self.cmap.get(ord(ch), 0)
            total += self.adv[min(g, len(self.adv) - 1)]
        return total * size / self.upm


REG = Metrics(FONTS / "Georgia.ttf")
BOLD = Metrics(FONTS / "Georgia Bold.ttf")
ITAL = Metrics(FONTS / "Georgia Italic.ttf")

# ---------- typography and box geometry (units of 0.1 mm) ----------
F_HEAD, F_COL, F_TYPE, F_TAG, F_LEG, F_FOOT = 31, 29, 24, 21, 25, 23
HEADER, ROW, PAD_T, PAD_B, PAD_X = 50, 42, 7, 9, 14
TAG_W = BOLD.width("PK, FK", F_TAG) + 12

# ---------- schema (selected columns; order: PK, FK, others) ----------
TABLES = {
    "product_product_class": [("PK, FK", "product_id", "integer"), ("PK, FK", "class_id", "integer")],
    "product_class": [("PK", "class_id", "integer"), ("", "name", "text")],
    "category": [("PK", "category_id", "integer"), ("", "path", "text"),
                 ("", "level1", "text, gen."), ("", "level2", "text, gen.")],
    "product": [("PK", "product_id", "integer"), ("FK", "category_id", "integer"),
                ("", "name", "text"), ("", "description", "text"),
                ("", "average_rating", "numeric(3,2)"), ("", "review_count", "integer"),
                ("", "attributes", "jsonb"), ("", "doc_text", "text, gen."),
                ("", "search_tsv", "tsvector, gen."), ("", "embedding", "vector(384)")],
    "relevance_label": [("", "query_id", "integer"), ("", "product_id", "integer"),
                        ("", "label", "relevance (enum)")],
    "label_raw": [("PK", "label_id", "integer"), ("FK", "product_id", "integer"),
                  ("FK", "query_id", "integer"), ("", "label", "relevance (enum)")],
    "wands_query": [("PK", "query_id", "integer"), ("", "query_text", "text"),
                    ("", "query_class", "text"), ("", "embedding", "vector(384)")],
}
VIEW_FOOT = ["min(label) FROM label_raw", "GROUP BY query_id, product_id"]


def need_width(name):
    w_head = PAD_X + BOLD.width(name, F_HEAD) + PAD_X + (REG.width("VIEW", F_TAG) + 16 if name == "relevance_label" else 0)
    w_rows = max(PAD_X + TAG_W + REG.width(c, F_COL) + 24 + REG.width(t, F_TYPE) + PAD_X for _, c, t in TABLES[name])
    w = max(w_head, w_rows)
    if name == "relevance_label":
        w = max(w, 2 * PAD_X + max(ITAL.width(t, F_FOOT) for t in VIEW_FOOT))
    return w


for n in TABLES:
    print(f"{n:24s} needs {need_width(n):6.1f}")

W_SIDE = max(need_width(n) for n in ("product_product_class", "product_class", "category",
                                     "label_raw", "wands_query"))
W_SIDE = max(390, round(W_SIDE + 6))
W_MID = max(need_width("product"), need_width("relevance_label"))
W_MID = max(480, round(W_MID + 6))
TOTAL_W, MARGIN = 1600, 4
PRINT_CM = 15.5                     # text block of the FIS template, as figures 4.1 and 4.2
XA = MARGIN
XC = TOTAL_W - MARGIN - W_SIDE
XB = round((XA + W_SIDE + XC) / 2 - W_MID / 2)
print("W_SIDE", W_SIDE, "W_MID", W_MID, "gaps", XB - (XA + W_SIDE), XC - (XB + W_MID))

VGAP = 100          # vertical gap between stacked boxes joined by a relationship


def box_h(name):
    h = HEADER + PAD_T + ROW * len(TABLES[name]) + PAD_B
    return h + (8 + 31 * len(VIEW_FOOT) if name == "relevance_label" else 0)


def row_y(top, i):           # centre line of row i (0-based)
    return top + HEADER + PAD_T + ROW * i + ROW / 2


# ---------- layout ----------
Y_PROD = 52
pos = {}
pos["product"] = (XB, Y_PROD, W_MID)
pos["product_product_class"] = (XA, Y_PROD, W_SIDE)                       # its product_id row = product_id row
pos["product_class"] = (XA, Y_PROD + box_h("product_product_class") + VGAP, W_SIDE)
pos["category"] = (XA, pos["product_class"][1] + box_h("product_class") + VGAP, W_SIDE)
# label_raw: its product_id row (index 1) aligned with product.product_id (index 0)
y_lr = row_y(Y_PROD, 0) - (row_y(0, 1))
pos["label_raw"] = (XC, y_lr, W_SIDE)
pos["wands_query"] = (XC, y_lr + box_h("label_raw") + VGAP, W_SIDE)
pos["relevance_label"] = (XB, Y_PROD + box_h("product") + 90, W_MID)

bottom = max(pos[n][1] + box_h(n) for n in TABLES)
TOTAL_H = round(bottom + MARGIN + 6)

out = []
add = out.append


def text(x, y, s, size, fill=INK, weight=None, style=None, anchor=None):
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-size="{size}"', f'fill="{fill}"']
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if style:
        attrs.append(f'font-style="{style}"')
    if anchor:
        attrs.append(f'text-anchor="{anchor}"')
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    add(f'  <text {" ".join(attrs)}>{s}</text>')


def baseline(yc, size):       # vertical centring of Georgia text (cap/x-height compromise)
    return yc + size * 0.34


def draw_table(name):
    x, y, w = pos[name]
    rows = TABLES[name]
    h = box_h(name)
    view = name == "relevance_label"
    dash = ' stroke-dasharray="9 6"' if view else ""
    add(f'  <!-- {name} -->')
    add(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{HEADER}" fill="{"#ffffff" if view else HEAD}" stroke="none"/>')
    add(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{LINE}" stroke-width="2.2"{dash}/>')
    add(f'  <line x1="{x:.1f}" y1="{y + HEADER:.1f}" x2="{x + w:.1f}" y2="{y + HEADER:.1f}" stroke="{LINE}" stroke-width="1.4"{dash}/>')
    text(x + PAD_X, baseline(y + HEADER / 2, F_HEAD), name, F_HEAD, weight="bold")
    if view:
        text(x + w - PAD_X, baseline(y + HEADER / 2, F_TAG), "VIEW", F_TAG, fill=MUTED, anchor="end")
    for i, (tag, col, typ) in enumerate(rows):
        yc = row_y(y, i)
        if tag:
            text(x + PAD_X, baseline(yc, F_TAG), tag, F_TAG, fill=ACCENT, weight="bold")
        text(x + PAD_X + TAG_W, baseline(yc, F_COL), col, F_COL)
        text(x + w - PAD_X, baseline(yc, F_TYPE), typ, F_TYPE, fill=MUTED, anchor="end")
    if view:
        yf = y + HEADER + PAD_T + ROW * len(rows) + 6
        add(f'  <line x1="{x + PAD_X:.1f}" y1="{yf:.1f}" x2="{x + w - PAD_X:.1f}" y2="{yf:.1f}" stroke="#bbbbbb" stroke-width="1" stroke-dasharray="4 4"/>')
        for j, t in enumerate(VIEW_FOOT):
            text(x + PAD_X, yf + 28 + 31 * j, t, F_FOOT, fill=MUTED, style="italic")


# ---------- crow's-foot glyphs ----------
SW = 2.2


def seg(x1, y1, x2, y2, dash=False):
    d = ' stroke-dasharray="9 6"' if dash else ""
    add(f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{LINE}" stroke-width="{SW}"{d}/>')


def glyph(ex, ey, dx, dy, kind):
    """End on the box edge (ex, ey); (dx, dy) = unit vector pointing away from the box."""
    nx, ny = -dy, dx
    P = lambda t, s: (ex + dx * t + nx * s, ey + dy * t + ny * s)

    def bar(t):
        (a, b), (c, d) = P(t, -11), P(t, 11)
        seg(a, b, c, d)

    def circle(t):
        cx, cy = P(t, 0)
        add(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="#ffffff" stroke="{LINE}" stroke-width="{SW}"/>')

    def crow():
        ax, ay = P(24, 0)
        for s in (-13, 0, 13):
            fx, fy = P(0, s)
            seg(ax, ay, fx, fy)

    if kind == "one":            # exactly one  ||
        bar(10); bar(19)
    elif kind == "zero_one":     # zero or one  o|
        bar(10); circle(29)
    elif kind == "zero_many":    # zero or many o<
        crow(); circle(33)


def path(points, dash=False):
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        seg(x1, y1, x2, y2, dash)


def right(n):
    x, y, w = pos[n]
    return x + w


def left(n):
    return pos[n][0]


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{PRINT_CM:.2f}cm" height="{PRINT_CM * TOTAL_H / TOTAL_W:.2f}cm" '
    f'viewBox="0 0 {TOTAL_W} {TOTAL_H}" font-family="{FAMILY}">')
add('  <title>Obrázek 3.1 – Databázové schéma prototypu (vybrané sloupce, notace vraní nohy)</title>')
add(f'  <rect x="0" y="0" width="{TOTAL_W}" height="{TOTAL_H}" fill="#ffffff"/>')

# relationships first (boxes are drawn over line ends)
add('  <!-- relationships -->')
yp0 = row_y(Y_PROD, 0)                       # product.product_id
yp1 = row_y(Y_PROD, 1)                       # product.category_id
# R2 product 1 — N product_product_class (straight)
seg(right("product_product_class"), yp0, left("product"), yp0)
glyph(left("product"), yp0, -1, 0, "one")
glyph(right("product_product_class"), yp0, 1, 0, "zero_many")
# R1 category 0..1 — N product (elbow)
yc0 = row_y(pos["category"][1], 0)
xe = (right("category") + left("product")) / 2
path([(right("category"), yc0), (xe, yc0), (xe, yp1), (left("product"), yp1)])
glyph(right("category"), yc0, 1, 0, "zero_one")
glyph(left("product"), yp1, -1, 0, "zero_many")
# R3 product_class 1 — N product_product_class (vertical)
xv = XA + W_SIDE / 2
y1 = pos["product_product_class"][1] + box_h("product_product_class")
y2 = pos["product_class"][1]
seg(xv, y1, xv, y2)
glyph(xv, y1, 0, 1, "zero_many")
glyph(xv, y2, 0, -1, "one")
# R4 product 1 — N label_raw (straight)
seg(right("product"), yp0, left("label_raw"), yp0)
glyph(right("product"), yp0, 1, 0, "one")
glyph(left("label_raw"), yp0, -1, 0, "zero_many")
# R5 wands_query 1 — N label_raw (vertical)
xv = XC + W_SIDE / 2
y1 = pos["label_raw"][1] + box_h("label_raw")
y2 = pos["wands_query"][1]
seg(xv, y1, xv, y2)
glyph(xv, y1, 0, 1, "zero_many")
glyph(xv, y2, 0, -1, "one")
# R6 label_raw -> relevance_label (derived view, dashed arrow)
ylab = row_y(pos["label_raw"][1], 3)
yvl = row_y(pos["relevance_label"][1], 2)
xg = (right("product") + left("label_raw")) / 2
path([(left("label_raw"), ylab), (xg, ylab), (xg, yvl), (right("relevance_label") + 12, yvl)], dash=True)
ax = right("relevance_label")
add(f'  <polygon points="{ax:.1f},{yvl:.1f} {ax + 17:.1f},{yvl - 7.5:.1f} {ax + 17:.1f},{yvl + 7.5:.1f}" fill="{LINE}"/>')

add('  <!-- tables -->')
for n in TABLES:
    draw_table(n)

# ---------- legend (bottom right, below wands_query) ----------
lx = XC + 6
ly = pos["wands_query"][1] + box_h("wands_query") + 46
add('  <!-- legend -->')
step = 36
TX = lx + 92                                   # legend text column
# PK and FK, each on its own line, text aligned with the other legend items
text(lx, baseline(ly, F_TAG), "PK", F_TAG, fill=ACCENT, weight="bold")
text(TX, baseline(ly, F_LEG), "primární klíč", F_LEG)
ly += step
text(lx, baseline(ly, F_TAG), "FK", F_TAG, fill=ACCENT, weight="bold")
text(TX, baseline(ly, F_LEG), "cizí klíč", F_LEG)
fx = lx
items = [("one", "právě jeden"), ("zero_one", "žádný nebo jeden"), ("zero_many", "žádný nebo více")]
for k, (kind, label) in enumerate(items, start=1):
    y = ly + step * k
    # mini table edge on the left, the glyph sits on it as in the diagram
    add(f'  <rect x="{lx:.1f}" y="{y - 14:.1f}" width="12" height="28" fill="{HEAD}" stroke="{LINE}" stroke-width="1.6"/>')
    seg(lx + 12, y, lx + 76, y)
    glyph(lx + 12, y, 1, 0, kind)
    text(TX, baseline(y, F_LEG), label, F_LEG)
y = ly + step * 4
seg(lx, y, lx + 58, y, dash=True)
add(f'  <polygon points="{lx + 76:.1f},{y:.1f} {lx + 59:.1f},{y - 7.5:.1f} {lx + 59:.1f},{y + 7.5:.1f}" fill="{LINE}"/>')
text(TX, baseline(y, F_LEG), "pohled odvozený dotazem", F_LEG)
y = ly + step * 5
text(lx, baseline(y, F_TYPE), "gen.", F_TYPE, fill=MUTED)
text(TX, baseline(y, F_LEG), "generovaný sloupec", F_LEG)
legend_bottom = y + 14
legend_right = TX + REG.width("pohled odvozený dotazem", F_LEG)
print("legend right", round(legend_right), "limit", TOTAL_W)
if legend_bottom > TOTAL_H:
    print("WARNING legend overflows", legend_bottom, TOTAL_H)

add("</svg>")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote", OUT, "size", TOTAL_W, "x", TOTAL_H, "legend bottom", legend_bottom,
      "png px for 2000 w:", 2000, round(2000 * TOTAL_H / TOTAL_W))
