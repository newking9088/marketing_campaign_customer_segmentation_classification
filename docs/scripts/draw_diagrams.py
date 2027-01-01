"""Draw the SVG diagrams in docs/diagrams. No packages needed: python docs/scripts/draw_diagrams.py

Every diagram is 880 units wide, which is about the width of a page on GitHub, so text
shows at its real size. Each has its own light background, so it also reads in dark mode.
"""

import json
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "diagrams"
WIDTH = 880
INK, SOFT, LINE = "#1f2328", "#59636e", "#6e7781"
# fill, border: the same meaning in every diagram
COLORS = {
    "code": ("#ddf4ff", "#0969da"),
    "model": ("#fbefff", "#8250df"),
    "person": ("#dafbe1", "#1a7f37"),
    "data": ("#fff8c5", "#9a6700"),
    "plain": ("#f6f8fa", "#818b98"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"


class Drawing:
    def __init__(self, name, height, title, description):
        self.name, self.height = name, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'width="{WIDTH}" height="{height}" role="img" aria-labelledby="t d" '
            f'font-family="{FONT}">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(description)}</desc>',
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
            f'markerHeight="8" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{LINE}"/>'
            "</marker></defs>",
            f'<rect x=".5" y=".5" width="{WIDTH - 1}" height="{height - 1}" rx="10" fill="#ffffff" '
            'stroke="#d1d9e0"/>',
        ]

    def text(self, x, y, words, size=14, color=INK, weight=400, anchor="start", room=None):
        """`room` is the space the words must fit in. Widths are estimates, on the wide side."""
        width = len(words) * size * (0.56 if weight > 400 else 0.52)
        if room and width > room:
            raise ValueError(f"{self.name}: {words!r} needs {width:.0f}, has {room:.0f}")
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}">{escape(words)}</text>'
        )

    def rect(self, x, y, w, h, kind, dashed=False):
        fill, border = COLORS[kind]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
            f'stroke="{border}" stroke-width="1.5"{dash}/>'
        )

    def box(self, x, y, w, h, title, lines=(), kind="code", dashed=False):
        """A box with a bold title and smaller lines, centered as one block."""
        self.rect(x, y, w, h, kind, dashed)
        top = y + (h - 16 - 19 * len(lines)) / 2 + 13
        self.text(x + w / 2, top, title, 16, INK, 600, "middle", w - 12)
        for number, line in enumerate(lines, 1):
            self.text(x + w / 2, top + 20 * number, line, 14, SOFT, 400, "middle", w - 12)

    def arrow(self, *points, dashed=False):
        path = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.parts.append(
            f'<polyline points="{path}" fill="none" stroke="{LINE}" stroke-width="1.5" '
            f'marker-end="url(#arrow)"{dash}/>'
        )

    def key(self, y, items):
        x = 40
        for kind, words in items:
            self.rect(x, y - 12, 16, 14, kind)
            self.text(x + 24, y, words, 13, SOFT)
            x += 46 + len(words) * 7

    def save(self):
        OUT.mkdir(exist_ok=True)
        text = "\n".join([*self.parts, "</svg>"]) + "\n"
        (OUT / f"{self.name}.svg").write_text(text, encoding="utf-8", newline="\n")


def evaluation():
    d = Drawing(
        "evaluation", 520,
        "What each part of the data is used for",
        "Rows are split into training, validation, and test. Models are fitted on training rows, one "
        "is chosen on validation rows, and the test rows are scored once.",
    )
    d.box(40, 30, 800, 62, "41,188 calls to bank customers", ["without call length, which is known only after the call"], "data")
    for x, name, share in ((40, "Training", "60%"), (320, "Validation", "20%"), (600, "Test", "20%")):
        d.arrow((x + 120, 92), (x + 120, 134))
        d.box(x, 136, 240, 62, name, [f"{share} of the rows"], "data")
        d.arrow((x + 120, 198), (x + 120, 240))
    d.box(40, 242, 240, 86, "Fit", ["two models and", "their preprocessing"], "model")
    d.box(320, 242, 240, 86, "Choose", ["one model", "and its threshold"])
    d.box(600, 242, 240, 86, "Score once", ["next to a rule that", "needs no model"])
    d.arrow((280, 285), (318, 285))
    d.arrow((560, 285), (598, 285))
    d.text(40, 378, "The split is made twice", 16, INK, 600)
    d.box(40, 394, 390, 66, "Random", ["each part holds calls from every period"], "plain")
    d.box(450, 394, 390, 66, "In calling order", ["the test holds only the latest calls"], "plain")
    d.key(492, [("data", "rows"), ("model", "models"), ("code", "code")])
    d.save()


def results():
    scores = json.loads((OUT.parent.parent / "results.json").read_text(encoding="utf-8"))
    d = Drawing(
        "results", 400,
        "Subscribers reached in the first 10% and 20% of calls",
        "On a random sample the model reaches more subscribers than the rule. On the latest calls it "
        "reaches fewer.",
    )
    d.text(40, 44, "Share of subscribers reached", 18, INK, 600)
    top = 74
    for kind, title in (("random", "Random sample of calls"), ("latest", "Latest calls")):
        test = scores[kind]["test"]
        rule = test["past subscribers first"]
        d.text(40, top + 12, title, 15, INK, 600)
        for row, share in enumerate(("10%", "20%")):
            y = top + 28 + 52 * row
            d.text(40, y + 22, f"First {share} of calls", 14, SOFT)
            for line, (who, color) in enumerate(((test[scores[kind]["chosen"]], "#0969da"), (rule, "#bc4c00"))):
                value = who[f"reached_at_{share}"]
                d.parts.append(f'<rect x="190" y="{y + 20 * line}" width="{value * 850:.0f}" height="16" rx="2" fill="{color}"/>')
                d.text(198 + value * 850, y + 13 + 20 * line, f"{value:.0%}", 13)
        top += 148
    for x, color, words in ((190, "#0969da", "Model"), (290, "#bc4c00", "Past subscribers first, no model")):
        d.parts.append(f'<rect x="{x}" y="366" width="14" height="14" rx="2" fill="{color}"/>')
        d.text(x + 22, 378, words, 13, SOFT)
    d.save()


if __name__ == "__main__":
    evaluation()
    results()
