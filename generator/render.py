"""Rendering text to images (single lines and full pages) plus scan/photo-style degradations.

The target text of a page follows LightOnOCR's own output style: blocks in reading order separated by a blank
line, wrapped paragraphs joined into one line, titles as Markdown headings, tables as HTML. Stamps are drawn on
top but are not part of the target (LightOnOCR does not transcribe stamps either).
"""

from __future__ import annotations

import html
import io
import math
import random
import re
from functools import lru_cache

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .fonts import FontPicker
from .textgen import SIGN_LABELS, TABLE_HEADERS, TOC_TITLES, TextSource, number, number_style

LEVELS = ("clean", "medium", "hard")


@lru_cache(maxsize=512)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _paper(rng: random.Random, size: tuple[int, int], level: str) -> Image.Image:
    w, h = size
    if level == "clean" and rng.random() < 0.6:
        base = (255, 255, 255)
    else:
        tint = rng.choice([(250, 248, 240), (245, 242, 230), (240, 240, 240), (236, 230, 214), (248, 246, 250)])
        base = tuple(max(0, c - rng.randint(0, 18 if level == "hard" else 8)) for c in tint)
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:] = base
    if level != "clean":  # low-frequency stains / uneven paper
        small = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 1, (max(2, h // 64), max(2, w // 64), 1))
        blot = np.asarray(Image.fromarray(((small - small.min()) / (np.ptp(small) + 1e-6) * 255).astype(np.uint8)[:, :, 0])
                          .resize((w, h), Image.BICUBIC), dtype=np.float32)[:, :, None]
        arr -= (blot / 255.0) * (14 if level == "hard" else 6)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _ink(rng: random.Random) -> tuple[int, int, int]:
    if rng.random() < 0.12:
        return (rng.randint(10, 40), rng.randint(20, 50), rng.randint(90, 140))  # blue ink / blue print
    g = rng.randint(0, 60)
    return (g, g, g)


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if font.getlength(cand) <= width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _stamp(img: Image.Image, rng: random.Random, picker: FontPicker, src: TextSource) -> None:
    r = rng.randint(70, 130)
    layer = Image.new("RGBA", (2 * r + 20, 2 * r + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = (rng.randint(20, 70), rng.randint(40, 90), rng.randint(150, 220), rng.randint(140, 210))
    c = r + 10
    d.ellipse([c - r, c - r, c + r, c + r], outline=col, width=rng.randint(3, 6))
    d.ellipse([c - r + 18, c - r + 18, c + r - 18, c + r - 18], outline=col, width=2)
    f = _font(picker.pick(rng)["path"], max(10, r // 7))
    for k, word in enumerate(src.text(rng, "natural", 40)[0].upper().split()[:10]):  # letters around the ring
        for j, ch in enumerate(word):
            a = (k * 5 + j) * 0.21
            x, y = c + (r - 11) * math.cos(a), c + (r - 11) * math.sin(a)
            d.text((x, y), ch, fill=col, font=f, anchor="mm")
    layer = layer.rotate(rng.uniform(0, 360), resample=Image.BICUBIC)
    x, y = rng.randint(0, max(0, img.width - layer.width)), rng.randint(0, max(0, img.height - layer.height))
    img.paste(layer, (x, y), layer)


def degrade(img: Image.Image, rng: random.Random, level: str, page: bool) -> Image.Image:
    strength = {"clean": 0, "medium": 1, "hard": 2}[level]
    fill = img.getpixel((2, 2))
    angle = rng.uniform(-1, 1) * (0.3, 1.2, 2.5)[strength]
    if abs(angle) > 0.05:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=not page, fillcolor=fill)
    if strength == 2 and rng.random() < 0.5:  # mild perspective (phone photo)
        w, h = img.size
        j = lambda: rng.uniform(0, 0.03) * min(w, h)  # noqa: E731
        quad = (j(), j(), j(), h - j(), w - j(), h - j(), w - j(), j())
        img = img.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC, fillcolor=fill)
    if strength and rng.random() < 0.5:  # low-resolution round trip
        s = rng.uniform(0.45 if strength == 2 else 0.65, 0.9)
        w, h = img.size
        img = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR).resize((w, h), Image.BICUBIC)
    blur = rng.uniform(0, (0.35, 0.8, 1.4)[strength])
    if blur > 0.2:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if strength:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.15))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.1))
    if page and strength == 2 and rng.random() < 0.4:  # shadow band
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        x0 = rng.randint(0, w)
        ramp = np.clip(1 - np.abs(np.arange(w) - x0) / (w * rng.uniform(0.15, 0.4)), 0, 1) * rng.uniform(0.15, 0.35)
        arr *= (1 - ramp)[None, :, None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    sigma = rng.uniform(0, (2, 6, 12)[strength])
    if sigma > 0.5:
        arr = np.asarray(img, dtype=np.float32)
        arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, sigma, arr.shape[:2])[:, :, None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if strength and rng.random() < 0.7:  # JPEG artefacts
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(25, 60) if strength == 2 else rng.randint(55, 85))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def render_line(text: str, rng: random.Random, picker: FontPicker, level: str) -> Image.Image:
    font_info = picker.pick(rng)
    size = rng.randint(18, 44)
    font = _font(font_info["path"], size)
    pad_x, pad_y = rng.randint(6, 30), rng.randint(4, 16)
    l, t, r, b = font.getbbox(text)
    w, h = int(r - min(l, 0)) + 2 * pad_x, int(max(b, size * 1.25) - min(t, 0)) + 2 * pad_y
    img = _paper(rng, (w, h), level)
    ImageDraw.Draw(img).text((pad_x - min(l, 0), pad_y - min(t, 0)), text, fill=_ink(rng), font=font)
    return degrade(img, rng, level, page=False)


def render_probe_page(lines: list[str], rng: random.Random, picker: FontPicker) -> Image.Image:
    """A clean page with one short text per line - the format LightOnOCR expects (isolated tiny crops make the
    base model drift into LaTeX/math mode, which would measure format adaptation instead of reading)."""
    font = _font(picker.pick(rng, bold=False)["path"], rng.randint(28, 38))
    line_h, margin = int(font.size * 1.7), 110
    img = _paper(rng, (1240, max(900, 2 * margin + line_h * len(lines))), "clean")
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((margin, margin + i * line_h), ln, fill=(20, 20, 20), font=font)
    return degrade(img, rng, "clean", page=True)


@lru_cache(maxsize=256)
def _cmap(path: str) -> frozenset:
    try:
        return frozenset((TTFont(path, lazy=True, fontNumber=0).getBestCmap() or {}).keys())
    except Exception:
        return frozenset()


def has_glyphs(path: str, chars: str) -> bool:
    cmap = _cmap(path)
    return all(ord(c) in cmap for c in chars)


PAGE_LANGS = ("kk", "ru", "en", "kk_ru")
PAGE_LAYOUTS = ("doc", "toc", "table")
LEADER = "........"  # dot leaders are written as 8 dots, whatever their printed length (TurkicOCR does the same)
BULLETS = ["•", "•", "–", "-", "·"]


class _Page:
    """A blank page plus a cursor. Blocks are drawn top to bottom; each drawn block is added to the target."""

    def __init__(self, rng: random.Random, picker: FontPicker, level: str, size_range=(20, 30)):
        self.rng, self.picker = rng, picker
        self.W, self.H = rng.choice([(1240, 1754), (1240, 1754), (1275, 1650), (1100, 1556)])
        self.margin = rng.randint(70, 140)
        self.body = picker.pick(rng, bold=False)
        self.bold = picker.pick(rng, bold=True) if rng.random() < 0.5 else self.body
        self.size = rng.randint(*size_range)
        self.f_body = _font(self.body["path"], self.size)
        self.f_title = _font(self.bold["path"], int(self.size * rng.uniform(1.15, 1.6)))
        self.img = _paper(rng, (self.W, self.H), level)
        self.d = ImageDraw.Draw(self.img)
        self.ink = _ink(rng)
        self.y = self.margin
        self.blocks: list[str] = []
        self.line_h = int(self.size * rng.uniform(1.3, 1.6))
        self.width = self.W - 2 * self.margin

    def fits(self, n_lines: int, lh: int | None = None) -> bool:
        return self.y + n_lines * (lh or self.line_h) <= self.H - self.margin

    def text_block(self, text: str, font=None, align: str = "left", lh: int | None = None, indent: int = 0,
                   hanging: int = 0) -> bool:
        """Draw wrapped text; False (and nothing drawn) if it does not fit."""
        font, lh = font or self.f_body, lh or self.line_h
        lines = _wrap(text, font, self.width - indent - hanging)
        if not lines or not self.fits(len(lines), lh):
            return False
        for i, ln in enumerate(lines):
            lw = font.getlength(ln)
            x0 = self.margin + indent + (hanging if i else 0)
            w = self.width - indent
            x = x0 + (w - lw) / 2 if align == "center" else self.margin + self.width - lw if align == "right" else x0
            self.d.text((x, self.y), ln, fill=self.ink, font=font)
            self.y += lh
        self.y += int(lh * self.rng.uniform(0.3, 0.9))
        return True

    def add(self, text: str, target: str | None = None, **kw) -> bool:
        if self.text_block(text, **kw):
            self.blocks.append(target if target is not None else text)
            return True
        return False

    def running_header(self, text: str) -> None:
        f = _font(self.body["path"], max(14, int(self.size * 0.75)))
        align = self.rng.choice(["right", "center", "left"])
        lw = f.getlength(text)
        if lw > self.width:
            return
        x = self.margin + (self.width - lw) / 2 if align == "center" else self.margin + self.width - lw if align == "right" else self.margin
        self.d.text((x, self.margin * 0.45), text, fill=self.ink, font=f)
        self.blocks.append(text)

    def footer_number(self, text: str) -> None:
        self.d.text((self.W / 2, self.H - self.margin / 2), text, fill=self.ink, font=self.f_body, anchor="mm")
        self.blocks.append(text)

    def bullet_list(self, items: list[str], numbered: str | None) -> bool:
        """Bulleted items become "- item" (LightOnOCR's list style); numbered items keep their printed number."""
        bullet = self.rng.choice(BULLETS)
        if not has_glyphs(self.body["path"], bullet):
            bullet = "-"
        indent = self.rng.randint(0, 40)
        out = []
        for i, item in enumerate(items):
            mark = {"1.": f"{i + 1}.", "1)": f"{i + 1})", "a)": f"{'абвгдежзик'[i % 10]})"}.get(numbered, bullet)
            hang = int(self.f_body.getlength(mark + "  "))
            if not self.text_block(f"{mark} {item}", indent=indent, hanging=hang, lh=self.line_h):
                break
            self.y -= int(self.line_h * 0.3)
            out.append(f"{mark} {item}" if numbered else f"- {item}")
        if out:
            self.blocks.append("\n".join(out))
        return bool(out)

    def finish(self, src: TextSource, level: str, stamp_p: float = 0.3) -> tuple[Image.Image, str]:
        if self.rng.random() < stamp_p:
            _stamp(self.img, self.rng, self.picker, src)
        # a gap of several spaces on the page is one space in the transcript
        return degrade(self.img, self.rng, level, page=True), "\n\n".join(re.sub(r" {2,}", " ", b) for b in self.blocks)


def _block_lang(rng: random.Random, lang: str) -> str:
    return rng.choice(["kk", "ru"]) if lang == "kk_ru" else lang


def render_page(src: TextSource, rng: random.Random, picker: FontPicker, level: str, lang: str = "kk",
                layout: str = "doc", kk_modes=None, kk_weights=None) -> tuple[Image.Image, str]:
    """One synthetic page and its target text.

    lang:   kk, ru, en, or kk_ru (every block is Kazakh or Russian, like bilingual Kazakh documents)
    layout: doc    letters and certificates: headers, paragraphs, key-value lines, small tables, lists, blanks
            toc    a contents page with dot leaders
            table  a long table of numbers (financial statements), often followed by signature blanks
    The pilot fine-tune looped on dot leaders, signature blanks, lists and repeated page numbers, so the
    last two layouts and the list/blank blocks exist to teach it where those end.
    """
    kk_modes = kk_modes or ("natural", "misspelled", "pseudo", "entities")
    if layout == "toc":
        return _toc_page(src, rng, picker, level, lang)
    if layout == "table":
        return _table_page(src, rng, picker, level, lang)
    p = _Page(rng, picker, level)
    para = lambda bl, n: src.para(rng, bl, n, kk_modes, kk_weights)  # noqa: E731
    if rng.random() < 0.2:
        p.running_header(src.org(rng, _block_lang(rng, lang)))
    if rng.random() < 0.6:  # organisation header
        bl = _block_lang(rng, lang)
        hdr = src.org(rng, bl) if rng.random() < 0.5 else src.entity_l(rng, bl)
        hdr = f"«{hdr}»" if rng.random() < 0.2 and "«" not in hdr else hdr
        p.add(hdr, align=rng.choice(["left", "center"]))
    if rng.random() < 0.85:  # title
        bl = _block_lang(rng, lang)
        title = rng.choice([src.entity_l(rng, bl), src.short(rng, bl, 15, 50)])
        title = title.upper() if rng.random() < 0.5 else title
        p.add(title, "# " + title, font=p.f_title, align=rng.choice(["center", "center", "left"]),
              lh=int(p.f_title.size * 1.4))
    for _ in range(rng.randint(2, 7)):
        bl = _block_lang(rng, lang)
        kind = rng.random()
        if kind < 0.5:  # paragraph
            if not p.add(para(bl, rng.randint(150, 600)), align=rng.choice(["left", "left", "center"])):
                break
        elif kind < 0.65:  # key: value lines
            kv = [src.entity_l(rng, bl) for _ in range(rng.randint(2, 5))]
            if not p.fits(len(kv) + 1):
                break
            done = []
            for ln in kv:
                if not p.text_block(ln):
                    break
                done.append(ln)  # only lines that were actually drawn go into the target
                p.y -= int(p.line_h * 0.3)
            if done:
                p.blocks.append("\n".join(done))
        elif kind < 0.78:  # bulleted or numbered list
            items = [src.short(rng, bl, 15, 140) for _ in range(rng.randint(2, 6))]
            if not p.bullet_list(items, rng.choice([None, None, "1.", "1)", "a)"])):
                break
        elif kind < 0.88:  # lines with blanks to fill in
            lines = [src.blank(rng, bl) for _ in range(rng.randint(1, 3))]
            if not p.fits(len(lines) + 1):
                break
            done = []
            for ln in lines:
                if not p.text_block(ln):
                    break
                done.append(ln)
            if done:
                p.blocks.append("\n".join(done))
        else:  # small table
            cols, rows = rng.randint(2, 4), rng.randint(2, 5)
            cells = [[(src.entity_l(rng, bl) if rng.random() < 0.5 else
                       src.text(rng, "pseudo", 18)[0] if bl == "kk" else src.short(rng, bl, 6, 18))[:24]
                      for _ in range(cols)] for _ in range(rows)]
            if not _draw_table(p, cells, None, [1 / cols] * cols, True, max(14, int(p.size * 0.8))):
                break
    if rng.random() < 0.4 and p.fits(1):  # signature line
        bl = _block_lang(rng, lang)
        p.add(f"{rng.choice(SIGN_LABELS[bl])}    {src.person_l(rng, bl)}")
    if rng.random() < 0.3:
        p.footer_number(src.page_number(rng, _block_lang(rng, lang)))
    return p.finish(src, level)


def _toc_page(src: TextSource, rng: random.Random, picker: FontPicker, level: str, lang: str):
    p = _Page(rng, picker, level, size_range=(18, 26))
    bl = _block_lang(rng, lang)
    title = rng.choice(TOC_TITLES[bl])
    p.add(title, "# " + title, font=p.f_title, align=rng.choice(["center", "left"]), lh=int(p.f_title.size * 1.5))
    leader = rng.choices([".", "·", " "], weights=[0.65, 0.2, 0.15])[0]
    if not has_glyphs(p.body["path"], "·"):
        leader = "." if leader == "·" else leader
    numbering = rng.choice(["1.", "1.1", "none", "section"])
    page_no, sec, sub = rng.randint(1, 10), 0, 0
    lh = int(p.size * rng.uniform(1.35, 1.8))
    out = []
    for _ in range(rng.randint(8, 32)):
        ebl = _block_lang(rng, lang)
        if numbering == "1.1" and sec and rng.random() < 0.6:
            sub += 1
            num, indent = f"{sec}.{sub}", 40
        else:
            sec, sub = sec + 1, 0
            num = {"1.": f"{sec}.", "1.1": f"{sec}.", "none": "",
                   "section": {"kk": f"{sec}-бөлім.", "ru": f"Раздел {sec}.", "en": f"Section {sec}."}[ebl]}[numbering]
            indent = 0
        page_no += rng.randint(1, 6)
        label = f"{num} {src.short(rng, ebl, 10, 55)}".strip()
        num_s = str(page_no)
        x0 = p.margin + indent
        right = p.margin + p.width
        nw = p.f_body.getlength(num_s)
        while p.f_body.getlength(label) > right - x0 - nw - 80 and " " in label:
            label = label.rsplit(" ", 1)[0]
        if not p.fits(1, lh):
            break
        p.d.text((x0, p.y), label, fill=p.ink, font=p.f_body)
        p.d.text((right - nw, p.y), num_s, fill=p.ink, font=p.f_body)
        if leader != " ":
            unit = "." if leader == "." else "· "
            start, stop = x0 + p.f_body.getlength(label + " "), right - nw - p.f_body.getlength(" ")
            n = int((stop - start) / p.f_body.getlength(unit))
            if n > 0:
                dots = unit * n
                p.d.text((stop - p.f_body.getlength(dots), p.y), dots, fill=p.ink, font=p.f_body)
        p.y += lh
        out.append(f"{label} {LEADER} {num_s}" if leader != " " else f"{label} {num_s}")
    if out:
        p.blocks.append("\n".join(out))
    if rng.random() < 0.5:
        p.footer_number(src.page_number(rng, bl))
    return p.finish(src, level, stamp_p=0.0)


def _draw_table(p: _Page, cells: list[list[str]], header: list[str] | None, col_frac: list[float], grid: bool,
                fs: int, right_cols: frozenset = frozenset()) -> bool:
    """Draw a table at the cursor; cells that don't fit their column are cut. Adds the HTML target."""
    f = _font(p.body["path"], fs)
    fb = _font(p.bold["path"], fs)
    row_h = int(fs * p.rng.uniform(1.5, 1.9))
    rows = ([header] if header else []) + cells
    if not p.fits(len(rows) + 1, row_h):
        return False
    xs = [p.margin]
    for frac in col_frac:
        xs.append(xs[-1] + frac * p.width)
    html_rows = []
    for ri, row in enumerate(rows):
        is_head = header is not None and ri == 0
        y0 = p.y + ri * row_h
        drawn = []
        for ci, cell in enumerate(row):
            font = fb if is_head else f
            cw = xs[ci + 1] - xs[ci]
            if is_head:  # headers shrink to fit their column before anything is cut
                size = fs
                while font.getlength(cell) > cw - 10 and size > 9:
                    size -= 1
                    font = _font(p.bold["path"], size)
            while font.getlength(cell) > cw - 10 and len(cell) > 1:
                cell = cell[:-1].rstrip()
            drawn.append(cell)
            if grid:
                p.d.rectangle([xs[ci], y0, xs[ci + 1], y0 + row_h], outline=p.ink, width=1)
            right = ci in right_cols and not is_head
            x = xs[ci + 1] - 6 - font.getlength(cell) if right else xs[ci] + 6
            p.d.text((x, y0 + (row_h - font.size) / 2), cell, fill=p.ink, font=font)
        tag = "th" if is_head else "td"
        html_rows.append("<tr>" + "".join(f"<{tag}>{html.escape(c, quote=False)}</{tag}>" for c in drawn) + "</tr>")
    p.y += len(rows) * row_h + p.line_h
    p.blocks.append("<table>" + "".join(html_rows) + "</table>")
    return True


def _col_kind(name: str) -> str:
    low = name.lower()
    if name.startswith(("№", "Р/с", "No.")):
        return "idx"
    if any(w in low for w in ("код", "коды", "note")):
        return "code"
    if any(w in low for w in ("срок", "мерзімі", "term")):
        return "text"
    if any(w in low for w in ("наименование", "атауы", "item", "description", "name")):
        return "label"
    return "num"


def _table_page(src: TextSource, rng: random.Random, picker: FontPicker, level: str, lang: str):
    p = _Page(rng, picker, level, size_range=(18, 26))
    bl = _block_lang(rng, lang)
    if rng.random() < 0.5:
        p.add(src.org(rng, bl), align=rng.choice(["left", "center", "right"]))
    phrases = {"kk": ["Бухгалтерлік баланс", "Пайда мен залал туралы есеп", "Ақша қаражатының қозғалысы туралы есеп"],
               "ru": ["Бухгалтерский баланс", "Отчет о прибылях и убытках", "Отчет о движении денежных средств"],
               "en": ["Balance sheet", "Income statement", "Statement of cash flows"]}[bl]
    title = rng.choice(phrases)
    title = title.upper() if rng.random() < 0.4 else title
    p.add(title, "# " + title, font=p.f_title, align="center", lh=int(p.f_title.size * 1.4))
    if rng.random() < 0.4:
        p.add({"kk": "(мың теңгемен)", "ru": "(в тысячах тенге)", "en": "(in thousands of tenge)"}[bl], align="right")
    header = list(rng.choice(TABLE_HEADERS[bl]))
    kinds = [_col_kind(h) for h in header]
    while kinds.count("num") > 1 and rng.random() < 0.35:  # fewer amount columns, never none
        i = len(kinds) - 1 - kinds[::-1].index("num")
        del header[i], kinds[i]
    widths = {"idx": 0.08, "code": 0.1, "text": 0.16}
    label_w = rng.uniform(0.38, 0.52)
    fixed = sum(widths.get(k, 0) for k in kinds) + label_w
    n_num = kinds.count("num")
    col_frac = [widths.get(k, label_w if k == "label" else (1 - fixed) / max(n_num, 1)) for k in kinds]
    right_cols = frozenset(i for i, k in enumerate(kinds) if k in ("num", "code", "idx"))
    style = number_style(rng, bl)
    code = rng.choice([10, 100])
    idx_dot = rng.random() < 0.3
    totals = {"kk": "Барлығы", "ru": "Итого", "en": "Total"}[bl]
    cells, chars = [], 0
    for r in range(rng.randint(10, 34)):
        row = []
        for k in kinds:
            if k == "idx":
                row.append(f"{r + 1}." if idx_dot else f"{r + 1}")
            elif k == "label":
                row.append(src.short(rng, _block_lang(rng, lang), 8, 55) if rng.random() > 0.08 else totals)
            elif k == "code":
                row.append(f"{code:03d}")
                code += 10
            elif k == "text":
                row.append(src.entity_l(rng, bl)[:14] if rng.random() < 0.3 else
                           f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2015, 2030)}")
            else:
                row.append("" if rng.random() < 0.08 else number(rng, bl, style=style))
        cells.append(row)
        chars += sum(len(x) for x in row) + 9 * len(row)
        if chars > 1800:  # whole target ~2,300 chars (~1,450 tokens) + up to ~2,370 image tokens < max_length 4096
            break
    fs = max(13, int(p.size * rng.uniform(0.65, 0.85)))
    head = header if rng.random() < 0.85 else None
    grid = rng.random() < 0.7
    # too tall for this page: retry with fewer rows
    while not _draw_table(p, cells, head, col_frac, grid, fs, right_cols) and len(cells) > 4:
        cells = cells[: len(cells) * 2 // 3]
    if rng.random() < 0.6:  # the signature blanks the pilot looped on, right after a table
        lines = []
        for _ in range(rng.randint(1, 2)):
            u = lambda: "_" * rng.randint(8, 30)  # noqa: E731
            labels = rng.sample(SIGN_LABELS[bl], 2)
            lines.append(rng.choice([f"{labels[0]} {u()}    {labels[1]} {u()}", f"{labels[0]}: {u()}",
                                     f"{labels[0]} {u()} {src.person_l(rng, bl)}"]))
        done = [ln for ln in lines if p.text_block(ln)]
        if done:
            p.blocks.append("\n".join(done))
    if rng.random() < 0.4:
        p.footer_number(src.page_number(rng, bl))
    return p.finish(src, level, stamp_p=0.15)
