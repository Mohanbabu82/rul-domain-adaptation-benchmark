"""Build manuscript/manuscript.docx from the compiled LaTeX manuscript (Word copy for editing and production).

  python3 scripts/build_docx.py BUILD_DIR OUT_DOCX

BUILD_DIR: a directory where manuscript.tex was compiled (it must contain manuscript.aux), e.g. the temp dir
printed by scripts/compile.sh. Every reference, citation and equation number is taken from manuscript.aux, so the
Word copy carries the same numbers as the PDF.

What it does
  * front matter written once: title, author placeholders, funding/affiliation placeholders, "Abstract—" and
    "Index Terms—" paragraphs (no second title from pandoc metadata);
  * \\cite -> IEEE numeric citations ([3], [8]-[12]); \\ref -> the number printed in the PDF;
  * every numbered equation is a Word equation (OMML, via pandoc) followed by its number "(n)";
  * every table is a real, editable Word table (built here from the LaTeX tabular, with merged cells), with the
    IEEE caption above it and its notes below; figures are 300-dpi PNG renderings of the vector PDFs;
  * the reference list is the formatted IEEE list from manuscript.bbl.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches

BUILD, OUT = sys.argv[1], sys.argv[2]
SRC = os.path.join(BUILD, "manuscript.tex")


# ------------------------------------------------------------------ helpers
def read(p):
    return open(p, encoding="utf-8").read()


def strip_comments(t):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in t.split("\n"))


def braced(t, i):
    """t[i] == '{' ; return (content, index after closing brace)."""
    assert t[i] == "{", t[i:i + 30]
    d, j = 0, i
    while True:
        c = t[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
            if d == 0:
                return t[i + 1:j], j + 1
        j += 1


def flatten(t, base):
    def inc(m):
        name = m.group(1)
        p = os.path.join(base, name if name.endswith(".tex") else name + ".tex")
        return flatten(strip_comments(read(p)), base) if os.path.exists(p) else ""
    return re.sub(r"\\input\{([^}]*)\}", inc, t)


aux = read(os.path.join(BUILD, "manuscript.aux"))
LABEL = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{", aux):
    outer, _ = braced(aux, m.end() - 1)
    val, _ = braced(outer, 0)
    LABEL[m.group(1)] = re.sub(r"\\mbox\s*\{([^}]*)\}", r"\1", val)
CITE = {m.group(1): int(m.group(2)) for m in re.finditer(r"\\bibcite\{([^}]*)\}\{(\d+)\}", aux)}


def cite_str(keys):
    ns = sorted(CITE[k.strip()] for k in keys.split(",") if k.strip())
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out.append(f"[{ns[i]}]–[{ns[j]}]" if j - i >= 2 else ", ".join(f"[{x}]" for x in ns[i:j + 1]))
        i = j + 1
    return ", ".join(out)


def refs(t):
    t = re.sub(r"\\cite\{([^}]*)\}", lambda m: cite_str(m.group(1)), t)
    t = re.sub(r"\\(?:eq)?ref\{([^}]*)\}", lambda m: LABEL.get(m.group(1), "??"), t)
    return t


# ------------------------------------------------------------------ LaTeX -> runs (for table cells / captions)
MATH = [(r"\\leftrightarrow", "↔"), (r"\\to", "→"), (r"\\Delta", "Δ"), (r"\\lambda", "λ"), (r"\\leq", "≤"), (r"\\le", "≤"), (r"\\geq", "≥"),
        (r"\\ddagger", "‡"), (r"\\dagger", "†"), (r"\\ge", "≥"), (r"\\pm", "±"), (r"\\times", "×"), (r"\\alpha", "α"), (r"\\delta", "δ"), (r"\\approx", "≈"),
        (r"\\infty", "∞"), (r"\\mu", "μ"), (r"\\sigma", "σ"), (r"\\cdot", "·"), (r"\\ldots", "…"), (r"\\dots", "…"),
        (r"\\%", "%"), (r"\\,", " "), (r"\\;", " "), (r"\\!", ""), (r"\\ ", " "), (r"~", " "), (r"\\&", "&"),
        (r"\\_", "_"), (r"\\#", "#")]


def to_runs(s, base=None):
    """Very small LaTeX-to-runs converter for cells and captions. Returns [(text, fmt)] with fmt in
    {'', 'b', 'i', 'sup', 'sub'} (combinations as a set string)."""
    base = base or ""
    out = []
    i = 0
    buf = ""
    in_math = False

    def flush(fmt=base):
        nonlocal buf
        if buf:
            out.append((buf, fmt))
            buf = ""

    while i < len(s):
        c = s[i]
        if c == "$":
            in_math = not in_math
            i += 1
            continue
        if in_math and c == "-":
            buf += "−"; i += 1; continue
        if c in "^_" and i + 1 < len(s):
            flush()
            if s[i + 1] == "{":
                inner, j = braced(s, i + 1)
            else:
                inner, j = s[i + 1], i + 2
            for tx, f in to_runs("$" + inner + "$" if in_math else inner, base):
                out.append((tx, ("sup" if c == "^" else "sub") + ("," + f if f else "")))
            i = j
            continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if m:
                cmd = m.group(1)
                j = i + m.end()
                if cmd in ("textbf", "emph", "textit", "mathrm", "text", "mathbf", "mathit", "texttt", "textsc",
                           "mathcal", "boldsymbol", "operatorname") and j < len(s) and s[j] == "{":
                    inner, k = braced(s, j)
                    flush()
                    f = {"textbf": "b", "mathbf": "b", "boldsymbol": "b", "emph": "i", "textit": "i", "mathit": "i"}.get(cmd, "")
                    sub = "$" + inner + "$" if (in_math and cmd not in ("text", "mathrm")) else inner
                    for tx, ff in to_runs(sub, ",".join(x for x in (base, f) if x)):
                        out.append((tx, ff))
                    i = k
                    continue
                if cmd == "shortstack" and j < len(s) and s[j] == "{":
                    inner, k = braced(s, j)
                    flush()
                    out += to_runs(inner.replace("\\\\", "\n"), base)
                    i = k
                    continue
                if cmd in ("hat", "bar", "tilde") and j < len(s) and s[j] == "{":
                    inner, k = braced(s, j)
                    buf += inner + {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303"}[cmd]
                    i = k
                    continue
                for pat, rep in MATH:
                    if re.match(pat + r"(?![A-Za-z])", s[i:]):
                        buf += rep
                        i += len(pat.replace("\\\\", "\\"))
                        break
                else:
                    i = j  # unknown command: drop it, keep its argument text
                continue
            # \% etc.
            two = s[i:i + 2]
            mp = {"\\%": "%", "\\,": " ", "\\;": " ", "\\!": "", "\\ ": " ", "\\&": "&", "\\_": "_", "\\#": "#", "\\\\": "\n"}
            buf += mp.get(two, "")
            i += 2
            continue
        if c in "{}":
            i += 1
            continue
        if c == "~":
            buf += "\u00a0"; i += 1; continue
        if s.startswith("---", i):
            buf += "—"; i += 3; continue
        if s.startswith("--", i):
            buf += "–"; i += 2; continue
        buf += c
        i += 1
    flush()
    return [(re.sub(r"[ \t\n]+", " ", t) if "\n" not in t.strip() else t, f) for t, f in out if t]


def add_runs(par, runs, size=None):
    for tx, f in runs:
        r = par.add_run(tx)
        fs = set(x for x in f.split(",") if x)
        r.bold = "b" in fs or None
        r.italic = "i" in fs or None
        if "sup" in fs:
            r.font.superscript = True
        if "sub" in fs:
            r.font.subscript = True
        if size:
            r.font.size = Pt(size)


# ------------------------------------------------------------------ tabular parsing
def split_top(s, sep):
    """split on sep at brace depth 0 (sep is '&' or the row separator '\\\\')."""
    parts, d, cur, i = [], 0, "", 0
    while i < len(s):
        if s[i] == "\\" and s.startswith("\\\\", i) and sep == "\\\\" and d == 0:
            parts.append(cur); cur = ""; i += 2
            if i < len(s) and s[i] == "[":          # \\[2pt]
                i = s.index("]", i) + 1
            continue
        if s[i] == "\\" and i + 1 < len(s):
            cur += s[i:i + 2]; i += 2; continue
        if s[i] == "{":
            d += 1
        elif s[i] == "}":
            d -= 1
        if s[i] == sep and d == 0 and sep == "&":
            parts.append(cur); cur = ""; i += 1; continue
        cur += s[i]; i += 1
    parts.append(cur)
    return parts


def parse_tabular(body):
    body = re.sub(r"\\(toprule|midrule|bottomrule|hline)(\[[^]]*\])?", "", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\addlinespace(\[[^]]*\])?", "", body)
    rows = []
    for r in split_top(body, "\\\\"):
        if not r.strip():
            continue
        cells = []
        for c in split_top(r, "&"):
            c = c.strip()
            span = 1
            m = re.match(r"\\multicolumn\{(\d+)\}", c)
            if m:
                span = int(m.group(1))
                j = c.index("}", m.end() - 1) + 1          # after {n}
                _, j = braced(c, j)                         # spec
                c, _ = braced(c, j)
            m = re.match(r"\\multirow\{[^}]*\}\{[^}]*\}", c)
            if m:
                c, _ = braced(c, m.end())
            cells.append((c.strip(), span))
        rows.append(cells)
    return rows


def find_tabular(t):
    i = t.index("\\begin{tabular}")
    j = i + len("\\begin{tabular}")
    if t[j] == "[":
        j = t.index("]", j) + 1
    _, j = braced(t, j)
    k = t.index("\\end{tabular}", j)
    return t[j:k], t[k + len("\\end{tabular}"):]


# ------------------------------------------------------------------ preprocess the LaTeX body
tex = strip_comments(read(SRC))
tex = flatten(tex, BUILD)
meta = strip_comments(read(os.path.join(BUILD, "author_metadata.tex")))
macros = {}
for name in ("CodeAvailability", "AIDisclosure"):
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{", meta)
    body, _ = braced(meta, m.end() - 1)
    macros[name] = body
author_block, _ = braced(meta, meta.index("\\author{") + len("\\author"))
thanks = []
ab = author_block
while "\\thanks{" in ab:
    k = ab.index("\\thanks{")
    th, e = braced(ab, k + len("\\thanks"))
    thanks.append(th)
    ab = ab[:k] + ab[e:]
authors = ab
for name, body in macros.items():
    tex = tex.replace("\\" + name + "{}", body).replace("\\" + name, body)

title, _ = braced(tex, tex.index("\\title{") + len("\\title"))
abstract = tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")].strip()
keywords = tex[tex.index("\\begin{IEEEkeywords}") + 20:tex.index("\\end{IEEEkeywords}")].strip()
body = tex[tex.index("\\end{IEEEkeywords}") + len("\\end{IEEEkeywords}"):tex.index("\\end{document}")]
body = re.sub(r"\\bibliographystyle\{[^}]*\}|\\bibliography\{[^}]*\}", "", body)
body = refs(body)

# equations: number them in document order, as LaTeX does
eqno = [0]
EQS = {}


def eq_repl(m):
    env, content = m.group(1), m.group(2)
    content = re.sub(r"\\label\{[^}]*\}", "", content)
    lines = split_top(content, "\\\\") if env == "align" else [content]
    out = []
    for ln in lines:
        if not ln.strip():
            continue
        numbered = "\\nonumber" not in ln and "\\notag" not in ln
        ln = ln.replace("\\nonumber", "").replace("\\notag", "").replace("&", "")
        ln = re.sub(r"\\[bB]igg?([\[\]()])", lambda mm: ("\\left" if mm.group(1) in "[(" else "\\right") + mm.group(1), ln)
        if numbered:
            eqno[0] += 1
            key = f"EQNUMMARK{eqno[0]}X"
            EQS[key] = eqno[0]
            out.append(f"\n\nEQLINEX $\\displaystyle {ln.strip()}$ {key}\n\n")
        else:
            out.append(f"\n\nEQLINEX $\\displaystyle {ln.strip()}$\n\n")
    return "".join(out)


body = re.sub(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", eq_repl, body, flags=re.S)

# tables and figures -> markers
TABLES, FIGS = [], []


def table_repl(m):
    t = m.group(0)
    cap_i = t.index("\\caption{")
    cap, _ = braced(t, cap_i + len("\\caption"))
    lab = re.search(r"\\label\{([^}]*)\}", t)
    num = LABEL.get(lab.group(1), "?") if lab else "?"
    tab, after = find_tabular(t)
    note = re.sub(r"\\end\{table\*?\}", "", after)
    note = re.sub(r"^\s*\}?\s*(\\\\\[[^]]*\])?", "", note)
    note = re.sub(r"\\(raggedright|scriptsize|footnotesize|small|centering)", "", note).strip()
    TABLES.append(dict(num=num, cap=cap, rows=parse_tabular(tab), note=note))
    return f"\n\nTABLEMARK{len(TABLES) - 1}X\n\n"


body = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", table_repl, body, flags=re.S)


def fig_repl(m):
    t = m.group(0)
    if t.count("{") != t.count("}"):
        print("UNBALANCED FIGURE:", t[:600])
    g = re.search(r"\\includegraphics(\[[^]]*\])?\{([^}]*)\}", t).group(2)
    cap, _ = braced(t, t.index("\\caption{") + len("\\caption"))
    lab = re.search(r"\\label\{([^}]*)\}", t)
    FIGS.append(dict(file=g, cap=cap, num=LABEL.get(lab.group(1), "?") if lab else "?"))
    return f"\n\nFIGMARK{len(FIGS) - 1}X\n\n"


body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", fig_repl, body, flags=re.S)
body = body.replace("\\appendices", "")
body = re.sub(r"\\section\*?\{Acknowledgment\}", r"\\section*{Acknowledgment}", body)

# section numbering as in IEEEtran (I, II, ... and A, B, ...)
ROM = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
sec = [0, 0]


def sec_repl(m):
    star, kind, text = m.group(2), m.group(1), m.group(3)
    if star:
        return f"\\{kind}*{{{text}}}"
    if kind == "section":
        sec[0] += 1; sec[1] = 0
        return f"\\section*{{{ROM[sec[0] - 1]}. {text.upper()}}}"
    sec[1] += 1
    return f"\\subsection*{{{chr(64 + sec[1])}. {text}}}"


body = re.sub(r"\\(section|subsection)(\*?)\{([^}]*)\}", sec_repl, body)

work = tempfile.mkdtemp()
pre = r"""\documentclass{article}
\usepackage{amsmath}
\begin{document}
""" + body + "\n\\end{document}\n"
open(os.path.join(work, "body.tex"), "w").write(pre)
subprocess.run(["pandoc", "body.tex", "-f", "latex", "-t", "docx", "-o", "body.docx"], cwd=work, check=True)

# ------------------------------------------------------------------ assemble with python-docx
doc = Document(os.path.join(work, "body.docx"))
for st in ("Normal", "Body Text", "First Paragraph", "Compact"):
    try:
        doc.styles[st].font.name = "Times New Roman"; doc.styles[st].font.size = Pt(11)
    except KeyError:
        pass
paras = list(doc.paragraphs)
first = paras[0]


def insert_before(p, text_runs, style=None, align=None, size=None):
    np_ = p.insert_paragraph_before()
    if style:
        np_.style = doc.styles[style]
    add_runs(np_, text_runs, size)
    if align:
        np_.alignment = align
    return np_


tp = insert_before(first, [("".join(t for t, _ in to_runs(title)), "b")], align=WD_ALIGN_PARAGRAPH.CENTER, size=20)
insert_before(first, to_runs(authors), align=WD_ALIGN_PARAGRAPH.CENTER)
for th in thanks:
    insert_before(first, to_runs(th), size=9)
ap = first.insert_paragraph_before()
r = ap.add_run("Abstract—"); r.bold = True; r.italic = True
add_runs(ap, to_runs(refs(abstract)), None)
for rr in ap.runs:
    rr.bold = True
kp = first.insert_paragraph_before()
r = kp.add_run("Index Terms—"); r.bold = True; r.italic = True
add_runs(kp, to_runs(keywords))
for rr in kp.runs:
    rr.bold = True


def set_cell_border(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for edge, val in (("top", top), ("bottom", bottom)):
        if val:
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(val)); e.set(qn("w:color"), "000000")
            b.append(e)
    tcPr.append(b)


def build_table(after_par, T):
    ncol = max(sum(sp for _, sp in r) for r in T["rows"])
    cap = after_par.insert_paragraph_before()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(cap, [(f"TABLE {T['num']}", "")], 9)
    cap2 = after_par.insert_paragraph_before()
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(cap2, to_runs(T["cap"].upper() if False else T["cap"]), 9)
    tbl = doc.add_table(rows=len(T["rows"]), cols=ncol)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(T["rows"]):
        j = 0
        for txt, sp in r:
            c = tbl.cell(i, j)
            if sp > 1 and j + sp - 1 < ncol:
                c = c.merge(tbl.cell(i, j + sp - 1))
            p = c.paragraphs[0]
            add_runs(p, to_runs(txt), 8)
            if j > 0 and sp == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            j += sp
    for j in range(ncol):
        set_cell_border(tbl.cell(0, j), top=12, bottom=6)
        set_cell_border(tbl.cell(len(T["rows"]) - 1, j), bottom=12)
    after_par._p.addprevious(tbl._tbl)
    if T["note"]:
        np_ = after_par.insert_paragraph_before()
        add_runs(np_, to_runs(T["note"]), 8)


for p in list(doc.paragraphs):
    m = re.fullmatch(r"\s*TABLEMARK(\d+)X\s*", p.text)
    if m:
        build_table(p, TABLES[int(m.group(1))])
        p._p.getparent().remove(p._p)
        continue
    m = re.fullmatch(r"\s*FIGMARK(\d+)X\s*", p.text)
    if m:
        F = FIGS[int(m.group(1))]
        src = os.path.join(BUILD, F["file"])
        png = os.path.join(work, os.path.basename(src).replace(".pdf", ""))
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", src, png], check=True)
        ip = p.insert_paragraph_before()
        ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ip.add_run().add_picture(png + ".png", width=Inches(6.5))
        cp = p.insert_paragraph_before()
        add_runs(cp, [(f"Fig. {F['num']}. ", "")] + to_runs(F["cap"]), 9)
        p._p.getparent().remove(p._p)
        continue
    if "EQLINEX" in p.text:
        num = None
        for key, n in EQS.items():
            if key in p.text:
                num = n
        for r in p.runs:
            r.text = re.sub(r"EQLINEX\s*|\s*EQNUMMARK\d+X", "", r.text)
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
        pf.space_before, pf.space_after = Pt(6), Pt(6)
        tab = OxmlElement("w:r"); tab.append(OxmlElement("w:tab"))
        ppr = p._p.pPr
        if ppr is not None:
            ppr.addnext(tab)
        else:
            p._p.insert(0, tab)
        if num is not None:
            p.add_run(f"\t({num})")

# references from the .bbl
bbl = read(os.path.join(BUILD, "manuscript.bbl"))
items = re.split(r"\\bibitem(?:\[[^]]*\])?\{[^}]*\}", bbl)[1:]
h = doc.add_paragraph()
add_runs(h, [("REFERENCES", "b")])
h.alignment = WD_ALIGN_PARAGRAPH.CENTER
for k, it in enumerate(items, 1):
    it = it.replace("\\end{thebibliography}", "")
    it = re.sub(r"\\BIBentry\w*\{[^}]*\}|\\providecommand.*", "", it)
    it = re.sub(r"\\url\{([^}]*)\}", r"\1", it)
    it = re.sub(r"\\newblock", " ", it)
    p = doc.add_paragraph()
    add_runs(p, [(f"[{k}] ", "")] + to_runs(it.strip()), 9)

doc.save(OUT)
shutil.rmtree(work, ignore_errors=True)
print("tables", len(TABLES), "figures", len(FIGS), "equations", eqno[0], "citations", len(CITE))
