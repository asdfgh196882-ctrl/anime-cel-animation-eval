"""Build the final report .docx from a markdown-like source, using the midterm report's
school form (same header tables, same fonts) as the template.

source syntax
  # 1. ...          form section header; sections fill the 3 big cells of the form in order
  ### 1) ...        bold sub-heading
  - item            bullet line
  | a | b |         table rows (first row = header, the |---| row is skipped)
  ![caption](path)  image (full cell width) followed by its caption
  **bold**          inline bold
  plain line        paragraph (consecutive lines are NOT merged; blank lines separate)
usage: python build_report.py <source.md> <out.docx>
"""
import copy, re, sys
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

TEMPLATE = r'<보고서 폴더>\02_중간보고서\26-2_<이름>_졸업논문_중간보고서.docx'
FONT = '맑은 고딕'


def set_font(run, size=None, bold=None):
    run.font.name = FONT
    rpr = run._r.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rpr.insert(0, rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rf.set(qn(a), FONT)
    if size: run.font.size = Pt(size)
    if bold is not None: run.bold = bold


def add_runs(par, text, size=None, bold=False):
    for i, part in enumerate(re.split(r'\*\*(.+?)\*\*', text)):
        if part:
            set_font(par.add_run(part), size, bold or (i % 2 == 1))


def clear_cell(cell):
    proto = copy.deepcopy(cell.paragraphs[0]._p)
    for p in list(cell._tc.iterchildren(qn('w:p'))) + list(cell._tc.iterchildren(qn('w:tbl'))):
        cell._tc.remove(p)
    return proto


def new_par(cell, proto):
    p = copy.deepcopy(proto)
    for r in p.findall(qn('w:r')):
        p.remove(r)
    cell._tc.append(p)
    return cell.paragraphs[-1]


def set_borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        x = OxmlElement(f'w:{e}'); x.set(qn('w:val'), 'single'); x.set(qn('w:sz'), '4'); x.set(qn('w:color'), '808080')
        b.append(x)
    tblPr.append(b)


def shade(cell, color='E8EDF3'):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), color)
    tcPr.append(s)


def add_table(cell, rows, proto, width_cm):
    rows = [r for r in rows if not re.match(r'^\|?\s*:?-{2,}', r.strip().strip('|').strip())]
    data = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
    ncol = max(len(r) for r in data)
    t = cell.add_table(rows=len(data), cols=ncol)
    set_borders(t)
    fr = {2: [0.28, 0.72], 3: [0.3, 0.35, 0.35], 4: [0.4, 0.22, 0.22, 0.16], 5: [0.3, 0.19, 0.19, 0.19, 0.13]}.get(ncol, [1 / ncol] * ncol)
    for j, col in enumerate(t.columns):
        col.width = Cm(width_cm * fr[j])
    for i, r in enumerate(data):
        for j in range(ncol):
            c = t.cell(i, j)
            c.width = Cm(width_cm * fr[j])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, r[j] if j < len(r) else '', size=9, bold=(i == 0))
            if i == 0: shade(c)
    # paragraph after table so the next block does not stick to it
    new_par(cell, proto)


def build(src, out):
    d = docx.Document(TEMPLATE)
    d.paragraphs[0].runs[0].text = '[졸업논문 최종보고서]'
    for r in d.paragraphs[0].runs[1:]:
        r.text = ''
    body = d.tables[1]
    cells = [body.rows[i].cells[0] for i in (1, 2, 3)]
    protos = [clear_cell(c) for c in cells]
    width_cm = cells[0].width.cm - 0.6

    lines = open(src, encoding='utf-8').read().splitlines()
    sec, buf_tbl, brk = -1, [], False

    def flush_tbl():
        nonlocal buf_tbl
        if buf_tbl:
            add_table(cells[sec], buf_tbl, protos[sec], width_cm); buf_tbl = []

    for ln in lines:
        s = ln.rstrip()
        if s.startswith('|'):
            buf_tbl.append(s); continue
        flush_tbl()
        if s.startswith('# '):
            sec += 1
            p = new_par(cells[sec], protos[sec]); add_runs(p, s[2:], bold=True); continue
        if s == '<!-- pagebreak -->':  # next paragraph starts on a new page
            brk = True; continue
        if sec < 0 or not s.strip() or s.startswith('<!--'):
            continue
        cell, proto = cells[sec], protos[sec]
        p = new_par(cell, proto)
        if brk:
            # Word ignores page breaks inside table cells; keep the heading with the next paragraph instead
            p.paragraph_format.keep_with_next = True; brk = False
        if s.startswith('### '):
            p.paragraph_format.space_before = Pt(6)
            add_runs(p, s[4:], bold=True)
        elif s.startswith('- '):
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            add_runs(p, '· ' + s[2:])
        elif s.startswith('!['):
            m = re.match(r'!\[(.*?)(?:\|(\d+))?\]\((.*)\)', s)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pct = int(m.group(2)) if m.group(2) else 100
            p.add_run().add_picture(m.group(3), width=Cm(width_cm * pct / 100))
            cap = new_par(cell, proto); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(cap, m.group(1), size=9)
        else:
            add_runs(p, s)
    flush_tbl()
    d.save(out)
    print('saved', out)


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])


