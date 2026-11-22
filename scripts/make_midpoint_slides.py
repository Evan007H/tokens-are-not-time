#!/usr/bin/env python
"""Mid-point report slides, filled into the course template.

Every number is read from results/runs and averaged over repetitions (seeds), so
rerunning this script after new runs refreshes the deck. Run in an environment
with python-pptx, pandas, and numpy:

    python scripts/make_midpoint_slides.py --wandb https://wandb.ai/<entity>/tokens-are-not-time
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from analyze import load_runs  # noqa: E402

TEMPLATE = os.path.join(os.path.dirname(REPO), "docs", "HPML_Midpoint_Report_Template.pptx")
OUT = os.path.join(REPO, "report", "Team21_Midpoint_Report.pptx")
GITHUB = "https://github.com/Evan007H/tokens-are-not-time"

TOPOS = ["sc", "dense_mad", "sparse_mad", "moa"]
LABEL = {"sc": "SC", "dense_mad": "Dense MAD", "sparse_mad": "Sparse MAD", "moa": "MoA"}
TOPO_COLOR = {"sc": "2A78D6", "dense_mad": "EB6834", "sparse_mad": "1BAF7A", "moa": "EDA100"}
DENSE_LIGHT = "F6B48F"
BASE_GRAY = "BFBFBF"
INK = RGBColor(0x26, 0x26, 0x26)
MUTED = RGBColor(0x59, 0x59, 0x59)
HEAD = RGBColor(0x1F, 0x3A, 0x5F)
GRID = RGBColor(0xD9, 0xD9, 0xD9)
PANEL = RGBColor(0xF2, 0xF4, 0xF7)
RED = RGBColor(0xC0, 0x00, 0x00)

SW, SH = 13.333, 7.5
LM = 0.6                      # left/right margin (in)
CW = SW - 2 * LM              # content width
TOP = 1.35                    # content top
FOOT_Y = 6.78                 # footnote top


# ---------------------------------------------------------------- data
class Data:
    """Seed-averaged access to run summaries."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def rows(self, suite, engine, topology, opt, dataset="gsm8k", n_agents=6, rounds=3):
        d = self.df
        m = ((d.suite == suite) & (d.engine == engine) & (d.topology == topology) & (d.opt == opt)
             & (d.dataset == dataset) & (d.n_agents == n_agents) & (d.rounds == rounds))
        return d[m]

    def stat(self, metric, *a, **k):
        r = self.rows(*a, **k)[metric].dropna()
        if r.empty:
            return (np.nan, np.nan, 0)
        return (float(r.mean()), float(r.std(ddof=1)) if len(r) > 1 else np.nan, int(len(r)))

    def mean(self, metric, *a, **k):
        return self.stat(metric, *a, **k)[0]


def f2(x, nd=2):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def pct(x):
    return "–" if not np.isfinite(x) else f"{100 * x:.0f}%"


def ms(s, nd=2):
    """'mean ± sd' when there are repetitions, otherwise the single value."""
    m, sd, n = s
    if n == 0:
        return "–"
    return f"{m:.{nd}f} ± {sd:.{nd}f}" if n > 1 and np.isfinite(sd) else f"{m:.{nd}f}"


# ---------------------------------------------------------------- pptx helpers
def _clear_bullets(pPr):
    for tag in ("a:buNone", "a:buAutoNum", "a:buChar", "a:buFont", "a:buBlip"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)


def _append_bu(pPr, el):
    # bullet elements must precede tabLst/defRPr/extLst
    for tag in ("a:tabLst", "a:defRPr", "a:extLst"):
        nxt = pPr.find(qn(tag))
        if nxt is not None:
            nxt.addprevious(el)
            return
    pPr.append(el)


def set_bullet(p, level=1, char="•"):
    pPr = p._p.get_or_add_pPr()
    _clear_bullets(pPr)
    pPr.set("marL", str(int(Inches(0.24 + 0.26 * (level - 1)))))
    pPr.set("indent", str(int(-Inches(0.2))))
    font = etree.Element(qn("a:buFont"))
    font.set("typeface", "Arial")
    _append_bu(pPr, font)
    bu = etree.Element(qn("a:buChar"))
    bu.set("char", char)
    _append_bu(pPr, bu)


def no_bullet(p):
    pPr = p._p.get_or_add_pPr()
    _clear_bullets(pPr)
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    _append_bu(pPr, etree.Element(qn("a:buNone")))


def add_runs(p, runs, size, color=INK, bold=False):
    """runs: str or list of (text, opts) with opts in {bold, italic, color, link, size}."""
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, o in runs:
        r = p.add_run()
        r.text = text
        f = r.font
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", False)
        f.color.rgb = o.get("color", color)
        if o.get("link"):
            r.hyperlink.address = o["link"]
            f.color.rgb = RGBColor(0x05, 0x63, 0xC1)
            f.underline = True


def write_items(tf, items, size=15, head_size=18, space=4):
    """items: list of (kind, runs) with kind in h (header), b/b2 (bullets), p (plain)."""
    tf.word_wrap = True
    first = True
    for kind, runs in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        if kind == "h":
            p.space_before = Pt(0 if first else 10)
            p.space_after = Pt(2)
            no_bullet(p)
            add_runs(p, runs, head_size, color=HEAD, bold=True)
        elif kind in ("b", "b2"):
            p.space_before = Pt(space)
            set_bullet(p, level=1 if kind == "b" else 2, char="•" if kind == "b" else "–")
            add_runs(p, runs, size if kind == "b" else size - 1)
        else:
            p.space_before = Pt(0 if first else space)
            no_bullet(p)
            add_runs(p, runs, size)
        first = False


def textbox(slide, x, y, w, h, items, size=15, head_size=18, name=None, anchor=MSO_ANCHOR.TOP, fill=None,
            margin=0.05):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    if fill is not None:
        tb.fill.solid()
        tb.fill.fore_color.rgb = fill
    write_items(tf, items, size=size, head_size=head_size)
    return tb


def footnote(slide, text):
    tb = textbox(slide, LM, FOOT_Y, CW, 0.62, [("p", [(text, {"color": MUTED})])], size=10.5, name="Run configuration")
    return tb


def set_title(slide, text, size=34):
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(LM), Inches(0.3), Inches(CW), Inches(0.9)
    tf = t.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = HEAD


def drop_body_placeholders(slide):
    for sh in list(slide.placeholders):
        if sh.placeholder_format.idx != 0:  # keep the title
            sh._element.getparent().remove(sh._element)


def table(slide, x, y, w, rows, col_w, size=12, row_h=0.36, header_fill=HEAD, name=None, bold_first_col=False,
          wrap_rows=None):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    if name:
        gf.name = name
    tbl = gf.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h if not wrap_rows else wrap_rows[i])
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            tf.clear()
            p = tf.paragraphs[0]
            runs = val if isinstance(val, list) else [(str(val), {})]
            hdr = i == 0
            add_runs(p, runs, size, color=RGBColor(0xFF, 0xFF, 0xFF) if hdr else INK,
                     bold=hdr or (bold_first_col and j == 0))
            if j > 0 and not hdr and isinstance(val, str) and val.replace(".", "").replace("%", "").replace(
                    "±", "").replace(" ", "").replace("–", "").replace("×", "").replace("k", "").isdigit():
                p.alignment = PP_ALIGN.RIGHT
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if hdr else (PANEL if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
    return gf


def _err_bars_xml(sds):
    c = "http://schemas.openxmlformats.org/drawingml/2006/chart"
    pts = "".join(f'<c:pt idx="{i}"><c:v>{0 if not np.isfinite(s) else s:.4f}</c:v></c:pt>' for i, s in enumerate(sds))
    lit = f'<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(sds)}"/>{pts}</c:numLit>'
    xml = (f'<c:errBars xmlns:c="{c}" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
           f'<c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>'
           f'<c:plus>{lit}</c:plus><c:minus>{lit}</c:minus>'
           f'<c:spPr><a:ln w="9525"><a:solidFill><a:srgbClr val="404040"/></a:solidFill></a:ln></c:spPr>'
           f'</c:errBars>')
    return etree.fromstring(xml)


def bar_chart(slide, x, y, w, h, cats, series, *, kind="column", number_format="0.00", y_max=None,
              y_title=None, title=None, legend=True, label_size=9, gap=60, overlap=-8, name=None,
              data_labels=True, label_color=None, rotate=False, hide_labels=(), reverse=False):
    """series: list of dicts {name, values, color, sds (optional)}."""
    cd = CategoryChartData()
    cd.categories = cats
    for s in series:
        cd.add_series(s["name"], [None if (v is None or not np.isfinite(v)) else float(v) for v in s["values"]],
                      number_format)
    ct = {"column": XL_CHART_TYPE.COLUMN_CLUSTERED, "bar": XL_CHART_TYPE.BAR_CLUSTERED,
          "stacked_bar": XL_CHART_TYPE.BAR_STACKED, "stacked100": XL_CHART_TYPE.BAR_STACKED_100}[kind]
    gf = slide.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    ch.font.size = Pt(11)
    ch.font.name = "Calibri"
    ch.font.color.rgb = MUTED
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = 100 if kind.startswith("stacked") else overlap
    for ser, s in zip(ch.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = RGBColor.from_string(s["color"])
        ser.format.line.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        ser.invert_if_negative = False
        sds = s.get("sds")
        if sds is not None and any(np.isfinite(v) and v > 0 for v in sds):
            cat = ser._element.find(qn("c:cat"))
            cat.addprevious(_err_bars_xml(sds))
    if data_labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = number_format
        dl.number_format_is_linked = False
        dl.font.size = Pt(label_size)
        dl.font.color.rgb = label_color or INK
        dl.position = XL_LABEL_POSITION.CENTER if kind.startswith("stacked") else XL_LABEL_POSITION.OUTSIDE_END
        if rotate:  # vertical labels so that neighbouring bars' values do not collide
            body = dl._element.find(qn("c:txPr")).find(qn("a:bodyPr"))
            body.set("rot", "-5400000")
            body.set("vert", "horz")
        for ser, s in zip(ch.series, series):
            if s["name"] in hide_labels:
                ser.data_labels.show_value = False
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(10)
    va.minimum_scale = 0
    if y_max:
        va.maximum_scale = y_max
    if kind == "stacked100":
        va.tick_labels.number_format = "0%"
        va.tick_labels.number_format_is_linked = False
    if y_title:
        va.has_title = True
        va.axis_title.text_frame.text = y_title
        va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
        va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    ca = ch.category_axis
    ca.reverse_order = reverse
    ca.tick_labels.font.size = Pt(10)
    ca.format.line.color.rgb = GRID
    ca.has_major_gridlines = False
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(10)
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = INK
    return gf


def tag(slide, x, y, text, color, w=0.62, h=0.42, size=14):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor.from_string(color)
    s.line.fill.background()
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, text, size, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)
    return s


def panel(slide, x, y, w, h, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.04
    s.fill.solid()
    s.fill.fore_color.rgb = PANEL
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def reorder(prs, slides):
    lst = prs.slides._sldIdLst
    by_part = {prs.part.related_part(sid.rId): sid for sid in lst}
    for sid in list(lst):
        lst.remove(sid)
    for s in slides:
        lst.append(by_part[s.part])


# ---------------------------------------------------------------- content
def build(args):
    df = load_runs(os.path.join(REPO, "results", "runs"))
    df = df[df.suite != "smoke"]
    D = Data(df)
    LAT, THR, FP8, MMLU = "midterm_latency", "midterm_throughput", "midterm_fp8kv", "midterm_mmlupro"

    def nrange(stats):
        ns = sorted({s[2] for s in stats if s[2] > 0})
        if not ns:
            return "n = 0"
        if len(ns) == 1:
            return f"n = {ns[0]} seed{'s' if ns[0] > 1 else ''}" + (" (mean ± sd)" if ns[0] > 1 else "")
        return f"n = {ns[0]}–{ns[-1]} seeds per configuration (mean ± sd where n > 1)"

    # latency
    lat = {t: {o: D.stat("jct_mean_s", LAT, "apc_on", t, o) for o in ("baseline", "T1", "T1+T2")} for t in TOPOS}
    lat_off = {t: D.mean("jct_mean_s", LAT, "apc_off", t, "baseline") for t in TOPOS}
    lat_energy = {t: (D.mean("energy_j_per_q", LAT, "apc_on", t, "baseline") /
                      D.mean("energy_j_per_q", LAT, "apc_on", t, "T1")) for t in TOPOS}
    lat_speed = {t: lat[t]["baseline"][0] / lat[t]["T1"][0] for t in TOPOS}
    # round-synchronous dispatch has one seed, so compare it with T1 at the same seed
    t1_rows = D.rows(LAT, "apc_on", "sparse_mad", "T1")
    rd_rows = D.rows(LAT, "apc_on", "sparse_mad", "round/baseline")
    common = sorted(set(t1_rows.seed) & set(rd_rows.seed))
    barrier = 1 - (t1_rows[t1_rows.seed.isin(common)].jct_mean_s.mean() /
                   rd_rows[rd_rows.seed.isin(common)].jct_mean_s.mean())
    itl_t1 = [D.mean("itl_mean_ms", LAT, "apc_on", t, "T1") for t in TOPOS]
    itl_b = [D.mean("itl_mean_ms", LAT, "apc_on", t, "baseline") for t in TOPOS]
    apc_gain = [1 - lat[t]["baseline"][0] / lat_off[t] for t in TOPOS]
    pre_share = [D.mean("phase_prefill_s", LAT, e, "dense_mad", "baseline") / D.mean("jct_mean_s", LAT, e, "dense_mad", "baseline")
                 for e in ("apc_on", "apc_off")]
    dec_share = [D.mean("phase_decode_s", LAT, "apc_on", t, "baseline") / lat[t]["baseline"][0] for t in TOPOS] + \
                [D.mean("phase_decode_s", LAT, "apc_off", t, "baseline") / lat_off[t] for t in TOPOS]
    dense_prompt_share = (D.mean("prompt_tok_per_q", LAT, "apc_on", "dense_mad", "baseline") /
                          D.mean("total_tok_per_q", LAT, "apc_on", "dense_mad", "baseline"))

    # throughput (steady-state GPU-seconds per question)
    G = "gpu_s_per_q_steady"
    thr = {t: {o: D.stat(G, THR, "apc_on", t, o) for o in ("baseline", "T1", "T1+T2")} for t in TOPOS}
    thr_red = {t: 1 - thr[t]["T1"][0] / thr[t]["baseline"][0] for t in TOPOS}
    dense_t1_kv = D.mean("kv_usage_max", THR, "apc_on", "dense_mad", "T1")
    dense_t1_pre = D.mean("srv_preemptions", THR, "apc_on", "dense_mad", "T1")
    dense_t2_kv = D.mean("kv_usage_max", THR, "apc_on", "dense_mad", "T1+T2")
    dense_t2_pre = D.mean("srv_preemptions", THR, "apc_on", "dense_mad", "T1+T2")
    t2_red = 1 - thr["dense_mad"]["T1+T2"][0] / thr["dense_mad"]["T1"][0]
    unc_t1 = D.mean("uncached_prompt_tok_per_q", LAT, "apc_on", "dense_mad", "T1")
    unc_t2 = D.mean("uncached_prompt_tok_per_q", LAT, "apc_on", "dense_mad", "T1+T2")
    hit_t1 = D.mean("srv_prefix_hit_rate", LAT, "apc_on", "dense_mad", "T1")
    hit_t2 = D.mean("srv_prefix_hit_rate", LAT, "apc_on", "dense_mad", "T1+T2")
    out_t1 = D.mean("completion_tok_per_q", LAT, "apc_on", "dense_mad", "T1")
    out_t2 = D.mean("completion_tok_per_q", LAT, "apc_on", "dense_mad", "T1+T2")

    # KV data path (T1 at 32 jobs)
    KVP = [("FA2", THR, "apc_on"), ("FlashInfer", FP8, "apc_on_flashinfer_bf16"), ("FlashInfer+FP8", FP8, "apc_on_fp8kv"),
           ("11 GiB FA2", THR, "apc_on_kv11g"), ("11 GiB FlashInfer", FP8, "apc_on_flashinfer_bf16_kv11g"),
           ("11 GiB FlashInfer+FP8", FP8, "apc_on_fp8kv_kv11g")]
    kv = {lab: {"dense": D.stat(G, s, e, "dense_mad", "T1"), "dense_t2": D.stat(G, s, e, "dense_mad", "T1+T2"),
                "sparse": D.stat(G, s, e, "sparse_mad", "T1"), "moa": D.stat(G, s, e, "moa", "T1"),
                "sc": D.stat(G, s, e, "sc", "T1")} for lab, s, e in KVP}
    fi_gain = [1 - kv["FlashInfer"][k][0] / kv["FA2"][k][0] for k in ("dense_t2", "sparse", "moa")]
    fi_sc_gain = 1 - kv["FlashInfer"]["sc"][0] / kv["FA2"]["sc"][0]
    rev = 1 - kv["11 GiB FlashInfer"]["dense_t2"][0] / kv["11 GiB FlashInfer"]["sparse"][0]
    tok = {t: D.mean("total_tok_per_q", THR, "apc_on", t, "T1") for t in TOPOS}
    tok_t2 = D.mean("total_tok_per_q", THR, "apc_on", "dense_mad", "T1+T2")
    tok_fi_t2 = D.mean("total_tok_per_q", FP8, "apc_on_flashinfer_bf16_kv11g", "dense_mad", "T1+T2")
    tok_fi_sp = D.mean("total_tok_per_q", FP8, "apc_on_flashinfer_bf16_kv11g", "sparse_mad", "T1")
    acc = {t: D.stat("accuracy", THR, "apc_on", t, "T1") for t in TOPOS}
    calls = {t: D.mean("n_calls", THR, "apc_on", t, "T1") / D.mean("n_jobs", THR, "apc_on", t, "T1") for t in TOPOS}

    # MMLU-Pro
    mm_t1 = D.mean(G, MMLU, "apc_on", "dense_mad", "T1", dataset="mmlu_pro")
    mm_t2 = D.mean(G, MMLU, "apc_on", "dense_mad", "T1+T2", dataset="mmlu_pro")
    mm_sp = D.mean(G, MMLU, "apc_on", "sparse_mad", "T1", dataset="mmlu_pro")

    # relative cost (dense MAD, original layout = 1)
    rel_settings = [
        ("Tokens", THR, "apc_on", "T1", "total_tok_per_q"),
        ("API price\n(out = 4× in)", THR, "apc_on", "T1", "price_tok_per_q"),
        ("1 job,\nbaseline", LAT, "apc_on", "baseline", "jct_mean_s"),
        ("1 job,\nT1", LAT, "apc_on", "T1", "jct_mean_s"),
        ("32 jobs,\nbaseline", THR, "apc_on", "baseline", G),
        ("32 jobs,\nT1", THR, "apc_on", "T1", G),
        ("32 jobs, T1,\nFlashInfer", FP8, "apc_on_flashinfer_bf16", "T1", G),
        ("32 jobs, T1,\n11 GiB FA2", THR, "apc_on_kv11g", "T1", G),
    ]
    rel = {}
    for lab, s, e, o, mtr in rel_settings:
        ref = D.mean(mtr, s, e, "dense_mad", o)
        rel[lab] = {t: D.mean(mtr, s, e, t, o) / ref for t in ("sc", "sparse_mad", "moa")}
        rel[lab]["dense_t2"] = (D.mean(mtr, s, e, "dense_mad", "T1+T2") / ref) if o == "T1" else np.nan
    sc_vals = [rel[k]["sc"] for k, *_ in rel_settings[2:]]
    spread = max(sc_vals) / min(sc_vals)

    # Nsight
    nsys = json.load(open(os.path.join(REPO, "results", "tables", "nsys_summary.json")))
    nsys = {r["workload"]: r for r in nsys}

    # accuracy tests
    # Each family compares one change with the baseline on the same questions: T1 alone (FA2, BF16 KV, APC on),
    # T2 (any BF16 engine), FP8 KV (any dispatch). Mixed engine/opt pairs are not counted as evidence for T1.
    mc = pd.read_csv(os.path.join(REPO, "results", "tables", "mcnemar.csv"))
    mc["eng"] = mc.other.str.split("/").str[0]
    mc["opt_o"] = mc.other.str.split("/", n=1).str[1]
    mc_t1 = mc[mc.baseline.str.startswith("apc_on/baseline") & (mc.eng == "apc_on") & (mc.opt_o == "T1")]
    mc_t2 = mc[(mc.opt_o == "T1+T2") & ~mc.eng.str.contains("fp8")]
    mc_fp8 = mc[mc.eng.str.contains("fp8")]

    def holm_sig(p, alpha=0.05):
        p = np.sort(np.asarray(p, float))
        k = 0
        for i, pi in enumerate(p):
            if pi > alpha / (len(p) - i):
                break
            k += 1
        return k

    lat_stats = [lat[t][o] for t in TOPOS for o in ("baseline", "T1")]
    thr_stats = [thr[t][o] for t in TOPOS for o in ("baseline", "T1")] + [thr["dense_mad"]["T1+T2"]]
    kv_stats = [kv[k][s] for k in kv for s in ("dense_t2", "sparse")]
    max_n = max(s_[2] for s_ in lat_stats + thr_stats + kv_stats)

    CFG = ("1× A100-SXM4-80GB · Qwen3-4B-Instruct-2507, BF16 weights and KV · vLLM 0.32.0, FlashAttention 2, "
           "chunked prefill, CUDA graphs · context ≤ 32k, ≤ 1,024 new tokens · N = 6, R = 3 · warm-up ≥ 20 requests, "
           "prefix cache reset per run")
    LAT_X = "1 job at a time, 50 GSM8K questions, engine batch ≈ 1 (baseline) / 4–5 (T1)"
    THR_X = ("32 jobs in flight, 300 GSM8K questions, engine batch 26–29 (baseline) / 119–157 (T1), "
             "steady-state GPU-s per question")
    CFG_LAT = f"{CFG} · {LAT_X} · {nrange(lat_stats)}"
    CFG_THR = f"{CFG} · {THR_X} · {nrange(thr_stats)}"
    # result slides cite the shared settings once and state their own conditions next to each result
    COMMON = ("Common setup (slide 4): 1× A100-SXM4-80GB · Qwen3-4B-Instruct-2507, BF16 weights · vLLM 0.32.0, "
              "chunked prefill, CUDA graphs, APC on · N = 6, R = 3 · context ≤ 32k; ≤ 1,024 new tokens (GSM8K), "
              "≤ 512 (MMLU-Pro) · warm-up ≥ 20 requests discarded, prefix cache reset per run · "
              "FlashAttention 2 (FA2) and BF16 KV cache unless labeled")

    def seeds(*stats):
        ns = sorted({s_[2] for s_ in stats if s_[2] > 0})
        if not ns:
            return "no runs"
        if len(ns) == 1:
            return f"{ns[0]} seed{'s' if ns[0] > 1 else ''}"
        return f"{ns[0]}–{ns[-1]} seeds"

    mm_stats = [D.stat(G, MMLU, "apc_on", "dense_mad", o, dataset="mmlu_pro") for o in ("T1", "T1+T2")]
    lat_t2_stats = [lat["dense_mad"]["T1"], lat["dense_mad"]["T1+T2"]]
    fp8_stats = [kv[k][s_] for k in kv if "FP8" in k for s_ in ("dense", "dense_t2", "sparse", "moa", "sc")]
    fi_stats = [kv[k][s_] for k in ("FA2", "FlashInfer") for s_ in ("dense_t2", "sparse", "moa", "sc")]
    rev_stats = [kv["11 GiB FlashInfer"]["dense_t2"], kv["11 GiB FlashInfer"]["sparse"]]
    rd_n = len(rd_rows)

    prs = Presentation(args.template)
    s_title, s_sum, s_prog, s_fut, s_blk = list(prs.slides)
    L_content = s_sum.slide_layout

    def new_slide():
        s = prs.slides.add_slide(L_content)
        return s

    # ---------------- 1. title
    t = s_title.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.9), Inches(0.75), Inches(11.53), Inches(2.3)
    tf = t.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    p = tf.paragraphs[0]
    add_runs(p, "Tokens Are Not Time: Measuring and Reducing the Serving Cost of LLM Multi-Agent Systems", 40,
             color=HEAD)
    sub = [ph for ph in s_title.placeholders if ph.placeholder_format.idx != 0][0]
    sub.left, sub.top, sub.width, sub.height = Inches(0.9), Inches(3.35), Inches(11.53), Inches(3.6)
    tf = sub.text_frame
    tf.clear()
    tf.word_wrap = True
    members = [
        ("Xinyan Hu", "xh2773", "Lead: measurement harness, integration, A100 runs"),
        ("Haoxiang Guo", "hg2825", "Cost model and statistical analysis"),
        ("Forrest Zhu", "fz2426", "Dispatch (T1) and latency studies"),
        ("Chenrui Yan", "cy2829", "Cache-aware layout (T2) and prefix-cache study"),
        ("Tuo Zhang", "tz2735", "Profiling and third optimization"),
        ("Zixuan Lu", "zl3796", "Load generation, experiment tracking, energy"),
    ]
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(10)
    add_runs(p, "Team 21 · HPML Fall 2026 · Mid-point Report", 20, color=MUTED, bold=True)
    for name, uni, role in members:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(3)
        add_runs(p, [(f"{name} ({uni})", {"bold": True}), (f" - {role}", {})], 18)

    # ---------------- 2. project summary (goal, background)
    set_title(s_sum, "Project Summary")
    drop_body_placeholders(s_sum)
    textbox(s_sum, LM, TOP, 7.15, 5.35, [
        ("h", "Project Goal"),
        ("b", "Question: do token counts rank LLM multi-agent systems (MAS) correctly by serving cost, and which "
              "serving optimizations recover the most GPU time at unchanged accuracy?"),
        ("b", "Main metrics: GPU-seconds per question and goodput at fixed accuracy; optimizations are chosen "
              "only when the profile shows their target resource is limiting."),
        ("b", [("Finding so far: ", {"bold": True}),
               (f"a topology's cost relative to dense debate changes by up to {spread:.0f}× with the serving "
                f"configuration, which token counts cannot predict.", {})]),
        ("h", "Background Context"),
        ("b", [("Model: ", {"bold": True}), ("Qwen3-4B-Instruct-2507, BF16 (144 KiB of KV cache per token).", {})]),
        ("b", [("Benchmarks: ", {"bold": True}),
               ("GSM8K (decode-heavy) and MMLU-Pro with brief answers (prefill-heavy); fixed 300-question "
                "test subsets.", {})]),
        ("b", [("Topologies: ", {"bold": True}),
               ("self-consistency (SC), dense multi-agent debate (MAD), sparse MAD (ring, 2 peers), "
                "Mixture-of-Agents (MoA); N = 6 agents, 3 rounds.", {})]),
        ("b", [("Hardware: ", {"bold": True}),
               ("1× NVIDIA A100-SXM4-80GB, vLLM 0.32.0, PyTorch 2.13, CUDA 13.0. An 11 GiB KV-cache cap "
                "reproduces a 24 GB L4's KV budget.", {})]),
    ], size=15, head_size=19, name="Goal and background")
    rows = [["Per question (GSM8K)", "LLM calls", "Tokens", "Accuracy"]]
    for tp in TOPOS:
        a_m, a_sd, a_n = acc[tp]
        rows.append([LABEL[tp], f"{calls[tp]:.0f}", f"{tok[tp] / 1000:.1f}k",
                     f"{100 * a_m:.1f} ± {100 * a_sd:.1f}%" if a_n > 1 else f"{100 * a_m:.1f}%"])
    panel(s_sum, 8.05, TOP, 4.68, 3.3, name="Topology panel")
    textbox(s_sum, 8.2, TOP + 0.1, 4.4, 0.4, [("p", [("Workload per question", {"bold": True, "color": HEAD})])],
            size=15)
    table(s_sum, 8.2, TOP + 0.55, 4.38, rows, [1.42, 0.8, 0.8, 1.36], size=12.5, row_h=0.42, name="Workload table")
    textbox(s_sum, 8.2, TOP + 2.75, 4.4, 0.5, [("p", [("Dense MAD reads all 5 peers per round; sparse MAD reads 2; "
                                                        "MoA: 6 + 6 + 1 aggregator.", {"color": MUTED})])],
            size=11)
    panel(s_sum, 8.05, TOP + 3.55, 4.68, 1.75, name="Platform panel")
    textbox(s_sum, 8.2, TOP + 3.65, 4.4, 1.6, [
        ("p", [("Why tokens and time differ", {"bold": True, "color": HEAD})]),
        ("b", "Prompt tokens: parallel, compute-bound prefill; reusable from the prefix cache"),
        ("b", "Output tokens: one at a time, bandwidth-bound decode"),
        ("b", "Sparse topologies mainly remove prompt tokens; every agent still writes a full answer"),
    ], size=12.5)
    footnote(s_sum, f"Tokens and accuracy: 300 GSM8K questions, T1 dispatch, 32 jobs in flight, FlashAttention 2, "
                    f"BF16 KV cache, APC on; {nrange(list(acc.values()))}. Full setup on slide 4.")

    # ---------------- 3. project summary (methods, tools, links)
    s_sum2 = new_slide()
    set_title(s_sum2, "Project Summary: Methods, Tools, Links")
    drop_body_placeholders(s_sum2)
    textbox(s_sum2, LM, TOP, 6.6, 0.45, [("h", "Optimization / Technical Methodology")], head_size=19)
    meth = [
        ("T1", "2A78D6", "Dependency-aware concurrent dispatch",
         "Issue every LLM call as soon as the outputs it reads exist; the original MAD driver sends one call at a time."),
        ("T2", "EB6834", "Cache-aware context layout (dense MAD)",
         "Shared content first (question, then all earlier answers in a fixed order), agent instruction last, so "
         "a round's agents share one cached prefix."),
        ("T3", "6250D6", "KV-cache data path (picked from the profile)",
         "FlashInfer attention backend; FP8 KV cache only where KV capacity binds."),
    ]
    y = TOP + 0.6
    for code, col, head, body in meth:
        tag(s_sum2, LM, y + 0.05, code, col)
        textbox(s_sum2, LM + 0.8, y, 5.8, 1.08, [("p", [(head, {"bold": True})]), ("p", [(body, {"color": MUTED})])],
                size=14)
        y += 1.2
    textbox(s_sum2, 7.55, TOP, 5.18, 0.45, [("h", "Profiling, Benchmarking & Evaluation Tools")], head_size=19)
    textbox(s_sum2, 7.55, TOP + 0.55, 5.18, 2.3, [
        ("b", "Client spans per LLM call (submit, first token, last token) → prefill, decode, and idle time per job"),
        ("b", "vLLM Prometheus counters: prefix-cache hits, KV usage, preemptions, batch size, estimated FLOPs and bytes"),
        ("b", "Nsight Systems with a CUDA-profiler range around measured jobs; NVML power and energy at 20 Hz"),
        ("b", "Quality: majority-vote accuracy and exact paired McNemar tests on identical questions"),
    ], size=14)
    # system pipeline: where the optimizations act and where the measurements come from
    boxes = [("MAS driver (asyncio)", "topologies, T1 dispatch, T2 layout · client spans"),
             ("vLLM 0.32 server", "APC, FA2 / FlashInfer · Prometheus counters"),
             ("1× A100-80GB", "Nsight Systems · NVML energy")]
    bx = 7.55
    for i, (hd, sub) in enumerate(boxes):
        b = s_sum2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(4.3), Inches(1.56), Inches(0.9))
        b.name = f"Pipeline step {i + 1}"
        b.fill.solid()
        b.fill.fore_color.rgb = HEAD if i == 1 else RGBColor(0x44, 0x54, 0x6A)
        b.line.fill.background()
        tf = b.text_frame
        tf.word_wrap = True
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, f"margin_{side}", Inches(0.05))
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p_ = tf.paragraphs[0]
        p_.alignment = PP_ALIGN.CENTER
        add_runs(p_, hd, 11.5, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        add_runs(p2, sub, 9.5, color=RGBColor(0xE8, 0xEC, 0xF2))
        if i < 2:
            a = s_sum2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + 1.6), Inches(4.62), Inches(0.2),
                                        Inches(0.26))
            a.name = f"Pipeline arrow {i + 1}"
            a.fill.solid()
            a.fill.fore_color.rgb = RGBColor(0xA6, 0xA6, 0xA6)
            a.line.fill.background()
        bx += 1.81
    panel(s_sum2, LM, 5.35, CW, 1.3, name="Links panel")
    wandb = args.wandb
    textbox(s_sum2, LM + 0.2, 5.43, CW - 0.4, 1.15, [
        ("p", [("Link to Experiment Tracking Dashboard (Weights & Biases): ", {"bold": True})] +
         ([(wandb, {"link": wandb})] if wandb else [("being uploaded; link added before submission", {"color": RED})])),
        ("p", [("Link to GitHub Repository: ", {"bold": True}), (GITHUB, {"link": GITHUB}),
               ("  (code, configs, every run's configuration and metrics, IEEE report)", {"color": MUTED})]),
    ], size=14, anchor=MSO_ANCHOR.MIDDLE)

    # ---------------- 4. current progress: setup
    set_title(s_prog, "Current Progress: Baseline & Experimental Setup")
    drop_body_placeholders(s_prog)
    n_runs = len(df)
    textbox(s_prog, LM, TOP, 5.45, 3.3, [
        ("h", "Baseline & Experimental Setup"),
        ("b", f"Working pipeline: asyncio MAS driver → vLLM OpenAI-compatible server; the baseline reproduces the "
              f"original MAD code (one call at a time). {n_runs} recorded runs so far."),
        ("b", "Each run logs its configuration, per-call spans, per-question outcomes, engine counters, and "
              "NVML samples to the repository and W&B."),
        ("b", [("Relevant papers: ", {"bold": True}),
               ("MAD (Du et al., ICML'24), sparse MAD (Li et al., EMNLP'24), MoA (Wang et al., ICLR'25), Debate or "
                "Vote (Choi et al., NeurIPS'25); vLLM (SOSP'23), KVFlow (NeurIPS'25), Continuum (ICLR'26), "
                "TokenDance (2026), KVCOMM (NeurIPS'25).", {})]),
    ], size=14, head_size=19, name="Setup text")

    def nseeds(suite, engine, topology="dense_mad", opt="T1", dataset="gsm8k"):
        return D.stat("accuracy", suite, engine, topology, opt, dataset=dataset)[2]

    rows = [["Experiment", "Load", "Questions", "Variants", "Runs"],
            ["Latency", "1 job at a time", "50 GSM8K", "4 topologies × {baseline, T1, T1+T2}; APC off/on",
             f"{sum(1 for _ in D.df[D.df.suite == LAT].index)}"],
            ["Throughput", "32 jobs (closed loop)", "300 GSM8K", "4 topologies × {baseline, T1, T1+T2}; APC off/on; "
             "11 GiB KV", f"{len(D.df[D.df.suite == THR])}"],
            ["KV data path", "32 jobs", "300 GSM8K", "FA2 vs FlashInfer BF16 vs FP8 KV; full vs 11 GiB",
             f"{len(D.df[D.df.suite == FP8])}"],
            ["Prefill-heavy", "32 jobs", "300 MMLU-Pro", "4 topologies × {baseline, T1, T1+T2}; APC off/on",
             f"{len(D.df[D.df.suite == MMLU])}"],
            ["Scaling", "32 jobs", "300 GSM8K", "N = 4, 6, 8; rounds = 2, 3, 4 (T1)",
             f"{len(D.df[D.df.suite == 'midterm_scaling'])}"],
            ["Profiling", "1 and 32 jobs", "2 / 32 GSM8K", "Nsight Systems on dense MAD", f"{len(D.df[D.df.suite == 'midterm_profile'])}"]]
    table(s_prog, 6.3, TOP + 0.05, 6.43, rows, [1.3, 1.25, 1.05, 2.3, 0.53], size=11, row_h=0.46,
          name="Experiment design", bold_first_col=True)
    panel(s_prog, LM, 4.75, CW, 1.95, name="Configuration panel")
    textbox(s_prog, LM + 0.2, 4.81, CW - 0.4, 1.85, [
        ("p", [("Run configuration behind every number", {"bold": True, "color": HEAD})]),
        ("b", "Hardware: 1× NVIDIA A100-SXM4-80GB (driver 620.70, CUDA 13.0); one GPU and one vLLM server per run"),
        ("b", "Model / dtype / backend: Qwen3-4B-Instruct-2507, BF16 weights and KV (FP8 KV where marked); vLLM 0.32.0 "
              "with FlashAttention 2 (FlashInfer where marked), chunked prefill, CUDA graphs, APC on unless marked"),
        ("b", "Batch / context: engine batch ≈ 1 (baseline, 1 job), 4–5 (T1, 1 job), 26–157 sequences (32 jobs); "
              "context ≤ 32k, ≤ 1,024 new tokens (GSM8K), ≤ 512 (MMLU-Pro)"),
        ("b", "Warm-up ≥ 20 requests discarded, prefix cache reset before each run. Repetitions: 3 seeds "
              "(mean ± sd) for the main configurations; 1 seed for APC off, FP8 KV, FA2 at 11 GiB, MMLU-Pro "
              "baselines, scaling, profiles, and the single runs marked on slides 6–7"),
    ], size=12, name="Configuration")

    # ---------------- 5. current progress: profiling
    s_prof = new_slide()
    set_title(s_prof, "Current Progress: Profiling / Baseline Analysis")
    drop_body_placeholders(s_prof)
    order = [("gsm8k-dense_mad-N6R3-sequential-baseline-C1-q2-s0", "Baseline,\n1 job"),
             ("gsm8k-dense_mad-N6R3-dag-baseline-C1-q2-s0", "T1,\n1 job"),
             ("gsm8k-dense_mad-N6R3-dag-baseline-C32-q32-s0", "T1,\n32 jobs")]
    cats = [lab for _, lab in order]
    sh = lambda k, w: [(nsys[wl]["share"].get(k, 0) + (nsys[wl]["share"].get("kv-cache write", 0) if k == "attention" else 0)
                        + (nsys[wl]["share"].get("norm/act/rope", 0) if k == "other" else 0)) for wl, _ in order]
    bar_chart(s_prof, LM, TOP, 5.6, 3.9, cats, [
        {"name": "GEMM (weights)", "values": sh("gemm", 0), "color": "44546A"},
        {"name": "Attention (KV cache)", "values": sh("attention", 0), "color": "6250D6"},
        {"name": "Norm / activation / other", "values": sh("other", 0), "color": "A6A6A6"},
        {"name": "Sampling", "values": sh("sampling", 0), "color": "D9D9D9"},
    ], kind="stacked100", number_format="0%", title="Dense MAD: share of GPU kernel time (Nsight Systems)",
        label_size=10, gap=55, name="Nsight chart", label_color=RGBColor(0xFF, 0xFF, 0xFF),
        hide_labels=("Sampling",), reverse=True)
    busy = [nsys[wl]["kernel_busy_frac"] for wl, _ in order]
    textbox(s_prof, LM, TOP + 3.95, 5.6, 0.95, [("p", [(f"One Nsight Systems run per bar (dense MAD, 2 questions at "
                                                         f"1 job, 32 at 32 jobs). Kernels run {pct(busy[0])}, "
                                                         f"{pct(busy[1])}, and {pct(busy[2])} of the measured window; "
                                                         f"NVML reports ≈ 99% utilization in every case, so it cannot "
                                                         f"show the batch-of-one problem.",
                                                         {"color": MUTED})])], size=11)
    findings = [
        ("1", "One job at a time: the GPU decodes a batch of one",
         f"Decode is {pct(min(dec_share))}–{pct(max(dec_share))} of job time; 77% of kernel time is GEMM "
         f"streaming all 8 GB of weights per token (≈ 1.1 TB/s, 55% of HBM peak; < 4% of BF16 FLOP/s). "
         f"Limiting resource: weight bandwidth."),
        ("2", "Prefill is small, so tokens overstate cost",
         f"Dense MAD's prompts are {pct(dense_prompt_share)} of its tokens but {pct(pre_share[0])}–{pct(pre_share[1])} "
         f"of its job time; APC saves only {pct(min(apc_gain))}–{pct(max(apc_gain))} here."),
        ("3", "32 jobs: the bottleneck moves to the KV cache",
         f"2k–4k-token debate contexts make attention 57% of kernel time; under T1 dense MAD fills the cache "
         f"(peak {pct(dense_t1_kv)}, {dense_t1_pre:.0f} preemptions). Limiting resource: KV capacity and bandwidth."),
    ]
    y = TOP
    for num, head, body in findings:
        tag(s_prof, 6.55, y + 0.04, num, "44546A", w=0.42, h=0.42, size=14)
        textbox(s_prof, 7.1, y - 0.02, 5.63, 1.62, [("p", [(head, {"bold": True})]), ("p", [(body, {"color": INK})])],
                size=13.5, name=f"Finding {num}")
        y += 1.62
    footnote(s_prof, f"{COMMON} · Chart: Nsight Systems 2025.5, CUDA-profiler range around the measured jobs · "
                     f"Findings 1–2 (phase split, bandwidth, APC): 1 job, 50 GSM8K, {seeds(*lat_stats)} (APC off: "
                     f"{seeds(*[D.stat('jct_mean_s', LAT, 'apc_off', t, 'baseline') for t in TOPOS])}) · Finding 3 "
                     f"(cache peak, preemptions): 32 jobs, 300 GSM8K, T1, "
                     f"{seeds(D.stat('kv_usage_max', THR, 'apc_on', 'dense_mad', 'T1'))}")

    # ---------------- 6. current progress: T1
    s_t1 = new_slide()
    set_title(s_t1, "Current Progress: First Optimization (T1)")
    drop_body_placeholders(s_t1)
    cats = [LABEL[t] for t in TOPOS]
    bar_chart(s_t1, LM, TOP, 4.05, 4.85, cats, [
        {"name": "Baseline (sequential)", "values": [lat[t]["baseline"][0] for t in TOPOS], "color": BASE_GRAY,
         "sds": [lat[t]["baseline"][1] for t in TOPOS]},
        {"name": "T1", "values": [lat[t]["T1"][0] for t in TOPOS], "color": "2A78D6",
         "sds": [lat[t]["T1"][1] for t in TOPOS]},
    ], number_format="0.0", title="1 job at a time: job completion time (s)", name="T1 latency chart")
    bar_chart(s_t1, LM + 4.2, TOP, 4.05, 4.85, cats, [
        {"name": "Baseline (sequential)", "values": [thr[t]["baseline"][0] for t in TOPOS], "color": BASE_GRAY,
         "sds": [thr[t]["baseline"][1] for t in TOPOS]},
        {"name": "T1", "values": [thr[t]["T1"][0] for t in TOPOS], "color": "2A78D6",
         "sds": [thr[t]["T1"][1] for t in TOPOS]},
    ], number_format="0.00", title="32 jobs in flight: GPU-seconds per question", name="T1 throughput chart")
    textbox(s_t1, LM, TOP + 4.9, 4.05, 0.45, [("p", [(f"50 GSM8K, 1 job at a time · "
                                                      f"{seeds(*lat_stats)}, ± 1 sd", {"color": MUTED})])],
            size=11, name="T1 latency conditions")
    textbox(s_t1, LM + 4.2, TOP + 4.9, 4.05, 0.45, [("p", [(f"300 GSM8K, 32 jobs in flight · "
                                                            f"{seeds(*thr_stats)}, ± 1 sd", {"color": MUTED})])],
            size=11, name="T1 throughput conditions")
    sp = sorted(lat_speed.values())
    en = sorted(lat_energy.values())
    textbox(s_t1, 9.05, TOP, 3.68, 5.3, [
        ("h", "First Optimization / Implementation Status"),
        ("b", [("Implemented and measured. ", {"bold": True}),
               (f"T1 batches each round's calls; at 1 job the engine batch grows from 1 to 4–5 at "
                f"{min(itl_t1):.1f}–{max(itl_t1):.1f} ms per token (baseline {min(itl_b):.1f}–{max(itl_b):.1f}).", {})]),
        ("b", f"1 job: {sp[0]:.1f}–{sp[-1]:.1f}× faster jobs, {en[0]:.1f}–{en[-1]:.1f}× less energy per question."),
        ("b", f"32 jobs: −{pct(thr_red['sc'])} GPU-s/q for SC, −{pct(thr_red['moa'])} MoA, −{pct(thr_red['sparse_mad'])} "
              f"sparse MAD, but only −{pct(thr_red['dense_mad'])} dense MAD, which overflows the KV cache."),
        ("b", f"Removing the round barrier adds only {100 * barrier:.1f}% (sparse MAD, 1 job, "
              f"{rd_n} seed{'s' if rd_n > 1 else ''}): the gain comes from batching."),
        ("b", (f"Paired McNemar tests found no significant accuracy difference between T1 and baseline "
               f"({len(mc_t1)} tests at 1 job, 32 jobs, and on MMLU-Pro; smallest p = {mc_t1.p_value.min():.3g})."
               if holm_sig(mc_t1.p_value) == 0 else
               f"Paired McNemar tests: {holm_sig(mc_t1.p_value)} of {len(mc_t1)} T1 vs. baseline comparisons differ "
               f"significantly after Holm correction.")),
    ], size=13, head_size=16, name="T1 status")
    footnote(s_t1, f"{COMMON} · Engine batch: ≈ 1 (baseline) and 4–5 (T1) at 1 job; 26–29 and 119–157 at 32 jobs · "
                   f"GPU-s per question over the 10th–90th percentile of job completions · MMLU-Pro tests: 300 "
                   f"questions, T1 seeds paired with the single baseline seed")

    # ---------------- 7. current progress: T2 and KV data path
    s_t2 = new_slide()
    set_title(s_t2, "Current Progress: T2 and the KV-Cache Data Path")
    drop_body_placeholders(s_t2)
    cats = [lab for lab, _, _ in KVP]
    bar_chart(s_t2, LM, TOP, 7.35, 4.45, cats, [
        {"name": "Dense MAD (T1)", "values": [kv[c]["dense"][0] for c in cats], "color": DENSE_LIGHT,
         "sds": [kv[c]["dense"][1] for c in cats]},
        {"name": "Dense MAD + T2", "values": [kv[c]["dense_t2"][0] for c in cats], "color": TOPO_COLOR["dense_mad"],
         "sds": [kv[c]["dense_t2"][1] for c in cats]},
        {"name": "Sparse MAD (T1)", "values": [kv[c]["sparse"][0] for c in cats], "color": TOPO_COLOR["sparse_mad"],
         "sds": [kv[c]["sparse"][1] for c in cats]},
    ], number_format="0.00", title="32 jobs, T1: GPU-seconds per question by backend and KV budget",
        gap=45, name="KV data path chart", rotate=True,
        y_max=1.25 * max(kv[c][k][0] for c in cats for k in ("dense", "dense_t2", "sparse")))
    # bars backed by a single run have no error bar; name them under the chart
    ser = {"dense": "dense MAD (T1)", "dense_t2": "dense MAD + T2", "sparse": "sparse MAD"}
    whole = [c for c in cats if all(kv[c][k][2] == 1 for k in ser)]
    part = [f"{ser[k]} in {c}" for c in cats if c not in whole for k in ser if kv[c][k][2] == 1]
    single = ", ".join(whole[:-1]) + (" and " if len(whole) > 1 else "") + (whole[-1] if whole else "")
    single = (f"all bars in {single}" if whole else "") + ("; " if whole and part else "") + "; ".join(part)
    textbox(s_t2, LM, TOP + 4.5, 7.35, 0.85, [
        ("p", [(f"300 GSM8K questions, 32 jobs in flight, T1 dispatch. FA2 = FlashAttention 2; FlashInfer uses a BF16 "
                f"KV cache unless +FP8; 11 GiB = KV cache capped at an L4's budget (80k BF16 tokens). Error bars ± 1 sd "
                f"over {seeds(*[kv[c][k] for c in cats for k in ser if kv[c][k][2] > 1])}; single runs: {single}.",
                {"color": MUTED})])], size=10.5, name="KV chart conditions")
    cond = {"color": MUTED}
    sg = lambda x: ("+" if x >= 0 else "−") + pct(abs(x))
    # FP8 vs. BF16 KV, same backend (FlashInfer) and KV budget
    fp8_r = {(b, k): kv[b + "+FP8"][k][0] / kv[b][k][0] - 1
             for b in ("FlashInfer", "11 GiB FlashInfer") for k in ("dense", "dense_t2", "sparse", "moa", "sc")}
    deb = [v for (b, k), v in fp8_r.items() if k in ("dense", "sparse") or (k == "dense_t2" and b != "FlashInfer")]
    oth = [v for (b, k), v in fp8_r.items() if k in ("moa", "sc")]
    fp8_deb, fp8_other = (max(deb), min(deb)), (min(oth), max(oth))
    fp8_t2_full = fp8_r[("FlashInfer", "dense_t2")]
    assert max(deb) < 0 < fp8_t2_full and min(oth) > 0, "FP8 pattern changed; rewrite the FP8 bullet"
    fp8_sig = holm_sig(mc_fp8.p_value)
    t2_sig = holm_sig(mc_t2.p_value)
    textbox(s_t2, 8.2, TOP, 4.53, 5.35, [
        ("h", "T2: shared prefix for dense MAD"),
        ("b", [(f"1 job, 50 GSM8K, {seeds(*lat_t2_stats)}: ", cond),
               (f"recomputed prompt tokens −{pct(1 - unc_t2 / unc_t1)}, prefix-cache hit rate {pct(hit_t1)} → "
                f"{pct(hit_t2)}; jobs {pct(lat['dense_mad']['T1+T2'][0] / lat['dense_mad']['T1'][0] - 1)} slower, "
                f"because agents re-solve instead of revising (+{pct(out_t2 / out_t1 - 1)} output tokens).", {})]),
        ("b", [(f"32 jobs, 300 GSM8K, {seeds(thr['dense_mad']['T1'], thr['dense_mad']['T1+T2'])}: ", cond),
               (f"no KV overflow (peak {pct(dense_t1_kv)} → {pct(dense_t2_kv)}, preemptions {dense_t1_pre:.0f} → "
                f"{dense_t2_pre:.0f}); −{pct(t2_red)} GPU-s/q.", {})]),
        ("b", [(f"32 jobs, 300 MMLU-Pro, {seeds(*mm_stats)}: ", cond), (f"−{pct(1 - mm_t2 / mm_t1)} GPU-s/q.", {})]),
        ("h", "T3: attention backend and FP8 KV"),
        ("b", [(f"FlashInfer, BF16 KV, {seeds(*fi_stats)}: ", cond),
               (f"−{pct(min(fi_gain))} to −{pct(max(fi_gain))} for the debates and MoA, −{pct(fi_sc_gain)} for SC.", {})]),
        ("b", [(f"FP8 vs. BF16 KV (FlashInfer, both budgets), {seeds(*fp8_stats)}: ", cond),
               (f"{sg(fp8_deb[0])} to {sg(fp8_deb[1])} for the debates except dense MAD + T2 with the full "
                f"cache ({sg(fp8_t2_full)}); {sg(fp8_other[0])} to {sg(fp8_other[1])} for SC and MoA.", {})]),
        ("b", [(f"11 GiB FlashInfer, BF16 KV, {seeds(*rev_stats)}: ", cond),
               (f"dense MAD + T2 is {pct(rev)} cheaper than sparse MAD ", {"bold": True}),
               (f"({f2(kv['11 GiB FlashInfer']['dense_t2'][0])} vs. {f2(kv['11 GiB FlashInfer']['sparse'][0])}) while "
                f"using {pct(tok_fi_t2 / tok_fi_sp - 1)} more tokens.", {})]),
        ("b", [("Quality, pending: ", {"bold": True}),
               (f"preliminary paired tests vs. baseline: {t2_sig or 'none'} of {len(mc_t2)} T2 tests and "
                f"{fp8_sig or 'none'} of {len(mc_fp8)} FP8 tests significant after Holm correction; validation "
                f"with 3 seeds on both datasets is listed under Future Work.", {})]),
    ], size=12.5, head_size=15, name="T2 and T3 findings")
    footnote(s_t2, f"{COMMON} · All results on this slide use T1 dispatch; T2 applies to dense MAD only")

    # ---------------- 8. current progress: tokens vs time
    s_tok = new_slide()
    set_title(s_tok, "Current Progress: Tokens vs. GPU Time")
    drop_body_placeholders(s_tok)
    cats = [lab for lab, *_ in rel_settings]
    bar_chart(s_tok, LM, TOP, 8.45, 4.6, cats, [
        {"name": "SC", "values": [rel[c]["sc"] for c in cats], "color": TOPO_COLOR["sc"]},
        {"name": "Sparse MAD", "values": [rel[c]["sparse_mad"] for c in cats], "color": TOPO_COLOR["sparse_mad"]},
        {"name": "MoA", "values": [rel[c]["moa"] for c in cats], "color": TOPO_COLOR["moa"]},
        {"name": "Dense MAD + T2", "values": [rel[c]["dense_t2"] for c in cats], "color": DENSE_LIGHT},
    ], number_format="0.00", y_max=1.3, title="Cost relative to dense MAD (= 1.00): token proxies vs. measured time",
        gap=40, label_size=9, name="Tokens vs time chart", rotate=True)
    rel_n = {lab: seeds(*[D.stat(mtr, s_, e, t, o) for t in TOPOS]) for lab, s_, e, o, mtr in rel_settings}
    ones = [lab.replace(chr(10), " ") for lab in cats if rel_n[lab] == "1 seed"]
    many = sorted({v for v in rel_n.values() if v != "1 seed"})
    textbox(s_tok, LM, TOP + 4.65, 8.45, 0.75, [
        ("p", [(f"Tokens and API price: 300 GSM8K, 32 jobs, T1. 1 job: job completion time, 50 GSM8K. 32 jobs: "
                f"steady-state GPU-s per question, 300 GSM8K. FA2 and BF16 KV in every column except FlashInfer "
                f"(BF16 KV). Ratios of seed means; {', '.join(many)} per column"
                + (f" except {', '.join(ones)} (1 seed)." if ones else "."), {"color": MUTED})])],
            size=10.5, name="Tokens vs time conditions")
    textbox(s_tok, 9.25, TOP, 3.48, 5.0, [
        ("h", "What the data say"),
        ("b", f"Tokens say sparse MAD costs {f2(rel['Tokens']['sparse_mad'])} of dense MAD and SC "
              f"{f2(rel['Tokens']['sc'])}."),
        ("b", f"Measured, sparse MAD costs {f2(rel['1 job,' + chr(10) + 'baseline']['sparse_mad'])} (1 job) to "
              f"{f2(rel['32 jobs,' + chr(10) + 'T1']['sparse_mad'])} (32 jobs, T1): tokens overstate its savings "
              f"one job at a time and understate them under KV pressure."),
        ("b", f"SC's relative cost moves {spread:.0f}× across configurations ({f2(min(sc_vals))}–{f2(max(sc_vals))})."),
        ("b", f"T2 adds {pct(tok_t2 / tok['dense_mad'] - 1)} tokens to dense MAD yet cuts its GPU time "
              f"{pct(t2_red)} under load."),
        ("b", "Ranking: SC is always cheapest and dense MAD (original layout) most expensive; the gaps between "
              "them are what change."),
    ], size=13, head_size=16, name="Tokens vs time findings")
    footnote(s_tok, f"{COMMON} · API price weights output tokens 4× input tokens")

    # ---------------- 9. future work
    set_title(s_fut, "Future Work")
    drop_body_placeholders(s_fut)
    textbox(s_fut, LM, TOP, 7.6, 0.45, [("h", "Remaining Work & Experiments")], head_size=19)
    rows = [["Task", "Owner", "Due"],
            ["Three seeds for the remaining single-seed runs (APC off, FP8, FA2 at 11 GiB, MMLU-Pro baselines, "
             "scaling); bootstrap CIs",
             "H. Guo, X. Hu", "Nov 30"],
            ["FP8 KV quality check on the three-seed runs (McNemar vs. BF16 KV); FlashInfer as default backend; "
             "Nsight profile of FlashInfer",
             "T. Zhang", "Nov 30"],
            ["T2 accuracy validation (GSM8K and MMLU-Pro, 3 seeds, McNemar vs. baseline); layout variants that "
             "keep answers short", "C. Yan", "Dec 1"],
            ["Open-loop Poisson arrivals; goodput under a job-level latency target", "Z. Lu", "Dec 3"],
            ["Cost model: GPU-s/q from recomputed prefill, decode tokens, context, concurrency (fit half, test half)",
             "H. Guo", "Dec 3"],
            ["T1: N and rounds sweeps at 1 job; stream partial outputs into the MoA aggregator", "F. Zhu", "Dec 3"],
            ["Freeze runs (Dec 6); IEEE report, README, contributions (Dec 11); presentation (Dec 17–23)", "All", "Dec 11"]]
    table(s_fut, LM, TOP + 0.55, 7.6, rows, [5.35, 1.35, 0.9], size=12, row_h=0.6, name="Remaining work")
    panel(s_fut, 8.45, TOP, 4.28, 4.1, name="Scope panel")
    textbox(s_fut, 8.6, TOP + 0.1, 4.0, 3.9, [
        ("h", "Scope Adjustments"),
        ("b", "Baseline runs on both datasets; no narrowing needed."),
        ("b", "GPU: 1× L4 on GCP → 1× A100-80GB in the lab (always available); an 11 GiB KV cap keeps the L4's KV "
              "budget, not its bandwidth; real-L4 runs optional."),
        ("b", "Optional, per proposal feedback: multi-GPU routing and tensor parallelism; CacheBlend."),
        ("b", "Third technique: from non-prefix KV reuse (CacheBlend) to attention backend + FP8 KV, as the "
              "profile indicated."),
    ], size=13.5, head_size=18, name="Scope adjustments")

    # ---------------- 10. blockers
    set_title(s_blk, "Blockers & Limitations")
    drop_body_placeholders(s_blk)
    G_, Y_, R_ = RGBColor(0x0C, 0x7A, 0x0C), RGBColor(0xB2, 0x6B, 0x00), RED
    rows = [["Blocker / limitation", "Status", "How we resolved it / plan"],
            ["Only the lead has a GPU; L4 quota and cost", [("Resolved", {"bold": True, "color": G_})],
             "Lab A100 with an 11 GiB KV cap; teammates write suite files that the lead runs; GCP L4 credits as backup"],
            ["Shared lab GPUs and ports (other users' vLLM servers)", [("Resolved", {"bold": True, "color": G_})],
             "Lock-based work sharing across free GPUs; free-port selection and an endpoint ownership check"],
            ["Dense MAD overflows the KV cache under T1 (preemptions)", [("Resolved", {"bold": True, "color": G_})],
             "T2 shares one prefix per round; FlashInfer; FP8 KV where capacity binds"],
            ["FP8 KV forces a backend switch, confounding the comparison", [("Resolved", {"bold": True, "color": G_})],
             "Added BF16 FlashInfer controls: the backend explains most of the gain"],
            ["Outputs differ across batching or caching even with fixed seeds", [("In progress", {"bold": True, "color": Y_})],
             "Paired McNemar tests on the same questions: T1 checked over three seeds; T2 and FP8 checks are "
             "preliminary (FP8: one seed); owners C. Yan and T. Zhang"],
            ["T2 makes answers longer (re-solving instead of revising)", [("Open", {"bold": True, "color": Y_})],
             "Layout variants that mark an agent's own answer; owner C. Yan, Dec 1"],
            ["vLLM 0.32 has no shared-prefix (cascade) attention", [("Limitation", {"bold": True, "color": Y_})],
             "Shared prefix still read once per sequence; FlashInfer profile will show how much this costs"],
            ["One model; GSM8K accuracy ≈ 90% for every topology", [("Limitation", {"bold": True, "color": Y_})],
             "Accuracy-sensitive claims rest on MMLU-Pro; Qwen3-8B check optional"]]
    if not args.wandb:
        rows.insert(6, ["Experiment dashboard not yet shared", [("Open", {"bold": True, "color": Y_})],
                        "All runs are logged offline to W&B; sync and share with the TAs before submission"])
    table(s_blk, LM, TOP, CW, rows, [4.7, 1.15, 6.28], size=12, row_h=0.5, name="Blockers table")

    reorder(prs, [s_title, s_sum, s_sum2, s_prog, s_prof, s_t1, s_t2, s_tok, s_fut, s_blk])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    prs.save(args.out)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--wandb", default="https://wandb.ai/xinyanhu2773-columbia-university/tokens-are-not-time",
                    help="URL of the W&B project dashboard")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
