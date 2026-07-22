"""Assemble the detailed large-run report."""
import json, pathlib, math

D = "/home/cm/Documents/langsimulation/outputs/20260722T063826Z-s900"
OUT = "/tmp/claude-1000/-home-cm-Documents-langsimulation/5e50a147-d836-451c-b843-b698492fe019/scratchpad/large-report.html"
R = json.load(open('/tmp/rich900.json'))
DICT = json.load(open('/tmp/dict900.json'))
inter = open(D + "/interaction_graph.svg").read()
adopt = open(D + "/adoption_graph.svg").read()

C = {"c0": "#2B6B66", "c1": "#9C3A4E", "c2": "#8A6720", "c3": "#3B5378"}
PAL = [C["c0"], C["c1"], C["c2"], C["c3"]]


def line_chart(series, w=330, h=120, ymax=None, ylabel="", xlabel="epoch", colors=None, labels=None):
    """series: list of list[(x,y)]"""
    pad_l, pad_b, pad_t, pad_r = 32, 20, 10, 8
    xs = [p[0] for s in series for p in s]
    ys = [p[1] for s in series for p in s if p[1] is not None]
    if not ys:
        return ""
    xmin, xmax = min(xs), max(xs)
    ymax = ymax if ymax is not None else max(ys) * 1.12
    def px(x): return pad_l + (x - xmin) / max(1, (xmax - xmin)) * (w - pad_l - pad_r)
    def py(y): return h - pad_b - (y / ymax) * (h - pad_b - pad_t)
    out = [f"<svg class='chart' viewBox='0 0 {w} {h}' role='img' aria-label='{ylabel} over {xlabel}'>"]
    out.append(f"<line class='ax' x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{h-pad_b}'/>")
    out.append(f"<line class='ax' x1='{pad_l}' y1='{h-pad_b}' x2='{w-pad_r}' y2='{h-pad_b}'/>")
    out.append(f"<text class='lbl' x='2' y='{pad_t+4}'>{ymax:.2f}</text>")
    out.append(f"<text class='lbl' x='2' y='{h-pad_b}'>0</text>")
    out.append(f"<text class='lbl' x='{pad_l}' y='{h-4}'>{xlabel} {xmin}</text>")
    out.append(f"<text class='lbl' x='{w-pad_r-24}' y='{h-4}'>{xmax}</text>")
    for i, s in enumerate(series):
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in s if y is not None)
        col = (colors or PAL)[i % len(colors or PAL)]
        out.append(f"<polyline fill='none' stroke='{col}' stroke-width='1.8' points='{pts}'/>")
        if labels:
            lx, ly = px(xmax), py([y for _, y in s if y is not None][-1])
            out.append(f"<text class='lbl' x='{lx-30:.0f}' y='{ly-3:.0f}' fill='{col}'>{labels[i]}</text>")
    out.append("</svg>")
    return "".join(out)


def bar_chart(items, w=330, h=120, color=C["c0"], xlabel="", topn=None, fmt=str):
    items = items[:topn] if topn else items
    if not items:
        return ""
    pad_l, pad_b, pad_t = 30, 22, 10
    mx = max(v for _, v in items)
    bw = (w - pad_l - 8) / len(items)
    out = [f"<svg class='chart' viewBox='0 0 {w} {h}' role='img' aria-label='{xlabel}'>"]
    out.append(f"<line class='ax' x1='{pad_l}' y1='{h-pad_b}' x2='{w-8}' y2='{h-pad_b}'/>")
    out.append(f"<text class='lbl' x='2' y='{pad_t+4}'>{mx}</text>")
    for i, (k, v) in enumerate(items):
        bh = (v / mx) * (h - pad_b - pad_t)
        x = pad_l + i * bw
        out.append(f"<rect x='{x:.1f}' y='{h-pad_b-bh:.1f}' width='{max(1.5,bw-1.6):.1f}' "
                   f"height='{bh:.1f}' fill='{color}' opacity='.85'><title>{k}: {v}</title></rect>")
        if len(items) <= 24:
            out.append(f"<text class='lbl' x='{x+bw/2:.1f}' y='{h-pad_b+9:.0f}' "
                       f"text-anchor='middle'>{fmt(k)}</text>")
    out.append("</svg>")
    return "".join(out)


def scatter(points, w=330, h=140, xlabel="log frequency", ylabel="syllables"):
    pad_l, pad_b, pad_t, pad_r = 30, 22, 10, 8
    xs = [math.log(p["f"]) for p in points]
    ys = [p["syl"] for p in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    def px(x): return pad_l + (x - xmin) / max(1e-9, xmax - xmin) * (w - pad_l - pad_r)
    def py(y): return h - pad_b - (y - ymin) / max(1e-9, ymax - ymin) * (h - pad_b - pad_t)
    out = [f"<svg class='chart' viewBox='0 0 {w} {h}' role='img' aria-label='{ylabel} vs {xlabel}'>"]
    out.append(f"<line class='ax' x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{h-pad_b}'/>")
    out.append(f"<line class='ax' x1='{pad_l}' y1='{h-pad_b}' x2='{w-pad_r}' y2='{h-pad_b}'/>")
    out.append(f"<text class='lbl' x='2' y='{pad_t+4}'>{ymax}</text><text class='lbl' x='2' y='{h-pad_b}'>{ymin}</text>")
    out.append(f"<text class='lbl' x='{pad_l}' y='{h-4}'>rare</text><text class='lbl' x='{w-40}' y='{h-4}'>frequent</text>")
    for p in points:
        out.append(f"<circle cx='{px(math.log(p['f'])):.1f}' cy='{py(p['syl']):.1f}' r='2' "
                   f"fill='{C['c0']}' opacity='.42'><title>{p['form']} ({p['f']}x, {p['syl']} syl)</title></circle>")
    # trend line
    n = len(points); mx = sum(xs)/n; my = sum(ys)/n
    cov = sum((a-mx)*(b-my) for a, b in zip(xs, ys)); vx = sum((a-mx)**2 for a in xs)
    if vx:
        slope = cov/vx; b0 = my - slope*mx
        out.append(f"<line x1='{px(xmin):.1f}' y1='{py(b0+slope*xmin):.1f}' "
                   f"x2='{px(xmax):.1f}' y2='{py(b0+slope*xmax):.1f}' stroke='{C['c1']}' "
                   f"stroke-width='1.5' stroke-dasharray='4 3'/>")
    out.append("</svg>")
    return "".join(out)


def heat_table(matrix, kind="agree"):
    rows = []
    for a, row in enumerate(matrix):
        cells = []
        for b, cell in enumerate(row):
            if cell is None:
                cells.append("<td class='dim'>—</td>"); continue
            if kind == "agree":
                pct = cell["pct"]; sub = f"{cell['agree']}/{cell['shared']}"
            else:
                pct = cell["acc"]; sub = f"n={cell['n']}"
            alpha = 0.10 + 0.75 * (pct / 100)
            strong = " style='font-weight:600'" if a == b else ""
            cells.append(
                f"<td class='n' style='background:rgba(43,107,102,{alpha:.2f})'>"
                f"<span{strong}>{pct}%</span> <span class='dim'>{sub}</span></td>")
        rows.append(f"<tr><td><b>C{a}</b></td>{''.join(cells)}</tr>")
    return "\n".join(rows)


def dict_rows():
    out = []
    for r in DICT:
        cls = ' class="agree"' if r["agree"] else ""
        cells = "".join(f'<td class="w">{c}</td>' if c else '<td class="dim">—</td>' for c in r["cells"])
        out.append(f'<tr{cls}><td>{r["gloss"]}</td>{cells}<td class="n">{r["uses"]}</td></tr>')
    return "\n".join(out)


def episode_cards(items, ok=True):
    out = []
    for e in items:
        badge = "ok" if e["ok"] else "miss"
        cross = "" if e["sc"] == e["lc"] else f" <span class='dim'>(cross-community)</span>"
        out.append(f"""
        <div class="episode {badge}">
          <div class="ep-head">epoch {e['epoch']} · {e['kind']} · agent {e['sender']}
            <span class="dim">(C{e['sc']})</span> → agent {e['listener']}
            <span class="dim">(C{e['lc']})</span>{cross}</div>
          <div class="ep-row"><span class="k">speaker sees</span>
            <span class="mean">{e['meaning']}</span></div>
          <div class="ep-row"><span class="k">utters</span>
            <span class="w big">{e['utt']}</span></div>
          <div class="ep-row"><span class="k">listener picks</span>
            <span class="mono">{e['choice']}</span>
            <span class="dim">target was {e['target']}</span>
            <span class="verdict {badge}">{'understood' if e['ok'] else 'misunderstood'}</span></div>
        </div>""")
    return "\n".join(out)


def influential_rows():
    return "\n".join(
        f"<tr><td class='n'>{a['agent']}</td>"
        f"<td><span class='dot' style='background:{PAL[a['comm']]}'></span> C{a['comm']}</td>"
        f"<td class='n'>{a['coined']}</td><td class='n'>{a['downstream']}</td>"
        f"<td class='n'>{a['downstream']/max(1,a['coined']):.0f}</td></tr>"
        for a in R["influential"])


def dialect_rows():
    out = []
    for d in R["dialects"]:
        cells = "".join(f'<td class="w">{c}</td>' if c else '<td class="dim">—</td>' for c in d["cells"])
        out.append(f'<tr><td>{d["gloss"]}</td>{cells}<td class="n">{d["uses"]}</td></tr>')
    return "\n".join(out)


charts = {
    "__CH_ACC__": line_chart(
        [[(s["epoch"], s["acc"]) for s in R["series"]]], ymax=0.55,
        ylabel="accuracy", labels=["accuracy"], colors=[C["c0"]]),
    "__CH_NOV__": line_chart(
        [[(s["epoch"], s["nov"]) for s in R["series"]]], ymax=0.6,
        ylabel="novelty rate", labels=["novelty"], colors=[C["c1"]]),
    "__CH_ENT__": line_chart(
        [[(s["epoch"], s["ent"]) for s in R["series"]]], ymax=2.2,
        ylabel="naming entropy", labels=["entropy"], colors=[C["c3"]]),
    "__CH_LEX__": line_chart(
        [[(h["epoch"], h["ever"]) for h in R["hist"]],
         [(h["epoch"], h["alive"]) for h in R["hist"]]],
        ymax=800, ylabel="forms", labels=["coined", "alive"], colors=[C["c1"], C["c0"]]),
    "__CH_SYL__": bar_chart(R["syllables"][:28], xlabel="syllable frequency",
                            fmt=lambda k: k if len(k) <= 3 else k[:3]),
    "__CH_LIFE__": bar_chart([(k, v) for k, v in R["lifespans"] if k <= 20],
                             color=C["c1"], xlabel="lifespan in epochs"),
    "__CH_ZIPF__": scatter(R["zipf"]),
    "__CH_WLEN__": bar_chart(R["word_lengths"], color=C["c3"], xlabel="words per utterance"),
    "__CH_SPW__": bar_chart(R["syl_per_word"], color=C["c2"], xlabel="syllables per word"),
}

HEAD = open('/tmp/report_head.html').read()
BODY = open('/tmp/report_body.html').read()
html = HEAD + BODY
for k, v in charts.items():
    html = html.replace(k, v)
html = (html.replace("__DICT_ROWS__", dict_rows())
            .replace("__INTERACTION_SVG__", inter)
            .replace("__ADOPTION_SVG__", adopt)
            .replace("__AGREE_MATRIX__", heat_table(R["agreement_matrix"], "agree"))
            .replace("__INTEL_MATRIX__", heat_table(R["intelligibility"], "intel"))
            .replace("__EP_GOOD__", episode_cards(R["examples"]["good"][:4]))
            .replace("__EP_BAD__", episode_cards(R["examples"]["bad"][:3]))
            .replace("__INFL_ROWS__", influential_rows())
            .replace("__DIALECT_ROWS__", dialect_rows()))
pathlib.Path(OUT).write_text(html, encoding="utf-8")
missing = [t for t in ("__" ,) if "__" in html]
print("wrote", OUT, len(html)//1024, "KB", "| unreplaced tokens:", html.count("__"))
