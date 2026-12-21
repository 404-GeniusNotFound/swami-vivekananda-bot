"""Draws how-it-works.svg for Vivekananda Knowledge Bot: RAG pipeline +
animated CPU retrieval benchmark chart (exact values from benchmark/README.md).

uv run --no-project python docs/make_svg.py
"""

from html import escape
from pathlib import Path

STEPS = [
    {"node": "pdf", "mood": "on", "edge": None,
     "say": "ingest_pinecone.py loads the Complete Works PDF.", "log": "PyPDFLoader -> pages"},
    {"node": "split", "mood": "on", "edge": "pdf>split",
     "say": "RecursiveCharacterTextSplitter creates 1,000-char chunks with 200 overlap.", "log": "split: 1000 / 200"},
    {"node": "index", "mood": "wait", "edge": "split>index",
     "say": "Pinecone serverless cosine index stores 1,024-dim multilingual-e5-large vectors.", "log": "Pinecone: 1024-d cosine"},
    {"node": "rewrite", "mood": "on", "edge": None,
     "say": "Follow-ups are rewritten into standalone queries using the last 6 messages.", "log": "rephrase_question()"},
    {"node": "mmr", "mood": "good", "edge": "rewrite>mmr",
     "say": "MultiQueryRetriever expands the query and MMR picks 2 from 8 candidates.", "log": "MMR: k=2, fetch_k=8"},
    {"node": "groq", "mood": "good", "edge": "mmr>groq",
     "say": "Groq llama-3.3-70b writes a concise reply (max 300 tokens).", "log": "Groq 70B -> reply"},
]

AT = {
    "pdf": (84, 136),
    "split": (244, 136),
    "index": (404, 136),
    "rewrite": (84, 266),
    "mmr": (244, 266),
    "groq": (404, 266),
}
LABELS = {
    "pdf": "Source PDF",
    "split": "Chunking",
    "index": "Pinecone",
    "rewrite": "Rephrase",
    "mmr": "MultiQuery+MMR",
    "groq": "Groq 70B",
}
EDGES = {
    "pdf>split": "M142 136H186",
    "split>index": "M302 136H346",
    "index>mmr": "M404 159C390 212 318 228 290 243",
    "rewrite>mmr": "M142 266H186",
    "mmr>groq": "M302 266H346",
}

BENCH = [
    ("MiniLM L6 v2", 20, 12, ".4312", ".3545"),
    ("BGE small en v1.5", 24, 23, ".6349", ".6326"),
    ("Multilingual E5 small", 24, 21, ".6633", ".5261"),
]

SECONDS, n = 2.5, len(STEPS)
total = SECONDS * n
frames, body = [], []


def shown(name, on):
    stops, last = [], None
    for i in range(n):
        now = int(i in on)
        if now != last:
            stops.append(f"{100 * i / n:.3f}%{{opacity:{now}}}")
        last = now
    stops.append(f"100%{{opacity:{last}}}")
    frames.append(f"@keyframes {name}{{{''.join(stops)}}}.{name}{{animation:{name} {total}s step-end infinite}}")


def when(name, on, markup, still=False):
    shown(name, on)
    body.append(f'<g class="{name}{"" if still else " hide"}">{markup}</g>')


body.append('<rect class="card" x="1" y="1" width="998" height="478" rx="18"/>')

# Left side: ingestion + retrieval pipeline
body.append('<g transform="translate(24 28)">')
body.append('<text x="16" y="34" class="lead-title">Ingestion &amp; RAG pipeline</text>')
body.append('<text x="16" y="56" class="small">Top row: offline indexing · Bottom row: query-time retrieval</text>')
body.append('<text x="244" y="96" class="tag" text-anchor="middle">INGEST (ingest_pinecone.py)</text>')
body.append('<text x="244" y="324" class="tag" text-anchor="middle">QUERY (rag_chain.py)</text>')

for d in EDGES.values():
    body.append(f'<path class="edge" d="{d}" marker-end="url(#tip)"/>')
for key, d in EDGES.items():
    on = {i for i, s in enumerate(STEPS) if s["edge"] == key}
    if on:
        when("e-" + key.replace(">", "-"), on, f'<path class="edge-on" d="{d}"/>')

for name, (x, y) in AT.items():
    box = f'x="{x - 58}" y="{y - 23}" width="116" height="46" rx="12"'
    body.append(f'<rect class="box" {box}/>')
    for mood in ("on", "good", "wait"):
        on = {i for i, s in enumerate(STEPS) if s["node"] == name and s["mood"] == mood}
        if on:
            when(f"n-{name}-{mood}", on, f'<rect class="{mood}" {box}/>')
    fs = ' style="font-size:12px"' if name == "mmr" else ""
    body.append(f'<text class="name" x="{x}" y="{y + 5}"{fs}>{LABELS[name]}</text>')
body.append('</g>')

for i, s in enumerate(STEPS):
    when(
        f"s{i}", {i},
        f'<text x="40" y="394" class="lead">{LABELS[s["node"]]}</text>'
        f'<text x="40" y="424" class="say">{escape(s["say"])}</text>',
        still=(i == n - 1),
    )
body.append('<rect class="track" x="40" y="446" width="492" height="4" rx="2"/>'
            '<rect class="bar" x="40" y="446" width="492" height="4" rx="2"/>')

# Right side: exact CPU retrieval benchmark comparison chart
body.append('<g transform="translate(558 28)">')
body.append('<rect class="web" width="416" height="422" rx="12"/>'
            '<path class="edge" d="M0 54H416"/>'
            '<text x="18" y="26" class="chart-title">Hits@5 out of 30 questions</text>'
            '<text x="18" y="44" class="small">CPU benchmark · PDF pages 18–144 (quantized ONNX)</text>')

# Legend
body.append('<rect x="18" y="70" width="14" height="14" rx="3" class="bar-500"/>'
            '<text x="38" y="82" class="legend">500-char chunks</text>'
            '<rect x="176" y="70" width="14" height="14" rx="3" class="bar-1000"/>'
            '<text x="196" y="82" class="legend">1,000-char chunks</text>')

MAX_W = 248
for idx, (label, h500, h1000, mrr500, mrr1000) in enumerate(BENCH):
    y = 114 + idx * 90
    w500 = round(MAX_W * h500 / 30, 1)
    w1000 = round(MAX_W * h1000 / 30, 1)
    body.append(f'<text x="18" y="{y + 6}" class="model-name">{escape(label)}</text>')
    # 500-char bar
    body.append(f'<rect x="18" y="{y + 16}" width="{MAX_W}" height="18" rx="5" class="bar-bg"/>')
    body.append(f'<rect x="18" y="{y + 16}" width="{w500}" height="18" rx="5" class="bar-500 anim-bar"/>')
    body.append(f'<text x="{24 + MAX_W}" y="{y + 30}" class="score b">{h500}/30 · MRR {mrr500}</text>')
    # 1000-char bar
    body.append(f'<rect x="18" y="{y + 40}" width="{MAX_W}" height="18" rx="5" class="bar-bg"/>')
    body.append(f'<rect x="18" y="{y + 40}" width="{w1000}" height="18" rx="5" class="bar-1000 anim-bar"/>')
    body.append(f'<text x="{24 + MAX_W}" y="{y + 54}" class="score">{h1000}/30 · MRR {mrr1000}</text>')

body.append('<path class="edge" d="M18 378H398"/>'
            '<text x="18" y="396" class="small">Smaller chunks improved Hits@5 for all three encoders.</text>'
            '<text x="18" y="411" class="small">Retrieval only — does not evaluate hosted E5-large.</text>')
body.append('</g>')

light = "--card:#fff;--panel:#f5ece1;--ink:#2b180b;--soft:#6f4d35;--line:#dfcbb5;--accent:#c96818;--accent-bg:#fdebd7;--good:#14794a;--good-bg:#d9f2e4;--wait:#8a5a00;--wait-bg:#fdeecb;--b500:#d96b14;--b1000:#b59472"
dark = "--card:#1d140e;--panel:#291d14;--ink:#f7eadc;--soft:#c9ae95;--line:#493425;--accent:#f59e42;--accent-bg:#47290e;--good:#6fd6a2;--good-bg:#123f2c;--wait:#f5c866;--wait-bg:#45340f;--b500:#f59e42;--b1000:#8c6e54"
css = (
    f"svg{{{light}}}@media (prefers-color-scheme:dark){{svg{{{dark}}}}}"
    'text{fill:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif}'
    ".card,.web,.box{fill:var(--card);stroke:var(--line);stroke-width:2}"
    ".edge{fill:none;stroke:var(--line);stroke-width:2}.edge-on{fill:none;stroke:var(--accent);stroke-width:4}"
    ".on{fill:var(--accent-bg);stroke:var(--accent);stroke-width:2}"
    ".good{fill:var(--good-bg);stroke:var(--good);stroke-width:2}"
    ".wait{fill:var(--wait-bg);stroke:var(--wait);stroke-width:2}"
    ".lead-title{font-size:21px;font-weight:700}.chart-title{font-size:16px;font-weight:700}"
    ".name{font-size:15px;font-weight:600;text-anchor:middle}"
    ".tag{font-size:11.5px;font-weight:700;fill:var(--soft);letter-spacing:.03em}"
    ".lead{font-size:19px;font-weight:700;fill:var(--accent)}"
    ".say{font-size:14px}.small{font-size:12px;fill:var(--soft)}"
    ".legend{font-size:12px;fill:var(--ink)}.model-name{font-size:13.5px;font-weight:700}"
    ".score{font-size:11.5px;fill:var(--soft)}.score.b{fill:var(--ink);font-weight:700}"
    ".bar-bg{fill:var(--panel)}.bar-500{fill:var(--b500)}.bar-1000{fill:var(--b1000)}"
    f".anim-bar{{transform-origin:18px 0;animation:grow {total}s ease-out infinite}}"
    "@keyframes grow{0%{transform:scaleX(.08)}14%,86%{transform:scaleX(1)}100%{transform:scaleX(.08)}}"
    f".track{{fill:var(--line)}}.bar{{fill:var(--accent);transform-origin:40px 0;animation:bar {total}s linear infinite}}"
    "@keyframes bar{from{transform:scaleX(0)}to{transform:scaleX(1)}}"
    + "".join(frames)
    + "\n@media (prefers-reduced-motion:reduce){*{animation:none!important}.hide{opacity:0}}"
)

svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 480" role="img" aria-labelledby="t">'
    '<title id="t">Vivekananda Knowledge Bot ingestion and RAG pipeline alongside CPU retrieval benchmark Hits@5 results for MiniLM L6 v2, BGE small en v1.5, and Multilingual E5 small at 500 and 1,000 character chunks.</title>'
    f'<style>{css}</style>'
    '<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">'
    '<path d="M0 0L8 4L0 8z" fill="var(--soft)"/></marker></defs>'
    + "".join(body)
    + '</svg>\n'
)

target = Path(__file__).with_name("how-it-works.svg")
target.write_text(svg, encoding="utf-8")
print(f"Wrote {target} ({len(svg)} bytes)")
