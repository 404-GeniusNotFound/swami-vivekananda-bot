"""Draws demo.svg for the Vivekananda Knowledge Bot: a two-turn Streamlit chat
showing follow-up question rewriting and RAG retrieval trace.

uv run --no-project python docs/make_demo.py
"""

from html import escape
from pathlib import Path

TOTAL, END = 22.0, 21.2
css, out = [], []


def pct(t):
    return f"{100 * max(0, min(t, TOTAL)) / TOTAL:.3f}%"


def show(name, start, stop=END, rise=0, fade=0.25):
    move = f"transform:translateY({rise}px);" if rise else ""
    rest = "transform:none;" if rise else ""
    css.append(
        f"@keyframes {name}{{0%,{pct(start)}{{opacity:0;{move}}}"
        f"{pct(start + fade)},{pct(stop)}{{opacity:1;{rest}}}"
        f"{pct(min(stop + fade, TOTAL))},100%{{opacity:0;{rest}}}}}"
        f".{name}{{animation:{name} {TOTAL}s ease-out infinite}}"
    )
    return name


def typed(name, x, y, text, width, start, seconds, cls, stop=END):
    css.append(
        f"@keyframes {name}{{0%,{pct(start)}{{transform:scaleX(0);animation-timing-function:steps({len(text)})}}"
        f"{pct(start + seconds)},{pct(stop)}{{transform:scaleX(1);animation-timing-function:step-end}}"
        f"{pct(min(stop + 0.2, TOTAL))},100%{{transform:scaleX(0)}}}}"
        f".{name}{{transform-origin:{x}px 0;animation:{name} {TOTAL}s linear infinite}}"
    )
    out.append(
        f'<clipPath id="{name}"><rect class="{name}" x="{x}" y="{y - 18}" width="{width + 4}" height="26"/></clipPath>'
        f'<text x="{x}" y="{y}" class="{cls}" textLength="{width}" clip-path="url(#{name})" xml:space="preserve">{escape(text)}</text>'
    )


# Warm saffron/amber backdrop echoing app.py's palette
out.append(
    '<rect width="1000" height="600" rx="18" fill="url(#bg)"/>'
    '<path d="M0 440C180 355 340 485 560 408S860 315 1000 388V582a18 18 0 0 1-18 18H18a18 18 0 0 1-18-18z" fill="#703510" opacity=".48"/>'
    '<path d="M0 512C220 445 420 550 660 482S900 438 1000 474V582a18 18 0 0 1-18 18H18a18 18 0 0 1-18-18z" fill="#4f2208" opacity=".6"/>'
    '<path d="M18 0H982a18 18 0 0 1 18 18V32H0V18A18 18 0 0 1 18 0z" fill="#2e1304" opacity=".82"/>'
    '<text x="24" y="21" class="menu b">Vivekananda Knowledge Bot</text>'
    '<text x="224" y="21" class="menu">Streamlit</text>'
    '<text x="304" y="21" class="menu">RAG Trace</text>'
    '<text x="976" y="21" class="menu" text-anchor="end">Illustrative flow · quotes fetched live</text>'
)

dots = "".join(
    f'<circle cx="{18 + 18 * i}" cy="16" r="5.5" fill="{c}"/>'
    for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840"))
)

# Left window: Streamlit app
out.append(
    '<g transform="translate(26 52)">'
    '<rect width="468" height="430" rx="14" fill="#000" opacity=".24" transform="translate(0 7)"/>'
    '<rect width="468" height="430" rx="14" fill="#fff5e6"/>'
    f'<path d="M0 36V14A14 14 0 0 1 14 0H454a14 14 0 0 1 14 14V36z" fill="#ebd5bc"/>{dots}'
    '<text x="234" y="23" class="bar-dark" text-anchor="middle">localhost:8501 · The Voice of Vedanta</text>'
    '<rect x="0" y="36" width="108" height="394" fill="#8b4513"/>'
    '<text x="14" y="64" class="side-h">Swami</text>'
    '<text x="14" y="82" class="side-h">Vivekananda</text>'
    '<rect x="14" y="100" width="80" height="2" fill="#ffd700" opacity=".6"/>'
    '<text x="14" y="124" class="side-p">Vedanta</text>'
    '<text x="14" y="144" class="side-p">Karma Yoga</text>'
    '<text x="14" y="164" class="side-p">Character</text>'
    '<rect x="6" y="376" width="96" height="28" rx="6" fill="#a0522d" stroke="#ffd700" stroke-width="1"/>'
    '<text x="54" y="394" class="side-btn" text-anchor="middle">Clear Conversation</text>'
    '</g>'
)

# Turn 1 user message
out.append(
    f'<g class="{show("u1", 0.5, rise=8)}">'
    '<rect x="150" y="106" width="324" height="58" rx="12" fill="#fff" stroke="#138808" stroke-width="2"/>'
    '<text x="164" y="127" class="tag-u">You · Turn 1</text>'
    '<text x="164" y="146" class="chat">What does Vivekananda say about</text>'
    '<text x="164" y="159" class="chat">attachment to the results of work?</text>'
    '</g>'
)

# Turn 1 assistant message
out.append(
    f'<g class="{show("a1", 5.2, rise=8)}">'
    '<rect x="150" y="174" width="324" height="80" rx="12" fill="#fff8dc" stroke="#ff9933" stroke-width="2"/>'
    '<text x="164" y="195" class="tag-a">Expert Guide · 3rd person</text>'
    '<text x="164" y="214" class="chat">Explains Karma Yoga from retrieved</text>'
    '<text x="164" y="231" class="chat">passages with verbatim quotations.</text>'
    '</g>'
)
out.append(
    f'<g class="{show("a1b", 5.2, rise=8)}">'
    '<text x="164" y="246" class="tiny-soft">(quotes pulled live from Complete Works PDF)</text>'
    '</g>'
)

# Turn 2 user follow-up
out.append(
    f'<g class="{show("u2", 9.6, rise=8)}">'
    '<rect x="150" y="264" width="324" height="52" rx="12" fill="#fff" stroke="#138808" stroke-width="2"/>'
    '<text x="164" y="285" class="tag-u">You · Follow-up (no topic repeated)</text>'
    '<text x="164" y="305" class="chat">How would that apply to helping someone?</text>'
    '</g>'
)

# Turn 2 assistant message
out.append(
    f'<g class="{show("a2", 14.8, rise=8)}">'
    '<rect x="150" y="330" width="324" height="76" rx="12" fill="#fff8dc" stroke="#ff9933" stroke-width="2"/>'
    '<text x="164" y="351" class="tag-a">Expert Guide · rewritten query</text>'
    '<text x="164" y="370" class="chat">Explains selfless service using the</text>'
    '<text x="164" y="387" class="chat">standalone query rewritten from history.</text>'
    '</g>'
)

# Input box at bottom of Streamlit app
out.append(
    '<rect x="150" y="424" width="324" height="38" rx="19" fill="#fff" stroke="#cd853f" stroke-width="1.8"/>'
    '<text x="168" y="448" class="tiny-soft">Ask a question about Swamiji\'s teachings...</text>'
)

# Right window: RAG pipeline trace terminal
out.append(
    '<g transform="translate(512 52)">'
    '<rect width="462" height="430" rx="14" fill="#000" opacity=".26" transform="translate(0 7)"/>'
    '<rect width="462" height="430" rx="14" fill="#1e140e"/>'
    f'<path d="M0 36V14A14 14 0 0 1 14 0H448a14 14 0 0 1 14 14V36z" fill="#362317"/>{dots}'
    '<text x="231" y="23" class="bar-light" text-anchor="middle">ConversationalRagChain · rag_chain.py</text>'
    '</g>'
)

typed("run", 530, 114, "$ python -m streamlit run app.py", 272, 0.2, 1.0, "mono cmd")

logs = [
    (1.4, "Turn 1: is_simple_greeting -> False", ""),
    (2.4, "history: 0 msgs (use raw question)", ""),
    (3.4, "MultiQueryRetriever: query variants", "cyan"),
    (4.3, "Pinecone MMR: k=2 from fetch_k=8", "gold"),
    (5.2, "Groq llama-3.3-70b -> 3rd-person reply", "ok"),
    (10.2, "Turn 2: follow-up detected", "warn"),
    (11.4, "rephrase_question(last 6 msgs):", "cyan"),
    (12.6, '-> "attachment to results when helping"', "gold"),
    (13.8, "Pinecone MMR: multilingual-e5-large", "gold"),
    (14.8, "Groq llama-3.3-70b (max_tokens=300)", "ok"),
]
for i, (t, text, cls) in enumerate(logs):
    out.append(f'<text x="530" y="{146 + 24 * i}" class="mono {cls} {show(f"l{i}", t)}">{escape(text)}</text>')

# Summary card inside terminal bottom
out.append(
    f'<g class="{show("note", 16.0, rise=10)}">'
    '<rect x="530" y="392" width="426" height="72" rx="10" fill="#2f1e14" stroke="#ff9933" stroke-width="1.5"/>'
    '<text x="546" y="414" class="tiny b" fill="#ffd28a">Index &amp; guardrails</text>'
    '<text x="546" y="434" class="mono-sm" fill="#f7e6cf">1,000-char chunks · 200 overlap · 1,024-dim cosine</text>'
    '<text x="546" y="453" class="mono-sm" fill="#cfb08f">Verify quotes against PDF before citing</text>'
    '</g>'
)

caps = [
    (0.2, 4.8, "1. Ask about a teaching", "Pinecone searches 1,024-dim multilingual-e5-large vectors."),
    (5.0, 9.4, "2. Diverse passages via MMR", "MultiQuery expansion feeds MMR (k=2 from fetch_k=8)."),
    (9.6, 15.0, "3. Follow-ups stay in context", "Last 6 messages rewrite the question before searching."),
    (15.2, END, "4. Scholarly third-person reply", "Session state stays in Streamlit; quotes need PDF check."),
]
for i, (a, b, head, sub) in enumerate(caps):
    out.append(
        f'<g class="{show(f"cap{i}", a, b)}{"" if i == 3 else " hide"}">'
        f'<text x="28" y="534" class="cap">{escape(head)}</text>'
        f'<text x="28" y="564" class="sub">{escape(sub)}</text>'
        '</g>'
    )

css.append(f"@keyframes prog{{from{{transform:scaleX(0)}}to{{transform:scaleX(1)}}}}.prog{{transform-origin:28px 0;animation:prog {TOTAL}s linear infinite}}")
out.append('<rect x="28" y="582" width="944" height="4" rx="2" fill="#fff" opacity=".2"/>'
           '<rect class="prog" x="28" y="582" width="944" height="4" rx="2" fill="#ffc46b"/>')

style = (
    "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}"
    ".menu{font-size:13px;fill:#fff1dc}.b{font-weight:700}"
    ".bar-dark{font-size:13px;font-weight:600;fill:#592d0e}"
    ".bar-light{font-size:13px;font-weight:600;fill:#e2c6a9}"
    ".side-h{font-size:13px;font-weight:700;fill:#ffd700}"
    ".side-p{font-size:11.5px;fill:#ffe4b5}.side-btn{font-size:9.2px;font-weight:600;fill:#fff}"
    ".tag-u{font-size:11px;font-weight:700;fill:#138808}"
    ".tag-a{font-size:11px;font-weight:700;fill:#b45309}"
    ".chat{font-size:13px;fill:#2b1e12}.tiny{font-size:12px}.tiny-soft{font-size:11.5px;fill:#7a5a3a}"
    ".mono{font:13px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:#dfbfa0}"
    ".mono-sm{font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}"
    ".cmd{fill:#fff}.ok{fill:#90e8b3}.warn{fill:#ffae9e}.cyan{fill:#8ce0f5}.gold{fill:#ffd466}"
    ".cap{font-size:25px;font-weight:800;fill:#fff}.sub{font-size:16px;fill:#ffebd1}"
    + "".join(css)
    + "\n@media (prefers-reduced-motion:reduce){*{animation:none!important}.hide{opacity:0}}"
)

svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 600" role="img" aria-labelledby="t">'
    '<title id="t">Vivekananda Knowledge Bot answers a question using MultiQuery and MMR retrieval in Pinecone, then rewrites a follow-up question using the last six messages.</title>'
    f'<style>{style}</style>'
    '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
    '<stop stop-color="#c96818"/><stop offset="1" stop-color="#6b2f0b"/>'
    '</linearGradient></defs>'
    + "".join(out)
    + '</svg>\n'
)

target = Path(__file__).with_name("demo.svg")
target.write_text(svg, encoding="utf-8")
print(f"Wrote {target} ({len(svg)} bytes)")
