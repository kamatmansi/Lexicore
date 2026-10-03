"""
dashboard.py
Streamlit frontend for LexiCore.

Run:
    1.  uvicorn api:app --port 8000      (backend, start first)
    2.  streamlit run dashboard.py        (this file)

ARCHITECTURE NOTE
This file no longer imports the pipeline. It talks to the FastAPI backend
over HTTP, which is the 3-tier design specified in the Phase 1 report
(section 7.1, Figure 4.1). The frontend holds no model, no database
connection and no business logic - it renders what the API returns.

Practical consequence: the model is loaded once by the API server at
startup, so the frontend never pays the ~18s initialisation cost, and the
same backend could serve a different frontend without changes.

DESIGN NOTE
Legal review is called "redlining" - a reviewer marks the margin of a
document with a pen. That is the visual language here: risk appears as
weighted margin rules rather than badges or cards. Risk colours are the
only saturated elements on the page; everything else is neutral, so a red
rule means something. Contract text is set in a serif and the app's own
words in a sans, so the document reads differently from the tool.
"""

import requests
import streamlit as st

API = "http://localhost:8000"
TIMEOUT = 180          # a 70-clause contract takes ~19s on CPU

st.set_page_config(page_title="LexiCore", page_icon="§", layout="wide",
                   initial_sidebar_state="expanded")

# ── Design tokens ───────────────────────────────────────────
RISK_INK = {
    "HIGH":   "#A32E22",   # oxblood - the redline pen
    "MEDIUM": "#B3701A",   # ochre
    "LOW":    "#7D8596",   # slate, deliberately desaturated
    "NONE":   "#D5D4CE",   # faint
}

RULE_WEIGHT = {"HIGH": 3, "MEDIUM": 3, "LOW": 2, "NONE": 1}

# NOTE: this style block must contain NO blank lines. Streamlit renders
# markdown before HTML, and a blank line inside an HTML block terminates it -
# everything after the gap then prints on the page as literal text (P44).
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:ital,wght@0,400;0,500;1,400&display=swap');
:root { --paper:#F7F7F5; --ink:#16181D; --ink-soft:#5A5F6B; --rule:#DEDDD8; }
.stApp { background:var(--paper); }
html, body, [class*="st-"], .stMarkdown, button, input, label { font-family:'IBM Plex Sans', system-ui, sans-serif; color:var(--ink); }
.block-container { padding-top:2.4rem; max-width:1180px; }
h1, h2, h3 { font-weight:600; letter-spacing:-0.015em; }
h1 { font-size:2.1rem; margin-bottom:0.1rem; }
.masthead-sub { color:var(--ink-soft); font-size:0.95rem; border-bottom:1px solid var(--rule); padding-bottom:1.1rem; margin-bottom:1.6rem; }
.spine { display:flex; gap:2px; height:46px; margin:0.2rem 0 0.5rem; }
.spine span { flex:1; border-radius:1px; transition:transform .12s ease; }
.spine span:hover { transform:scaleY(1.12); }
.spine-key { display:flex; gap:1.4rem; font-size:0.78rem; color:var(--ink-soft); margin-bottom:1.6rem; align-items:center; }
.spine-key i { display:inline-block; width:9px; height:9px; margin-right:6px; font-style:normal; vertical-align:middle; }
.verdict { font-family:'IBM Plex Serif', Georgia, serif; font-size:2.9rem; line-height:1; font-weight:500; }
.verdict-label { font-size:0.82rem; color:var(--ink-soft); margin-top:0.35rem; }
.figure { font-family:'IBM Plex Serif', Georgia, serif; font-size:1.9rem; font-weight:400; line-height:1; }
.figure-label { font-size:0.8rem; color:var(--ink-soft); }
.annot { padding:0 0 0 1.1rem; margin:0 0 1.6rem; }
.annot-head { font-size:0.95rem; font-weight:600; margin-bottom:0.35rem; }
.annot-head em { font-style:normal; font-weight:400; color:var(--ink-soft); }
.annot-quote { font-family:'IBM Plex Serif', Georgia, serif; font-size:1rem; line-height:1.6; max-width:72ch; margin-bottom:0.45rem; }
.annot-why { font-size:0.82rem; color:var(--ink-soft); max-width:78ch; line-height:1.5; }
section[data-testid="stSidebar"] { background:#F1F1EE; border-right:1px solid var(--rule); }
section[data-testid="stSidebar"] .stButton button { text-align:left; justify-content:flex-start; background:transparent; border:none; padding:0.3rem 0.2rem; font-size:0.88rem; }
section[data-testid="stSidebar"] .stButton button:hover { background:#E7E7E2; color:var(--ink); }
.saved-meta { font-size:0.74rem; color:var(--ink-soft); padding-left:0.2rem; margin:-0.5rem 0 0.9rem; }
.stExpander { border:1px solid var(--rule); border-radius:2px; background:transparent; }
#MainMenu, footer, header { visibility:hidden; }
div[data-testid="stDecoration"] { display:none; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ─────────────────────────────────────────────
def api_get(path, **kw):
    return requests.get(f"{API}{path}", timeout=TIMEOUT, **kw)


def api_ok():
    try:
        r = api_get("/health")
        return r.json() if r.status_code == 200 else None
    except requests.RequestException:
        return None


def pretty_type(t):
    """CUAD labels are title-cased, so acronyms need restoring (P40)."""
    for a, b in [("Ip ", "IP "), ("Rofr", "ROFR"), ("Rofo", "ROFO"),
                 ("Rofn", "ROFN"), ("Gst", "GST")]:
        t = t.replace(a, b)
    return t


# ── Backend check ───────────────────────────────────────────
health = api_ok()

if health is None:
    st.markdown("# LexiCore")
    st.markdown("<p class='masthead-sub'>Contract risk triage</p>",
                unsafe_allow_html=True)
    st.error("The analysis service isn't running.")
    st.code("uvicorn api:app --port 8000", language="bash")
    st.caption("Start it in a separate terminal, then reload this page.")
    st.stop()


# ── Sidebar: saved analyses ─────────────────────────────────
with st.sidebar:
    st.markdown("#### Saved")

    try:
        saved = api_get("/contracts", params={"limit": 25}).json()
    except requests.RequestException:
        saved = []

    if not saved:
        st.markdown("<p class='saved-meta'>Nothing analysed yet.</p>",
                    unsafe_allow_html=True)
    else:
        for row in saved:
            ink = RISK_INK.get(row["overall_level"], "#D5D4CE")
            c1, c2 = st.columns([6, 1])
            with c1:
                if st.button(row["filename"][:30],
                             key=f"o{row['contract_id']}", width="stretch"):
                    st.session_state.load_id = row["contract_id"]
                    st.rerun()
            with c2:
                if st.button("✕", key=f"d{row['contract_id']}"):
                    requests.delete(f"{API}/contracts/{row['contract_id']}",
                                    timeout=30)
                    if st.session_state.get("load_id") == row["contract_id"]:
                        st.session_state.pop("load_id", None)
                    st.rerun()

            st.markdown(
                f"<div class='saved-meta'>"
                f"<span style='color:{ink};font-weight:600'>"
                f"{row['overall_score']}</span> of 100 &nbsp;·&nbsp; "
                f"{row['total_clauses']} clauses</div>",
                unsafe_allow_html=True)

    st.divider()
    st.markdown(
        f"<p class='saved-meta'>Backend connected"
        f"{'' if health['ner_available'] else ' · entity extraction off'}"
        f"</p>", unsafe_allow_html=True)


# ── Masthead ────────────────────────────────────────────────
st.markdown("# LexiCore")
st.markdown("<p class='masthead-sub'>Contract risk triage. Shows you which "
            "clauses to read first, and why.</p>", unsafe_allow_html=True)


# ── Get an analysis: load saved, or upload ──────────────────
data = None

if st.session_state.get("load_id"):
    r = api_get(f"/contracts/{st.session_state.load_id}")
    if r.status_code == 200:
        data = r.json()
        a, b = st.columns([5, 1])
        a.markdown(f"Showing **{data['filename']}** from earlier.")
        if b.button("Analyse new", width="stretch"):
            st.session_state.pop("load_id", None)
            st.rerun()
    else:
        st.session_state.pop("load_id", None)
        st.warning("That analysis is no longer stored.")

if data is None:
    up = st.file_uploader("Choose a contract", type=["pdf"],
                          label_visibility="collapsed")
    if up is None:
        st.markdown("Upload a PDF contract to begin, or open a saved "
                    "analysis from the sidebar.")
        st.stop()

    with st.spinner("Reading the contract…"):
        try:
            r = requests.post(f"{API}/analyze",
                              files={"file": (up.name, up.getvalue(),
                                              "application/pdf")},
                              timeout=TIMEOUT)
        except requests.RequestException as e:
            st.error(f"Couldn't reach the analysis service. {e}")
            st.stop()

    if r.status_code == 422:
        st.warning(r.json().get("detail", "No clauses could be extracted."))
        st.stop()
    if r.status_code != 200:
        st.error(f"Analysis failed ({r.status_code}). {r.text[:300]}")
        st.stop()

    data = r.json()

stats = data["stats"]
clauses = data["clauses"]
summary = data.get("summary")
entities = data.get("entities") or {}


# ── Hero: the risk spine ────────────────────────────────────
# One segment per clause, in document order. Shows at a glance whether
# risk is clustered or spread through the contract - something a single
# score cannot convey.
spine = "".join(
    f"<span style='background:{RISK_INK[c['risk_level']]}' "
    f"title='Clause {c['clause_index'] + 1}: {c['risk_level'].title()}'>"
    f"</span>"
    for c in clauses
)

st.markdown(f"<div class='spine'>{spine}</div>", unsafe_allow_html=True)
key_items = "".join(
    f"<div><i style='background:{RISK_INK[k]}'></i>{k.title()}</div>"
    for k in ["HIGH", "MEDIUM", "LOW", "NONE"])
st.markdown(
    f"<div class='spine-key'>{key_items}"
    f"<div style='margin-left:auto'>Each mark is one clause, in the order "
    f"it appears.</div></div>", unsafe_allow_html=True)

verdict_ink = RISK_INK[stats["overall_level"]]
h1, h2, h3, h4 = st.columns([2, 1, 1, 1])

with h1:
    st.markdown(
        f"<div class='verdict' style='color:{verdict_ink}'>"
        f"{stats['overall_level'].title()} risk</div>"
        f"<div class='verdict-label'>{stats['overall_score']} of 100, "
        f"weighted by clause length</div>", unsafe_allow_html=True)
with h2:
    st.markdown(f"<div class='figure'>{stats['total_clauses']}</div>"
                f"<div class='figure-label'>clauses found</div>",
                unsafe_allow_html=True)
with h3:
    st.markdown(f"<div class='figure'>{stats['high'] + stats['medium']}</div>"
                f"<div class='figure-label'>need attention</div>",
                unsafe_allow_html=True)
with h4:
    secs = data.get("analysis_time")
    st.markdown(f"<div class='figure'>{secs:.0f}s</div>"
                f"<div class='figure-label'>to analyse</div>"
                if secs else "", unsafe_allow_html=True)

st.divider()


# ── Read these first ────────────────────────────────────────
if summary and summary.get("provisions"):
    st.markdown("### Read these first")
    st.markdown("<p style='color:var(--ink-soft);font-size:0.9rem;"
                "margin-top:-0.5rem'>Ranked by how central each clause is "
                "to the contract and how much it exposes you.</p>",
                unsafe_allow_html=True)

    for p in summary["provisions"]:
        ink = RISK_INK[p["risk_level"]]
        w = RULE_WEIGHT[p["risk_level"]]
        why = "; ".join(p.get("reasons", []))

        st.markdown(
            f"<div class='annot' style='border-left:{w}px solid {ink}'>"
            f"<div class='annot-head'>{pretty_type(p['clause_type'])} "
            f"<em>— {p['risk_level'].lower()}, scored "
            f"{p['risk_score']} of 10</em></div>"
            f"<div class='annot-quote'>{p['quote']}</div>"
            + (f"<div class='annot-why'>{why}</div>" if why else "")
            + "</div>", unsafe_allow_html=True)

# ── What the risk is about ──────────────────────────────────
if summary and summary.get("risk_areas"):
    st.markdown("### What the risk is about")
    cols = st.columns(min(len(summary["risk_areas"]), 4))
    for i, area in enumerate(summary["risk_areas"][:4]):
        name, count = area[0], area[1]
        with cols[i]:
            st.markdown(
                f"<div style='border-top:1px solid var(--rule);"
                f"padding-top:0.6rem'>"
                f"<div class='figure' style='font-size:1.5rem'>{count}</div>"
                f"<div class='figure-label'>{name.lower()}</div></div>",
                unsafe_allow_html=True)
    st.write("")

# ── Who, when, how much ─────────────────────────────────────
if entities:
    st.markdown("### Who, when, how much")

    named = {"ORG": "Organisations", "PERSON": "People", "DATE": "Dates",
             "MONEY": "Amounts", "GPE": "Places"}
    present = [(k, v) for k, v in named.items() if entities.get(k)]

    if present:
        cols = st.columns(len(present))
        for col, (code, label) in zip(cols, present):
            with col:
                items = "<br>".join(e["text"] for e in entities[code][:6])
                col.markdown(
                    f"<div style='border-top:1px solid var(--rule);"
                    f"padding-top:0.6rem'>"
                    f"<div class='figure-label' style='margin-bottom:.4rem'>"
                    f"{label}</div>"
                    f"<div style='font-family:IBM Plex Serif,serif;"
                    f"font-size:0.92rem;line-height:1.5'>{items}</div></div>",
                    unsafe_allow_html=True)

    obligations = entities.get("OBLIGATIONS", [])
    if obligations:
        with st.expander(f"Obligations found ({len(obligations)})"):
            for ob in obligations:
                who = ob["party"] or "unspecified"
                st.markdown(
                    f"<div style='margin-bottom:0.7rem'>"
                    f"<span style='font-size:0.78rem;color:var(--ink-soft)'>"
                    f"{who}, clause {ob['clause_index'] + 1}</span><br>"
                    f"<span style='font-family:IBM Plex Serif,serif'>"
                    f"{ob['text']}</span></div>", unsafe_allow_html=True)

st.divider()


# ── Every clause ────────────────────────────────────────────
st.markdown("### Every clause")

show = st.multiselect("Filter", ["HIGH", "MEDIUM", "LOW", "NONE"],
                      default=["HIGH", "MEDIUM", "LOW"],
                      label_visibility="collapsed")

visible = [c for c in clauses if c["risk_level"] in show]
st.markdown(f"<p class='figure-label'>{len(visible)} of {len(clauses)} "
            f"clauses</p>", unsafe_allow_html=True)

for c in visible:
    ink = RISK_INK[c["risk_level"]]
    label = (f"Clause {c['clause_index'] + 1} — "
             f"{pretty_type(c['clause_type'])}")

    with st.expander(label, expanded=(c["risk_level"] == "HIGH")):
        st.markdown(
            f"<div style='border-left:{RULE_WEIGHT[c['risk_level']]}px "
            f"solid {ink};padding-left:1rem'>"
            f"<div class='annot-head'><em>{c['risk_level'].lower()}, "
            f"scored {c['risk_score']} of 10</em></div>"
            + "".join(f"<div class='annot-why'>{r}</div>"
                      for r in c["reasons"])
            + f"<div class='annot-quote' style='margin-top:.8rem'>"
              f"{c['clause_text']}</div>"
            + (f"<div class='annot-why'>Classifier confidence "
               f"{c['confidence']:.2f}</div>"
               if c.get("confidence") and
               c["clause_type"] != "General / Unclassified" else "")
            + "</div>", unsafe_allow_html=True)


# ── Export ──────────────────────────────────────────────────
st.divider()
st.markdown("### Take it with you")

import json as _json
stem = data["filename"].rsplit(".", 1)[0]

e1, e2, _ = st.columns([1, 1, 2])
e1.download_button("Full analysis (JSON)",
                   data=_json.dumps(data, indent=2),
                   file_name=f"{stem}_analysis.json",
                   mime="application/json", width="stretch")

rows = ["clause,type,risk,score,reasons"]
for c in clauses:
    text = c["clause_type"].replace('"', "'")
    why = "; ".join(c["reasons"]).replace('"', "'")
    rows.append(f'{c["clause_index"] + 1},"{text}",{c["risk_level"]},'
                f'{c["risk_score"]},"{why}"')
e2.download_button("Clause list (CSV)", data="\n".join(rows),
                   file_name=f"{stem}_clauses.csv", mime="text/csv",
                   width="stretch")