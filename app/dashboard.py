"""
PipelineShield AI - Streamlit dashboard.

Single-page app that drives the full demo loop visually:

    1. Cost-by-service timeline with anomalies marked
    2. Anomaly summary table
    3. NetworkX root-cause graph (rendered with Plotly)
    4. LLM recommendation card with savings estimate
    5. Governance panel - team-level cost ownership

Run:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# Make the project root importable when launched via `streamlit run app/dashboard.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from data.generator import generate, DemoScenario
from ml.anomaly_detector import CostAnomalyDetector
from ml.root_cause import RootCauseAnalyzer
from llm.recommender import recommend


# ---------------------------------------------------------------------------
# Page config + colour palette (Midnight Executive)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PipelineShield AI",
    page_icon="🛡️",
    layout="wide",
)

PRIMARY = "#1E2761"   # navy
SECONDARY = "#CADCFC" # ice blue
ACCENT = "#F96167"    # coral
SUCCESS = "#02C39A"   # mint
MUTED = "#7B8794"

st.markdown(
    f"""
    <style>
    .ps-hero {{
        background: linear-gradient(120deg, {PRIMARY} 0%, #2D3F8C 100%);
        color: white;
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }}
    .ps-hero h1 {{ margin:0; font-size: 1.8rem; letter-spacing: 0.5px; }}
    .ps-hero p  {{ margin:0.3rem 0 0 0; opacity: 0.85; }}
    .ps-card {{
        background: white;
        border: 1px solid #E4E7EB;
        border-radius: 10px;
        padding: 1.0rem 1.2rem;
        margin-bottom: 0.8rem;
    }}
    .ps-stat {{ font-size: 2.0rem; font-weight: 700; color: {PRIMARY}; }}
    .ps-stat-label {{ font-size: 0.85rem; color: {MUTED}; text-transform: uppercase; letter-spacing: 1px; }}
    .ps-pill {{
        display:inline-block; padding: 2px 10px; border-radius: 999px;
        background:{SECONDARY}; color:{PRIMARY}; font-size:0.75rem; font-weight:600;
    }}
    .ps-savings {{ color:{SUCCESS}; font-size: 2.4rem; font-weight: 800; }}
    .ps-step {{ padding: 6px 10px; border-left: 3px solid {ACCENT}; margin-bottom: 6px; background: #FAFBFD; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.markdown(f"### 🛡️ PipelineShield AI")
st.sidebar.caption("2026 TCS Hackathon · Team Mahesh, Sowmini, Gnanasekhar & Sreemathi")

seed = st.sidebar.number_input("Random seed", min_value=1, max_value=10_000, value=42, step=1)
hours = st.sidebar.slider("Time window (hours)", 6, 48, 24, step=2)
multiplier = st.sidebar.slider("Spike intensity (×)", 1.5, 6.0, 3.2, step=0.1)

run_button = st.sidebar.button("▶ Run Detection", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Stack**\n\n"
    "- Python · scikit-learn\n"
    "- Isolation Forest + 2σ baseline\n"
    "- NetworkX RCA graph\n"
    "- Ollama / LLaMA 3 (with mock fallback)\n"
    "- Streamlit"
)


# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def run_pipeline(seed, hours, multiplier):
    scenario = DemoScenario(cost_multiplier=multiplier)
    data = generate(hours=hours, seed=seed, scenario=scenario)
    detector = CostAnomalyDetector()
    scored = detector.fit_score(data.billing)
    anomalies = detector.to_anomalies(scored)
    summary = detector.summarize(anomalies)
    rca = RootCauseAnalyzer()
    rca.build(data.events, anomalies)
    top_causes = rca.rank_root_causes(data.events, anomalies, top_k=3)
    recommendation = None
    if top_causes:
        recommendation = recommend(summary, top_causes[0], anomalies).to_dict()
    return {
        "scenario": data.scenario,
        "billing": data.billing,
        "scored": scored,
        "events": data.events,
        "anomalies": anomalies,
        "summary": summary,
        "top_causes": top_causes,
        "recommendation": recommendation,
        "baseline_hourly_cost": data.baseline_hourly_cost,
        "graph": rca.graph,
    }


# Cache key is in session state so the button can refresh it
if "run_id" not in st.session_state:
    st.session_state.run_id = 0
if run_button:
    st.session_state.run_id += 1
    run_pipeline.clear()

result = run_pipeline(seed, hours, multiplier)


# ---------------------------------------------------------------------------
# HERO
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="ps-hero">
        <h1>🛡️ PipelineShield AI · FinOps Observability Accelerator</h1>
        <p>AI-powered monitoring, optimization, cost intelligence · cloud-agnostic · freeware MVP</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Top-line KPIs
# ---------------------------------------------------------------------------

s = result["summary"]
rec = result["recommendation"]
total_cost = float(result["billing"]["cost_usd"].sum())
saving_str = rec["estimated_savings_pretty"] if rec else "$—"

col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    st.markdown('<div class="ps-card">', unsafe_allow_html=True)
    st.markdown('<div class="ps-stat-label">Anomalies Detected</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ps-stat">{s["count"]}</div>', unsafe_allow_html=True)
    st.caption(f"Across {len(s.get('services', []))} services · last seen {s.get('last_seen', '—')[:16]}")
    st.markdown('</div>', unsafe_allow_html=True)
with col_b:
    st.markdown('<div class="ps-card">', unsafe_allow_html=True)
    st.markdown('<div class="ps-stat-label">Cost Delta</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ps-stat">${s["total_delta_usd"]}</div>', unsafe_allow_html=True)
    st.caption(f"Excess vs. rolling baseline")
    st.markdown('</div>', unsafe_allow_html=True)
with col_c:
    st.markdown('<div class="ps-card">', unsafe_allow_html=True)
    st.markdown('<div class="ps-stat-label">Window Cost</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ps-stat">${total_cost:,.0f}</div>', unsafe_allow_html=True)
    st.caption(f"Across {hours}h, {len(result['events'])} pipeline events")
    st.markdown('</div>', unsafe_allow_html=True)
with col_d:
    st.markdown('<div class="ps-card">', unsafe_allow_html=True)
    st.markdown('<div class="ps-stat-label">Estimated Savings</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ps-savings">{saving_str}</div>', unsafe_allow_html=True)
    src = rec["source"] if rec else "—"
    st.caption(f"Source: {src}")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("")


# ---------------------------------------------------------------------------
# Cost timeline + anomalies
# ---------------------------------------------------------------------------

st.subheader("Cost timeline · anomalies highlighted")

bill = result["billing"].copy()
bill_pivot = bill.pivot_table(
    index="timestamp", columns="service", values="cost_usd", aggfunc="sum"
).fillna(0)
bill_pivot["total"] = bill_pivot.sum(axis=1)

fig = go.Figure()
service_palette = {
    "messaging": "#F96167",
    "compute": "#1E2761",
    "warehouse": "#02C39A",
    "storage": "#7B8794",
    "orchestration": "#F9A03F",
}
for service in bill_pivot.columns:
    if service == "total":
        continue
    fig.add_trace(go.Scatter(
        x=bill_pivot.index, y=bill_pivot[service],
        name=service, mode="lines",
        line=dict(width=1.6, color=service_palette.get(service, "#888")),
        stackgroup="one",
    ))

# Anomaly markers
anom_df = pd.DataFrame([a.to_dict() for a in result["anomalies"]])
if not anom_df.empty:
    anom_df["timestamp"] = pd.to_datetime(anom_df["timestamp"])
    fig.add_trace(go.Scatter(
        x=anom_df["timestamp"],
        y=anom_df["observed_cost"],
        mode="markers",
        name="anomaly",
        marker=dict(size=10, color=ACCENT, symbol="x", line=dict(width=2, color="white")),
        hovertemplate="%{x}<br>$%{y:.2f}<extra>anomaly</extra>",
    ))

fig.update_layout(
    height=360,
    margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", y=-0.15),
    plot_bgcolor="white",
    yaxis_title="cost $/min",
)
st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Two-column: Recommendation + Root cause
# ---------------------------------------------------------------------------

c_rec, c_rca = st.columns([3, 2])

with c_rec:
    st.subheader("Recommendation")
    if rec:
        st.markdown('<div class="ps-card">', unsafe_allow_html=True)
        st.markdown(
            f'<span class="ps-pill">{rec["source"]}</span> '
            f'<span class="ps-pill">confidence {rec["confidence"]:.0%}</span> '
            f'<span class="ps-pill">savings {rec["estimated_savings_pretty"]}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f"#### {rec['summary']}")
        st.markdown("**Suggested fix:**")
        for step in rec["fix_steps"]:
            st.markdown(f'<div class="ps-step">• {step}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No anomalies escalated this run — try increasing the spike intensity.")

with c_rca:
    st.subheader("Root cause")
    if result["top_causes"]:
        for i, rc in enumerate(result["top_causes"]):
            st.markdown('<div class="ps-card">', unsafe_allow_html=True)
            st.markdown(
                f"**#{i+1} · {rc.dag_id}.{rc.task_id}**  "
                f"<span class='ps-pill'>score {rc.score:.2f}</span>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"owner: `{rc.owner_team}`  ·  {rc.timestamp}  ·  "
                f"explains {rc.anomalies_explained} anomalies"
            )
            if rc.note:
                st.markdown(f"> {rc.note}")
            st.markdown(
                "Affected: " + ", ".join(f"`{s}`" for s in rc.affected_services)
            )
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No root cause candidates - graph empty.")


# ---------------------------------------------------------------------------
# RCA graph viz (Plotly network)
# ---------------------------------------------------------------------------

st.subheader("Event graph · NetworkX trace")
g = result["graph"]

# Build a simple force-style layout. Anchor anomalies right, services centre, events left.
top_event_ids = {rc.event_id for rc in result["top_causes"]}
xs, ys, labels, colors, sizes, hovers = [], [], [], [], [], []

# Service node positions
service_nodes = [n for n in g.nodes if n.startswith("svc::")]
event_nodes = [n for n in g.nodes if g.nodes[n].get("kind") == "event" and g.out_degree(n) > 0]
anom_nodes = [n for n in g.nodes if n.startswith("anom::")]

import math
def _layout_column(nodes, x):
    return {n: (x, (i - len(nodes) / 2) * 0.9) for i, n in enumerate(nodes)}

pos = {}
pos.update(_layout_column(event_nodes, -2.5))
pos.update(_layout_column(service_nodes, 0.0))
pos.update(_layout_column(anom_nodes, 2.5))

edge_x, edge_y = [], []
for u, v in g.edges():
    if u not in pos or v not in pos:
        continue
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    edge_x += [x0, x1, None]
    edge_y += [y0, y1, None]

fig_g = go.Figure()
fig_g.add_trace(go.Scatter(
    x=edge_x, y=edge_y, mode="lines",
    line=dict(color="rgba(123,135,148,0.35)", width=1),
    hoverinfo="none", showlegend=False,
))

def _add_nodes(nodes, color, symbol, size_default, kind):
    xs, ys, labels, sizes, hovers, line_colors = [], [], [], [], [], []
    for n in nodes:
        if n not in pos:
            continue
        x, y = pos[n]
        xs.append(x); ys.append(y)
        attrs = g.nodes[n]
        if kind == "event":
            label = attrs.get("dag_id", n)
            highlight = n in top_event_ids
            sizes.append(20 if highlight else 12)
            line_colors.append(ACCENT if highlight else "white")
            hovers.append(
                f"{attrs.get('dag_id','?')}.{attrs.get('task_id','?')}<br>"
                f"team: {attrs.get('owner_team','?')}<br>"
                f"note: {attrs.get('note','')}"
            )
        elif kind == "service":
            label = attrs.get("name", n.replace('svc::',''))
            sizes.append(18)
            line_colors.append("white")
            hovers.append(f"service: {label}")
        else:
            label = ""
            sizes.append(10)
            line_colors.append("white")
            hovers.append(
                f"{attrs.get('service','?')}<br>"
                f"delta ${attrs.get('delta',0):.2f}<br>"
                f"confidence {attrs.get('confidence',0):.2f}"
            )
        labels.append(label)
    fig_g.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text",
        marker=dict(size=sizes, color=color, symbol=symbol, line=dict(width=2, color=line_colors)),
        text=labels, textposition="top center",
        textfont=dict(size=10, color=PRIMARY),
        hovertext=hovers, hoverinfo="text", showlegend=False, name=kind,
    ))

_add_nodes(event_nodes, PRIMARY, "circle", 12, "event")
_add_nodes(service_nodes, SECONDARY, "square", 16, "service")
_add_nodes(anom_nodes, ACCENT, "x", 12, "anomaly")

fig_g.update_layout(
    height=420, margin=dict(l=10, r=10, t=10, b=10),
    plot_bgcolor="white", showlegend=False,
    xaxis=dict(visible=False, range=[-3.5, 3.5]),
    yaxis=dict(visible=False),
)
st.plotly_chart(fig_g, use_container_width=True)
st.caption("Left: pipeline events  →  Centre: services  →  Right: anomalies. "
           "Highlighted events are the top-ranked root causes.")


# ---------------------------------------------------------------------------
# Anomaly table
# ---------------------------------------------------------------------------

st.subheader("Anomaly detail")
if result["anomalies"]:
    df = pd.DataFrame([a.to_dict() for a in result["anomalies"]])
    df = df.sort_values("timestamp")
    st.dataframe(
        df[["timestamp", "service", "observed_cost", "expected_cost",
            "delta_usd", "z_score", "confidence", "escalated"]],
        use_container_width=True, hide_index=True,
    )
else:
    st.info("No anomalies in this run.")


# ---------------------------------------------------------------------------
# Governance panel - team-level cost ownership (slide 8 'Governance Guard')
# ---------------------------------------------------------------------------

st.subheader("Governance · team-level cost ownership")
events_df = pd.DataFrame(result["events"])
if not events_df.empty:
    team_summary = (
        events_df.groupby("owner_team")
        .agg(events=("event_id", "count"))
        .reset_index()
        .sort_values("events", ascending=False)
    )

    # Attribute anomaly cost to the top root cause's team
    if result["top_causes"]:
        owner = result["top_causes"][0].owner_team
        team_summary["anomaly_cost_usd"] = (
            team_summary["owner_team"].apply(
                lambda t: round(s["total_delta_usd"], 2) if t == owner else 0.0
            )
        )
    else:
        team_summary["anomaly_cost_usd"] = 0.0

    fig_t = px.bar(
        team_summary, x="owner_team", y="events",
        color="anomaly_cost_usd",
        color_continuous_scale=[(0, SECONDARY), (1, ACCENT)],
        height=300,
    )
    fig_t.update_layout(
        margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
        coloraxis_colorbar=dict(title="anomaly $"),
    )
    st.plotly_chart(fig_t, use_container_width=True)

st.markdown("---")
st.caption("PipelineShield AI · 2026 TCS Hackathon · Team: Mahesh, Sowmini, Gnanasekhar & Sreemathi · Freeware MVP. All synthetic data is generated locally; no cloud spend, no PII.")
