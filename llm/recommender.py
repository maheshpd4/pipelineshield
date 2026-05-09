"""
LLM recommender for PipelineShield AI.

Uses a local Ollama server (default: http://localhost:11434, model: llama3) to
generate plain-English remediation guidance + a savings estimate. If Ollama is
unreachable, falls back to a deterministic template-based recommender so the
demo always produces output.

The deck (slide 5) promises:
- "plain-English remediation steps with projected savings per discovery"
- savings range "$1K to $100K"

That contract is what this module enforces.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass
from typing import Optional

import requests


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
REQUEST_TIMEOUT = 8.0  # seconds


@dataclass
class Recommendation:
    summary: str               # 1-line description of the issue
    fix_steps: list            # ordered list of remediation steps
    estimated_savings_usd: int # single $ estimate, $1K..$100K
    confidence: float          # 0..1
    source: str                # "ollama:llama3" or "mock"
    raw_text: str = ""

    def to_dict(self):
        return {
            "summary": self.summary,
            "fix_steps": self.fix_steps,
            "estimated_savings_usd": self.estimated_savings_usd,
            "estimated_savings_pretty": _pretty_usd(self.estimated_savings_usd),
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "raw_text": self.raw_text,
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recommend(anomaly_summary, root_cause, anomalies):
    """Return a Recommendation using Ollama if available, else mock."""
    rec = _try_ollama(anomaly_summary, root_cause, anomalies)
    if rec is not None:
        return rec
    return _mock_recommend(anomaly_summary, root_cause, anomalies)


# ---------------------------------------------------------------------------
# Ollama path
# ---------------------------------------------------------------------------

def _try_ollama(anomaly_summary, root_cause, anomalies):
    try:
        # Quick health probe so we don't block the demo if the server is down
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5)
        if resp.status_code != 200:
            return None
    except requests.RequestException:
        return None

    prompt = _build_prompt(anomaly_summary, root_cause, anomalies)
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3, "num_ctx": 2048},
    }
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate", json=payload, timeout=REQUEST_TIMEOUT * 6
        )
        r.raise_for_status()
        text = r.json().get("response", "").strip()
    except (requests.RequestException, ValueError):
        return None

    return _parse_llm_text(text, root_cause)


def _build_prompt(anomaly_summary, root_cause, anomalies):
    rc_line = (
        f"{root_cause.dag_id}.{root_cause.task_id} "
        f"(owner: {root_cause.owner_team}, note: '{root_cause.note}')"
    )
    affected = ", ".join(anomaly_summary.get("services", []))
    return (
        "You are PipelineShield AI, a senior cloud FinOps engineer. "
        "Given the cost anomaly and root cause below, return STRICT JSON with keys: "
        "summary (1 sentence), fix_steps (3-5 imperative bullet points, each <120 chars), "
        "estimated_savings_usd (integer between 1000 and 100000), "
        "confidence (float 0..1). No markdown, no backticks.\n\n"
        f"ANOMALY: {anomaly_summary.get('count')} anomalies across [{affected}], "
        f"total cost delta ${anomaly_summary.get('total_delta_usd')}, "
        f"window {anomaly_summary.get('window_min')}min.\n"
        f"ROOT CAUSE: {rc_line}\n"
        f"AFFECTED SERVICES: {root_cause.affected_services}\n"
    )


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_llm_text(text, root_cause):
    """Best-effort JSON extraction from a chat completion."""
    raw = text
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    summary = str(data.get("summary", "")).strip()
    steps = data.get("fix_steps") or []
    if isinstance(steps, str):
        steps = [s.strip("- ").strip() for s in steps.splitlines() if s.strip()]
    steps = [str(s).strip() for s in steps if str(s).strip()]
    savings = _coerce_savings(data.get("estimated_savings_usd"))
    confidence = float(data.get("confidence", 0.85))
    confidence = max(0.0, min(1.0, confidence))

    if not summary or not steps:
        return None

    return Recommendation(
        summary=summary,
        fix_steps=steps,
        estimated_savings_usd=savings,
        confidence=confidence,
        source=f"ollama:{OLLAMA_MODEL}",
        raw_text=raw,
    )


def _coerce_savings(val):
    try:
        if isinstance(val, str):
            val = re.sub(r"[^0-9]", "", val) or "0"
        n = int(val)
    except (TypeError, ValueError):
        n = 5000
    return max(1000, min(n, 100000))


# ---------------------------------------------------------------------------
# Mock path - deterministic, no network
# ---------------------------------------------------------------------------

_TEMPLATES = {
    "duplicate": {
        "summary": (
            "Duplicate workflow trigger for `{dag}` is doubling messaging, compute, "
            "and warehouse spend during peak windows."
        ),
        "fix_steps": [
            "Set Airflow `max_active_runs=1` and `catchup=False` on the `{dag}` DAG.",
            "Add an idempotency key (dag_run_id + execution_date) to upstream triggers.",
            "Configure `dagrun_timeout` so duplicates are auto-killed after 15 min.",
            "Add an alert on duplicate dag_run_id collisions in the metadata DB.",
            "Replay-protect the messaging consumer with `enable.idempotence=true`.",
        ],
        "savings": (8000, 25000),
    },
    "fanout": {
        "summary": "Fan-out task is spawning more workers than the SLA requires for `{dag}`.",
        "fix_steps": [
            "Cap parallelism for `{dag}` via `task_concurrency` and queue limits.",
            "Switch to autoscaled compute with min=0 and a 5-minute cooldown.",
            "Tag the workload with cost-center so chargeback is enforced.",
        ],
        "savings": (4000, 18000),
    },
    "default": {
        "summary": (
            "Cost anomaly detected on `{dag}` impacting {svc_list} - likely caused "
            "by an unbounded job or misconfigured trigger."
        ),
        "fix_steps": [
            "Review recent commits to `{dag}` and the linked DAG configs.",
            "Right-size the job: cap memory + cpu requests to recent p95 utilisation.",
            "Add a Prometheus alert at >2σ deviation from rolling 7-day baseline.",
            "Tag the DAG with owner_team='{team}' for accountability and chargeback.",
        ],
        "savings": (2000, 12000),
    },
}


def _mock_recommend(anomaly_summary, root_cause, anomalies):
    note = (root_cause.note or "").lower()
    if "duplicate" in note:
        template = _TEMPLATES["duplicate"]
    elif "fanout" in note or "fan-out" in note:
        template = _TEMPLATES["fanout"]
    else:
        template = _TEMPLATES["default"]

    svc_list = ", ".join(root_cause.affected_services) or "multiple services"
    summary = template["summary"].format(
        dag=root_cause.dag_id, svc_list=svc_list, team=root_cause.owner_team
    )
    fix_steps = [
        s.format(dag=root_cause.dag_id, team=root_cause.owner_team, svc_list=svc_list)
        for s in template["fix_steps"]
    ]

    # Scale savings by observed delta and the breadth of the cost spike
    delta = float(anomaly_summary.get("total_delta_usd", 0))
    breadth = max(len(root_cause.affected_services), 1)
    base_low, base_high = template["savings"]
    multiplier = 1.0 + min(delta / 50.0, 4.0) + 0.4 * (breadth - 1)
    estimated = int(base_high * multiplier)
    estimated = max(base_low, min(estimated, 100000))

    return Recommendation(
        summary=summary,
        fix_steps=fix_steps,
        estimated_savings_usd=estimated,
        confidence=0.82,
        source="mock",
        raw_text="(deterministic template - Ollama unreachable)",
    )


def _pretty_usd(n):
    if n >= 1000:
        return f"${n/1000:.1f}K"
    return f"${n}"


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data.generator import generate
    from ml.anomaly_detector import CostAnomalyDetector
    from ml.root_cause import RootCauseAnalyzer

    data = generate(seed=42)
    det = CostAnomalyDetector()
    scored = det.fit_score(data.billing)
    anomalies = det.to_anomalies(scored)
    summary = det.summarize(anomalies)
    rca = RootCauseAnalyzer()
    rca.build(data.events, anomalies)
    top_rc = rca.rank_root_causes(data.events, anomalies, top_k=1)[0]

    rec = recommend(summary, top_rc, anomalies)
    print(json.dumps(rec.to_dict(), indent=2))
