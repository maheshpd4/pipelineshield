"""
Headless end-to-end demo runner for the 'Duplicate Workflow Trigger' scenario.

Usage:
    python -m scenarios.duplicate_workflow [--json]

This wires every PipelineShield component together exactly the way the
Streamlit dashboard does, but with no UI. Useful for CI, smoke tests, and
showing a stage-by-stage trace during the live demo.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from data.generator import generate
from ml.anomaly_detector import CostAnomalyDetector
from ml.root_cause import RootCauseAnalyzer
from llm.recommender import recommend


def run(seed=42):
    """Execute the full detection -> RCA -> recommendation pipeline."""
    data = generate(seed=seed)

    detector = CostAnomalyDetector()
    scored = detector.fit_score(data.billing)
    anomalies = detector.to_anomalies(scored)
    summary = detector.summarize(anomalies)

    rca = RootCauseAnalyzer()
    rca.build(data.events, anomalies)
    top_causes = rca.rank_root_causes(data.events, anomalies, top_k=3)

    recommendation = None
    if top_causes:
        recommendation = recommend(summary, top_causes[0], anomalies)

    return {
        "scenario": data.scenario.name,
        "spike_at": data.scenario.spike_at.isoformat(),
        "baseline_hourly_cost": round(data.baseline_hourly_cost, 2),
        "anomaly_summary": summary,
        "top_root_causes": [rc.to_dict() for rc in top_causes],
        "recommendation": recommendation.to_dict() if recommendation else None,
        "billing_rows": len(data.billing),
        "events": len(data.events),
    }


def _pretty_print(result):
    print("=" * 72)
    print(f"PipelineShield AI - scenario: {result['scenario']}")
    print("=" * 72)
    print(f"Synthetic billing rows : {result['billing_rows']:,}")
    print(f"Pipeline events        : {result['events']:,}")
    print(f"Spike injected at      : {result['spike_at']}")
    print(f"Baseline hourly cost   : ${result['baseline_hourly_cost']}")
    print()
    s = result["anomaly_summary"]
    print(f"[1] DETECTION  -> {s['count']} anomalies on {s.get('services')} "
          f"(cost delta ${s['total_delta_usd']})")
    print()
    if result["top_root_causes"]:
        rc = result["top_root_causes"][0]
        print(f"[2] ROOT CAUSE -> {rc['dag_id']}.{rc['task_id']}")
        print(f"                  owner: {rc['owner_team']}  score: {rc['score']}")
        print(f"                  note : {rc['note']!r}")
    print()
    rec = result["recommendation"]
    if rec:
        print(f"[3] RECOMMENDATION ({rec['source']}) - "
              f"savings {rec['estimated_savings_pretty']}")
        print(f"    {rec['summary']}")
        for step in rec["fix_steps"]:
            print(f"      - {step}")
    print()
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="PipelineShield AI demo runner")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run(seed=args.seed)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        _pretty_print(result)


if __name__ == "__main__":
    main()
