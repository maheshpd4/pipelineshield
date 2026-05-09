"""
Root-cause analysis using a NetworkX event graph.

Slide 5 of the deck: "NetworkX graph traversal correlates cost spikes to their
source pipeline event - in seconds, not hours."

We build a directed graph:

    pipeline_event ---> service ---> anomaly

Edges are weighted by temporal proximity (seconds between cause and effect)
and by event metadata signals like the literal token DUPLICATE in the note
field. Walking backward from each anomaly through the graph and picking the
highest-scoring upstream event gives us a probable root cause.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import networkx as nx

from ml.anomaly_detector import Anomaly


SUSPICIOUS_TOKENS = ("duplicate", "retry storm", "fanout", "backfill")
LOOKBACK = timedelta(minutes=45)
SUSPICION_WEIGHT = 4.0


@dataclass
class RootCause:
    event_id: str
    dag_id: str
    task_id: str
    owner_team: str
    timestamp: datetime
    note: str
    score: float
    affected_services: list
    anomalies_explained: int

    def to_dict(self):
        return {
            "event_id": self.event_id,
            "dag_id": self.dag_id,
            "task_id": self.task_id,
            "owner_team": self.owner_team,
            "timestamp": self.timestamp.isoformat(),
            "note": self.note,
            "score": round(self.score, 4),
            "affected_services": self.affected_services,
            "anomalies_explained": self.anomalies_explained,
        }


class RootCauseAnalyzer:
    """Build an event graph and surface the most likely cause per anomaly cluster."""

    def __init__(self, lookback=None):
        self.lookback = lookback if lookback is not None else LOOKBACK
        self.graph = nx.DiGraph()

    def build(self, events, anomalies):
        g = nx.DiGraph()

        for evt in events:
            g.add_node(
                evt["event_id"],
                kind="event",
                timestamp=evt["timestamp"],
                dag_id=evt.get("dag_id", "?"),
                task_id=evt.get("task_id", "?"),
                owner_team=evt.get("owner_team", "?"),
                status=evt.get("status", "?"),
                note=evt.get("note", ""),
            )

        for service in {a.service for a in anomalies}:
            g.add_node(f"svc::{service}", kind="service", name=service)

        for i, anomaly in enumerate(anomalies):
            anomaly_id = f"anom::{i:04d}"
            g.add_node(
                anomaly_id,
                kind="anomaly",
                timestamp=anomaly.timestamp,
                service=anomaly.service,
                delta=anomaly.delta_usd,
                confidence=anomaly.confidence,
                z_score=anomaly.z_score,
            )
            g.add_edge(f"svc::{anomaly.service}", anomaly_id, kind="manifests")

            window_start = anomaly.timestamp - self.lookback
            for evt in events:
                if window_start <= evt["timestamp"] <= anomaly.timestamp:
                    weight = self._edge_weight(evt, anomaly)
                    g.add_edge(
                        evt["event_id"],
                        f"svc::{anomaly.service}",
                        weight=weight,
                        delta_seconds=(anomaly.timestamp - evt["timestamp"]).total_seconds(),
                    )

        self.graph = g
        return g

    def _edge_weight(self, evt, anomaly):
        delta_s = max((anomaly.timestamp - evt["timestamp"]).total_seconds(), 1.0)
        proximity = 1.0 / (1.0 + delta_s / 60.0)
        suspicion = 0.0
        note = (evt.get("note") or "").lower()
        if any(tok in note for tok in SUSPICIOUS_TOKENS):
            suspicion = SUSPICION_WEIGHT
        if evt.get("status") == "started":
            suspicion += 0.1
        return round(proximity + suspicion, 4)

    def rank_root_causes(self, events, anomalies, top_k=3):
        if not anomalies:
            return []
        if not self.graph or self.graph.number_of_nodes() == 0:
            self.build(events, anomalies)

        scores = {}
        for u, v, data in self.graph.edges(data=True):
            if not v.startswith("svc::"):
                continue
            evt_node = self.graph.nodes[u]
            if evt_node.get("kind") != "event":
                continue
            entry = scores.setdefault(
                u,
                {"weight_sum": 0.0, "services": set(), "explained": 0, "node": evt_node},
            )
            entry["weight_sum"] += float(data.get("weight", 0.0))
            entry["services"].add(v.replace("svc::", ""))
            entry["explained"] += 1

        if not scores:
            return []

        max_weight = max(s["weight_sum"] for s in scores.values()) or 1.0
        ranked = sorted(scores.items(), key=lambda kv: kv[1]["weight_sum"], reverse=True)

        results = []
        for event_id, data in ranked[:top_k]:
            node = data["node"]
            results.append(
                RootCause(
                    event_id=event_id,
                    dag_id=node.get("dag_id", "?"),
                    task_id=node.get("task_id", "?"),
                    owner_team=node.get("owner_team", "?"),
                    timestamp=node["timestamp"],
                    note=node.get("note", ""),
                    score=float(data["weight_sum"] / max_weight),
                    affected_services=sorted(data["services"]),
                    anomalies_explained=int(data["explained"]),
                )
            )
        return results

    def to_cytoscape(self):
        nodes = []
        edges = []
        for n, attrs in self.graph.nodes(data=True):
            nodes.append({"id": n, **{k: _json_safe(v) for k, v in attrs.items()}})
        for u, v, attrs in self.graph.edges(data=True):
            edges.append(
                {"source": u, "target": v, **{k: _json_safe(val) for k, val in attrs.items()}}
            )
        return {"nodes": nodes, "edges": edges}


def _json_safe(v):
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, set):
        return sorted(v)
    return v


if __name__ == "__main__":
    from data.generator import generate
    from ml.anomaly_detector import CostAnomalyDetector

    data = generate(seed=42)
    detector = CostAnomalyDetector()
    scored = detector.fit_score(data.billing)
    anomalies = detector.to_anomalies(scored)

    rca = RootCauseAnalyzer()
    rca.build(data.events, anomalies)
    top = rca.rank_root_causes(data.events, anomalies, top_k=3)
    print("graph nodes :", rca.graph.number_of_nodes())
    print("graph edges :", rca.graph.number_of_edges())
    print("top root causes:")
    for rc in top:
        print(" ", rc.to_dict())
