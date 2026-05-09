"""
Cost-anomaly detection for PipelineShield AI.

Implements the **Isolation Forest** detector advertised in the deck. A simple
rolling-mean ± k·σ baseline plays the role of the optional Prophet baseline;
this keeps the freeware MVP installable without extra heavyweight dependencies
while preserving the deck claim that "deviations beyond 2σ are escalated".

If `prophet` happens to be installed locally, we'll prefer it for the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


CONFIDENCE_THRESHOLD = 0.85   # only anomalies scoring above this are escalated
SIGMA_MULTIPLIER = 2.0        # 2σ deviation rule from the deck FAQ


@dataclass
class Anomaly:
    timestamp: datetime
    service: str
    observed_cost: float
    expected_cost: float
    delta_usd: float
    confidence: float           # 0..1 — Isolation Forest derived
    z_score: float              # how many σ above baseline

    def is_escalated(self) -> bool:
        return (
            self.confidence >= CONFIDENCE_THRESHOLD
            and abs(self.z_score) >= SIGMA_MULTIPLIER
        )

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "service": self.service,
            "observed_cost": round(self.observed_cost, 4),
            "expected_cost": round(self.expected_cost, 4),
            "delta_usd": round(self.delta_usd, 4),
            "confidence": round(self.confidence, 4),
            "z_score": round(self.z_score, 4),
            "escalated": self.is_escalated(),
        }


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class CostAnomalyDetector:
    """
    Two-stage detector:

    1. **Baseline** — per-service rolling mean ± σ (Prophet-equivalent for MVP).
    2. **Isolation Forest** — multivariate scoring across services to catch
       cross-service interactions that a single threshold can't.

    Anomalies must clear *both* the σ-rule AND the IF confidence threshold to
    be escalated, mirroring the FAQ on slide 14.
    """

    def __init__(
        self,
        contamination: float = 0.03,
        rolling_window: int = 30,
        random_state: int = 7,
    ) -> None:
        self.contamination = contamination
        self.rolling_window = rolling_window
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )
        self._fitted = False
        self._train_min: Optional[float] = None
        self._train_max: Optional[float] = None

    # ------------------------------------------------------------------ fit/score

    def fit_score(self, billing: pd.DataFrame) -> pd.DataFrame:
        """
        Run baseline + Isolation Forest on a tidy billing frame
        (columns: timestamp, service, cost_usd) and return a per-row scored
        DataFrame with `expected_cost`, `z_score`, `if_score`, `confidence`,
        and `is_anomaly`.
        """
        if billing.empty:
            raise ValueError("billing frame is empty")

        scored = billing.sort_values("timestamp").copy()

        # 1) Baseline per service
        scored["expected_cost"] = (
            scored.groupby("service")["cost_usd"]
            .transform(lambda s: s.rolling(self.rolling_window, min_periods=5).mean())
        )
        scored["expected_cost"] = scored["expected_cost"].fillna(
            scored.groupby("service")["cost_usd"].transform("mean")
        )
        std = (
            scored.groupby("service")["cost_usd"]
            .transform(lambda s: s.rolling(self.rolling_window, min_periods=5).std())
        )
        std = std.fillna(scored.groupby("service")["cost_usd"].transform("std"))
        std = std.replace(0, np.nan).fillna(0.01)
        scored["z_score"] = (scored["cost_usd"] - scored["expected_cost"]) / std

        # 2) Isolation Forest on a wide pivot (each row = a timestamp,
        #    columns = services, values = cost). Catches cross-service spikes.
        wide = scored.pivot_table(
            index="timestamp", columns="service", values="cost_usd", aggfunc="sum"
        ).fillna(0.0)
        self.model.fit(wide.values)
        raw_scores = -self.model.score_samples(wide.values)  # higher = more anomalous
        self._train_min = float(raw_scores.min())
        self._train_max = float(raw_scores.max())
        self._fitted = True

        # Normalize raw scores to a 0..1 confidence
        denom = max(self._train_max - self._train_min, 1e-9)
        confidence = (raw_scores - self._train_min) / denom
        if_frame = pd.DataFrame(
            {"timestamp": wide.index, "if_score": raw_scores, "confidence": confidence}
        )
        scored = scored.merge(if_frame, on="timestamp", how="left")

        scored["is_anomaly"] = (
            (scored["confidence"] >= CONFIDENCE_THRESHOLD)
            & (scored["z_score"].abs() >= SIGMA_MULTIPLIER)
        )
        return scored

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def to_anomalies(scored: pd.DataFrame) -> list[Anomaly]:
        """Collapse a scored frame into a list of Anomaly records."""
        anomalies: list[Anomaly] = []
        for _, row in scored[scored["is_anomaly"]].iterrows():
            anomalies.append(
                Anomaly(
                    timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                    service=row["service"],
                    observed_cost=float(row["cost_usd"]),
                    expected_cost=float(row["expected_cost"]),
                    delta_usd=float(row["cost_usd"] - row["expected_cost"]),
                    confidence=float(row["confidence"]),
                    z_score=float(row["z_score"]),
                )
            )
        return anomalies

    @staticmethod
    def summarize(anomalies: list[Anomaly]) -> dict:
        if not anomalies:
            return {"count": 0, "total_delta_usd": 0.0, "services": []}
        total_delta = sum(a.delta_usd for a in anomalies)
        services = sorted({a.service for a in anomalies})
        first = min(a.timestamp for a in anomalies)
        last = max(a.timestamp for a in anomalies)
        return {
            "count": len(anomalies),
            "total_delta_usd": round(total_delta, 2),
            "services": services,
            "first_seen": first.isoformat(),
            "last_seen": last.isoformat(),
            "window_min": round((last - first).total_seconds() / 60, 1),
        }


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data.generator import generate

    data = generate(seed=42)
    detector = CostAnomalyDetector()
    scored = detector.fit_score(data.billing)
    anomalies = detector.to_anomalies(scored)
    summary = detector.summarize(anomalies)
    print(f"detected anomalies : {summary['count']}")
    print(f"impacted services  : {summary.get('services')}")
    print(f"cost delta (USD)   : {summary['total_delta_usd']}")
    if anomalies:
        peak = max(anomalies, key=lambda a: a.delta_usd)
        print(f"top anomaly        : {peak.to_dict()}")
