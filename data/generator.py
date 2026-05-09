"""
Synthetic data generator for PipelineShield AI.

Produces two artefacts that imitate what a real cloud-data platform exports:

1. **Billing time series**  — a per-minute pandas DataFrame of cost ($) by service
   (messaging, compute, warehouse, storage, orchestration). Has realistic daily
   seasonality + a programmable cost-spike injection.

2. **Pipeline event log**  — a list of dict records with timestamps, dag_id,
   task_id, status, duration_s, owner_team. Includes the *duplicate workflow
   trigger* anomaly used in the demo scenario from slide 7.

The generator is deterministic when ``seed`` is set, so demos are reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np
import pandas as pd


SERVICES: tuple[str, ...] = (
    "messaging",
    "compute",
    "warehouse",
    "storage",
    "orchestration",
)

TEAMS: tuple[str, ...] = (
    "bfsi-fraud",
    "retail-recsys",
    "telco-cdr",
    "tls-pricing",
    "platform-core",
)

DAGS: tuple[str, ...] = (
    "fraud_scoring",
    "regulatory_reporting",
    "recommendation_refresh",
    "cdr_processing",
    "pricing_engine",
    "etl_master",
)


@dataclass
class DemoScenario:
    """Configuration for an injected anomaly."""

    name: str = "duplicate_workflow_trigger"
    dag_id: str = "etl_master"
    owner_team: str = "platform-core"
    # Spike characteristics
    spike_at: datetime | None = None        # when the spike begins
    spike_duration_min: int = 45            # how long it lasts
    cost_multiplier: float = 3.2            # peak vs baseline
    affected_services: tuple[str, ...] = ("messaging", "compute", "warehouse")
    description: str = (
        "Duplicate Airflow workflow trigger fires the same DAG twice; "
        "messaging consumed 2x, warehouse writes doubled, compute scaled out "
        "to absorb the redundant load."
    )


@dataclass
class GeneratedData:
    billing: pd.DataFrame                  # tidy: timestamp, service, cost_usd
    events: list[dict]                     # pipeline event records
    scenario: DemoScenario                 # for downstream RCA hints
    baseline_hourly_cost: float = field(default=0.0)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generate(
    hours: int = 24,
    freq_minutes: int = 1,
    seed: int = 42,
    scenario: DemoScenario | None = None,
) -> GeneratedData:
    """Build a fresh synthetic dataset for the demo.

    Parameters
    ----------
    hours
        Total time window covered by the timeseries.
    freq_minutes
        Sampling cadence of the billing export.
    seed
        Deterministic seed for reproducible demos.
    scenario
        Optional scenario override. Defaults to the duplicate-workflow trigger
        scenario described in the deck.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)

    end = datetime.utcnow().replace(second=0, microsecond=0)
    start = end - timedelta(hours=hours)

    if scenario is None:
        scenario = DemoScenario()
    if scenario.spike_at is None:
        # Place the spike ~70% of the way through so we have plenty of pre/post data
        scenario.spike_at = start + timedelta(hours=int(hours * 0.7))

    timestamps = pd.date_range(start=start, end=end, freq=f"{freq_minutes}min")
    billing = _build_billing(timestamps, rng, scenario)
    events = _build_events(timestamps, rng, scenario)

    baseline = (
        billing[billing["timestamp"] < scenario.spike_at]
        .groupby(pd.Grouper(key="timestamp", freq="h"))["cost_usd"].sum().mean()
    )

    return GeneratedData(
        billing=billing,
        events=events,
        scenario=scenario,
        baseline_hourly_cost=float(baseline),
    )


# ---------------------------------------------------------------------------
# Billing series
# ---------------------------------------------------------------------------

# Per-service baseline (USD/min) and how reactive each service is to load.
_SERVICE_BASE = {
    "messaging":     (0.45, 0.20),
    "compute":       (1.80, 0.60),
    "warehouse":     (1.20, 0.45),
    "storage":       (0.30, 0.05),
    "orchestration": (0.15, 0.03),
}


def _build_billing(
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
    scenario: DemoScenario,
) -> pd.DataFrame:
    rows: list[dict] = []
    spike_start = scenario.spike_at
    spike_end = spike_start + timedelta(minutes=scenario.spike_duration_min)

    for ts in timestamps:
        # Diurnal seasonality — peaks around 10:00 and 15:00 UTC, quiet at night.
        hour = ts.hour + ts.minute / 60.0
        season = 0.55 + 0.45 * (
            np.exp(-((hour - 10) ** 2) / 12)
            + 0.8 * np.exp(-((hour - 15) ** 2) / 8)
        )

        for service, (base, noise) in _SERVICE_BASE.items():
            cost = base * season + rng.normal(0, noise)
            cost = max(cost, 0.01)

            # Inject the spike on the affected services
            if (
                spike_start <= ts < spike_end
                and service in scenario.affected_services
            ):
                # Bell-shape inside the spike window so it feels realistic
                progress = (ts - spike_start).total_seconds() / (
                    scenario.spike_duration_min * 60
                )
                shape = np.exp(-((progress - 0.5) ** 2) / 0.04)
                cost *= 1 + (scenario.cost_multiplier - 1) * shape

            rows.append(
                {"timestamp": ts.to_pydatetime(), "service": service, "cost_usd": round(cost, 4)}
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pipeline events
# ---------------------------------------------------------------------------

def _build_events(
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
    scenario: DemoScenario,
) -> list[dict]:
    """Produce a believable pipeline event log with the duplicate trigger embedded."""
    events: list[dict] = []
    event_id = 0

    def emit(ts: datetime, **kwargs) -> None:
        nonlocal event_id
        event_id += 1
        events.append({"event_id": f"evt-{event_id:05d}", "timestamp": ts, **kwargs})

    # 1) Background: each DAG fires every ~30-60 minutes
    for dag in DAGS:
        team = random.choice(TEAMS)
        cadence = timedelta(minutes=int(rng.integers(30, 60)))
        t = timestamps[0] + timedelta(minutes=int(rng.integers(0, 30)))
        while t <= timestamps[-1]:
            emit(
                t,
                dag_id=dag,
                task_id=f"{dag}.start",
                status="started",
                owner_team=team,
                duration_s=0,
            )
            run_time = int(rng.integers(180, 480))
            emit(
                t + timedelta(seconds=run_time),
                dag_id=dag,
                task_id=f"{dag}.complete",
                status="success",
                owner_team=team,
                duration_s=run_time,
            )
            t += cadence

    # 2) Embed the demo scenario: duplicate trigger of `scenario.dag_id`
    spike = scenario.spike_at
    emit(
        spike - timedelta(seconds=2),
        dag_id=scenario.dag_id,
        task_id=f"{scenario.dag_id}.start",
        status="started",
        owner_team=scenario.owner_team,
        duration_s=0,
        note="primary trigger",
    )
    # Duplicate trigger fires almost simultaneously — the root cause
    emit(
        spike + timedelta(seconds=1),
        dag_id=scenario.dag_id,
        task_id=f"{scenario.dag_id}.start",
        status="started",
        owner_team=scenario.owner_team,
        duration_s=0,
        note="DUPLICATE TRIGGER — same dag_run_id collision",
    )
    # Both runs cascade into the affected services
    for offset_min, svc in enumerate(scenario.affected_services, start=1):
        emit(
            spike + timedelta(minutes=offset_min),
            dag_id=scenario.dag_id,
            task_id=f"{scenario.dag_id}.write_{svc}",
            status="running",
            owner_team=scenario.owner_team,
            duration_s=int(rng.integers(60, 180)),
            note=f"duplicate writes amplifying {svc} cost",
        )

    events.sort(key=lambda e: e["timestamp"])
    return events


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data = generate()
    print(f"billing rows : {len(data.billing):,}")
    print(f"events       : {len(data.events):,}")
    print(f"baseline $/h : {data.baseline_hourly_cost:.2f}")
    print(f"spike at     : {data.scenario.spike_at}")
    print(data.billing.head())
