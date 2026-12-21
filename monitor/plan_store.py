"""明日观察计划持久化存储（读写 data/watch_plan.json）."""

from __future__ import annotations

import json
from pathlib import Path

from config import BASE_DIR
from custom_strategies.protocol import DailyWatchPlan

PLAN_FILE = BASE_DIR / "data" / "watch_plan.json"


def save_watch_plan(plan: DailyWatchPlan, path: Path = PLAN_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(plan.to_dict(), f, ensure_ascii=False, indent=2)
    return path


def load_watch_plan(path: Path = PLAN_FILE) -> DailyWatchPlan | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return DailyWatchPlan.from_dict(data)
