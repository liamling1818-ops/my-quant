"""选股前 5 项自动排雷盾（第 3 层 · quant/risk_shield.py）.

对任何策略产出的候选股，在展示/推送盯盘前自动核查 5 大风险项：
1. ST / *ST / 退市整理（🔴 一票否决）
2. 近期减持计划 / 减持公告（🔴 高危）
3. 未来 30 天限售解禁 ≥ 1%（🟠 预警）
4. 最新业绩预告为首亏 / 增亏 / 预减（🟠 预警）
5. 流动性不足（5日均成交额 < 1亿）或极端妖股波动（20日年化波动 > 80%）（🟡 提示）

纯 Python 无 UI 依赖，返回结构化明细，便于 Streamlit 与未来 React/FastAPI 共用。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any
import pandas as pd

from data_provider.supplement_fetcher import fetch_em_earnings_warning, load_local_lake_risk_map
from monitor.market_scanner import TdxMetaCache


@dataclass
class RiskShieldItem:
    symbol: str
    name: str
    level: str  # "pass" | "warn" | "danger"
    score: int  # 0~100，100 为最安全
    flags: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_market_sym(sym: str) -> str:
    s = str(sym).strip().upper()
    if "." in s:
        return s
    return f"{s}.SH" if s.startswith(("6", "5")) else f"{s}.SZ"


def _is_earnings_blackout_window(now_dt: datetime | None = None) -> bool:
    """判断当前是否处于 A 股财报/业绩预告暴雷密集窗口（1/4/8/10 月下旬）."""
    dt = now_dt or datetime.now()
    return dt.month in (1, 4, 8, 10) and dt.day >= 15


def scan_risk_shield(
    symbols: list[str],
    check_earnings_online: bool = True,
) -> list[RiskShieldItem]:
    """对候选股列表执行硬事实排雷（含财报季预亏升级为一票否决）."""
    if not symbols:
        return []

    msyms = [_to_market_sym(s) for s in symbols]
    lake_map = load_local_lake_risk_map(msyms)
    meta_cache = TdxMetaCache()
    in_earnings_season = _is_earnings_blackout_window()

    # 并发批量拉取东财最新业绩预告，避免逐只串行请求拖慢选股响应
    earnings_map: dict[str, dict[str, Any] | None] = {}
    if check_earnings_online:
        uniq_codes = sorted({m.split(".")[0] for m in msyms})
        if len(uniq_codes) == 1:
            earnings_map[uniq_codes[0]] = fetch_em_earnings_warning(uniq_codes[0])
        elif uniq_codes:
            with ThreadPoolExecutor(max_workers=min(8, len(uniq_codes))) as ex:
                for c6, info in zip(uniq_codes, ex.map(fetch_em_earnings_warning, uniq_codes)):
                    earnings_map[c6] = info

    results: list[RiskShieldItem] = []
    for msym in msyms:
        code6 = msym.split(".")[0]
        linfo = lake_map.get(msym, {})
        name = str(linfo.get("name") or "")

        # 读取通达信本地缓存元数据（减持排雷 + 最新公告）
        tmeta: dict[str, Any] = {}
        try:
            tmeta = meta_cache.get_stock_meta(msym) if hasattr(meta_cache, "get_stock_meta") else {}
        except Exception:
            tmeta = {}

        flags: list[str] = []
        level = "pass"
        score = 100

        # 0. 交易权限硬屏蔽：自动过滤创业板(300/301)、科创板(688)与北交所(.BJ)
        if msym.startswith(("300", "301", "688")) or msym.endswith(".BJ"):
            flags.append("🔴 非主板权限屏蔽(双创/北交所)")
            level = "danger"
            score -= 80

        # 1. ST / *ST / 退市一票否决
        if "ST" in name.upper() or "退" in name:
            flags.append("🔴 ST/退市风险股")
            level = "danger"
            score -= 60

        # 2. 减持计划 / 减持公告排雷
        reduce_plan = str(tmeta.get("reduce_plan") or "").strip()
        notice = str(tmeta.get("notice") or "").strip()
        if (reduce_plan and "无减持" not in reduce_plan) or ("减持" in notice and "终止减持" not in notice):
            flags.append(f"🔴 减持风险({reduce_plan or '公告含减持'})")
            level = "danger"
            score -= 40

        # 3. 未来 30 天限售解禁
        unlock = linfo.get("upcoming_unlock")
        if isinstance(unlock, dict):
            ratio = float(unlock.get("ratio_pct", 0) or 0)
            udate = unlock.get("date", "")
            if ratio >= 1.0:
                flags.append(f"🟠 近期解禁({udate} 约{ratio:.1f}%)")
                if level == "pass":
                    level = "warn"
                score -= 25
            elif udate:
                flags.append(f"🟡 小额解禁({udate})")
                score -= 5

        # 4. 业绩预亏 / 首亏 / 增亏排雷（财报密集期 1/4/8/10 月下旬自动升级为 🔴 一票否决）
        earnings_info = None
        if check_earnings_online:
            earnings_info = earnings_map.get(code6)
            if earnings_info:
                ptype = earnings_info.get("predict_type", "")
                if any(k in ptype for k in ("首亏", "增亏", "续亏", "预减")):
                    if in_earnings_season and any(k in ptype for k in ("首亏", "增亏", "续亏")):
                        flags.append(f"🔴 财报季业绩暴雷硬否决({ptype})")
                        level = "danger"
                        score -= 45
                    else:
                        flags.append(f"🟠 业绩预警({ptype})")
                        if level == "pass":
                            level = "warn"
                        score -= 25

        # 5. 流动性与极端波动提示
        avg_amt5 = linfo.get("avg_amt5_yi")
        ann_vol20 = linfo.get("ann_vol20")
        if avg_amt5 is not None and avg_amt5 < 1.0:
            flags.append(f"🟡 流动性偏低(5日均{avg_amt5:.2f}亿)")
            if level == "pass":
                level = "warn"
            score -= 15
        if ann_vol20 is not None and ann_vol20 > 80.0:
            flags.append(f"🟡 高波妖股轨(年化{ann_vol20:.0f}%·趋势轨禁买/仅限轨道B首阴弱转强半仓)")
            if level == "pass":
                level = "warn"
            score -= 10

        results.append(
            RiskShieldItem(
                symbol=msym,
                name=name or code6,
                level=level,
                score=max(0, score),
                flags=flags if flags else ["✅ 5项排雷通过"],
                details={
                    "avg_amt5_yi": avg_amt5,
                    "ann_vol20": ann_vol20,
                    "reduce_plan": reduce_plan or "无记录",
                    "notice": notice[:120] if notice else "",
                    "upcoming_unlock": unlock,
                    "earnings": earnings_info,
                },
            )
        )
    return results


def attach_risk_shield(
    df: pd.DataFrame,
    symbol_col: str = "symbol",
    hide_danger: bool = False,
    check_earnings_online: bool = True,
) -> pd.DataFrame:
    """给任意选股结果 DataFrame 挂载排雷列，并可选一键过滤高危雷股."""
    if df.empty or symbol_col not in df.columns:
        return df

    items = scan_risk_shield(df[symbol_col].astype(str).tolist(), check_earnings_online=check_earnings_online)
    shield_map = {it.symbol: it for it in items}
    out = df.copy()
    levels, summaries, scores = [], [], []
    for raw_sym in out[symbol_col].astype(str):
        it = shield_map.get(_to_market_sym(raw_sym))
        if it:
            levels.append(it.level)
            summaries.append(" | ".join(it.flags))
            scores.append(it.score)
        else:
            levels.append("pass")
            summaries.append("✅ 未检出异常")
            scores.append(100)

    out["排雷等级"] = levels
    out["排雷评分"] = scores
    out["排雷明细"] = summaries
    if hide_danger:
        out = out[out["排雷等级"] != "danger"].reset_index(drop=True)
    return out
