"""单股一键 AI 深度诊断引擎（与 UI 解耦，复用 ai.provider_runtime 统一通道）."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ai.provider_runtime import call_ai, load_ai_settings
from config import BASE_DIR
from data_provider.supplement_fetcher import fetch_tencent_realtime_snapshots


def _build_stock_fact_packet(
    symbol: str,
    name: str = "",
    row_context: dict[str, Any] | None = None,
    market_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从本地数据湖 + 腾讯 0 积分实时盘口组装客观个股数据包（绝不含个人资金/持仓手数）."""
    sym = str(symbol).strip().upper()
    lake = BASE_DIR / "data" / "cnequity-all" / "staging" / "daily_bars"
    bars_glob = (lake / "**/*.parquet").as_posix()

    df = pd.DataFrame()
    if lake.exists():
        try:
            con = duckdb.connect()
            df = con.execute(
                f"""
                SELECT CAST(trade_date AS VARCHAR) AS dt,
                       CAST(open AS DOUBLE) AS open,
                       CAST(high AS DOUBLE) AS high,
                       CAST(low AS DOUBLE) AS low,
                       CAST(close AS DOUBLE) AS close,
                       CAST(amount AS DOUBLE) / 1e8 AS amt_yi
                FROM read_parquet('{bars_glob}', hive_partitioning=true)
                WHERE symbol = '{sym}' AND close > 0
                QUALIFY row_number() OVER (PARTITION BY trade_date ORDER BY amount DESC) = 1
                ORDER BY trade_date DESC
                LIMIT 80
                """
            ).df()
            if not df.empty:
                df = df.sort_values("dt").reset_index(drop=True)
        except Exception:
            df = pd.DataFrame()

    # 实时 0 积分腾讯盘口
    snap = {}
    try:
        snap = fetch_tencent_realtime_snapshots([sym]).get(sym, {}) or {}
    except Exception:
        snap = {}

    now_p = float(snap.get("Now", 0) or 0)
    pre_c = float(snap.get("LastClose", 0) or 0)
    opn_p = float(snap.get("Open", 0) or 0)
    hi_p = float(snap.get("Max", 0) or 0)
    lo_p = float(snap.get("Min", 0) or 0)
    avg_p = float(snap.get("Average", 0) or 0)
    amt_yi_live = round(float(snap.get("Amount", 0) or 0) / 1e4, 2)

    tech: dict[str, Any] = {}
    recent_5d: list[dict[str, Any]] = []

    if not df.empty and len(df) >= 5:
        c = df["close"].values
        o = df["open"].values
        h = df["high"].values
        l = df["low"].values
        a = df["amt_yi"].values
        if now_p <= 0:
            now_p = float(c[-1])
        if pre_c <= 0:
            pre_c = float(c[-2]) if len(c) >= 2 else float(c[-1])

        ma5 = float(np.mean(c[-5:]))
        ma10 = float(np.mean(c[-10:])) if len(c) >= 10 else ma5
        ma20 = float(np.mean(c[-20:])) if len(c) >= 20 else ma10
        ma60 = float(np.mean(c[-60:])) if len(c) >= 60 else float(np.mean(c))

        ret5 = round((now_p / float(c[-6]) - 1.0) * 100.0, 2) if len(c) >= 6 else 0.0
        ret20 = round((now_p / float(c[-21]) - 1.0) * 100.0, 2) if len(c) >= 21 else 0.0
        ret60 = round((now_p / float(c[-61]) - 1.0) * 100.0, 2) if len(c) >= 61 else ret20

        hi20 = float(np.max(h[-20:])) if len(h) >= 20 else float(np.max(h))
        hi60 = float(np.max(h[-60:])) if len(h) >= 60 else float(np.max(h))
        lo60 = float(np.min(l[-60:])) if len(l) >= 60 else float(np.min(l))
        dd20 = round((now_p / hi20 - 1.0) * 100.0, 2) if hi20 > 0 else 0.0
        dd60 = round((now_p / hi60 - 1.0) * 100.0, 2) if hi60 > 0 else 0.0
        pos60 = round((now_p - lo60) / (hi60 - lo60) * 100.0, 1) if hi60 > lo60 else 50.0

        avg_amt5 = round(float(np.mean(a[-5:])), 2)
        avg_amt20 = round(float(np.mean(a[-20:])), 2) if len(a) >= 20 else avg_amt5

        zt_20d = sum(1 for k in range(max(1, len(c) - 20), len(c)) if c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005)
        zt_60d = sum(1 for k in range(max(1, len(c) - 60), len(c)) if c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005)
        vol_atk_15d = 0
        if avg_amt20 > 0:
            for k in range(max(1, len(c) - 15), len(c)):
                if c[k - 1] > 0 and (c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.8:
                    vol_atk_15d += 1

        trend_align = (
            "多头排列(MA5>MA10>MA20)" if (ma5 > ma10 > ma20)
            else ("空头排列(MA5<MA10<MA20)" if (ma5 < ma10 < ma20) else "均线纠缠震荡")
        )
        tech = {
            "latest_lake_date": str(df["dt"].iloc[-1]),
            "ma5": round(ma5, 2),
            "ma10": round(ma10, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "vs_ma5_pct": round((now_p / ma5 - 1.0) * 100.0, 2),
            "vs_ma10_pct": round((now_p / ma10 - 1.0) * 100.0, 2),
            "vs_ma20_pct": round((now_p / ma20 - 1.0) * 100.0, 2),
            "trend_align": trend_align,
            "ret5_pct": ret5,
            "ret20_pct": ret20,
            "ret60_pct": ret60,
            "hi20": round(hi20, 2),
            "dd_from_hi20_pct": dd20,
            "dd_from_hi60_pct": dd60,
            "pos60_pct": pos60,
            "avg_amt5_yi": avg_amt5,
            "avg_amt20_yi": avg_amt20,
            "zt_20d": int(zt_20d),
            "zt_60d": int(zt_60d),
            "vol_atk_15d": int(vol_atk_15d),
        }

        tail = df.tail(6).reset_index(drop=True)
        for idx in range(1, len(tail)):
            prev_close_i = float(tail.loc[idx - 1, "close"])
            r_i = tail.loc[idx]
            chg_i = round((float(r_i["close"]) / prev_close_i - 1.0) * 100.0, 2) if prev_close_i > 0 else 0.0
            recent_5d.append({
                "date": str(r_i["dt"]),
                "open": round(float(r_i["open"]), 2),
                "high": round(float(r_i["high"]), 2),
                "low": round(float(r_i["low"]), 2),
                "close": round(float(r_i["close"]), 2),
                "chg_pct": chg_i,
                "amt_yi": round(float(r_i["amt_yi"]), 2),
            })

    pct_live = round((now_p / pre_c - 1.0) * 100.0, 2) if (now_p > 0 and pre_c > 0) else 0.0
    vs_vwap = round((now_p / avg_p - 1.0) * 100.0, 2) if (now_p > 0 and avg_p > 0) else 0.0

    # 清洗选股行上下文（只保留客观行情与策略字段）
    rc = row_context or {}
    strategy_ctx = {
        k: rc.get(k)
        for k in (
            "选股分层", "活跃基因", "买入场景", "风格定位", "主线板块",
            "预估量比", "建议仓位", "执行窗口", "建议防守位", "第一止盈位",
            "形态风险", "选股理由", "AI参考买点", "AI防守位", "AI止盈位", "持仓状态",
        )
        if rc.get(k) is not None and str(rc.get(k)).strip() != ""
    }

    mc = market_context or {}
    live_ov = mc.get("live_overlay") or {}
    mkt_ctx = {
        "gate": live_ov.get("live_gate") or mc.get("gate_label") or "",
        "style": live_ov.get("live_style") or mc.get("style_compass") or "",
        "score": live_ov.get("live_score") or mc.get("mkt_score"),
        "bottom_ready": bool(mc.get("bottom_ready", False)),
        "detail": live_ov.get("detail") or mc.get("gate_reason") or "",
    }

    return {
        "as_of": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "symbol": sym,
        "name": name or str(rc.get("name") or rc.get("名称") or sym),
        "live_quote": {
            "price": round(now_p, 2),
            "pre_close": round(pre_c, 2),
            "pct": pct_live,
            "open": round(opn_p, 2),
            "high": round(hi_p, 2),
            "low": round(lo_p, 2),
            "vwap": round(avg_p, 2),
            "vs_vwap_pct": vs_vwap,
            "amt_yi": amt_yi_live,
        },
        "tech_profile": tech,
        "recent_5d_bars": recent_5d,
        "strategy_context": strategy_ctx,
        "market_context": mkt_ctx,
    }


def analyze_single_stock_with_ai(
    symbol: str,
    name: str = "",
    row_context: dict[str, Any] | None = None,
    market_context: dict[str, Any] | None = None,
    timeout_sec: int = 75,
) -> dict[str, Any]:
    """一键调用当前已配置的本地/API AI，对单只主板 10cm 个股做结构化实战诊断."""
    t0 = time.time()
    facts = _build_stock_fact_packet(
        symbol=symbol,
        name=name,
        row_context=row_context,
        market_context=market_context,
    )
    cfg = load_ai_settings()
    provider_label = f"{cfg.get('provider', 'auto')} / {cfg.get('model') or 'default'}"

    system_prompt = (
        "你是一位拥有 15 年 A 股纯主板（10cm）短线与波段交易经验的纪律型量化交易教练。"
        "你只根据用户提供的客观数据包做分析，严禁编造任何未提供的财报、新闻或价格数据。"
        "回复必须使用简洁、直白、像老交易员复盘一样的中文 Markdown，总字数控制在 380~550 字以内，绝不废话。"
        "严格按以下 4 个小节输出：\n"
        "1. **一句话定性 & 操作评级**：必须以 `🟢 优先关注`、`🟡 观察等回踩` 或 `🔴 放弃观望` 开头，说明与当前大盘基调和板块主线的匹配度。\n"
        "2. **股性与量价形态诊断**：结合近 20/60 日涨停与放量攻击基因、近 5 日 K 线承接、均线位置与上方压力位做客观拆解。\n"
        "3. **关键锚点与执行预案**：给出具体的「参考低吸/介入区间」「严格防守止损位」「第一止盈/压力位」，以及什么盘面信号出现就立刻放弃。\n"
        "4. **核心风险提示**：列出 2~3 条最实质的短线踩坑风险。\n"
        "最后用一行小字注明：以上仅基于客观量价数据的量化纪律参考，不构成投资建议。"
    )
    user_prompt = (
        "请基于以下该股的客观日K、量价、活跃基因、策略锚点与大盘基调数据包，给出简洁直白的实战诊断：\n"
        f"```json\n{json.dumps(facts, ensure_ascii=False, indent=2)}\n```"
    )

    try:
        report = call_ai(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            cfg=cfg,
            timeout_sec=timeout_sec,
        )
        return {
            "ok": True,
            "symbol": facts["symbol"],
            "name": facts["name"],
            "provider": provider_label,
            "elapsed_sec": round(time.time() - t0, 1),
            "as_of": facts["as_of"],
            "report": report,
            "facts": facts,
        }
    except Exception as exc:
        return {
            "ok": False,
            "symbol": facts["symbol"],
            "name": facts["name"],
            "provider": provider_label,
            "elapsed_sec": round(time.time() - t0, 1),
            "as_of": facts["as_of"],
            "error": str(exc),
            "facts": facts,
        }
