"""我的持仓与买卖复盘记录模块（持久化至 data/my_portfolio.json）.

核心能力：
1. 当前持仓管理：记录代码、名称、股数、成本价、买入日期、买入理由，支持手动调整或自动计算技术位；
2. 自动技术位标定：基于本地全 A 股数据湖日线，自动计算短期压力位、短期支撑位、建议止盈位与止损位；
3. 买卖流水与复盘日志：记录每一笔买入/加仓/减仓做T/清仓，自动重算摊薄成本与股数，并在 K 线图上精准标注 B/S 买卖点、压力位、止盈位与止损位。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import httpx
import numpy as np
import pandas as pd

from config import BASE_DIR

PORTFOLIO_FILE = BASE_DIR / "data" / "my_portfolio.json"


def _default_store() -> dict:
    return {
        "positions": [],  # 当前持仓列表
        "trades": [],     # 全部买卖流水（含买入/加仓/减仓/清仓）用于 K 线 B/S 标注与复盘
    }


def load_portfolio(path: Path = PORTFOLIO_FILE) -> dict:
    """读取本地持仓与交易流水."""
    if not path.exists():
        return _default_store()
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return _default_store()
        data.setdefault("positions", [])
        data.setdefault("trades", [])
        return data
    except Exception:
        return _default_store()


def save_portfolio(data: dict, path: Path = PORTFOLIO_FILE) -> Path:
    """持久化保存持仓与交易流水."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def compute_technical_levels(df_k: pd.DataFrame, cost_price: float = 0.0) -> dict:
    """根据个股近期日线自动计算短期压力位、短期支撑位、建议止盈位与止损位.

    规则说明（通俗透明）：
    - 短期压力位：取近 20 日最高价与近 10 日最高价中离现价上方最近的阻力位（若现价已创新高则取现价 +7%）；
    - 短期支撑位：取 MA5 / MA10 / 近 5 日最低价中位于现价下方最近的支撑；
    - 建议止损位：取 max(支撑位下方 2%, 成本价 -5%)，防止单笔深套；
    - 建议止盈位：贴近短期压力位下方 1%（或成本 +8% 附近，确保盈亏比合理）。
    """
    if df_k is None or df_k.empty:
        base_p = cost_price if cost_price > 0 else 0.0
        return {
            "last_close": round(base_p, 2),
            "ma5": 0.0,
            "ma10": 0.0,
            "ma20": 0.0,
            "resistance": round(base_p * 1.07, 2) if base_p > 0 else 0.0,
            "support": round(base_p * 0.96, 2) if base_p > 0 else 0.0,
            "take_profit": round(base_p * 1.08, 2) if base_p > 0 else 0.0,
            "stop_loss": round(base_p * 0.95, 2) if base_p > 0 else 0.0,
            "level_note": "暂无本地历史日线，按默认成本 ±5%~8% 估算",
        }

    closes = df_k["close"].to_numpy(dtype=float)
    highs = df_k["high"].to_numpy(dtype=float)
    lows = df_k["low"].to_numpy(dtype=float)
    last_c = float(closes[-1])
    ref_p = cost_price if cost_price > 0 else last_c

    ma5 = float(np.mean(closes[-5:])) if len(closes) >= 5 else last_c
    ma10 = float(np.mean(closes[-10:])) if len(closes) >= 10 else ma5
    ma20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else ma10
    high10 = float(np.max(highs[-10:])) if len(highs) >= 10 else float(np.max(highs))
    high20 = float(np.max(highs[-20:])) if len(highs) >= 20 else high10
    low5 = float(np.min(lows[-5:])) if len(lows) >= 5 else float(np.min(lows))
    low10 = float(np.min(lows[-10:])) if len(lows) >= 10 else low5

    # 1. 短期压力位：优先取位于现价上方 >= 1.5% 的近 10/20 日前高
    upper_cands = sorted(p for p in (high10, high20) if p >= last_c * 1.015)
    resistance = upper_cands[0] if upper_cands else last_c * 1.07

    # 2. 短期支撑位：优先取位于现价下方但不过远的 MA5 / MA10 / 近5日低点
    lower_cands = sorted(
        (p for p in (ma5, ma10, low5, low10) if last_c * 0.88 <= p <= last_c * 0.995),
        reverse=True,
    )
    support = lower_cands[0] if lower_cands else min(ma10, last_c * 0.96)

    # 3. 建议止损位：支撑位下方 1.5% 与 成本价 -5% 取较高者（严控回撤）
    stop_from_sup = support * 0.985
    stop_from_cost = ref_p * 0.95
    stop_loss = max(stop_from_sup, stop_from_cost) if stop_from_sup < last_c * 0.99 else last_c * 0.95
    if stop_loss >= last_c * 0.99:
        stop_loss = last_c * 0.95

    # 4. 建议止盈位：贴近短期压力位下方 1%，若太近则给现价 +7%
    take_profit = resistance * 0.99 if resistance >= last_c * 1.03 else last_c * 1.07

    note = (
        f"MA5={ma5:.2f} / MA10={ma10:.2f} / 近10日高={high10:.2f} / 近20日高={high20:.2f} / 近5日低={low5:.2f}"
    )
    return {
        "last_close": round(last_c, 2),
        "ma5": round(ma5, 2),
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "resistance": round(resistance, 2),
        "support": round(support, 2),
        "take_profit": round(take_profit, 2),
        "stop_loss": round(stop_loss, 2),
        "level_note": note,
    }


def record_trade(
    code: str,
    name: str,
    action: str,
    price: float,
    shares: int,
    trade_date: str,
    reason: str = "",
    review_note: str = "",
    resistance: float | None = None,
    take_profit: float | None = None,
    stop_loss: float | None = None,
    sector: str = "",
    path: Path = PORTFOLIO_FILE,
) -> dict:
    """记录一笔买卖操作（买入/加仓/减仓/清仓），并自动更新当前持仓与摊薄成本."""
    c6 = str(code).strip().split(".")[0]
    nm = str(name).strip() or c6
    price = round(float(price), 3)
    shares = int(shares)
    data = load_portfolio(path)

    trade_rec = {
        "id": f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{c6}",
        "trade_date": str(trade_date).strip(),
        "code": c6,
        "name": nm,
        "sector": sector,
        "action": action,  # 买入 / 加仓 / 减仓做T / 清仓卖出
        "price": price,
        "shares": shares,
        "amount": round(price * shares, 2),
        "reason": str(reason).strip(),
        "review_note": str(review_note).strip(),
        "realized_pnl": None,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    positions: list[dict] = data["positions"]
    pos = next((p for p in positions if p.get("code") == c6), None)

    if action in ("买入", "加仓"):
        if pos is None:
            pos = {
                "code": c6,
                "name": nm,
                "sector": sector,
                "shares": shares,
                "cost_price": price,
                "buy_date": str(trade_date).strip(),
                "resistance": round(float(resistance), 2) if resistance else 0.0,
                "take_profit": round(float(take_profit), 2) if take_profit else 0.0,
                "stop_loss": round(float(stop_loss), 2) if stop_loss else 0.0,
                "buy_reason": str(reason).strip(),
                "review_note": str(review_note).strip(),
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            positions.append(pos)
        else:
            old_sh = int(pos.get("shares", 0))
            old_cost = float(pos.get("cost_price", 0.0))
            new_sh = old_sh + shares
            new_cost = ((old_sh * old_cost) + (shares * price)) / new_sh if new_sh > 0 else price
            pos["shares"] = new_sh
            pos["cost_price"] = round(new_cost, 3)
            if sector:
                pos["sector"] = sector
            if resistance:
                pos["resistance"] = round(float(resistance), 2)
            if take_profit:
                pos["take_profit"] = round(float(take_profit), 2)
            if stop_loss:
                pos["stop_loss"] = round(float(stop_loss), 2)
            if reason:
                pos["buy_reason"] = str(reason).strip()
            if review_note:
                pos["review_note"] = str(review_note).strip()
            pos["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elif action in ("减仓做T", "清仓卖出"):
        if pos is not None:
            old_sh = int(pos.get("shares", 0))
            old_cost = float(pos.get("cost_price", 0.0))
            sell_sh = old_sh if action == "清仓卖出" else min(shares, old_sh)
            trade_rec["shares"] = sell_sh
            trade_rec["amount"] = round(price * sell_sh, 2)
            trade_rec["realized_pnl"] = round((price - old_cost) * sell_sh, 2)
            rem_sh = old_sh - sell_sh
            if rem_sh <= 0:
                positions.remove(pos)
            else:
                # 减仓做 T 后按盈亏摊薄剩余持仓成本
                rem_cost = (old_sh * old_cost - sell_sh * price) / rem_sh
                pos["shares"] = rem_sh
                pos["cost_price"] = round(max(rem_cost, 0.01), 3)
                if review_note:
                    pos["review_note"] = str(review_note).strip()
                pos["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    data["trades"].insert(0, trade_rec)
    save_portfolio(data, path)
    return data


def update_position_levels(
    code: str,
    resistance: float,
    take_profit: float,
    stop_loss: float,
    review_note: str = "",
    cost_price: float | None = None,
    shares: int | None = None,
    path: Path = PORTFOLIO_FILE,
) -> dict:
    """更新某只持仓股的压力位/止盈位/止损位与复盘笔记."""
    c6 = str(code).strip().split(".")[0]
    data = load_portfolio(path)
    for pos in data["positions"]:
        if pos.get("code") == c6:
            pos["resistance"] = round(float(resistance), 2)
            pos["take_profit"] = round(float(take_profit), 2)
            pos["stop_loss"] = round(float(stop_loss), 2)
            if cost_price is not None and cost_price > 0:
                pos["cost_price"] = round(float(cost_price), 3)
            if shares is not None and shares > 0:
                pos["shares"] = int(shares)
            pos["review_note"] = str(review_note).strip()
            pos["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            break
    save_portfolio(data, path)
    return data


def delete_trade_record(trade_id: str, path: Path = PORTFOLIO_FILE) -> dict:
    """删除单条误录的交易流水（不影响当前持仓，手动维护用）."""
    data = load_portfolio(path)
    data["trades"] = [t for t in data["trades"] if t.get("id") != trade_id]
    save_portfolio(data, path)
    return data


def resolve_stock_by_name_or_code(query: str, all_stocks: dict[str, str]) -> tuple[str, str]:
    """支持直接输入股票名称（如“麦迪科技”）或 6 位代码，返回 (6位代码, 股票名称)."""
    q = str(query or "").strip().replace(" ", "").replace("Ａ", "A").replace("Ｂ", "B")
    if not q:
        return "", ""
    c_part = q.split(".")[0]
    if len(c_part) == 6 and c_part.isdigit():
        return c_part, all_stocks.get(c_part, c_part).replace(" ", "")

    # 1. 精确名称匹配
    for c6, nm in all_stocks.items():
        clean_nm = nm.replace(" ", "").replace("Ａ", "A").replace("Ｂ", "B")
        if clean_nm == q or clean_nm.rstrip("A") == q:
            return c6, nm.replace(" ", "")
    # 2. 前缀/包含模糊匹配（优先字数最接近的）
    cands = []
    for c6, nm in all_stocks.items():
        clean_nm = nm.replace(" ", "").replace("Ａ", "A").replace("Ｂ", "B")
        if q in clean_nm:
            cands.append((len(clean_nm), c6, nm.replace(" ", "")))
    if cands:
        cands.sort(key=lambda x: x[0])
        return cands[0][1], cands[0][2]
    return "", ""


def analyze_position_intraday(pos: dict, quote: dict, tech: dict) -> dict:
    """盘中分钟级自动盘面诊断引擎（0 API 费用实时运行，结合价格/均价/主动买盘/五档托单/止盈止损位）."""
    cost_p = float(pos.get("cost_price", 0.0) or 0.0)
    res_p = float(pos.get("resistance", 0.0) or 0.0) or float(tech.get("resistance", 0.0) or 0.0)
    tp_p = float(pos.get("take_profit", 0.0) or 0.0) or float(tech.get("take_profit", 0.0) or 0.0)
    sl_p = float(pos.get("stop_loss", 0.0) or 0.0) or float(tech.get("stop_loss", 0.0) or 0.0)

    now_p = float(quote.get("now", 0.0) or 0.0) or float(tech.get("last_close", 0.0) or cost_p)
    avg_p = float(quote.get("average", 0.0) or 0.0)
    pct = float(quote.get("pct_chg", 0.0) or 0.0)
    open_c = float(quote.get("open_chg", 0.0) or 0.0)
    buy_p = float(quote.get("buy_pressure_pct", 50.0) or 50.0)
    zangsu = float(quote.get("zangsu", 0.0) or 0.0)

    # 五档委买/委卖分析（识别“下托上空+内盘净砸”假托单出货）
    buyp, buyv = quote.get("buyp") or [], quote.get("buyv") or []
    sellp, sellv = quote.get("sellp") or [], quote.get("sellv") or []
    bid_w = sum(float(p or 0) * float(v or 0) * 100 / 1e4 for p, v in zip(buyp, buyv))
    ask_w = sum(float(p or 0) * float(v or 0) * 100 / 1e4 for p, v in zip(sellp, sellv))
    fake_support = (bid_w >= max(ask_w * 3.0, 1500.0)) and (buy_p < 45.0) and (pct < -1.5)

    above_avg = (avg_p <= 0) or (now_p >= avg_p * 0.997)
    pnl_pct = ((now_p / cost_p - 1.0) * 100.0) if cost_p > 0 else 0.0

    # 综合判定动作信号与盘面解读
    signals: list[str] = []
    if sl_p > 0 and now_p <= sl_p:
        action = "🔴 触发止损·果断离场"
        signals.append(f"现价 {now_p:.2f} 已跌破止损位 {sl_p:.2f}")
    elif tp_p > 0 and now_p >= tp_p:
        action = "🎉 触及止盈·分批兑现"
        signals.append(f"现价 {now_p:.2f} 已达止盈位 {tp_p:.2f}（浮盈 {pnl_pct:+.1f}%）")
    elif fake_support:
        action = "⚠️ 假托单出货·警惕减仓"
        signals.append(f"五档买盘堆单{bid_w:.0f}万但主动买盘仅{buy_p:.0f}%，防托单诱多")
    elif res_p > 0 and now_p >= res_p * 0.985:
        action = "🟠 逼近压力·防滞涨高抛"
        signals.append(f"逼近短期压力位 {res_p:.2f}，关注放量突破或遇阻高抛")
    elif (not above_avg) and buy_p < 46.0 and (open_c - pct >= 2.0):
        action = "🟠 破均价弱势·逢反抽减"
        signals.append(f"高开回落跌破均价 {avg_p:.2f} 且买盘偏弱({buy_p:.0f}%)")
    elif above_avg and buy_p >= 55.0:
        action = "🟢 强势站稳·安心持有"
        signals.append(f"稳站均价 {avg_p:.2f} 上方，主力净买({buy_p:.0f}%)")
    elif above_avg:
        action = "🟢 均价上方·正常持有"
        signals.append(f"价格稳在均价 {avg_p:.2f} 附近，量价温和")
    else:
        action = "🟡 均价下方·盯紧防守位"
        signals.append(f"暂压在均价 {avg_p:.2f} 下方，不破止损 {sl_p:.2f} 先观察")

    if zangsu >= 1.5:
        signals.append(f"盘中点火拉升(涨速{zangsu:+.1f}%)")
    elif zangsu <= -1.5:
        signals.append(f"短线急跌(涨速{zangsu:+.1f}%)")

    return {
        "action": action,
        "summary": "；".join(signals),
        "above_avg": above_avg,
        "fake_support": fake_support,
        "bid_wan": round(bid_w, 0),
        "ask_wan": round(ask_w, 0),
    }


def ai_diagnose_position_with_llm(
    pos: dict,
    quote: dict,
    tech: dict,
    rule_diag: dict,
) -> dict:
    """预留大模型 API 盘中/盘后深度持仓诊断接口（复用 .env 中 GEMINI_API_KEY 或 LLM_API_KEY）.

    未配置 API Key 时优雅降级返回本地规则引擎诊断结果；后续填入 API Key 后即刻自动启用。
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    llm_key = os.getenv("LLM_API_KEY", "").strip()
    if not gemini_key and not llm_key:
        return {
            "ok": False,
            "mode": "local_rule",
            "text": (
                f"【本地实时盘面诊断】{rule_diag['action']} —— {rule_diag['summary']}。\n"
                f"技术结构：{tech.get('level_note', '')}。\n"
                "（提示：当前未配置大模型 API Key，后续在 .env 填入 GEMINI_API_KEY 或 LLM_API_KEY 即可一键解锁 AI 深度盘面诊断。）"
            ),
        }

    prompt = (
        "你是一位实战经验丰富的 A 股短线交易风控顾问。请严格基于以下真实盘口与技术数据，"
        "用简洁大白话给出 3 点建议：① 当前盘口强弱定性；② 盯盘关键价位（压力/支撑/均价）；③ 明确的持有/加减仓/止损纪律（不超过 180 字）：\n"
        f"标的：{pos.get('code')} {pos.get('name')}，持仓成本：{pos.get('cost_price')}，股数：{pos.get('shares')}\n"
        f"实时盘口：现价 {quote.get('now')}，涨跌幅 {quote.get('pct_chg')}%，开盘 {quote.get('open_chg')}%，"
        f"分时均价 {quote.get('average')}，主动买盘 {quote.get('buy_pressure_pct')}%，涨速 {quote.get('zangsu')}%\n"
        f"技术位：短期压力 {pos.get('resistance') or tech.get('resistance')}，止盈 {pos.get('take_profit') or tech.get('take_profit')}，"
        f"止损 {pos.get('stop_loss') or tech.get('stop_loss')}，指标参考：{tech.get('level_note')}\n"
        f"规则初判：{rule_diag.get('action')}（{rule_diag.get('summary')}）"
    )
    try:
        if gemini_key:
            model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            resp = httpx.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=20.0,
            )
            resp.raise_for_status()
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            return {"ok": True, "mode": f"Gemini({model})", "text": txt}
        else:
            base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
            model = os.getenv("LLM_MODEL", "deepseek-chat").strip()
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {llm_key}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3},
                timeout=20.0,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"].strip()
            return {"ok": True, "mode": f"LLM({model})", "text": txt}
    except Exception as exc:
        return {"ok": False, "mode": "fallback", "text": f"API 调用失败（已降级本地诊断）：{exc}\n{rule_diag['summary']}"}

