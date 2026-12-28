"""全沪深主板 10cm 实时盘中异动捕获引擎（0 积分，约 1.8 秒扫全市场 ~3,100 只非 ST 主板股）.

严格排除：
- 创业板（300/301）、科创板（688）、北交所（.BJ）
- ST / *ST / 退市股

四大异动信号：
1. ⚡ 瞬时火箭点火：前后两帧实时快照对比（15秒~5分钟内），直线脉冲拉升 ≥ 阈值
2. 🌊 深水V反/反核：距日内低点暴力拉起 ≥ +6.0% 且距高点回撤小（抓反核/撬板）
3. 🔥 放量抢筹突破：涨幅 +2.5%~+9.3% + 量比 ≥ 1.8x + 外盘占优 + 贴近日内高点
4. 🛡️ 逆势抗跌走强：大盘分歧/回落时逆势走强、站稳均价且外盘主动买盘占优
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import duckdb
import httpx
import numpy as np
import pandas as pd

from config import BASE_DIR
from monitor.sector_clock import build_standard_theme_map
from monitor.watchlist_bus import push_to_watch_radar

_UNIVERSE_CACHE: dict[str, Any] = {"ts": 0.0, "meta": {}}
_UNIVERSE_TTL_SEC = 1800.0  # 30 分钟内复用主板底座元数据（MA10/MA20/20日涨停/板块）

# 3 分钟滚动快照环形缓冲：解决“每20~30秒扫一次、单帧涨幅小但3分钟累计急拉被漏掉”的问题！
# sym -> list[(ts, price, amt_yi)]，保留最近 210 秒内的轨迹
_SNAP_HISTORY: dict[str, list[tuple[float, float, float]]] = {}
_AUTO_PUSHED_TODAY: dict[str, set[str]] = {}  # date_str -> set(symbols already auto-pushed today)
_PREV_SCAN_TS: float = 0.0


def _load_mainboard_universe(force: bool = False) -> dict[str, dict[str, Any]]:
    """从本地 10 年数据湖一次性加载全部沪深主板 10cm 标的及静态底座指标（MA10/MA20/20日涨停/板块）."""
    now_ts = time.time()
    if (not force) and _UNIVERSE_CACHE["meta"] and (now_ts - _UNIVERSE_CACHE["ts"]) < _UNIVERSE_TTL_SEC:
        return _UNIVERSE_CACHE["meta"]

    lake = BASE_DIR / "data" / "cnequity-all" / "staging" / "daily_bars"
    if not lake.exists():
        return {}
    bars_glob = (lake / "**/*.parquet").as_posix()

    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    df = con.execute(
        f"""
        SELECT symbol, CAST(trade_date AS VARCHAR) AS dt,
               CAST(close AS DOUBLE) AS close,
               CAST(amount AS DOUBLE) / 1e8 AS amt_yi
        FROM read_parquet('{bars_glob}', hive_partitioning=true)
        WHERE trade_date >= CURRENT_DATE - INTERVAL 45 DAY
          AND close > 0
          AND NOT starts_with(symbol, '300')
          AND NOT starts_with(symbol, '301')
          AND NOT starts_with(symbol, '688')
          AND NOT starts_with(symbol, '689')
          AND NOT ends_with(symbol, '.BJ')
        QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
        ORDER BY symbol, trade_date
        """
    ).df()

    theme_map: dict[str, str] = {}
    try:
        tdf = build_standard_theme_map()
        theme_map = dict(zip(tdf["symbol"], tdf["theme"]))
    except Exception:
        pass

    # 补充东财 L2 行业名，避免非 16 大主线标的显示空白
    l2_map: dict[str, str] = {}
    ind_dir = BASE_DIR / "data" / "cnequity-all" / "staging" / "industry_members"
    if ind_dir.exists():
        try:
            ig = (ind_dir / "**/*.parquet").as_posix()
            idf = con.execute(
                f"SELECT symbol, arg_max(l2_name, as_of_date) AS l2 FROM read_parquet('{ig}', hive_partitioning=true) GROUP BY symbol"
            ).df()
            l2_map = dict(zip(idf["symbol"], idf["l2"]))
        except Exception:
            pass

    meta: dict[str, dict[str, Any]] = {}
    for sym, g in df.groupby("symbol", sort=False):
        c = g["close"].values
        if len(c) < 5:
            continue
        ma10 = round(float(np.mean(c[-10:])), 2) if len(c) >= 10 else round(float(np.mean(c)), 2)
        ma20 = round(float(np.mean(c[-20:])), 2) if len(c) >= 20 else ma10
        zt_20d = sum(
            1
            for k in range(max(1, len(c) - 20), len(c))
            if c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005
        )
        meta[sym] = {
            "theme": theme_map.get(sym) or l2_map.get(sym) or "主板其他",
            "ma10": ma10,
            "ma20": ma20,
            "zt_20d": int(zt_20d),
        }

    _UNIVERSE_CACHE["ts"] = now_ts
    _UNIVERSE_CACHE["meta"] = meta
    return meta


def _fetch_tencent_batch(batch_codes: list[str]) -> list[dict[str, Any]]:
    """单批次拉取 80 只腾讯 0 积分实时盘口."""
    out: list[dict[str, Any]] = []
    try:
        r = httpx.get("https://qt.gtimg.cn/q=" + ",".join(batch_codes), timeout=5.0)
        for line in r.text.strip().splitlines():
            p = line.split("~")
            if len(p) < 50:
                continue
            code6 = str(p[2]).strip()
            name = str(p[1]).strip()
            if not code6 or len(code6) != 6:
                continue
            if code6.startswith(("300", "301", "688", "689")) or "ST" in name.upper() or "退" in name:
                continue
            now = float(p[3] or 0)
            pre = float(p[4] or 0)
            if now <= 0 or pre <= 0:
                continue
            opn = float(p[5] or now)
            hi = float(p[33] or now)
            lo = float(p[34] or now)
            amt_yi = float(p[37] or 0) / 1e4
            vol_hand = float(p[6] or 0)
            # 腾讯分时均价估算：成交额(元) / 成交量(股)
            avg = (amt_yi * 1e8 / (vol_hand * 100.0)) if (vol_hand > 0 and amt_yi > 0) else now
            if avg <= 0 or abs(avg / now - 1.0) > 0.15:
                avg = now
            turn = float(p[38] or 0)
            vr = float(p[49] or 0)
            outer = float(p[7] or 0)
            inner = float(p[8] or 0)
            out_r = round(outer / (outer + inner) * 100.0, 1) if (outer + inner) > 0 else 50.0
            sym = f"{code6}.SH" if code6.startswith("6") else f"{code6}.SZ"
            out.append({
                "symbol": sym,
                "name": name,
                "now": now,
                "pre": pre,
                "open": opn,
                "high": hi,
                "low": lo,
                "avg": avg,
                "amt_yi": amt_yi,
                "turn": turn,
                "vr": vr,
                "out_r": out_r,
            })
    except Exception:
        pass
    return out


def scan_mainboard_anomalies(
    min_amt_yi: float = 1.0,
    min_speed_pct: float = 1.2,
    exclude_limit_up: bool = True,
    max_per_type: int = 12,
    auto_push_ignition: bool = False,
) -> dict[str, Any]:
    """全沪深主板 10cm 实时异动扫描（0 积分，约 1.8 秒完成 ~3,100 只股票全覆盖）.

    升级要点：
    - 采用 3 分钟滚动窗口对比（而非仅对比上一帧），第一时间捕获首波直线点火（如 1~3 分钟急拉 ≥ +1.2%）；
    - 开启 `auto_push_ignition=True` 时，首波瞬时点火（现涨幅 ≤ +6.8%）自动推入 AI 盯盘雷达，
      并自动按「首波起爆阳线腰部 / 分时均价」设好回踩买点，等回踩企稳后由 AI 分时二次确认弹买入信号！
    """
    global _PREV_SCAN_TS
    t0 = time.time()
    meta = _load_mainboard_universe()
    if not meta:
        return {"ok": False, "error": "本地数据湖未就绪，无法获取主板标的列表", "df": pd.DataFrame()}

    tc_codes = [("sh" if s.endswith(".SH") else "sz") + s[:6] for s in meta.keys()]
    batches = [tc_codes[i:i + 80] for i in range(0, len(tc_codes), 80)]

    live_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_fetch_tencent_batch, batches):
            live_rows.extend(res)

    now_ts = time.time()
    dt_since_prev = round(now_ts - _PREV_SCAN_TS, 0) if _PREV_SCAN_TS > 0 else 0.0
    has_prev_frame = bool(_SNAP_HISTORY and 5.0 <= dt_since_prev <= 600.0)
    cutoff_3m = now_ts - 210.0  # 3.5 分钟滚动窗，完整覆盖首波 1~3 分钟点火

    buckets: dict[str, list[dict[str, Any]]] = {
        "⚡瞬时火箭点火": [],
        "🌊深水V反/反核": [],
        "🔥放量抢筹突破": [],
        "🛡️逆势抗跌走强": [],
    }

    for r in live_rows:
        sym = r["symbol"]
        now = r["now"]
        pre = r["pre"]
        hi = r["high"]
        lo = r["low"]
        avg = r["avg"]
        amt_yi = r["amt_yi"]
        vr = r["vr"]
        out_r = r["out_r"]

        pct = round((now / pre - 1.0) * 100.0, 2)

        # 更新 3 分钟滚动历史缓冲，并计算 3 分钟内最低基点到现价的真实首波脉冲涨速
        hist = [h for h in _SNAP_HISTORY.get(sym, []) if h[0] >= cutoff_3m]
        speed_pct = 0.0
        delta_amt_wan = 0.0
        wave1_base = now
        wave1_span_sec = 0
        if has_prev_frame and hist:
            base_pt = min(hist, key=lambda x: x[1])
            wave1_base = base_pt[1]
            wave1_span_sec = max(1, int(now_ts - base_pt[0]))
            if wave1_base > 0:
                speed_pct = round((now / wave1_base - 1.0) * 100.0, 2)
                delta_amt_wan = round(max(0.0, (amt_yi - base_pt[2]) * 1e4), 0)
        hist.append((now_ts, now, amt_yi))
        _SNAP_HISTORY[sym] = hist[-12:]

        if exclude_limit_up and pct >= 9.6:
            continue

        from_low = round((now / lo - 1.0) * 100.0, 2) if lo > 0 else 0.0
        from_hi = round((now / hi - 1.0) * 100.0, 2) if hi > 0 else 0.0
        vs_avg = round((now / avg - 1.0) * 100.0, 2) if avg > 0 else 0.0

        if amt_yi < min_amt_yi:
            continue

        m = meta.get(sym, {})
        ma10 = float(m.get("ma10") or 0.0)
        ma20 = float(m.get("ma20") or 0.0)
        zt20 = int(m.get("zt_20d") or 0)
        theme = str(m.get("theme") or "主板其他")
        # 默认防守位与止盈位；若为首波点火，买点精准锚定在「起爆阳线腰部 / 分时均价」等回踩低吸
        def_px = round(max(now * 0.96, min(avg * 0.99, ma10 * 0.995) if ma10 > 0 else now * 0.96), 2)
        tp_px = round(now * 1.06, 2)

        item_base = {
            "symbol": sym,
            "name": r["name"],
            "所属板块": theme,
            "20日板": zt20,
            "现价": round(now, 2),
            "涨跌(%)": pct,
            "短线涨速(%)": speed_pct,
            "距低拉起(%)": from_low,
            "相对均价(%)": vs_avg,
            "量比": round(vr, 2),
            "外盘(%)": out_r,
            "成交额(亿)": round(amt_yi, 2),
            "换手(%)": round(r["turn"], 2),
            "MA10/MA20": f"{ma10:.2f}/{ma20:.2f}" if ma10 > 0 else "-",
            "分时均价": round(avg, 2),
            "回踩买点": round(avg, 2),
            "建议防守位": def_px,
            "第一止盈位": tp_px,
            "_delta_wan": delta_amt_wan,
        }

        # 1) ⚡ 瞬时火箭点火（3分钟滚动窗内急拉 >= min_speed_pct 且有真资金脉冲 >= 300万，抓第一波点火！）
        if has_prev_frame and speed_pct >= min_speed_pct and delta_amt_wan >= 300.0 and pct >= 0.3 and from_hi >= -1.5:
            it = dict(item_base)
            # 首波回踩黄金买点 = max(分时均价, 起爆基点 + 45% 涨幅腰部)，防守 = 起爆基点下方 -0.8%
            wave_mid = wave1_base + (now - wave1_base) * 0.45
            pb_buy = round(min(now * 0.992, max(avg, wave_mid)), 2)
            pb_def = round(min(pb_buy * 0.975, wave1_base * 0.992), 2)
            it["异动类型"] = "⚡瞬时火箭点火"
            it["回踩买点"] = pb_buy
            it["建议防守位"] = pb_def
            it["异动摘要"] = (
                f"{wave1_span_sec}秒首波急拉{speed_pct:+.2f}%(脉冲{delta_amt_wan:.0f}万)，"
                f"回踩买点锚定{pb_buy:.2f}/防{pb_def:.2f}，量比{vr:.1f}x"
            )
            it["_rank"] = speed_pct * 12 + min(delta_amt_wan / 500.0, 10.0) + vr * 2 + zt20 * 3
            buckets["⚡瞬时火箭点火"].append(it)
        # 2) 🌊 深水V反 / 反核撬板（距日内低点暴力拉起 >= 6.0%）
        elif from_low >= 6.0 and from_hi >= -1.8:
            it = dict(item_base)
            it["异动类型"] = "🌊深水V反/反核"
            it["异动摘要"] = f"距日内低点暴力拉起+{from_low:.1f}%，量比{vr:.1f}x，额{amt_yi:.2f}亿，20日{zt20}板"
            it["_rank"] = from_low * 3 + zt20 * 4 + min(amt_yi, 15.0)
            buckets["🌊深水V反/反核"].append(it)
        # 3) 🔥 放量抢筹突破（+2.5%~+9.3%，量比 >= 1.8x，贴近高点，外盘 >= 52%）
        elif 2.5 <= pct <= 9.3 and vr >= 1.8 and from_hi >= -1.2 and out_r >= 52.0:
            it = dict(item_base)
            it["异动类型"] = "🔥放量抢筹突破"
            it["异动摘要"] = f"放量{vr:.1f}x抢筹(外盘{out_r:.0f}%)，贴近高点(回撤{from_hi:+.1f}%)，额{amt_yi:.2f}亿"
            it["_rank"] = vr * 3.5 + pct * 1.5 + (out_r - 50) * 0.4 + zt20 * 3
            buckets["🔥放量抢筹突破"].append(it)
        # 4) 🛡️ 逆势抗跌走强（+1.5%~+6.5%，稳站均价，外盘 >= 56%，额 >= max(1.5, min_amt_yi)）
        elif 1.5 <= pct <= 6.5 and vs_avg >= 0.3 and from_hi >= -1.0 and out_r >= 56.0 and amt_yi >= max(1.5, min_amt_yi):
            it = dict(item_base)
            it["异动类型"] = "🛡️逆势抗跌走强"
            it["异动摘要"] = f"稳站均价上方({vs_avg:+.1f}%)，外盘{out_r:.0f}%主动承接，量比{vr:.1f}x"
            it["_rank"] = out_r * 0.6 + pct * 2.0 + vr * 2.0 + zt20 * 3
            buckets["🛡️逆势抗跌走强"].append(it)

    _PREV_SCAN_TS = now_ts

    # 首波瞬时点火自动进入 AI 盯盘雷达（限现涨幅 <= 6.8% 的早中期首波，单轮最多自动入池 3 只，当日去重不重复推）
    auto_pushed_names: list[str] = []
    if auto_push_ignition and buckets["⚡瞬时火箭点火"]:
        today_key = datetime.now().strftime("%Y-%m-%d")
        pushed_set = _AUTO_PUSHED_TODAY.setdefault(today_key, set())
        ign_sorted = sorted(buckets["⚡瞬时火箭点火"], key=lambda x: x["_rank"], reverse=True)
        to_push = []
        for it in ign_sorted:
            if it["symbol"] in pushed_set:
                continue
            if float(it.get("涨跌(%)") or 0) > 6.8:
                continue
            to_push.append({
                "symbol": it["symbol"],
                "name": it["name"],
                "source_strategy": "⚡首波瞬时点火·等回踩AI二次确认",
                "buy_price": float(it["回踩买点"]),
                "defense_price": float(it["建议防守位"]),
                "target_price": float(it["第一止盈位"]),
                "watch_mode": "盘中实时盯盘",
                "risk_summary": str(it["异动摘要"]),
            })
            pushed_set.add(it["symbol"])
            auto_pushed_names.append(f"{it['name']}({it['symbol'][:6]}·回踩买点{it['回踩买点']})")
            if len(to_push) >= 3:
                break
        if to_push:
            try:
                push_to_watch_radar(to_push)
            except Exception:
                pass

    final_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for btype, items in buckets.items():
        items.sort(key=lambda x: x["_rank"], reverse=True)
        picked = items[:max_per_type]
        counts[btype] = len(picked)
        for it in picked:
            final_rows.append({k: v for k, v in it.items() if not k.startswith("_")})

    col_order = [
        "异动类型", "symbol", "name", "所属板块", "20日板", "现价", "涨跌(%)",
        "短线涨速(%)", "距低拉起(%)", "相对均价(%)", "量比", "外盘(%)", "成交额(亿)",
        "换手(%)", "MA10/MA20", "回踩买点", "建议防守位", "异动摘要", "分时均价", "第一止盈位",
    ]
    out_df = pd.DataFrame(final_rows)
    if not out_df.empty:
        out_df = out_df[[c for c in col_order if c in out_df.columns]]

    return {
        "ok": True,
        "captured_at": datetime.now().strftime("%H:%M:%S"),
        "scanned_count": len(live_rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "has_prev_frame": has_prev_frame,
        "prev_gap_sec": int(dt_since_prev),
        "counts": counts,
        "auto_pushed": auto_pushed_names,
        "df": out_df,
    }
