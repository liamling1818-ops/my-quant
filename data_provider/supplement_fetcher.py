"""精准补齐数据源模块（第 1 层 · data_provider/）.

设计原则：
- 历史日K/复权严格走 P0 CNEquity 本地 10 年湖，盘中实时行情严格走 P1 tdxAIDATA；
- 本模块只补齐两者未覆盖的 2 类轻量实战数据：
  1. 东财短线四池（涨停池 / 炸板池 / 跌停池 / 昨日涨停今日表现池），供 6 时点情绪快照与 15:35 每日归档使用；
  2. 个股排雷元数据（ST/退市、减持计划、限售解禁、业绩预告），优先读本地 CNEquity staging 表 + TdxMetaCache，辅以公开接口兜底。
- 严格零前端依赖，纯 Python 返回标准 dict / DataFrame，方便未来无缝切换 React/FastAPI。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
import threading
import time
from typing import Any

import duckdb
import httpx
import pandas as pd

from config import BASE_DIR

EM_PUSH2_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
}

# 简单内存缓存（避免盘中 15 秒内重复请求同一池子）
_POOL_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_POOL_TTL_SEC = 15.0
_EARNINGS_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any] | None]] = {}
_EARNINGS_TTL_SEC = 21600.0  # 6 小时内同股票不重复查东财业绩预告

_CN_CLIENT_LOCK = threading.Lock()
_CN_HTTP_CLIENT: httpx.Client | None = None


def _get_cn_http_client() -> httpx.Client:
    """复用连接池并强制直连国内财经数据源（trust_env=False 绕开本地 127.0.0.1 代理拖慢或超时）."""
    global _CN_HTTP_CLIENT
    if _CN_HTTP_CLIENT is None:
        with _CN_CLIENT_LOCK:
            if _CN_HTTP_CLIENT is None:
                _CN_HTTP_CLIENT = httpx.Client(
                    trust_env=False,
                    timeout=httpx.Timeout(6.0, connect=3.5),
                    limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
                )
    return _CN_HTTP_CLIENT


def _fmt_ymd(trade_date: str | date | None) -> str:
    if trade_date is None:
        return datetime.now().strftime("%Y%m%d")
    if isinstance(trade_date, date):
        return trade_date.strftime("%Y%m%d")
    return str(trade_date).replace("-", "").strip()[:8]


def _fetch_em_topic_pool(endpoint: str, trade_date: str | date | None = None) -> dict[str, Any]:
    ymd = _fmt_ymd(trade_date)
    cache_key = (endpoint, ymd)
    now_ts = time.time()
    cached = _POOL_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _POOL_TTL_SEC:
        return cached[1]

    url = f"https://push2ex.eastmoney.com/{endpoint}"
    params = {
        "ut": "7eea3edcaed734bea9cbfc24409ed989",
        "dpt": "wz.ztzt",
        "Pageindex": "0",
        "pagesize": "500",
        "sort": "fbt:asc" if endpoint == "getTopicZTPool" else "zdp:desc",
        "date": ymd,
    }
    try:
        resp = _get_cn_http_client().get(url, params=params, headers=EM_PUSH2_HEADERS, timeout=6.0)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") or {}
        pool = data.get("pool") or []
        res = {
            "ok": True,
            "source": "eastmoney",
            "trade_date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}",
            "count": len(pool),
            "items": pool,
            "error": None,
        }
        _POOL_CACHE[cache_key] = (now_ts, res)
        return res
    except Exception as exc:
        return {
            "ok": False,
            "source": "eastmoney",
            "trade_date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}",
            "count": 0,
            "items": [],
            "error": f"东财 {endpoint} 拉取失败: {exc}",
        }


def fetch_shortline_pools(trade_date: str | date | None = None) -> dict[str, Any]:
    """一次并发拉取短线四池（涨停 / 炸板 / 跌停 / 昨日涨停今日表现），用于盘中 6 时点快照与 15:35 归档."""
    endpoints = (
        "getTopicZTPool",
        "getTopicZBPool",
        "getTopicDTPool",
        "getTopicPreviousZTPool",
    )
    with ThreadPoolExecutor(max_workers=4) as pool_ex:
        futs = [pool_ex.submit(_fetch_em_topic_pool, ep, trade_date) for ep in endpoints]
        zt, zb, dt, yzt = [f.result() for f in futs]

    zt_items = zt["items"]
    zb_items = zb["items"]
    dt_items = dt["items"]
    yzt_items = yzt["items"]

    zt_cnt = len(zt_items)
    zb_cnt = len(zb_items)
    dt_cnt = len(dt_items)
    seal_rate = round(zt_cnt / (zt_cnt + zb_cnt) * 100.0, 1) if (zt_cnt + zb_cnt) > 0 else 0.0

    # 最高连板 & 1进2 晋级率
    streaks = [int(x.get("lbc", 1) or 1) for x in zt_items]
    max_streak = max(streaks) if streaks else 0
    two_board_cnt = sum(1 for s in streaks if s == 2)

    # 昨日首板家数 & 昨日涨停股今日中位涨幅
    yzt_first_cnt = sum(1 for x in yzt_items if int(x.get("ylbc", x.get("lbc", 1)) or 1) == 1)
    yzt_pcts = [float(x.get("zdp", 0) or 0) for x in yzt_items if x.get("zdp") is not None]
    yzt_median_pct = round(float(pd.Series(yzt_pcts).median()), 2) if yzt_pcts else 0.0
    yzt_red_ratio = round(sum(1 for p in yzt_pcts if p > 0) / len(yzt_pcts) * 100.0, 1) if yzt_pcts else 0.0
    promo_1to2 = round(two_board_cnt / yzt_first_cnt * 100.0, 1) if yzt_first_cnt > 0 else 0.0

    # 行业涨停分布（前 6 个热点行业）
    ind_counts: dict[str, int] = {}
    for item in zt_items:
        ind = str(item.get("hybk") or "其他").strip()
        ind_counts[ind] = ind_counts.get(ind, 0) + 1
    top_industries = sorted(ind_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]

    return {
        "ok": zt["ok"],
        "trade_date": zt["trade_date"],
        "zt_cnt": zt_cnt,
        "zb_cnt": zb_cnt,
        "dt_cnt": dt_cnt,
        "seal_rate": seal_rate,
        "max_streak": max_streak,
        "promo_1to2": promo_1to2,
        "yzt_cnt": len(yzt_items),
        "yzt_median_pct": yzt_median_pct,
        "yzt_red_ratio": yzt_red_ratio,
        "top_industries": top_industries,
        "zt_items": zt_items,
        "zb_items": zb_items,
        "dt_items": dt_items,
        "yzt_items": yzt_items,
        "errors": [x["error"] for x in (zt, zb, dt, yzt) if x["error"]],
    }


def load_local_lake_risk_map(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """从本地 CNEquity 数据湖快速批量读取 ST/退市名称、未来 30 天解禁与 5 日流动性/波动率."""
    lake = BASE_DIR / "data" / "cnequity-all"
    if not lake.exists() or not symbols:
        return {}

    norm_syms = []
    for s in symbols:
        code = str(s).strip().upper()
        if "." not in code and len(code) == 6:
            code = f"{code}.SH" if code.startswith(("6", "5")) else f"{code}.SZ"
        norm_syms.append(code)

    sym_sql = ",".join(repr(s) for s in sorted(set(norm_syms)))
    con = duckdb.connect()
    out: dict[str, dict[str, Any]] = {s: {} for s in norm_syms}

    # 1. 名称与 ST 状态
    inst_glob = (lake / "staging/instruments/**/*.parquet").as_posix()
    try:
        inst_df = con.execute(
            f"SELECT symbol, MAX(name) AS name FROM read_parquet('{inst_glob}', hive_partitioning=true) "
            f"WHERE symbol IN ({sym_sql}) GROUP BY symbol"
        ).df()
        for row in inst_df.to_dict(orient="records"):
            out.setdefault(row["symbol"], {})["name"] = str(row["name"] or "")
    except Exception:
        pass

    # 2. 近 25 日量价（5 日均成交额 & 20 日年化波动率）
    bars_glob = (lake / "staging/daily_bars/**/*.parquet").as_posix()
    try:
        bars_df = con.execute(
            f"SELECT symbol, trade_date, close, amount FROM read_parquet('{bars_glob}', hive_partitioning=true) "
            f"WHERE symbol IN ({sym_sql}) AND trade_date >= CURRENT_DATE - INTERVAL 45 DAY "
            f"ORDER BY symbol, trade_date"
        ).df()
        for sym, g in bars_df.groupby("symbol", sort=False):
            c = g["close"].astype(float).values
            a = g["amount"].astype(float).values
            avg_amt5_yi = float(a[-5:].mean() / 1e8) if len(a) >= 5 else float(a.mean() / 1e8)
            ann_vol20 = 0.0
            if len(c) >= 10:
                rets = pd.Series(c[-21:]).pct_change().dropna()
                ann_vol20 = float(rets.std() * (252 ** 0.5) * 100.0) if len(rets) >= 5 else 0.0
            out.setdefault(sym, {})["avg_amt5_yi"] = round(avg_amt5_yi, 2)
            out.setdefault(sym, {})["ann_vol20"] = round(ann_vol20, 1)
    except Exception:
        pass

    # 3. 未来 30 天限售解禁（优先读本地 CNEquity share_unlock_schedule）
    unlock_glob = (lake / "staging/share_unlock_schedule/**/*.parquet").as_posix()
    try:
        today = date.today()
        end_d = today + timedelta(days=30)
        u_df = con.execute(
            f"SELECT * FROM read_parquet('{unlock_glob}', hive_partitioning=true) "
            f"WHERE symbol IN ({sym_sql})"
        ).df()
        if not u_df.empty:
            date_col = next((c for c in u_df.columns if "date" in c.lower()), None)
            ratio_col = next((c for c in u_df.columns if "ratio" in c.lower() or "pct" in c.lower()), None)
            if date_col:
                u_df[date_col] = pd.to_datetime(u_df[date_col], errors="coerce").dt.date
                upcoming = u_df[(u_df[date_col] >= today) & (u_df[date_col] <= end_d)]
                for sym, g in upcoming.groupby("symbol"):
                    first_d = str(g[date_col].min())
                    max_r = float(g[ratio_col].max()) if ratio_col and g[ratio_col].notna().any() else 0.0
                    out.setdefault(sym, {})["upcoming_unlock"] = {"date": first_d, "ratio_pct": round(max_r, 2)}
    except Exception:
        pass

    return out


def fetch_em_earnings_warning(code6: str) -> dict[str, Any] | None:
    """按需轻量查询东财最新业绩预告（仅用于选股结果排雷，直连+缓存，失败静默返回 None）."""
    today_key = date.today().isoformat()
    cache_key = (code6, today_key)
    now_ts = time.time()
    cached = _EARNINGS_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _EARNINGS_TTL_SEC:
        return cached[1]

    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    params = {
        "reportName": "RPT_PUBLIC_OP_NEWPREDICT",
        "columns": "SECURITY_CODE,REPORT_DATE,PREDICT_TYPE,PREDICT_CONTENT,NOTICE_DATE",
        "filter": f'(SECURITY_CODE="{code6}")',
        "pageNumber": "1",
        "pageSize": "1",
        "sortColumns": "NOTICE_DATE",
        "sortTypes": "-1",
    }
    try:
        resp = _get_cn_http_client().get(url, params=params, headers=EM_PUSH2_HEADERS, timeout=4.0)
        data = (resp.json().get("result") or {}).get("data") or []
        if not data:
            _EARNINGS_CACHE[cache_key] = (now_ts, None)
            return None
        row = data[0]
        notice_d = str(row.get("NOTICE_DATE") or "")[:10]
        # 只关注近 120 天内的业绩预告
        if notice_d:
            dt = datetime.strptime(notice_d, "%Y-%m-%d").date()
            if (date.today() - dt).days > 120:
                _EARNINGS_CACHE[cache_key] = (now_ts, None)
                return None
        res = {
            "predict_type": str(row.get("PREDICT_TYPE") or ""),
            "notice_date": notice_d,
            "report_date": str(row.get("REPORT_DATE") or "")[:10],
        }
        _EARNINGS_CACHE[cache_key] = (now_ts, res)
        return res
    except Exception:
        return None


def fetch_tencent_realtime_snapshots(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """0 积分腾讯 3 秒级实时盘口快照（与 tdxAIDATA 返回字段对齐：Now/LastClose/Average/Amount/Outside/Inside）."""
    if not symbols:
        return {}
    tx_codes: list[tuple[str, str]] = []
    for raw in symbols:
        s = str(raw).strip().upper()
        if "." in s:
            code6, mkt = s.split(".", 1)
            prefix = "sh" if mkt == "SH" else ("bj" if mkt == "BJ" else "sz")
            norm = f"{code6}.{mkt}"
        else:
            code6 = s
            prefix = "sh" if code6.startswith(("6", "5")) else "sz"
            norm = f"{code6}.{'SH' if prefix == 'sh' else 'SZ'}"
        tx_codes.append((norm, f"{prefix}{code6}"))

    out: dict[str, dict[str, Any]] = {}
    batches = [tx_codes[i:i + 60] for i in range(0, len(tx_codes), 60)]

    def _fetch_batch(batch: list[tuple[str, str]]) -> dict[str, dict[str, Any]]:
        batch_out: dict[str, dict[str, Any]] = {}
        q_str = ",".join(tc for _, tc in batch)
        tx_to_norm = {tc: nm for nm, tc in batch}
        try:
            resp = _get_cn_http_client().get(
                f"https://qt.gtimg.cn/q={q_str}",
                headers={"User-Agent": EM_PUSH2_HEADERS["User-Agent"]},
                timeout=5.0,
            )
            text = resp.content.decode("gbk", errors="ignore")
            for line in text.splitlines():
                line = line.strip()
                if not line.startswith("v_") or '="' not in line:
                    continue
                head, body = line.split('="', 1)
                tc = head[2:]
                norm = tx_to_norm.get(tc)
                if not norm:
                    continue
                parts = body.rstrip('";').split("~")
                if len(parts) < 38:
                    continue
                now = float(parts[3] or 0)
                pre = float(parts[4] or 0)
                opn = float(parts[5] or 0)
                vol_hand = float(parts[6] or 0)
                out_v = float(parts[7] or 0)
                in_v = float(parts[8] or 0)
                hi = float(parts[33] or 0)
                lo = float(parts[34] or 0)
                amt_wan = float(parts[37] or 0)
                # 均价优先取腾讯字段或成交额/成交量换算（A股个股 1手=100股，万元*100 / 手 = 元/股）
                avg = 0.0
                if len(parts) > 51 and parts[51]:
                    try:
                        avg = float(parts[51])
                    except ValueError:
                        avg = 0.0
                if avg <= 0 and vol_hand > 0 and amt_wan > 0:
                    avg = (amt_wan * 100.0) / vol_hand
                circ_cap_yi = 0.0
                total_cap_yi = 0.0
                if len(parts) > 45:
                    try:
                        circ_cap_yi = float(parts[44] or 0)
                    except ValueError:
                        circ_cap_yi = 0.0
                    try:
                        total_cap_yi = float(parts[45] or 0)
                    except ValueError:
                        total_cap_yi = 0.0
                batch_out[norm] = {
                    "Now": str(now),
                    "LastClose": str(pre),
                    "Open": str(opn),
                    "Max": str(hi),
                    "Min": str(lo),
                    "Average": f"{avg:.3f}",
                    "Amount": f"{amt_wan:.2f}",
                    "Outside": str(out_v),
                    "Inside": str(in_v),
                    "CircCapYi": f"{circ_cap_yi:.1f}",
                    "TotalCapYi": f"{total_cap_yi:.1f}",
                    "Source": "tencent_free",
                }
        except Exception:
            pass
        return batch_out

    if len(batches) == 1:
        out.update(_fetch_batch(batches[0]))
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(batches))) as ex:
            for part in ex.map(_fetch_batch, batches):
                out.update(part)
    return out


_INTRADAY_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_INTRADAY_TTL_SEC = 20.0
_TECH_ANCHOR_CACHE: dict[str, dict[str, Any]] = {}


def fetch_tencent_intraday_profiles(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """0 积分拉取腾讯 1 分钟日内分时曲线，提炼分时形态、高低点时间、均价上方占比与近 15 分钟斜率."""
    out: dict[str, dict[str, Any]] = {}
    now_ts = time.time()
    for raw in symbols:
        s = str(raw).strip().upper()
        if not s:
            continue
        if "." in s:
            code6, mkt = s.split(".", 1)
            prefix = "sh" if mkt == "SH" else ("bj" if mkt == "BJ" else "sz")
            norm = f"{code6}.{mkt}"
        else:
            code6 = s
            prefix = "sh" if code6.startswith(("6", "5")) else "sz"
            norm = f"{code6}.{'SH' if prefix == 'sh' else 'SZ'}"

        cached = _INTRADAY_CACHE.get(norm)
        if cached and (now_ts - cached[0]) < _INTRADAY_TTL_SEC:
            out[norm] = cached[1]
            continue

        tc = f"{prefix}{code6}"
        try:
            resp = _get_cn_http_client().get(
                "https://web.ifzq.gtimg.cn/appstock/app/minute/query",
                params={"code": tc},
                headers={"User-Agent": EM_PUSH2_HEADERS["User-Agent"]},
                timeout=5.0,
            )
            payload = resp.json().get("data", {}).get(tc, {})
            mins = (payload.get("data") or {}).get("data") or []
            parsed: list[tuple[str, float, float, float]] = []
            for row in mins:
                parts = str(row).split()
                if len(parts) < 4:
                    continue
                hhmm = parts[0]
                if hhmm > "1500":
                    continue
                p = float(parts[1])
                cv = float(parts[2])
                ca = float(parts[3])
                if p > 0:
                    parsed.append((hhmm, p, cv, ca))
            if len(parsed) < 2:
                continue

            # 计算逐分钟 VWAP、开盘30分钟涨幅、高低点时间、近15分钟斜率与量能
            first_p = parsed[0][1]
            last_t, last_p, last_cv, _ = parsed[-1]
            hi_bar = max(parsed, key=lambda x: x[1])
            lo_bar = min(parsed, key=lambda x: x[1])
            hi_t = f"{hi_bar[0][:2]}:{hi_bar[0][2:]}"
            lo_t = f"{lo_bar[0][:2]}:{lo_bar[0][2:]}"

            above_vwap = 0
            for _, p, cv, ca in parsed:
                vwap = (ca / (cv * 100.0)) if cv > 0 and ca > 0 else p
                if p >= vwap * 0.999:
                    above_vwap += 1
            above_vwap_ratio = round(above_vwap / len(parsed) * 100.0, 1)

            # 开盘 30 分钟表现（约前 30 根）
            p30 = parsed[min(30, len(parsed) - 1)][1]
            open_30m_pct = round((p30 / first_p - 1) * 100.0, 2) if first_p > 0 else 0.0

            # 距日内高点回撤
            pullback_from_high = round((last_p / hi_bar[1] - 1) * 100.0, 2) if hi_bar[1] > 0 else 0.0

            # 近 15 分钟 / 近 5 分钟斜率、距日内低点反弹与量能比（用于防接飞刀分时二次确认）
            idx15 = max(0, len(parsed) - 16)
            p15 = parsed[idx15][1]
            v15 = max(0.0, last_cv - parsed[idx15][2])
            avg_v_per_min = (last_cv / len(parsed)) if len(parsed) > 0 else 0.0
            span_min = max(1, len(parsed) - 1 - idx15)
            recent_15m_pct = round((last_p / p15 - 1) * 100.0, 2) if p15 > 0 else 0.0
            recent_15m_vol_ratio = round((v15 / span_min) / avg_v_per_min, 2) if avg_v_per_min > 0 else 1.0

            idx5 = max(0, len(parsed) - 6)
            p5 = parsed[idx5][1]
            recent_5m_pct = round((last_p / p5 - 1) * 100.0, 2) if p5 > 0 else 0.0
            rebound_from_low_pct = round((last_p / lo_bar[1] - 1) * 100.0, 2) if lo_bar[1] > 0 else 0.0

            # 提炼最近 12 分钟关键采样点轨迹，供 AI 直观判断是“单边下杀”还是“探底企稳拐头”
            tail_bars = parsed[-12:]
            step = 2 if len(tail_bars) > 8 else 1
            sampled = tail_bars[::step]
            if sampled and sampled[-1][0] != tail_bars[-1][0]:
                sampled.append(tail_bars[-1])
            recent_bars_tail = " → ".join(f"{t[:2]}:{t[2:]}={p:.2f}" for t, p, _, _ in sampled)

            # 形态定性
            if pullback_from_high >= -0.5 and above_vwap_ratio >= 65 and recent_15m_pct >= 0.3:
                pattern = "📈 阶梯走高强势"
            elif pullback_from_high <= -2.0 and hi_bar[0] <= "1100":
                pattern = "⚠️ 早盘冲高回落"
            elif recent_15m_pct <= -0.8 and recent_15m_vol_ratio >= 1.3:
                pattern = "🔴 放量急跌破位"
            elif above_vwap_ratio >= 55 and recent_15m_pct >= -0.2:
                pattern = "🟢 均价上方企稳"
            elif above_vwap_ratio <= 35 and recent_15m_pct < 0:
                pattern = "🟡 水下弱势阴跌"
            else:
                pattern = "⚪ 均价附近震荡"

            is_falling_knife = bool(
                pattern == "🔴 放量急跌破位"
                or (recent_15m_pct <= -0.60 and recent_5m_pct <= -0.15 and rebound_from_low_pct < 0.25)
                or (recent_5m_pct <= -0.45 and rebound_from_low_pct < 0.15)
            )
            is_stabilized = bool(
                (not is_falling_knife)
                and (rebound_from_low_pct >= 0.25 or recent_5m_pct >= 0.05)
                and (recent_15m_pct >= -0.45)
            )

            prof = {
                "bars": len(parsed),
                "last_time": f"{last_t[:2]}:{last_t[2:]}",
                "high_time": hi_t,
                "low_time": lo_t,
                "open_30m_pct": open_30m_pct,
                "pullback_from_high_pct": pullback_from_high,
                "rebound_from_low_pct": rebound_from_low_pct,
                "above_vwap_ratio": above_vwap_ratio,
                "recent_5m_pct": recent_5m_pct,
                "recent_15m_pct": recent_15m_pct,
                "recent_15m_vol_ratio": recent_15m_vol_ratio,
                "recent_bars_tail": recent_bars_tail,
                "is_falling_knife": is_falling_knife,
                "is_stabilized": is_stabilized,
                "pattern": pattern,
                "summary": (
                    f"{pattern} | {hi_t}见高(回撤{pullback_from_high}%)/{lo_t}探低(反弹+{rebound_from_low_pct}%) | "
                    f"均价上占比{above_vwap_ratio}% | 近5m:{recent_5m_pct:+.2f}% / 近15m:{recent_15m_pct:+.2f}%(量比{recent_15m_vol_ratio})"
                ),
            }
            _INTRADAY_CACHE[norm] = (now_ts, prof)
            out[norm] = prof
        except Exception:
            continue
    return out


def load_local_tech_anchors(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """0 积分从本地 10 年 CNEquity 数据湖毫秒级计算 MA5/10/20/60、短期压力位/支撑位、20日涨幅与5日均额."""
    norm_syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    missing = [s for s in norm_syms if s not in _TECH_ANCHOR_CACHE]
    lake = BASE_DIR / "data" / "cnequity-all"
    if missing and lake.exists():
        bars_glob = (lake / "staging/daily_bars/**/*.parquet").as_posix()
        sym_sql = ",".join(repr(s) for s in sorted(set(missing)))
        try:
            con = duckdb.connect()
            df = con.execute(
                f"""
                WITH raw AS (
                    SELECT symbol, trade_date, open, high, low, close, amount,
                           row_number() OVER (PARTITION BY symbol ORDER BY trade_date DESC) AS rn
                    FROM read_parquet('{bars_glob}', hive_partitioning=true)
                    WHERE symbol IN ({sym_sql})
                      AND trade_date >= CURRENT_DATE - INTERVAL 150 DAY
                )
                SELECT symbol,
                       ROUND(AVG(CASE WHEN rn <= 5 THEN close END), 2) AS ma5,
                       ROUND(AVG(CASE WHEN rn <= 10 THEN close END), 2) AS ma10,
                       ROUND(AVG(CASE WHEN rn <= 20 THEN close END), 2) AS ma20,
                       ROUND(AVG(CASE WHEN rn <= 60 THEN close END), 2) AS ma60,
                       ROUND(MAX(CASE WHEN rn = 1 THEN high END), 2) AS prev_high,
                       ROUND(MAX(CASE WHEN rn = 1 THEN low END), 2) AS prev_low,
                       ROUND(MAX(CASE WHEN rn <= 5 THEN high END), 2) AS high_5d,
                       ROUND(MIN(CASE WHEN rn <= 5 THEN low END), 2) AS low_5d,
                       ROUND(MAX(CASE WHEN rn <= 20 THEN high END), 2) AS high_20d,
                       ROUND(MIN(CASE WHEN rn <= 20 THEN low END), 2) AS low_20d,
                       ROUND((MAX(CASE WHEN rn = 1 THEN close END) / NULLIF(MAX(CASE WHEN rn = 20 THEN close END), 0) - 1) * 100, 2) AS ret_20d_pct,
                       ROUND(AVG(CASE WHEN rn <= 5 THEN amount END) / 1e8, 2) AS avg_amt_5d_yi
                FROM raw
                GROUP BY symbol
                """
            ).df()
            for r in df.to_dict(orient="records"):
                sym = str(r["symbol"]).upper()
                ma5 = float(r.get("ma5") or 0)
                ma10 = float(r.get("ma10") or 0)
                ma20 = float(r.get("ma20") or 0)
                ma60 = float(r.get("ma60") or 0)
                if ma5 > ma10 > ma20 > 0:
                    ma_align = "多头排列"
                elif ma5 < ma10 < ma20 and ma20 > 0:
                    ma_align = "空头压制"
                elif ma20 > 0 and abs(ma5 - ma20) / ma20 <= 0.015:
                    ma_align = "均线粘合"
                else:
                    ma_align = "震荡交错"
                _TECH_ANCHOR_CACHE[sym] = {
                    "ma5": ma5,
                    "ma10": ma10,
                    "ma20": ma20,
                    "ma60": ma60,
                    "ma_align": ma_align,
                    "prev_high": float(r.get("prev_high") or 0),
                    "prev_low": float(r.get("prev_low") or 0),
                    "high_5d": float(r.get("high_5d") or 0),
                    "low_5d": float(r.get("low_5d") or 0),
                    "high_20d": float(r.get("high_20d") or 0),
                    "low_20d": float(r.get("low_20d") or 0),
                    "ret_20d_pct": float(r.get("ret_20d_pct") or 0),
                    "avg_amt_5d_yi": float(r.get("avg_amt_5d_yi") or 0),
                }
        except Exception:
            pass
        for s in missing:
            _TECH_ANCHOR_CACHE.setdefault(s, {})
    return {s: _TECH_ANCHOR_CACHE.get(s, {}) for s in norm_syms}


