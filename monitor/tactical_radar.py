"""全闭环短线战术盯盘雷达（基于 37 万行全 A 股历史统计标定阈值）.

4 环实战闭环：
1. 盘后 3 因子主线锁定：宽度(45) + 持续与高度(30) + 势能(25) -> 锁定 Top 4 核心主线；
2. 9:25 策略 3 竞价骗炮排雷：昨未板高开>=5% / 昨炸板高开>=5% / 昨板高开>=7.5%非一字 / 无量虚开；
3. 9:30~11:00 策略 2 预期差抢筹：强股基因 + 开盘黄金甜区 [-1%, +5.5%] + 涨速/主动买盘/均价承接；
4. 全天策略 4 看 A 做 B 联动监控：自动挖掘近 10 日同日涨停共生组(进攻>=3次 / 避险>=2次) + 主线龙一龙二组；
5. 自动信号台账与盘后批改作业（data/signal_journal.json）：记录每日触发信号，盘后自动算胜率反哺校准。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd

from config import BASE_DIR
from ai.guru_analyzer import load_guru_reviews
from custom_strategies.protocol import DailyWatchPlan, StockWatchItem
from monitor.data_service import MonitorDataService
from monitor.market_scanner import ALL_LAKE_CONFIG, AllMarketThemeScanner
from monitor.plan_store import load_watch_plan, save_watch_plan
from monitor.zt_summary import (
    STANDARD_THEMES,
    THEME_HOT_PRIORITY,
    THEME_MERGE_RULES,
    _assign_themes_3tier,
    _get_candidate_themes_with_hits,
    load_guru_theme_tags,
    load_theme_overrides,
)

THRESHOLDS_FILE = BASE_DIR / "data" / "strategy_thresholds.json"
JOURNAL_FILE = BASE_DIR / "data" / "signal_journal.json"

# 基于 2026-09-01 ~ 2026-12-21 全 A 股 372,302 行日线实证标定的默认黄金阈值
DEFAULT_THRESHOLDS = {
    "strategy2_open_min_pct": -1.0,       # 预期差抢筹开盘下沿
    "strategy2_open_max_pct": 5.5,        # 预期差抢筹开盘上沿（+6%为大面分水岭）
    "strategy2_min_zangsu": 1.2,          # 盘中点火最小涨速(%)
    "strategy2_min_buy_pressure": 58.0,   # 最小主动买盘占比(%)
    "strategy3_normal_trap_open": 5.0,    # 昨未涨停高开 >=5% 骗炮红灯(历史大面率45%~55%)
    "strategy3_zha_trap_open": 5.0,       # 昨炸板高开 >=5% 骗炮红灯
    "strategy3_zt_overheat_open": 7.5,    # 昨涨停高开 >=7.5%(非一字) 透支防兑现
    "strategy3_auction_ratio_min": 0.03,  # 普通高开 9:25 竞昨比无量红线（竞价额 < 基准日额*3%）
    "strategy3_zha_auction_ratio_min": 0.06,  # 昨炸板反高开 9:25 竞昨比红线（套牢盘重，要求 >= 6%）
    "strategy3_early5m_ratio_min": 0.08,  # 9:31~9:35 盘初前5分钟无量红线（< 基准日额*8%）
    "strategy3_zt_blowout_ratio": 1.8,    # 昨涨停高开>=5%且未封死时，放量>=1.8x基准日额触发爆量兑现红灯(历史大面率54.1%)
    "strategy3_floor_wan": 300.0,         # 超微盘股绝对保底门槛(万)
    "strategy4_attack_co_zt": 3,          # 看A做B进攻共生次数阈值(历史同日封板率20.4%)
    "strategy4_defense_co_zt": 2,         # 看A撤B避险共生次数阈值(A跌4%时B收跌率70.9%)
}


def _load_latest_premarket_boost() -> dict:
    """读取最新一条「盘前策略」记录，提取新主线与盘前锚定核心股（用于自动并入核心池）."""
    reviews = load_guru_reviews()
    for rec in reviews:
        if rec.get("category") == "盘前策略":
            themes = [t for t in rec.get("themes", []) if t in STANDARD_THEMES]
            stocks = [
                str(s.get("code", "")).strip()
                for s in rec.get("stocks", [])
                if str(s.get("code", "")).strip()
            ]
            return {
                "title": rec.get("title", ""),
                "date": rec.get("review_date", ""),
                "themes": themes,
                "stocks": stocks,
            }
    return {"title": "", "date": "", "themes": [], "stocks": []}


def load_thresholds(path: Path = THRESHOLDS_FILE) -> dict:
    cfg = dict(DEFAULT_THRESHOLDS)
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg


def load_signal_journal(path: Path = JOURNAL_FILE) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def append_signal_journal(new_records: list[dict], path: Path = JOURNAL_FILE) -> int:
    """将盘中触发的实战信号按 (日期, 代码, 信号类型) 去重写入本地台账."""
    if not new_records:
        return 0
    journal = load_signal_journal(path)
    existing_keys = {(r.get("date"), r.get("code"), r.get("signal_type")) for r in journal}
    added = 0
    for rec in new_records:
        key = (rec.get("date"), rec.get("code"), rec.get("signal_type"))
        if key not in existing_keys:
            journal.insert(0, rec)
            existing_keys.add(key)
            added += 1
    if added > 0:
        journal = journal[:500]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(journal, f, ensure_ascii=False, indent=2)
    return added


def grade_signal_journal(path: Path = JOURNAL_FILE) -> dict:
    """盘后自动批改作业：用本地全 A 股数据湖的最新收盘价给历史触发信号算真实胜率与收益."""
    journal = load_signal_journal(path)
    if not journal:
        return {"total": 0, "graded": 0, "records": [], "summary": {}}

    sc = AllMarketThemeScanner(ALL_LAKE_CONFIG)
    if not sc.is_lake_ready():
        return {"total": len(journal), "graded": 0, "records": journal, "summary": {}}

    df = sc.load_all_recent_bars(lookback_calendar_days=45)
    lookup = df.set_index(["trade_date", "code6"])[["close", "pct_chg", "is_zt"]].to_dict(orient="index")

    changed = False
    for rec in journal:
        dt = rec.get("date", "")
        c6 = rec.get("code", "")
        trig_px = float(rec.get("trigger_price", 0.0) or 0.0)
        bar = lookup.get((dt, c6))
        if bar and trig_px > 0:
            close_p = float(bar["close"])
            ret_from_trig = round((close_p / trig_px - 1.0) * 100.0, 2)
            rec["close_price"] = round(close_p, 2)
            rec["close_pct_chg"] = round(float(bar["pct_chg"]), 2)
            rec["ret_from_trigger_pct"] = ret_from_trig
            rec["hit_zt"] = bool(bar["is_zt"])
            changed = True

    if changed:
        with path.open("w", encoding="utf-8") as f:
            json.dump(journal, f, ensure_ascii=False, indent=2)

    graded = [r for r in journal if "ret_from_trigger_pct" in r]
    summary = {}
    for stype in ("🚀 预期差抢筹", "🟢 看A做B进攻", "☠️ 疑似骗炮排雷"):
        sub = [r for r in graded if r.get("signal_type") == stype]
        if not sub:
            continue
        rets = [float(r["ret_from_trigger_pct"]) for r in sub]
        zt_rate = np.mean([bool(r.get("hit_zt")) for r in sub]) * 100.0
        win_rate = np.mean([x > 0 for x in rets]) * 100.0
        summary[stype] = {
            "样本数": len(sub),
            "平均日内收益(%)": round(float(np.mean(rets)), 2),
            "胜率(%)": round(float(win_rate), 1),
            "封板率(%)": round(float(zt_rate), 1),
        }

    return {"total": len(journal), "graded": len(graded), "records": journal, "summary": summary}


class TacticalClosedLoopRadar:
    """集成 3 因子主线锁定 + 策略2/3/4 实时监控的闭环引擎."""

    def __init__(self, data_service: MonitorDataService | None = None):
        self.svc = data_service or MonitorDataService()
        self.scanner = AllMarketThemeScanner(ALL_LAKE_CONFIG)
        self.thresholds = load_thresholds()

    def build_context_from_lake(self, top_themes: int = 4) -> dict:
        """从本地全 A 股数据湖 0 积分构建：
        1. 当前 3 因子核心主线 Top N；
        2. 主线内近期活跃强股池（含昨日涨停/昨日炸板/近15日板数标签）；
        3. 看 A 做 B 联动监控组（主线龙一龙二组 + 近 10 日同日涨停共生组）。
        """
        if not self.scanner.is_lake_ready():
            return {"error": "本地全市场数据湖尚未就绪"}

        df = self.scanner.load_all_recent_bars(lookback_calendar_days=35)
        if df.empty:
            return {"error": "本地数据湖暂无日线"}

        df = df.sort_values(["code6", "trade_date"]).reset_index(drop=True)
        trade_dates = sorted(df["trade_date"].unique())
        latest_date = trade_dates[-1]
        last5_dates = trade_dates[-5:]
        last10_dates = trade_dates[-10:]
        last15_dates = set(trade_dates[-15:])

        # 1. 计算连板数、昨日炸板、近15日涨停次数
        g = df.groupby("code6", sort=False)
        df["prev_close"] = g["close"].shift(1)
        df["high_pct"] = (df["high"] / df["prev_close"] - 1.0) * 100.0
        df["is_zha"] = (df["high_pct"] >= df["limit_th"]) & (~df["is_zt"])

        streak_latest: dict[str, int] = {}
        zha_latest: set[str] = set()
        zt_cnt_15d: dict[str, int] = {}
        last_close_map: dict[str, float] = {}
        base_amt_wan_map: dict[str, float] = {}
        name_map: dict[str, str] = {}

        sub15 = df[df["trade_date"].isin(last15_dates)]
        for c6, grp in sub15.groupby("code6", sort=False):
            zts = grp["is_zt"].to_numpy(dtype=bool)
            dts = grp["trade_date"].to_numpy()
            amts = grp["amount"].to_numpy(dtype=float)
            zt_cnt_15d[c6] = int(zts.sum())
            name_map[c6] = str(grp["name"].iloc[-1])
            last_close_map[c6] = float(grp["close"].iloc[-1])
            # 个股历史基准日成交额(万) = max(昨日成交额, 近5日均额)，防止一字缩量或单日异常失真
            last_amt_wan = float(amts[-1]) / 1e4 if len(amts) >= 1 else 0.0
            ma5_amt_wan = float(np.mean(amts[-5:])) / 1e4 if len(amts) >= 1 else 0.0
            base_amt_wan_map[c6] = round(max(last_amt_wan, ma5_amt_wan), 1)

            s = 0
            if dts[-1] == latest_date:
                for f in reversed(zts):
                    if f:
                        s += 1
                    else:
                        break
                if bool(grp["is_zha"].iloc[-1]):
                    zha_latest.add(c6)
            streak_latest[c6] = s

        # 2. 对近 5 日涨停股归类主线，按 3 因子主线评分选出 Top 4 核心主线
        zt5_df = df[df["trade_date"].isin(last5_dates) & df["is_zt"]].copy()
        overrides = load_theme_overrides()
        cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})
        # 确保近 5 日涨停股都有缓存
        missing = [c for c in zt5_df["code6"].unique() if c not in cached_meta or "themes" not in cached_meta[c]]
        for c in missing[:60]:
            self.scanner.meta_cache.get_stock_meta(c)
        if missing:
            self.scanner.meta_cache.save()
            cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})

        # 与复盘模块 100% 对齐：按交易日调用 3 层精准归类引擎（人工纠偏 > 官方涨停原因 > 本色主题加权+浓度+游资分）
        def _build_cand_item(c6: str) -> dict:
            m = cached_meta.get(c6) or {}
            zt_r = str(m.get("zt_reason", "") or "")
            hits = _get_candidate_themes_with_hits(
                zt_r, m.get("concepts", []), "", themes=m.get("themes", [])
            )
            return {
                "code6": c6,
                "zt_reason": zt_r,
                "candidates": list(hits.keys()),
                "cand_hits": hits,
            }

        theme_by_row: dict[int, str] = {}
        for _, dgrp in zt5_df.groupby("trade_date", sort=False):
            idxs = dgrp.index.tolist()
            items = [_build_cand_item(str(c)) for c in dgrp["code6"].tolist()]
            assigned = _assign_themes_3tier(items, overrides=overrides)
            for idx, th in zip(idxs, assigned):
                theme_by_row[idx] = th

        zt5_df["theme"] = zt5_df.index.map(lambda i: theme_by_row.get(i, ""))
        valid5 = zt5_df[zt5_df["theme"].isin(STANDARD_THEMES)]
        tot5 = max(len(valid5), 1)
        late_dates = set(last5_dates[-2:])
        tot_late = max(int(valid5["trade_date"].isin(late_dates).sum()), 1)

        theme_rows = []
        theme_top_stocks: dict[str, list[str]] = {}
        for th, tgrp in valid5.groupby("theme"):
            share5 = len(tgrp) / tot5 * 100.0
            width_sc = min(share5 * 2.0, 45.0)
            act_days = int(tgrp["trade_date"].nunique())
            max_lbc = max((streak_latest.get(c, 1) for c in tgrp["code6"].unique()), default=1)
            persist_sc = min(act_days * 3.5, 15.0) + min(max_lbc * 3.0, 15.0)
            late_share = int(tgrp["trade_date"].isin(late_dates).sum()) / tot_late * 100.0
            mom_sc = min(late_share * 1.2, 25.0)
            total_sc = round(width_sc + persist_sc + mom_sc, 1)

            # 挑出该主线近 5 日连板最高、涨停最频繁的核心股
            uniq_c = list(dict.fromkeys(tgrp["code6"].tolist()))
            uniq_c.sort(key=lambda c: (streak_latest.get(c, 0), zt_cnt_15d.get(c, 0)), reverse=True)
            theme_top_stocks[th] = uniq_c[:10]
            rep_str = "、".join(
                f"{name_map.get(c, c)}({streak_latest.get(c, 0)}板)" if streak_latest.get(c, 0) > 0 else name_map.get(c, c)
                for c in uniq_c[:3]
            )
            theme_rows.append(
                {
                    "核心主线": th,
                    "来源": "📊 历史3因子",
                    "主线综合分": total_sc,
                    "近5日涨停数": len(tgrp),
                    "活跃天数": f"{act_days}/5天",
                    "当前最高板": max_lbc,
                    "前排核心": rep_str,
                }
            )

        theme_rows.sort(key=lambda x: x["主线综合分"], reverse=True)
        selected_rows = theme_rows[:top_themes]
        core_theme_names = [r["核心主线"] for r in selected_rows]

        # 2.5 自动并入最新「盘前策略」钦点的新主线（补齐老主线模型看不到周末/盘前突发利好的盲区）
        premarket_boost = _load_latest_premarket_boost()
        row_by_theme = {r["核心主线"]: r for r in theme_rows}
        boosted_new_themes: list[str] = []
        for p_th in premarket_boost.get("themes", []):
            if p_th not in core_theme_names and len(boosted_new_themes) < 2:
                boosted_new_themes.append(p_th)
                core_theme_names.append(p_th)
                if p_th in row_by_theme:
                    nr = dict(row_by_theme[p_th])
                    nr["来源"] = f"🌅 盘前策略并入({premarket_boost['date']})"
                    selected_rows.append(nr)
                else:
                    selected_rows.append(
                        {
                            "核心主线": p_th,
                            "来源": f"🌅 盘前策略并入({premarket_boost['date']})",
                            "主线综合分": 0.0,
                            "近5日涨停数": 0,
                            "活跃天数": "新催化",
                            "当前最高板": 0,
                            "前排核心": "盘前策略点名新主线",
                        }
                    )

        core_themes_df = pd.DataFrame(selected_rows)

        # 3. 收集核心主线内的活跃强股池（历史Top4 + 盘前策略新主线/点名锚定股 + 昨日炸板股）
        focus_pool: dict[str, dict] = {}
        for th in core_theme_names:
            for c6 in theme_top_stocks.get(th, []):
                if c6 not in focus_pool:
                    focus_pool[c6] = {
                        "code": c6,
                        "name": name_map.get(c6, c6),
                        "theme": th,
                        "prev_lbc": streak_latest.get(c6, 0),
                        "prev_is_zt": streak_latest.get(c6, 0) > 0,
                        "prev_is_zha": c6 in zha_latest,
                        "zt_15d": zt_cnt_15d.get(c6, 0),
                        "last_close": last_close_map.get(c6, 0.0),
                        "base_amt_wan": base_amt_wan_map.get(c6, 0.0),
                    }
        # 将盘前策略明确点名的核心锚定股也全部并入监控池（确保突发新主线标的不遗漏）
        pm_codes = [c for c in premarket_boost.get("stocks", []) if c not in focus_pool and c in name_map]
        if pm_codes:
            pm_items = [_build_cand_item(c) for c in pm_codes]
            pm_themes = _assign_themes_3tier(pm_items, overrides=overrides)
            for c6, th in zip(pm_codes, pm_themes):
                focus_pool[c6] = {
                    "code": c6,
                    "name": name_map.get(c6, c6),
                    "theme": th if th in STANDARD_THEMES else (premarket_boost["themes"][0] if premarket_boost["themes"] else "其他题材"),
                    "prev_lbc": streak_latest.get(c6, 0),
                    "prev_is_zt": streak_latest.get(c6, 0) > 0,
                    "prev_is_zha": c6 in zha_latest,
                    "zt_15d": zt_cnt_15d.get(c6, 0),
                    "last_close": last_close_map.get(c6, 0.0),
                    "base_amt_wan": base_amt_wan_map.get(c6, 0.0),
                }
        # 顺手把昨日炸板股（最容易出骗炮）也纳入排雷监控池
        zha_cands = [c for c in list(zha_latest)[:25] if c not in focus_pool]
        if zha_cands:
            zha_items = [_build_cand_item(c) for c in zha_cands]
            zha_themes = _assign_themes_3tier(zha_items, overrides=overrides)
            for c6, th in zip(zha_cands, zha_themes):
                if th in core_theme_names:
                    focus_pool[c6] = {
                        "code": c6,
                        "name": name_map.get(c6, c6),
                        "theme": th,
                        "prev_lbc": 0,
                        "prev_is_zt": False,
                        "prev_is_zha": True,
                        "zt_15d": zt_cnt_15d.get(c6, 0),
                        "last_close": last_close_map.get(c6, 0.0),
                        "base_amt_wan": base_amt_wan_map.get(c6, 0.0),
                    }

        # 4. 构建「看 A 做 B 联动监控组」
        # (a) 主线龙一/龙二组
        groups: list[dict] = []
        for th in core_theme_names:
            top3 = theme_top_stocks.get(th, [])[:3]
            if len(top3) >= 2:
                groups.append(
                    {
                        "group_name": f"【{th}】龙一龙二组",
                        "group_type": "主线龙头组",
                        "co_count": 3,
                        "members": [{"code": c, "name": name_map.get(c, c)} for c in top3],
                    }
                )

        # (b) 近 10 日同日涨停 >= 2 次的「同板块 / 近概念」强共生股对（严禁不同板块乱凑）
        zt10_df = df[df["trade_date"].isin(last10_dates) & df["is_zt"]].copy()
        zt10_by_day = zt10_df.groupby("trade_date")["code6"].apply(set).to_dict()

        # 为近 10 日涨停股统一计算标准主线与有效概念集合（剔除万金油泛标签）
        generic_concepts = {
            "融资融券", "深股通", "沪股通", "转融券标的", "富时罗素", "标普道琼斯A股",
            "MSCI概念", "国企改革", "央企国企改革", "地方国企改革", "专精特新",
            "一带一路", "西部大开发", "参股银行", "股权转让", "ST板块", "昨日涨停",
            "昨日连板", "昨日涨停_含一字", "微盘股", "超跌反弹", "高股息精选",
        }
        uniq10_codes = sorted(zt10_df["code6"].unique().tolist())
        # 复用第 4 层归类引擎拿到每只票的标准主线
        c10_items = [_build_cand_item(c) for c in uniq10_codes]
        c10_themes_list = _assign_themes_3tier(c10_items, overrides=overrides)
        code_theme_map: dict[str, str] = dict(zip(uniq10_codes, c10_themes_list))
        code_concept_map: dict[str, set[str]] = {}
        for c in uniq10_codes:
            m = cached_meta.get(c) or {}
            raw_cs = list(m.get("themes", [])) + list(m.get("concepts", [])[:10])
            code_concept_map[c] = {x for x in raw_cs if x and x not in generic_concepts}

        def _relation_label(a: str, b: str) -> str:
            ta, tb = code_theme_map.get(a, ""), code_theme_map.get(b, "")
            if ta and ta == tb and ta in STANDARD_THEMES:
                return f"同主线·{ta}"
            shared_c = code_concept_map.get(a, set()) & code_concept_map.get(b, set())
            if shared_c:
                # 优先取字数短且精准的共同概念
                pick = sorted(shared_c, key=len)[:2]
                return f"近概念·{'/'.join(pick)}"
            return ""

        co_cnt: dict[tuple[str, str], int] = defaultdict(int)
        for d in last10_dates:
            s_codes = sorted(zt10_by_day.get(d, set()))
            for i in range(len(s_codes)):
                for j in range(i + 1, len(s_codes)):
                    a, b = s_codes[i], s_codes[j]
                    if _relation_label(a, b):
                        co_cnt[(a, b)] += 1

        # 按「同主线优先 -> 共生次数 -> 活跃度」挑出最具辨识度的前 6 对同板块/近概念共生股
        top_pairs = sorted(
            [
                (
                    1 if _relation_label(a, b).startswith("同主线") else 0,
                    cnt,
                    a,
                    b,
                    _relation_label(a, b),
                )
                for (a, b), cnt in co_cnt.items()
                if cnt >= 2
            ],
            key=lambda x: (x[0], x[1], zt_cnt_15d.get(x[2], 0) + zt_cnt_15d.get(x[3], 0)),
            reverse=True,
        )[:6]
        for _, cnt, a, b, rel_lbl in top_pairs:
            groups.append(
                {
                    "group_name": f"[{rel_lbl}]({cnt}次同板)：{name_map.get(a, a)} ↔ {name_map.get(b, b)}",
                    "group_type": "强共生进攻" if cnt >= self.thresholds["strategy4_attack_co_zt"] else "共生避险",
                    "co_count": cnt,
                    "members": [
                        {"code": a, "name": name_map.get(a, a)},
                        {"code": b, "name": name_map.get(b, b)},
                    ],
                }
            )

        return {
            "latest_date": latest_date,
            "core_themes_df": core_themes_df,
            "core_theme_names": core_theme_names,
            "focus_pool": focus_pool,
            "look_a_do_b_groups": groups,
        }

    def run_live_scan(self, ctx: dict, auto_log: bool = True) -> dict:
        """基于实时批量快照执行策略 2（预期差抢筹）+ 策略 3（竞价骗炮排雷）+ 策略 4（看 A 做 B）."""
        if "error" in ctx:
            return ctx

        th_cfg = self.thresholds
        focus_pool: dict[str, dict] = ctx["focus_pool"]
        groups: list[dict] = ctx["look_a_do_b_groups"]

        # 收集所有待拉取快照的 6 位代码（一次批量请求，极省积分）
        all_codes = set(focus_pool.keys())
        for grp in groups:
            for m in grp["members"]:
                all_codes.add(m["code"])
        quotes = self.svc.fetch_live_quotes(sorted(all_codes))

        now_dt = datetime.now()
        today_str = now_dt.strftime("%Y-%m-%d")
        now_hhmm = now_dt.strftime("%H:%M")
        is_afternoon = (now_dt.hour >= 13)

        # 统计各主线当前已封板数与均涨跌幅（用于联合判定板块强弱，避免误杀强板块内的换手高开股）
        theme_zt_now: dict[str, int] = defaultdict(int)
        theme_pcts: dict[str, list[float]] = defaultdict(list)
        for c6, meta in focus_pool.items():
            q = quotes.get(c6, {})
            if q and q.get("now", 0) > 0:
                theme_pcts[meta["theme"]].append(float(q.get("pct_chg", 0.0)))
                if _is_live_zt(c6, q):
                    theme_zt_now[meta["theme"]] += 1
        theme_avg_pct: dict[str, float] = {
            th: (float(np.mean(vals)) if vals else 0.0) for th, vals in theme_pcts.items()
        }

        trap_rows = []
        opportunity_rows = []
        journal_batch = []

        for c6, meta in focus_pool.items():
            q = quotes.get(c6, {})
            if not q or q.get("now", 0) <= 0:
                continue

            open_chg = float(q.get("open_chg", 0.0))
            pct_chg = float(q.get("pct_chg", 0.0))
            now_p = float(q.get("now", 0.0))
            avg_p = float(q.get("average", 0.0))
            zangsu = float(q.get("zangsu", 0.0))
            buy_p = float(q.get("buy_pressure_pct", 50.0))
            amt_wan = float(q.get("amount", 0.0))
            if amt_wan > 1e6:
                amt_wan = amt_wan / 10000.0
            is_zt = _is_live_zt(c6, q)

            # ---------- 策略 3：量 + 板块 + 分时承接 三维联合排雷（不再单凭“高开未封死”误杀强板块承接股） ----------
            trap_reasons = []
            high_risk_flag = False
            base_amt_wan = float(meta.get("base_amt_wan", 0.0) or 0.0)
            sec_zt = theme_zt_now.get(meta["theme"], 0)
            sec_avg = theme_avg_pct.get(meta["theme"], 0.0)
            sector_is_weak = (sec_zt == 0) and (sec_avg < 1.5)
            drop_from_open = open_chg - pct_chg  # 较开盘回落幅度(%)
            below_avg_weak = (avg_p > 0 and now_p < avg_p * 0.992 and buy_p < 48.0)

            if open_chg >= 5.0 and (not is_zt):
                # 维度1：个股自适应“无量虚高开”（9:25~9:35，按基准日额动态红线判定）
                if amt_wan > 0 and base_amt_wan > 0 and now_hhmm <= "09:35":
                    if now_hhmm <= "09:30":
                        req_ratio = (
                            float(th_cfg.get("strategy3_zha_auction_ratio_min", 0.06))
                            if meta["prev_is_zha"]
                            else float(th_cfg.get("strategy3_auction_ratio_min", 0.03))
                        )
                    else:
                        req_ratio = float(th_cfg.get("strategy3_early5m_ratio_min", 0.08))
                    floor_wan = float(th_cfg.get("strategy3_floor_wan", 300.0))
                    dyn_min_wan = max(floor_wan, base_amt_wan * req_ratio)
                    actual_ratio = amt_wan / base_amt_wan * 100.0
                    if amt_wan < dyn_min_wan:
                        high_risk_flag = True
                        trap_reasons.append(
                            f"无量虚高开(现{amt_wan:.0f}万/占基准日额{actual_ratio:.1f}%<红线{dyn_min_wan:.0f}万)"
                        )

                # 维度2：逆板块孤立硬高开（昨未板/昨炸板高开>=5%，但所属主线弱：0封板且均涨<1.5%）
                if (not meta["prev_is_zt"]) and sector_is_weak:
                    high_risk_flag = True
                    st_lbl = "昨炸板" if meta["prev_is_zha"] else "昨未板"
                    trap_reasons.append(
                        f"{st_lbl}逆板块高开{open_chg:+.1f}%(板块0板/均涨{sec_avg:+.1f}%)"
                    )

                # 维度3：高开砸盘失守（较开盘已回落>=2.5%，或跌破分时均线且主动买盘<48%）
                if drop_from_open >= 2.5 or below_avg_weak:
                    high_risk_flag = True
                    trap_reasons.append(
                        f"高开砸盘兑现(开{open_chg:+.1f}%→现{pct_chg:+.1f}%,回落{drop_from_open:.1f}%)"
                    )

                # 维度4：连板高位爆量兑现（昨涨停高开>=5%且成交>=1.8x基准日额仍封不住、买盘<55%）
                blowout_ratio = float(th_cfg.get("strategy3_zt_blowout_ratio", 1.8))
                if meta["prev_is_zt"] and base_amt_wan > 0 and amt_wan >= base_amt_wan * blowout_ratio and buy_p < 55.0:
                    trap_reasons.append(
                        f"高位爆量兑现(已成交{amt_wan/base_amt_wan:.1f}倍基准日额未封板,历史大面率54%)"
                    )

                # 维度5：连板高开透支 + 板块无撑腰（昨涨停高开>=7.5%且板块偏弱）
                if meta["prev_is_zt"] and open_chg >= th_cfg["strategy3_zt_overheat_open"] and sector_is_weak:
                    trap_reasons.append(
                        f"连板高开{open_chg:+.1f}%透支且板块偏弱(0板)"
                    )

            if trap_reasons:
                trap_rows.append(
                    {
                        "排雷级别": "☠️ 高危骗炮" if high_risk_flag else "⚠️ 防兑现",
                        "代码": c6,
                        "名称": meta["name"],
                        "所属主线": meta["theme"],
                        "板块状态": f"{sec_zt}板/均{sec_avg:+.1f}%",
                        "开盘(%)": open_chg,
                        "现价": now_p,
                        "涨幅(%)": pct_chg,
                        "主动买(%)": buy_p,
                        "排雷原因": "；".join(trap_reasons),
                    }
                )
                journal_batch.append(
                    {
                        "date": today_str,
                        "time": now_hhmm,
                        "signal_type": "☠️ 疑似骗炮排雷",
                        "code": c6,
                        "name": meta["name"],
                        "theme": meta["theme"],
                        "trigger_price": now_p,
                        "detail": "；".join(trap_reasons),
                    }
                )
                continue  # 触发骗炮红灯的直接剔除，绝不进抢筹机会池

            # ---------- 策略 2：预期差小高开抢筹信号（非涨停、开盘在黄金甜区 [-1%, +5.5%]） ----------
            if (
                (not is_zt)
                and (th_cfg["strategy2_open_min_pct"] <= open_chg <= th_cfg["strategy2_open_max_pct"])
                and (pct_chg > open_chg)  # 开盘后走强
                and (now_p >= avg_p * 0.995 if avg_p > 0 else True)
                and (buy_p >= th_cfg["strategy2_min_buy_pressure"] or zangsu >= th_cfg["strategy2_min_zangsu"])
            ):
                sec_zt_cnt = theme_zt_now.get(meta["theme"], 0)
                score = 60.0 + min(sec_zt_cnt * 8.0, 20.0) + max(0.0, (buy_p - 55.0) * 0.6) + max(0.0, zangsu * 4.0)
                if 2.0 <= open_chg <= 5.5:
                    score += 6.0  # 命中高封板黄金甜区
                score = round(min(score, 100.0), 1)
                tag = "🛡️ 下午仅观望" if is_afternoon else ("🚀 预期差抢筹" if sec_zt_cnt >= 1 else "🟡 自主走强观察")
                opportunity_rows.append(
                    {
                        "信号": tag,
                        "综合分": score,
                        "代码": c6,
                        "名称": meta["name"],
                        "所属主线": meta["theme"],
                        "主线已板": f"{sec_zt_cnt}家",
                        "开盘(%)": open_chg,
                        "现价": now_p,
                        "涨幅(%)": pct_chg,
                        "均价": avg_p,
                        "涨速(%)": zangsu,
                        "主动买(%)": buy_p,
                    }
                )
                if not is_afternoon and sec_zt_cnt >= 1:
                    journal_batch.append(
                        {
                            "date": today_str,
                            "time": now_hhmm,
                            "signal_type": "🚀 预期差抢筹",
                            "code": c6,
                            "name": meta["name"],
                            "theme": meta["theme"],
                            "trigger_price": now_p,
                            "detail": f"开盘{open_chg:+.1f}%/现{pct_chg:+.1f}%/买盘{buy_p:.0f}%/主线已板{sec_zt_cnt}家",
                        }
                    )

        # ---------- 策略 4：看 A 做 B 实时联动监控 ----------
        link_rows = []
        for grp in groups:
            mems = grp["members"]
            m_states = []
            for m in mems:
                c6 = m["code"]
                q = quotes.get(c6, {})
                is_zt = _is_live_zt(c6, q)
                m_states.append(
                    {
                        "code": c6,
                        "name": m["name"],
                        "now": q.get("now", 0.0),
                        "pct": q.get("pct_chg", 0.0),
                        "buy_p": q.get("buy_pressure_pct", 50.0),
                        "is_zt": is_zt,
                    }
                )
            if not m_states:
                continue

            # 找出组内最强龙头 A 与其余联动股 B
            m_states.sort(key=lambda x: (x["is_zt"], x["pct"]), reverse=True)
            leader = m_states[0]
            followers = m_states[1:]
            worst = min(m_states, key=lambda x: x["pct"])

            hint = "⚪ 组内平稳观察"
            if leader["is_zt"] and any(1.0 <= f["pct"] <= 6.5 and f["buy_p"] >= 55.0 for f in followers):
                target_b = next(f for f in followers if 1.0 <= f["pct"] <= 6.5 and f["buy_p"] >= 55.0)
                hint = f"🟢 看A做B：{leader['name']}已封板，盯 {target_b['name']}({target_b['pct']:+.1f}%) 承接低吸"
                if not is_afternoon:
                    journal_batch.append(
                        {
                            "date": today_str,
                            "time": now_hhmm,
                            "signal_type": "🟢 看A做B进攻",
                            "code": target_b["code"],
                            "name": target_b["name"],
                            "theme": grp["group_name"],
                            "trigger_price": target_b["now"],
                            "detail": f"大哥{leader['name']}封板带动",
                        }
                    )
            elif worst["pct"] <= -3.5:
                hint = f"🔴 避险预警：{worst['name']}大跌({worst['pct']:+.1f}%)，组内冲高警惕补跌/做T高抛"
            elif leader["is_zt"]:
                hint = f"🔥 龙一 {leader['name']} 稳封，留意组内分歧回踩"

            members_str = " ｜ ".join(
                f"{x['name']}(涨停)" if x["is_zt"] else f"{x['name']}({x['pct']:+.1f}%)"
                for x in m_states
            )
            link_rows.append(
                {
                    "联动组": grp["group_name"],
                    "类型": grp["group_type"],
                    "组内实时表现": members_str,
                    "看A做B实时提示": hint,
                }
            )

        if auto_log and journal_batch:
            append_signal_journal(journal_batch)

        # ---------- 战线 1 高质量实时盯盘候选池（自动排除已排雷标的，汇集主线前排+盘前锚定+预期差抢筹） ----------
        trapped_codes = {r["代码"] for r in trap_rows}
        opp_codes = {r["代码"] for r in opportunity_rows}
        pre_boost = _load_latest_premarket_boost()
        pre_stock_set = set(pre_boost.get("stocks", []))

        b1_rows = []
        for c6, meta in focus_pool.items():
            if c6 in trapped_codes:
                continue
            q = quotes.get(c6, {})
            if not q or q.get("now", 0) <= 0:
                continue
            open_chg = float(q.get("open_chg", 0.0))
            pct_chg = float(q.get("pct_chg", 0.0))
            now_p = float(q.get("now", 0.0))
            avg_p = float(q.get("average", 0.0))
            buy_p = float(q.get("buy_pressure_pct", 50.0))
            is_zt = _is_live_zt(c6, q)
            sec_zt = theme_zt_now.get(meta["theme"], 0)
            sec_avg = theme_avg_pct.get(meta["theme"], 0.0)

            # 只保留高质量标的：板块有撑腰 或 盘前点名 或 命中预期差 或 盘中走强站稳均价
            is_holding = (avg_p <= 0) or (now_p >= avg_p * 0.992)
            if not (is_zt or c6 in opp_codes or c6 in pre_stock_set or (sec_zt >= 1 and pct_chg >= 0 and is_holding)):
                continue

            tags = []
            q_score = 52.0
            if c6 in opp_codes:
                tags.append("🚀预期差抢筹")
                q_score += 18.0
            if c6 in pre_stock_set:
                tags.append("🌅盘前锚定")
                q_score += 10.0
            if meta["prev_lbc"] >= 2:
                tags.append(f"🔥{meta['prev_lbc']}板高标")
                q_score += min(meta["prev_lbc"] * 4.0, 12.0)
            elif meta["prev_is_zt"]:
                tags.append("昨涨停")
                q_score += 5.0
            if sec_zt >= 2:
                q_score += 10.0
            elif sec_zt == 1:
                q_score += 5.0
            if is_zt:
                tags.append("已封板")
                q_score += 12.0
            elif is_holding and pct_chg > open_chg:
                q_score += 8.0
            if buy_p >= 56.0:
                q_score += min((buy_p - 55.0) * 0.5, 8.0)
            if pct_chg < -2.0:
                q_score -= 12.0
            q_score = round(max(0.0, min(q_score, 100.0)), 1)

            if is_zt:
                level = "🔥 龙头封板(看联动)"
                hint = f"已封死，关注同主线({meta['theme']})低位补涨/分歧回踩"
            elif q_score >= 78.0:
                level = "🟢 高质量重点盯盘"
                hint = "主线强+承接稳，回踩分时均价不破可关注半路/低吸"
            elif q_score >= 65.0:
                level = "🟡 分歧承接观察"
                hint = "观察能否放量站稳均价线及板块前排带动"
            else:
                level = "⚪ 弱势跟踪"
                hint = "暂不主动出手，等板块二次回流确认"

            b1_rows.append(
                {
                    "实战评级": level,
                    "质量分": q_score,
                    "代码": c6,
                    "名称": meta["name"],
                    "所属主线": meta["theme"],
                    "信号标签": " / ".join(tags) if tags else "主线活跃",
                    "现价": now_p,
                    "开盘(%)": open_chg,
                    "涨跌幅(%)": pct_chg,
                    "主动买(%)": buy_p,
                    "板块状态": f"{sec_zt}板/均{sec_avg:+.1f}%",
                    "实时操作提示": hint,
                }
            )

        b1_df = pd.DataFrame(b1_rows)
        if not b1_df.empty:
            b1_df = b1_df.sort_values(["质量分", "涨跌幅(%)"], ascending=[False, False]).head(25).reset_index(drop=True)

        opp_df = pd.DataFrame(opportunity_rows)
        if not opp_df.empty:
            opp_df = opp_df.sort_values("综合分", ascending=False).reset_index(drop=True)
        trap_df = pd.DataFrame(trap_rows)
        if not trap_df.empty:
            trap_df = trap_df.sort_values("开盘(%)", ascending=False).reset_index(drop=True)

        return {
            "scan_time": now_hhmm,
            "is_afternoon": is_afternoon,
            "core_themes_df": ctx["core_themes_df"],
            "battle1_picks_df": b1_df,
            "opportunity_df": opp_df,
            "trap_df": trap_df,
            "link_df": pd.DataFrame(link_rows),
        }

    def evaluate_premarket_vector_anchors(self) -> dict:
        """需求 1：基于最新盘前策略，用 4 维加权欧氏向量距离法实时评估板块与个股到理想锚定点的差距.

        4 维归一化表现向量 X = (x1_价格强度, x2_时间节奏, x3_梯队数量, x4_承接质量) vs 目标锚定点 T = (1, 1, 1, 1):
        加权距离 D = sqrt(w1*(1-x1)^2 + w2*(1-x2)^2 + w3*(1-x3)^2 + w4*(1-x4)^2)，预期贴合度 = (1 - D) * 100%。
        """
        reviews = load_guru_reviews()
        pre_rec = next((r for r in reviews if r.get("category") == "盘前策略"), None)
        if not pre_rec:
            return {"error": "暂无「盘前策略」记录，请先在「每日高手复盘拆解」存入盘前策略。"}

        all_stocks = self.scanner.meta_cache.get_all_non_st_stocks()
        name_to_code: dict[str, str] = {}
        for c6, nm in all_stocks.items():
            clean = nm.replace(" ", "").replace("Ａ", "A").replace("Ｂ", "B")
            name_to_code[clean] = (c6, nm.replace(" ", ""))
            if clean.endswith("A") and len(clean) >= 4:
                name_to_code[clean[:-1]] = (c6, nm.replace(" ", ""))

        # 解析盘前策略中每个板块的点名标的 + 锚定时间窗 + 目标晋级数
        breakdown = pre_rec.get("sector_breakdown") or []
        sector_specs = []
        all_codes: set[str] = set()

        for item in breakdown:
            sec_name = str(item.get("板块", "")).strip()
            core_txt = str(item.get("点名核心标的", "")).strip()
            cond_txt = str(item.get("明日锚定与操作要点", "")).strip()
            if not sec_name or not core_txt:
                continue

            # 匹配该板块点名的真实 6 位代码
            matched = []
            seen_c = set()
            for nm_key, (c6, real_nm) in name_to_code.items():
                if len(nm_key) >= 3 and nm_key in core_txt and c6 not in seen_c:
                    seen_c.add(c6)
                    matched.append({"code": c6, "name": real_nm})
                    all_codes.add(c6)
            if not matched:
                continue

            # 提取目标时间窗口（如 10分钟 / 15分钟 / 20分钟 / 30分钟）与目标晋级数
            m_min = re.search(r"(\d+)\s*分钟", cond_txt)
            target_mins = int(m_min.group(1)) if m_min else (30 if "半小时" in cond_txt else 20)
            m_cnt = re.search(r"(\d+)\s*(?:[-~到]\s*\d+\s*)?(?:个|只).{0,6}(?:晋级|涨停|反包|一字|秒板)", cond_txt)
            if m_cnt:
                target_cnt = max(1, int(m_cnt.group(1)))
            elif "全部" in cond_txt or "都要" in cond_txt:
                target_cnt = len(matched)
            else:
                target_cnt = max(1, min(2, len(matched)))

            sector_specs.append(
                {
                    "sector": sec_name,
                    "members": matched,
                    "target_mins": target_mins,
                    "target_cnt": target_cnt,
                    "cond_txt": cond_txt,
                }
            )

        # 也补充盘前策略顶层 stocks 列表
        for s in pre_rec.get("stocks", []):
            c6 = str(s.get("code", "")).strip()
            if c6:
                all_codes.add(c6)

        if not all_codes:
            return {"error": "最新盘前策略中未识别到有效 A 股标的。"}

        quotes = self.svc.fetch_live_quotes(sorted(all_codes))
        now_dt = datetime.now()
        # 计算距 09:30 开盘的已过去分钟数（用于评估时间节奏 x2）
        mins_since_open = max(0, (now_dt.hour - 9) * 60 + (now_dt.minute - 30))

        def _signal_from_fit(fit_pct: float) -> str:
            if fit_pct >= 85.0:
                return "🔥 强达标/超预期"
            if fit_pct >= 65.0:
                return "🟢 临门一脚·重点观察"
            if fit_pct >= 45.0:
                return "🟡 分歧观望"
            return "🧊 不及预期·放弃"

        sector_rows = []
        stock_rows = []
        seen_stock_codes = set()

        # 权重：价格强度 0.35 + 梯队数量 0.30 + 承接质量 0.25 + 时间节奏 0.10
        w_sec = (0.35, 0.10, 0.30, 0.25)
        w_stk = (0.45, 0.15, 0.40)  # 单股：价格达成 0.45 + 时间节奏 0.15 + 承接质量 0.40

        for spec in sector_specs:
            mems = spec["members"]
            t_mins = spec["target_mins"]
            t_cnt = spec["target_cnt"]

            zt_cnt = 0
            strong_cnt = 0
            price_scores = []
            hold_scores = []
            perf_parts = []

            for m in mems:
                c6, nm = m["code"], m["name"]
                q = quotes.get(c6, {})
                if not q or q.get("now", 0) <= 0:
                    continue
                lim_th = 19.5 if c6.startswith(("30", "68")) else 9.7
                pct = float(q.get("pct_chg", 0.0))
                open_chg = float(q.get("open_chg", 0.0))
                now_p = float(q.get("now", 0.0))
                avg_p = float(q.get("average", 0.0))
                buy_p = float(q.get("buy_pressure_pct", 50.0))
                is_zt = _is_live_zt(c6, q)

                if is_zt:
                    zt_cnt += 1
                    perf_parts.append(f"{nm}(板)")
                else:
                    if pct >= lim_th * 0.6:
                        strong_cnt += 1
                    perf_parts.append(f"{nm}({pct:+.1f}%)")

                # x1: 单股价格达成度 [0, 1]
                x1 = 1.0 if is_zt else float(np.clip(pct / lim_th, 0.0, 0.95))
                # x2: 单股时间节奏达成度 [0.2, 1.0]
                if is_zt:
                    x2 = 1.0
                elif mins_since_open <= t_mins:
                    x2 = 0.85
                else:
                    x2 = float(np.clip(1.0 - (mins_since_open - t_mins) / 120.0 * 0.5, 0.25, 0.85))
                # x4: 承接质量（站稳均价 + 主动买盘 + 未高开大砸盘）
                drop_open = max(0.0, open_chg - pct)
                avg_ok = 1.0 if (avg_p <= 0 or now_p >= avg_p * 0.995) else 0.45
                buy_norm = float(np.clip((buy_p - 35.0) / 30.0, 0.0, 1.0))
                trap_pen = float(np.clip(drop_open / 8.0, 0.0, 0.6))
                x4 = 1.0 if is_zt else float(np.clip(0.5 * avg_ok + 0.5 * buy_norm - trap_pen, 0.0, 1.0))

                price_scores.append(x1)
                hold_scores.append(x4)

                # 单股向量距离
                if c6 not in seen_stock_codes:
                    seen_stock_codes.add(c6)
                    d_stk = float(
                        np.sqrt(
                            w_stk[0] * (1.0 - x1) ** 2
                            + w_stk[1] * (1.0 - x2) ** 2
                            + w_stk[2] * (1.0 - x4) ** 2
                        )
                    )
                    fit_stk = round((1.0 - d_stk) * 100.0, 1)
                    stock_rows.append(
                        {
                            "观察信号": _signal_from_fit(fit_stk),
                            "预期贴合度(%)": fit_stk,
                            "向量距离D": round(d_stk, 3),
                            "代码": c6,
                            "名称": nm,
                            "盘前板块": spec["sector"],
                            "开盘(%)": open_chg,
                            "现涨(%)": pct,
                            "主动买(%)": buy_p,
                            "盘前锚定要求": spec["cond_txt"][:42],
                        }
                    )

            if not price_scores:
                continue

            # 板块 4 维向量：取前排 target_cnt 只的均值更能反映核心梯队是否达标
            top_p = sorted(price_scores, reverse=True)[:t_cnt]
            sec_x1 = float(np.mean(top_p))
            sec_x3 = float(np.clip((zt_cnt + 0.5 * strong_cnt) / max(t_cnt, 1), 0.0, 1.0))
            sec_x4 = float(np.mean(sorted(hold_scores, reverse=True)[:t_cnt]))
            if zt_cnt >= t_cnt:
                sec_x2 = 1.0
            elif mins_since_open <= t_mins:
                sec_x2 = 0.85
            else:
                sec_x2 = float(np.clip(1.0 - (mins_since_open - t_mins) / 120.0 * 0.5, 0.25, 0.85))

            d_sec = float(
                np.sqrt(
                    w_sec[0] * (1.0 - sec_x1) ** 2
                    + w_sec[1] * (1.0 - sec_x2) ** 2
                    + w_sec[2] * (1.0 - sec_x3) ** 2
                    + w_sec[3] * (1.0 - sec_x4) ** 2
                )
            )
            fit_sec = round((1.0 - d_sec) * 100.0, 1)
            sector_rows.append(
                {
                    "观察信号": _signal_from_fit(fit_sec),
                    "预期贴合度(%)": fit_sec,
                    "向量距离D": round(d_sec, 3),
                    "盘前锚定板块": spec["sector"],
                    "目标晋级": f"{t_cnt}只/{t_mins}分",
                    "当前达成": f"{zt_cnt}板 + {strong_cnt}冲高",
                    "核心股实时表现": " ｜ ".join(perf_parts[:5]),
                }
            )

        sec_df = pd.DataFrame(sector_rows)
        if not sec_df.empty:
            sec_df = sec_df.sort_values("预期贴合度(%)", ascending=False).reset_index(drop=True)
        stk_df = pd.DataFrame(stock_rows)
        if not stk_df.empty:
            stk_df = stk_df.sort_values("预期贴合度(%)", ascending=False).reset_index(drop=True)

        return {
            "strategy_title": pre_rec.get("title", ""),
            "strategy_date": pre_rec.get("review_date", ""),
            "sector_df": sec_df,
            "stock_df": stk_df,
        }

    def scan_tomorrow_swing_picks(
        self,
        top_n: int = 25,
        auto_sync_watch_plan: bool = True,
    ) -> dict:
        """需求 2：全市场非 ST A 股扫描明日观察标的（37万行历史回测标定参数）+ 自动生成买卖计划并同步至每日观察池.

        两套正期望选股子模型：
        - 模型 A（N字缩量回踩）：近15日>=2涨停 + 缩量<=50% + 回踩MA10(±3.5%) + 站稳MA20 + 收阳/长下影止跌；
        - 模型 B（断板缩量企稳）：近12日最高连板>=2 + 距近10日高点回撤8%~20% + 缩量<=55% + 站稳MA20(98%) + 振幅收窄(-3.5%~+3.5%)。
        """
        if not self.scanner.is_lake_ready():
            return {"error": "本地全市场数据湖尚未就绪"}

        df = self.scanner.load_all_recent_bars(lookback_calendar_days=45)
        if df.empty:
            return {"error": "本地数据湖暂无日线"}

        df = df.sort_values(["code6", "trade_date"]).reset_index(drop=True)
        latest_date = df["trade_date"].max()

        # 获取当前核心主线（用于主线加权排序）
        ctx = self.build_context_from_lake(top_themes=4)
        core_themes = set(ctx.get("core_theme_names", [])) if "error" not in ctx else set()

        picks_raw = []
        for c6, grp in df.groupby("code6", sort=False):
            if len(grp) < 20 or grp["trade_date"].iloc[-1] != latest_date:
                continue
            closes = grp["close"].to_numpy(dtype=float)
            opens = grp["open"].to_numpy(dtype=float)
            highs = grp["high"].to_numpy(dtype=float)
            lows = grp["low"].to_numpy(dtype=float)
            amts = grp["amount"].to_numpy(dtype=float)
            pcts = grp["pct_chg"].to_numpy(dtype=float)
            zts = grp["is_zt"].to_numpy(dtype=bool)

            # 排除当日已涨停或跌停
            if zts[-1] or pcts[-1] <= -8.0:
                continue

            zt_15 = int(zts[-15:].sum())
            if zt_15 < 2:
                continue

            # 近 12 日最大连板数
            max_lbc12 = 0
            cur_s = 0
            for f in zts[-12:]:
                cur_s = cur_s + 1 if f else 0
                if cur_s > max_lbc12:
                    max_lbc12 = cur_s

            c_now = float(closes[-1])
            o_now = float(opens[-1])
            l_now = float(lows[-1])
            h_now = float(highs[-1])
            pct_now = float(pcts[-1])
            ma5 = float(np.mean(closes[-5:]))
            ma10 = float(np.mean(closes[-10:]))
            ma20 = float(np.mean(closes[-20:]))
            max_amt10 = float(np.max(amts[-10:]))
            max_high10 = float(np.max(highs[-10:]))
            if max_amt10 <= 0 or max_high10 <= 0 or ma20 <= 0:
                continue

            vol_shrink = float(amts[-1] / max_amt10)
            dd10 = (c_now / max_high10 - 1.0) * 100.0
            dist_ma10 = (c_now / ma10 - 1.0) * 100.0
            is_yang = c_now >= o_now
            lower_shadow = (min(o_now, c_now) - l_now) / c_now * 100.0

            # 模型 B（断板缩量企稳，优先判定，历史日内胜率 53.8% / 冲高>=3%率 45.3%）
            hit_b = (
                (max_lbc12 >= 2)
                and (-20.0 <= dd10 <= -8.0)
                and (vol_shrink <= 0.55)
                and (c_now >= ma20 * 0.98)
                and (-3.5 <= pct_now <= 3.5)
            )
            # 模型 A（N字缩量回踩，历史冲高>=3%率 40.7%）
            hit_a = (
                (zt_15 >= 2)
                and (vol_shrink <= 0.50)
                and (abs(dist_ma10) <= 3.5)
                and (c_now >= ma20)
                and (is_yang or lower_shadow >= 1.5)
            )

            if not (hit_a or hit_b):
                continue

            if hit_a and hit_b:
                pattern = "🌟 双模型共振(回踩+企稳)"
                base_score = 84.0
            elif hit_b:
                pattern = "🧲 模型B·断板缩量企稳"
                base_score = 78.0
            else:
                pattern = "📈 模型A·N字缩量回踩"
                base_score = 74.0

            # 自动计算明日结构化买卖计划价位
            if hit_b:
                buy_low = round(max(l_now, c_now * 0.975), 2)
                buy_high = round(c_now * 1.02, 2)
                stop_loss = round(l_now * 0.98, 2)
                take_profit = round(min(max_high10 * 0.98, c_now * 1.08), 2)
                buy_cond = f"明平/小低开(-3%~+2%)不破{l_now:.2f}，分时站稳均价+主线助攻低吸"
                sell_cond = f"有效跌破{stop_loss:.2f}止损；反抽{take_profit:.2f}遇阻先止盈一半，封板格局"
            else:
                buy_low = round(min(ma10, c_now * 0.985), 2)
                buy_high = round(max(h_now, c_now * 1.03), 2)
                stop_loss = round(min(ma10 * 0.975, l_now * 0.975), 2)
                take_profit = round(max(max_high10, c_now * 1.07), 2)
                buy_cond = f"明开盘-2%~+3%，回踩MA10({ma10:.2f})不破翻红或放量突破{h_now:.2f}半路"
                sell_cond = f"收盘破{stop_loss:.2f}止损；冲高{take_profit:.2f}封不住板分批高抛"

            score = base_score + min(zt_15 * 2.5, 10.0) + max(0.0, (0.55 - vol_shrink) * 15.0)
            picks_raw.append(
                {
                    "code": c6,
                    "name": str(grp["name"].iloc[-1]),
                    "pattern": pattern,
                    "zt_15": zt_15,
                    "max_lbc12": max_lbc12,
                    "close": round(c_now, 2),
                    "pct_chg": round(pct_now, 2),
                    "vol_shrink_pct": round(vol_shrink * 100.0, 1),
                    "dd10_pct": round(dd10, 1),
                    "ma10": round(ma10, 2),
                    "buy_low": buy_low,
                    "buy_high": buy_high,
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                    "buy_cond": buy_cond,
                    "sell_cond": sell_cond,
                    "score": round(score, 1),
                }
            )

        if not picks_raw:
            return {"latest_date": latest_date, "picks_df": pd.DataFrame(), "synced_count": 0}

        # 统一走 4 层主线归类引擎（大神复盘第一顺位）给每只选股打板块标签，并对核心主线加权
        cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})
        missing = [p["code"] for p in picks_raw if p["code"] not in cached_meta or "themes" not in cached_meta[p["code"]]]
        for c in missing[:50]:
            self.scanner.meta_cache.get_stock_meta(c)
        if missing:
            self.scanner.meta_cache.save()
            cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})

        overrides = load_theme_overrides()
        c_items = []
        for p in picks_raw:
            m = cached_meta.get(p["code"]) or {}
            zt_r = str(m.get("zt_reason", "") or "")
            hits = _get_candidate_themes_with_hits(zt_r, m.get("concepts", []), "", themes=m.get("themes", []))
            c_items.append({"code6": p["code"], "zt_reason": zt_r, "candidates": list(hits.keys()), "cand_hits": hits})

        assigned_themes = _assign_themes_3tier(c_items, overrides=overrides)
        for p, th in zip(picks_raw, assigned_themes):
            p["theme"] = th if th in STANDARD_THEMES else (th or "其他题材")
            if p["theme"] in core_themes:
                p["score"] = round(min(p["score"] + 8.0, 100.0), 1)
                p["is_core_theme"] = "🔥 核心主线"
            else:
                p["is_core_theme"] = "全市场轮动"

        picks_raw.sort(key=lambda x: x["score"], reverse=True)
        selected = picks_raw[:top_n]

        synced_count = 0
        if auto_sync_watch_plan and selected:
            # 自动加载到每日观察池（保留用户手动添加的标的，替换旧的自动选股批次，保持幂等整洁）
            existing_plan = load_watch_plan()
            if existing_plan is None:
                existing_plan = DailyWatchPlan(
                    plan_date=latest_date,
                    strategy_name="全市场强股回踩/断板企稳(模型A+B)",
                    sectors=[],
                    stocks=[],
                )
            manual_items = [
                x for x in existing_plan.stocks if not str(x.reason or "").startswith("[自动选股]")
            ]
            manual_codes = {str(x.symbol).strip() for x in manual_items}
            auto_items: list[StockWatchItem] = []
            for p in selected:
                if p["code"] in manual_codes:
                    continue
                auto_items.append(
                    StockWatchItem(
                        symbol=p["code"],
                        name=p["name"],
                        sector=p["theme"],
                        base_score=float(p["score"]),
                        last_close=float(p["close"]),
                        buy_low=float(p["buy_low"]),
                        buy_high=float(p["buy_high"]),
                        stop_loss=float(p["stop_loss"]),
                        take_profit=float(p["take_profit"]),
                        reason=(
                            f"[自动选股] {p['pattern']}（近15日{p['zt_15']}板/缩量{p['vol_shrink_pct']:.0f}%/回撤{p['dd10_pct']:.1f}%）"
                            f"｜{p['buy_cond']}"
                        ),
                        sell_plan=p["sell_cond"],
                        enabled=True,
                    )
                )
            existing_plan.plan_date = latest_date
            existing_plan.stocks = manual_items + auto_items
            save_watch_plan(existing_plan)
            synced_count = len(auto_items)

        out_rows = [
            {
                "评分": p["score"],
                "选股模型": p["pattern"],
                "所属板块": p["theme"],
                "主线属性": p["is_core_theme"],
                "代码": p["code"],
                "名称": p["name"],
                "现价": p["close"],
                "今日(%)": p["pct_chg"],
                "近15日板数": p["zt_15"],
                "缩量比(%)": p["vol_shrink_pct"],
                "距高点(%)": p["dd10_pct"],
                "买入区间": f"{p['buy_low']}~{p['buy_high']}",
                "止损价": p["stop_loss"],
                "止盈价": p["take_profit"],
                "明日买入条件": p["buy_cond"],
                "卖出/风控条件": p["sell_cond"],
            }
            for p in selected
        ]
        return {
            "latest_date": latest_date,
            "picks_df": pd.DataFrame(out_rows),
            "synced_count": synced_count,
        }

    def scan_three_regime_pools(
        self,
        top_n_each: int = 8,
        with_live_quotes: bool = True,
    ) -> dict:
        """三方向随机应变选股池（盘中根据大盘强/平/弱随时切换，严格按第一主线去重）：
        - 方向 A（🔥 大盘强·进攻池）：当前最强主线内，近1月连板/强股缩量回踩止跌 + 未启动低位多头；
        - 方向 B（🌤️ 大盘中性·回调修复池）：近几日充分回调的老主线内，放量突破->缩量回踩->止跌信号；
        - 方向 C（🛡️ 大盘弱·逆指数防御池）：大消费/海南/医药等逆指数方向内，强股缩量回踩止跌(含强首板如安记食品)或多头沿5日线蓄势。
        """
        if not self.scanner.is_lake_ready():
            return {"error": "本地全市场数据湖尚未就绪"}

        df = self.scanner.load_all_recent_bars(lookback_calendar_days=50)
        if df.empty:
            return {"error": "本地数据湖暂无日线"}

        df = df.sort_values(["code6", "trade_date"]).reset_index(drop=True)
        latest_date = df["trade_date"].max()

        # 动态划分三大方向板块（覆盖全部 16 大标准主线，零写死白名单、零思维定式）
        ctx = self.build_context_from_lake(top_themes=6)
        core_df = ctx.get("core_themes_df", pd.DataFrame()) if "error" not in ctx else pd.DataFrame()

        # 1) 方向 A（进攻）：取当下 3 因子主线综合分排名前 2 的最强主线
        attack_themes: set[str] = set()
        if not core_df.empty:
            for th in core_df["核心主线"].tolist():
                if th in STANDARD_THEMES and len(attack_themes) < 2:
                    attack_themes.add(th)
        if not attack_themes:
            attack_themes = set(STANDARD_THEMES[:2])

        # 2) 方向 C（逆指数防御）：用近 20 日真实全市场日线计算每条主线的「指数相关性 corr20」与「大盘下跌日超额收益 down_alpha」
        last20_dates = sorted(df["trade_date"].unique())[-20:]
        df20 = df[df["trade_date"].isin(last20_dates)].copy()
        mkt_daily = df20.groupby("trade_date")["pct_chg"].mean()
        down_days = mkt_daily[mkt_daily < -0.3].index

        cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})
        overrides = load_theme_overrides()
        guru_map = load_guru_theme_tags()
        rules_dict = dict(THEME_MERGE_RULES)

        # 快速给全市场近20日有元数据的股票映射到 16 大主线，计算各主线日收益曲线
        code_to_th20: dict[str, str] = {}
        for c6 in df20["code6"].unique():
            if c6 in overrides:
                code_to_th20[c6] = overrides[c6]
            elif c6 in guru_map:
                code_to_th20[c6] = guru_map[c6]
            else:
                m = cached_meta.get(c6)
                if m:
                    txt = " ".join(list(m.get("themes", [])) + list(m.get("concepts", [])[:6]))
                    for th_nm, kws in THEME_MERGE_RULES:
                        if any(k in txt for k in kws):
                            code_to_th20[c6] = th_nm
                            break

        df20["th20"] = df20["code6"].map(code_to_th20)
        th_daily = (
            df20[df20["th20"].isin(STANDARD_THEMES)]
            .groupby(["trade_date", "th20"])["pct_chg"]
            .mean()
            .unstack("th20")
        )

        defense_metrics: list[tuple[float, str, float, float]] = []
        for th in STANDARD_THEMES:
            if th in attack_themes:
                continue
            if th in th_daily.columns and th_daily[th].dropna().shape[0] >= 10:
                s = th_daily[th].reindex(mkt_daily.index).dropna()
                m_aligned = mkt_daily.reindex(s.index)
                corr20 = float(s.corr(m_aligned)) if len(s) >= 5 else 0.8
                if np.isnan(corr20):
                    corr20 = 0.8
                dd_s = s.reindex(down_days).dropna()
                dd_m = mkt_daily.reindex(dd_s.index)
                down_alpha = float((dd_s - dd_m).mean()) if len(dd_s) >= 1 else 0.0
                # 越抗跌(down_alpha越高) + 与大盘相关性越低(corr20越低) -> 越适合逆指数防御
                def_sc = down_alpha * 1.5 - corr20 * 2.0
                defense_metrics.append((def_sc, th, round(corr20, 2), round(down_alpha, 2)))
            else:
                defense_metrics.append((-99.0, th, 0.8, 0.0))

        defense_metrics.sort(key=lambda x: x[0], reverse=True)
        defense_themes = {x[1] for x in defense_metrics[:4]}
        defense_detail = [f"{th}(相关{c:.2f}/跌市超额{a:+.2f}%)" for _, th, c, a in defense_metrics[:4]]

        # 3) 方向 B（回调修复）：剩余全部标准主线（一个不漏，含房地产、有色化工、汽车零部件等）
        repair_themes = set(STANDARD_THEMES) - attack_themes - defense_themes

        # 第一步：全市场非 ST 扫描，先筛选出符合任一形态的候选股
        raw_cands = []
        for c6, grp in df.groupby("code6", sort=False):
            if len(grp) < 22 or grp["trade_date"].iloc[-1] != latest_date:
                continue
            closes = grp["close"].to_numpy(dtype=float)
            opens = grp["open"].to_numpy(dtype=float)
            highs = grp["high"].to_numpy(dtype=float)
            lows = grp["low"].to_numpy(dtype=float)
            amts = grp["amount"].to_numpy(dtype=float)
            pcts = grp["pct_chg"].to_numpy(dtype=float)
            zts = grp["is_zt"].to_numpy(dtype=bool)

            if zts[-1] or pcts[-1] <= -8.0:
                continue
            avg_amt5 = float(np.mean(amts[-5:])) / 1e4
            max_amt10 = float(np.max(amts[-10:]))
            max_high10 = float(np.max(highs[-10:]))
            ma5 = float(np.mean(closes[-5:]))
            ma10 = float(np.mean(closes[-10:]))
            ma20 = float(np.mean(closes[-20:]))
            if avg_amt5 < 8000 or max_amt10 <= 0 or ma20 <= 0:
                continue

            c_now, o_now, h_now, l_now = float(closes[-1]), float(opens[-1]), float(highs[-1]), float(lows[-1])
            pct_now = float(pcts[-1])
            if c_now < ma20 * 0.98:
                continue

            zt_20 = int(zts[-20:].sum())
            max_lbc20, cur_s = 0, 0
            for f in zts[-20:]:
                cur_s = cur_s + 1 if f else 0
                if cur_s > max_lbc20:
                    max_lbc20 = cur_s

            vol_shrink = float(amts[-1] / max_amt10)
            dd10 = (c_now / max_high10 - 1.0) * 100.0
            dist_ma5 = (c_now / ma5 - 1.0) * 100.0
            dist_ma10 = (c_now / ma10 - 1.0) * 100.0
            is_yang = c_now >= o_now
            lower_shadow = (min(o_now, c_now) - l_now) / c_now * 100.0
            has_stop = is_yang or (lower_shadow >= 1.8)
            ma_bull = (ma5 >= ma10 * 0.995) and (ma10 >= ma20 * 0.99)

            # 宽入口预筛（满足强股回踩止跌 OR 多头沿5日线蓄势）
            cond_pullback = (zt_20 >= 1) and (vol_shrink <= 0.65) and (min(abs(dist_ma5), abs(dist_ma10)) <= 4.0) and has_stop and (-3.5 <= pct_now <= 5.5)
            cond_trend = ma_bull and (abs(dist_ma5) <= 2.5) and is_yang and (0.0 <= pct_now <= 4.5) and (vol_shrink <= 0.85) and (avg_amt5 >= 12000)
            if not (cond_pullback or cond_trend):
                continue

            raw_cands.append(
                {
                    "code": c6,
                    "name": str(grp["name"].iloc[-1]),
                    "close": round(c_now, 2),
                    "high": round(h_now, 2),
                    "low": round(l_now, 2),
                    "pct_now": round(pct_now, 2),
                    "ma5": round(ma5, 2),
                    "ma10": round(ma10, 2),
                    "max_high10": round(max_high10, 2),
                    "zt_20": zt_20,
                    "max_lbc20": max_lbc20,
                    "vol_shrink": vol_shrink,
                    "dd10": dd10,
                    "dist_ma5": dist_ma5,
                    "dist_ma10": dist_ma10,
                    "lower_shadow": lower_shadow,
                    "ma_bull": ma_bull,
                    "cond_pullback": cond_pullback,
                    "cond_trend": cond_trend,
                }
            )

        if not raw_cands:
            empty = pd.DataFrame()
            return {
                "latest_date": latest_date,
                "attack_themes": sorted(attack_themes),
                "repair_themes": sorted(repair_themes),
                "defense_themes": sorted(defense_themes),
                "attack_df": empty,
                "repair_df": empty,
                "defense_df": empty,
            }

        # 第二步：统一走 4 层归类引擎（大神第一顺位）确定每只票的唯一本色主线（彻底杜绝跨池重复）
        cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})
        missing = [p["code"] for p in raw_cands if p["code"] not in cached_meta or "themes" not in cached_meta[p["code"]]]
        for c in missing[:50]:
            self.scanner.meta_cache.get_stock_meta(c)
        if missing:
            self.scanner.meta_cache.save()
            cached_meta = self.scanner.meta_cache.data.get("stock_meta", {})

        overrides = load_theme_overrides()
        c_items = []
        for p in raw_cands:
            m = cached_meta.get(p["code"]) or {}
            zt_r = str(m.get("zt_reason", "") or "")
            hits = _get_candidate_themes_with_hits(zt_r, m.get("concepts", []), "", themes=m.get("themes", []))
            c_items.append({"code6": p["code"], "zt_reason": zt_r, "candidates": list(hits.keys()), "cand_hits": hits})

        assigned_themes = _assign_themes_3tier(c_items, overrides=overrides)

        pool_a, pool_b, pool_c = [], [], []
        for p, th in zip(raw_cands, assigned_themes):
            if th not in STANDARD_THEMES:
                continue
            p["theme"] = th
            c_now = p["close"]
            buy_lo = round(min(p["ma10"], c_now * 0.985), 2)
            buy_hi = round(max(p["high"], c_now * 1.025), 2)
            sl = round(min(p["ma10"] * 0.975, p["low"] * 0.975), 2)
            tp = round(max(p["max_high10"] * 0.99, c_now * 1.07), 2)
            p["buy_low"], p["buy_high"], p["stop_loss"], p["take_profit"] = buy_lo, buy_hi, sl, tp

            if th in attack_themes:
                if p["cond_pullback"]:
                    sc = 62.0 + min(p["max_lbc20"] * 8.0, 20.0) + (10.0 if p["ma_bull"] else 0.0) + max(0.0, (0.65 - p["vol_shrink"]) * 20.0)
                    p["morph"] = f"近20日{p['zt_20']}板({p['max_lbc20']}连)｜缩量{int(p['vol_shrink']*100)}%回踩均线止跌"
                else:
                    sc = 56.0 + (8.0 if p["zt_20"] >= 1 else 0.0) + min(p["pct_now"] * 2.0, 8.0)
                    p["morph"] = f"多头沿5日线低位蓄势(缩量{int(p['vol_shrink']*100)}%)"
                p["score"] = round(min(sc, 100.0), 1)
                pool_a.append(p)
            elif th in defense_themes:
                if p["cond_pullback"] and (-16.0 <= p["dd10"] <= -2.0) and (p["vol_shrink"] <= 0.60):
                    sc = 60.0 + min(p["zt_20"] * 4.5, 14.0) + max(0.0, (0.60 - p["vol_shrink"]) * 22.0) + min(p["lower_shadow"] * 3.0, 12.0)
                    p["morph"] = f"强股缩量{int(p['vol_shrink']*100)}%回踩+下影{p['lower_shadow']:.1f}%止跌"
                elif p["cond_trend"]:
                    sc = 55.0 + (8.0 if p["zt_20"] >= 1 else 0.0) + min(p["pct_now"] * 2.0, 8.0)
                    p["morph"] = f"逆指数多头沿5日线蓄势(缩量{int(p['vol_shrink']*100)}%)"
                else:
                    continue
                if th in ("新零售/大消费", "海南自贸"):
                    sc += 4.0
                p["score"] = round(min(sc, 100.0), 1)
                pool_c.append(p)
            elif th in repair_themes:
                if p["cond_pullback"] and (-18.0 <= p["dd10"] <= -5.0) and (p["vol_shrink"] <= 0.55) and (-3.5 <= p["pct_now"] <= 3.5):
                    sc = 58.0 + min(p["max_lbc20"] * 7.0, 18.0) + (8.0 if p["ma_bull"] else 0.0) + max(0.0, (0.55 - p["vol_shrink"]) * 25.0) + min(p["lower_shadow"] * 2.5, 10.0)
                    p["morph"] = f"回撤{p['dd10']:.1f}%｜缩量{int(p['vol_shrink']*100)}%｜下影{p['lower_shadow']:.1f}%止跌"
                    p["score"] = round(min(sc, 100.0), 1)
                    pool_b.append(p)

        top_a = sorted(pool_a, key=lambda x: x["score"], reverse=True)[:top_n_each]
        top_b = sorted(pool_b, key=lambda x: x["score"], reverse=True)[:top_n_each]
        top_c = sorted(pool_c, key=lambda x: x["score"], reverse=True)[:top_n_each]

        # 第三步：批量拉取 3 个池子共 <=24 只票的实时盘口快照（1 次请求，极省积分）
        all_codes = sorted({p["code"] for p in (top_a + top_b + top_c)})
        live_q = self.svc.fetch_live_quotes(all_codes) if (with_live_quotes and all_codes) else {}

        def _to_df(items: list[dict]) -> pd.DataFrame:
            rows = []
            for p in items:
                q = live_q.get(p["code"], {})
                now_p = float(q.get("now", 0.0) or 0.0) or p["close"]
                avg_p = float(q.get("average", 0.0) or 0.0)
                pct = float(q.get("pct_chg", 0.0) or 0.0)
                open_c = float(q.get("open_chg", 0.0) or 0.0)
                buy_p = float(q.get("buy_pressure_pct", 50.0) or 50.0)
                above_avg = "✅均上" if (avg_p <= 0 or now_p >= avg_p * 0.997) else "⚠️均下"
                rows.append(
                    {
                        "评分": p["score"],
                        "代码": p["code"],
                        "名称": p["name"],
                        "所属主线": p["theme"],
                        "形态与选股原因": p["morph"],
                        "现价": round(now_p, 2),
                        "开盘(%)": round(open_c, 2),
                        "实时(%)": round(pct, 2),
                        "均价态": above_avg,
                        "主动买(%)": round(buy_p, 1),
                        "计划买区": f"{p['buy_low']}~{p['buy_high']}",
                        "止损位": p["stop_loss"],
                        "止盈位": p["take_profit"],
                        "_buy_low": p["buy_low"],
                        "_buy_high": p["buy_high"],
                    }
                )
            return pd.DataFrame(rows)

        return {
            "latest_date": latest_date,
            "attack_themes": sorted(attack_themes),
            "repair_themes": sorted(repair_themes),
            "defense_themes": sorted(defense_themes),
            "defense_detail": defense_detail,
            "attack_df": _to_df(top_a),
            "repair_df": _to_df(top_b),
            "defense_df": _to_df(top_c),
        }


def _is_live_zt(code6: str, q: dict) -> bool:
    if not q or q.get("now", 0) <= 0:
        return False
    th = 19.5 if code6.startswith(("30", "68")) else 9.7
    sellp = q.get("sellp") or []
    return (q.get("pct_chg", 0.0) >= th) and (not sellp or float(sellp[0] or 0) == 0)
