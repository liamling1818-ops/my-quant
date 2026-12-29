"""AI 情绪因子与盘前策略锚定选股引擎（ai/sentiment_anchor_engine.py）.

核心流程：
1. 读取每日新闻早报（https://daily-news-brief-theta.vercel.app/）结构化 JSON，
   结合 AI 大脑（未配置 API/CLI 时自动回退高精度产业词典引擎）提取当日利好板块与催化分；
2. 解析大神盘前策略，剔除水帖，提取分板块锚定规则（核心晋级、梯队晋级、辨识度反包、中军助攻、
   补跌否决项、时间窗与关联 ETF）并自动匹配本地 CNEquity 真实 6 位股票代码；
3. 次日早盘（竞价 / 09:35 / 09:45 / 10:00 随时点击）拉取 0 积分实时盘口，逐条核验锚定条件
   是否满足（已满足加分 / 冲刺预热 / 补跌背刺减分），合成「新闻利好 + 盘前锚定」板块综合情绪分；
4. 将板块综合情绪分注入定稿版 V2.6 三分层选股引擎（同一套排雷、Stretch_Z 控高、长阴压制、
   L2 共振与热点记忆逻辑），精选输出总计最多 12 支高优先级候选股。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any

import duckdb
import httpx
import pandas as pd

from ai.provider_runtime import call_ai, load_ai_settings
from config import BASE_DIR
from data_provider.supplement_fetcher import (
    fetch_shortline_pools,
    fetch_tencent_realtime_snapshots,
)
from monitor.zt_summary import STANDARD_THEMES

NEWS_BRIEF_BASE_URL = "https://daily-news-brief-theta.vercel.app"
# 跨设备 Git 同步持久化路径（纯公开盘前策略锚定，不含任何密钥或隐私信息）
PREMARKET_PLAN_FILE = BASE_DIR / "state" / "premarket_anchor_plan.json"
LEGACY_PREMARKET_PLAN_FILE = BASE_DIR / "data" / "premarket_anchor_plan.json"
CATALYST_POOL_FILE = BASE_DIR / "data" / "catalyst_watch_pool.json"
_NEWS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_STOCK_MAP_CACHE: tuple[float, dict[str, tuple[str, str]]] | None = None

# 容易与板块名/指数名撞车的通用词（绝不误识别为个股，如“机器人”板块词、ETF 简称“数字经济”“科创50”）
GENERIC_NON_STOCK_WORDS: set[str] = {
    "数字经济", "机器人", "科创50", "创50", "人工智能", "新能源", "半导体", "芯片",
    "大消费", "消费", "医药", "房地产", "锂电池", "稀土永磁", "量子科技", "华为概念",
    "商业航天", "低空经济", "中证1000", "沪深300", "上证50", "创业板",
}

# 常见简称/别名映射（用于精准识别大神原文口语简称）
STOCK_ALIASES: dict[str, str] = {
    "360": "三六零",
    "峨眉山": "峨眉山A",
    "粤宏远": "粤宏远A",
    "粤宏远A": "粤宏远A",
    "深华发": "深华发A",
    "深赛格": "深赛格",
}

# 水帖/互动/广告过滤词
_NOISE_PATTERNS = (
    "点赞", "催播", "龙粉", "金粉", "银粉", "铁粉", "预约直播", "点我头像",
    "直播回放", "课代表", "爬楼", "发财手", "特别关注", "以下内容都重复了",
    "虎狼之词", "互动值", "祝咱们催播", "送大家一句话", "做兄弟在心中",
    "只看楼主", "辛苦大家", "保住直播名额", "绝对干的沙漠",
)

# 新闻早报 -> 16 大标准主线高精度催化词典（AI 不可用时作为确定性兜底）
NEWS_THEME_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("AI应用/DeepSeek", ("大模型", "AI生态", "Anthropic", "OpenAI", "人工智能", "国产AI", "AI应用", "智能体", "数字经济", "数据要素", "算力生态", "软件")),
    ("量子科技/AI安全", ("量子", "网络安全", "AI安全", "信息安全", "数据安全", "自主可控", "信创", "密码")),
    ("华为概念", ("华为", "鸿蒙", "昇腾", "鲲鹏", "海思")),
    ("芯片/半导体", ("芯片", "半导体", "算力硬件", "光刻", "晶圆", "集成电路", "存储", "自主替代", "高技术产业")),
    ("5G/算力通信", ("算力", "数据中心", "光通信", "CPO", "5G", "6G", "服务器", "液冷")),
    ("机器人", ("机器人", "人形", "具身智能", "高端制造", "自动化", "工业母机")),
    ("AI终端/消费电子", ("AI眼镜", "消费电子", "端侧", "智能穿戴", "手机", "PC")),
    ("低空/商业航天", ("海洋装备", "海洋工程", "军工", "商业航天", "低空", "无人机", "卫星", "航空", "航天", "深蓝")),
    ("电力/储能", ("电力", "电网", "储能", "核电", "特高压", "虚拟电厂", "风电")),
    ("光伏/新能源", ("锂电池", "固态电池", "光伏", "新能源", "氢能", "碳中和", "新能源车")),
    ("汽车/零部件", ("汽车", "智能驾驶", "自动驾驶", "无人驾驶", "车企", "整车")),
    ("新零售/大消费", ("冰雪游", "旅游", "消费", "元旦", "零售", "餐饮", "免税", "食品", "白酒", "家电", "民企", "省际贸易")),
    ("医药/医疗", ("新药", "创新药", "医保", "医药", "医疗", "首发价格", "生物制药", "看病买药")),
    ("有色/化工/周期", ("黄金", "原油", "天然气", "大宗商品", "稀土", "有色", "化工", "煤炭", "钢铁", "俄乌", "地缘", "空袭")),
    ("房地产/基建", ("高标准农田", "农田建设", "基建", "地产", "房地产", "保障房", "城中村", "水利", "建材")),
    ("海南自贸", ("海南", "自贸港")),
]

# 盘前策略板块名 -> 系统 16 大标准主线映射词典
SECTOR_TO_THEMES_RULES: list[tuple[str, tuple[str, ...], list[str]]] = [
    ("数字经济/AI安全/量子科技", ("数字经济", "量子科技", "ai安全", "网络安全", "网安", "信息安全", "密码"), ["量子科技/AI安全", "AI应用/DeepSeek"]),
    ("算力/华为概念", ("算力", "华为概念", "华为老东西", "鸿蒙", "昇腾"), ["华为概念", "5G/算力通信", "AI应用/DeepSeek"]),
    ("芯片/半导体", ("芯片", "半导体", "科创50", "存储", "光刻"), ["芯片/半导体"]),
    ("机器人", ("机器人", "宇树", "三花智控", "人形"), ["机器人"]),
    ("稀土永磁", ("稀土", "永磁", "盛和资源", "英洛华"), ["有色/化工/周期"]),
    ("锂电池/新能源", ("锂电池", "锂电", "固态电池", "光伏", "新能源"), ["光伏/新能源"]),
    ("大消费/旅游", ("大消费", "消费", "旅游", "峨眉山", "海欣食品"), ["新零售/大消费"]),
    ("抱团/玄学(羊字辈)", ("羊字辈", "东方海洋", "九阳股份", "抱团"), ["新零售/大消费"]),
    ("电力/储能", ("电力", "核电", "储能", "电网"), ["电力/储能"]),
    ("低空/商业航天/军工", ("低空", "商业航天", "无人机", "卫星", "军工"), ["低空/商业航天"]),
    ("汽车/零部件", ("汽车", "零部件", "智能驾驶"), ["汽车/零部件"]),
    ("消费电子/AI终端", ("消费电子", "端侧", "ai眼镜"), ["AI终端/消费电子"]),
    ("海南自贸", ("海南", "自贸"), ["海南自贸"]),
    ("医药/医疗", ("医药", "医疗", "创新药"), ["医药/医疗"]),
    ("房地产/基建", ("地产", "房地产", "基建"), ["房地产/基建"]),
]

# 预置用户 2026-12-28 周一盘前战略，开箱即可直接看拆解和实时早盘核验
DEFAULT_PREMARKET_TEXT = """跨年龙12月28号周一盘前战略（必看）
全市场情绪先锋：格尔软件，全市场情绪温度10度。支撑位，3528，3495压力位，3590，3606
跨年龙顺还是逆。不重要的。
跨年龙的条件第一：辨识度排第一
第二：跨年龙最怕就是名牌，有预期差的才容易成。周一周二周三周四。4天，一定要让自己的票被议论成跨年。
第三：一定要涨停
第四：如果大盘差，注意抱团的票的反包涨停，还有低位崛起。大消费。
第五：大盘好，注意结构形态好的，新高票。
第六：股性好，历史或者最近连扳基因强。
第七：首板。最安全。高位首版，调整后的首版。尽量不要低位顺指数。辨识度不够。
第八：留意明天连扳断板，后天主动反包涨停的票。超预期，有气质。
第九：注意二波结构票。
第十一：最好周五没跌停板。最好是红盘。筹码结构差，10天套牢盘特别多，最近不可能跨年。
第十二：不要碰异动的票。空间少别看，最好20%以上空间的，第十三点：周五走弱的或者红盘的票，明天主动走强的超预期的首板。连扳。弱转强。
跨年龙形态好辨识度的票：二六三，360，东方海洋，峨眉山，秦川机床，电科网安，吉大正元，东信和平，楚天龙。
首先聊一下大家最想的板块。数字经济，前排恒宝股份，天融信，这两个比较重要，最好晋级3板和4板，形成4321梯队结构，15分钟内。如果板块万一爆发，可以看ETF：159590，159899，159613，562920。我个人把AI安全加数字经济量子科技归纳成一个板块，明天周一倾向于看这个板块。
数字经济：
恒宝股份，天融信，这两个比较重要，最好晋级3板和4板，形成4321梯队结构，15分钟内。
15分钟内只要有1个晋级就满足梯队了：海量数据，榕基软件，启明星辰，安妮股份，浙江东方，格尔软件
东信和平，楚天龙，电科网安，二六三，三六零，海能达，太极股份，吉大正元，其中有1-2个能反包涨停。加分项，20分钟内
算力 华为概念：
海量数据，榕基软件，一起晋级20分钟内。
荣联科技，常山北明，华胜天成，四川长虹，拓维信息，证通电子，有1~2个反包涨停，半个小时内是加分项。
芯片板块想回流：
爱丽家居，秒板或者15分钟内晋级
东方嘉盛，20分钟内晋级。还得科创50发力。
锂电池：
核心看三峡新材能否一字板或者秒板，15分钟内涨停。其次龙蟠科技或者金龙羽能否20分钟晋级。这几个先晋级2-3个再说，20分钟内：三峡新材，科恒股份，龙蟠科技，金龙羽，宏工科技。如果上面的都补跌了，那这个板块就凉凉。
稀土永磁：
盛和资源是核心，秒板或者15分钟内晋级
华宏科技，20分钟内晋级。
中国稀土和英洛华可以半小时内反包涨停。如果上述有补跌甚至大深水的话，就会背刺板块。
机器人概念：
广东鸿图，一字或者秒板，15分钟内晋级5板
华宏科技，20分钟内晋级
秦川机床、粤宏远A，20分钟内反包涨停是加分项
中军三花智控10点前红5以上助攻，是加分项。机器人起码10点前得有8~10个涨停板才算有诚意。如果补跌则延续分歧。
大消费逆指数：
大盘继续跌、上面板块都不行时，看海欣食品+峨眉山能否继续走强反包+晋级。
羊字辈抱团：
核心在东方海洋做反包大阳线或者涨停姿态，需要九阳股份不要再跌停和大深水。
大盘波段指数：
明天12.28号周一，上午走弱中午左右会有120分钟低9、30分钟底部结构；如果周一周二都走弱，下周三下午指数出现日线钝化+9，这周再跌机会大于风险。仓位单票1~2成平铺，极限不超过2.5~3成。"""


def _load_stock_name_index() -> dict[str, tuple[str, str]]:
    """从本地 CNEquity instruments 加载全市场股票简称 -> (symbol, clean_name) 索引."""
    global _STOCK_MAP_CACHE
    now_ts = time.time()
    if _STOCK_MAP_CACHE and (now_ts - _STOCK_MAP_CACHE[0] < 3600):
        return _STOCK_MAP_CACHE[1]

    inst_glob = (BASE_DIR / "data" / "cnequity-all" / "staging" / "instruments" / "**/*.parquet").as_posix()
    mapping: dict[str, tuple[str, str]] = {}
    try:
        con = duckdb.connect()
        df = con.execute(
            f"SELECT symbol, MAX(name) AS name FROM read_parquet('{inst_glob}', hive_partitioning=true) GROUP BY symbol"
        ).df()
        for r in df.to_dict(orient="records"):
            sym = str(r["symbol"]).strip().upper()
            raw_nm = str(r["name"] or "").strip()
            if not raw_nm or sym.endswith(".BJ"):
                continue
            # 仅保留真实 A 股代码（屏蔽 51/56/58/15/16 等 ETF/LOF 基金，避免把“数字经济/科创50”当股票）
            if not sym.startswith(("00", "30", "60", "68")):
                continue
            clean_nm = raw_nm.replace(" ", "").replace("Ａ", "A").replace("Ｂ", "B")
            if "ST" in clean_nm.upper() or "退" in clean_nm or clean_nm in GENERIC_NON_STOCK_WORDS:
                continue
            mapping[clean_nm] = (sym, clean_nm)
            # 去掉尾部 A，支持如 峨眉山 -> 峨眉山A
            if clean_nm.endswith("A") and len(clean_nm) >= 4:
                short_nm = clean_nm[:-1]
                if short_nm not in GENERIC_NON_STOCK_WORDS:
                    mapping.setdefault(short_nm, (sym, clean_nm))
            # 也支持 6 位代码反查
            mapping[sym[:6]] = (sym, clean_nm)
    except Exception:
        pass

    # 注册别名
    for alias, target_nm in STOCK_ALIASES.items():
        if target_nm in mapping:
            mapping[alias] = mapping[target_nm]

    _STOCK_MAP_CACHE = (now_ts, mapping)
    return mapping


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """安全提取 AI 输出中的 JSON 对象."""
    s = (text or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s, re.I)
    cand = m.group(1) if m else s
    if not cand.startswith("{"):
        i, j = cand.find("{"), cand.rfind("}")
        if i != -1 and j > i:
            cand = cand[i : j + 1]
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _try_call_ai_json(system_prompt: str, user_prompt: str, timeout_sec: int = 45) -> tuple[dict[str, Any] | None, str]:
    """尝试调用已配置 AI 引擎返回 JSON；若本机未配置或调用失败，返回 (None, reason) 以便平滑降级."""
    cfg = load_ai_settings()
    try:
        raw = call_ai(system_prompt=system_prompt, user_prompt=user_prompt, cfg=cfg, timeout_sec=timeout_sec)
        parsed = _extract_json_block(raw)
        if parsed is not None:
            return parsed, f"🤖 AI({cfg.get('provider', 'ai')})"
        return None, "AI 返回非标准 JSON，已自动切换本地规则引擎"
    except Exception as exc:
        return None, f"本地规则引擎（AI 未就绪: {str(exc)[:60]}）"


# ==============================================================================
# 1. 每日新闻早报拉取与利好板块提取
# ==============================================================================

def fetch_daily_news_brief(target_date: str | None = None, force_refresh: bool = False) -> dict[str, Any]:
    """从 https://daily-news-brief-theta.vercel.app/ 拉取结构化每日要闻与日期清单."""
    cache_key = target_date or "latest"
    now_ts = time.time()
    if not force_refresh and cache_key in _NEWS_CACHE:
        ts, payload = _NEWS_CACHE[cache_key]
        if now_ts - ts < 900:
            return payload

    last_err = ""
    # 依次尝试系统代理和直连，确保无论是否开代理都能稳定访问 Vercel
    for use_env in (True, False):
        try:
            with httpx.Client(timeout=15.0, follow_redirects=True, trust_env=use_env) as cli:
                m_resp = cli.get(f"{NEWS_BRIEF_BASE_URL}/api/news", params={"type": "manifest", "t": int(now_ts)})
                m_resp.raise_for_status()
                manifest = m_resp.json()
                dates = manifest.get("dates") or []
                latest_dt = manifest.get("latestDate") or (dates[0] if dates else None)
                use_dt = target_date if (target_date and target_date in dates) else latest_dt
                if not use_dt:
                    return {"ok": False, "error": "新闻早报 manifest 未返回可用日期"}
                d_resp = cli.get(f"{NEWS_BRIEF_BASE_URL}/api/news", params={"date": use_dt, "t": int(now_ts)})
                d_resp.raise_for_status()
                day_data = d_resp.json()
                res = {
                    "ok": True,
                    "date": use_dt,
                    "available_dates": dates[:14],
                    "updated_at": day_data.get("updatedAt") or manifest.get("latestUpdatedAt") or "",
                    "editor_note": day_data.get("editorNote") or "",
                    "editor_summary": day_data.get("editorSummary") or [],
                    "lianbo": day_data.get("lianbo") or {},
                    "items": day_data.get("items") or [],
                    "source_url": NEWS_BRIEF_BASE_URL,
                }
                _NEWS_CACHE[cache_key] = (now_ts, res)
                _NEWS_CACHE[use_dt] = (now_ts, res)
                return res
        except Exception as exc:
            last_err = str(exc)

    return {"ok": False, "error": f"拉取每日要闻失败：{last_err}"}


def _extract_news_bullish_local(news_data: dict[str, Any]) -> dict[str, Any]:
    """高精度本地新闻语义 -> 16 大标准主线利好评分兜底."""
    scores: dict[str, float] = {}
    reasons: dict[str, list[str]] = {}
    catalysts: dict[str, list[str]] = {}
    risk_alerts: list[str] = []

    def _scan_block(text: str, weight: float, label: str) -> None:
        if not text:
            return
        if any(k in text for k in ("空袭", "导弹", "冲突", "跌", "波动放大", "风险", "承压", "警惕")):
            if label and len(risk_alerts) < 4 and label not in risk_alerts:
                risk_alerts.append(label[:70])
        for th, kws in NEWS_THEME_KEYWORDS:
            matched = [kw for kw in kws if kw.lower() in text.lower()]
            if matched:
                add_s = weight * (1.0 + 0.25 * min(len(matched) - 1, 2))
                scores[th] = scores.get(th, 0.0) + add_s
                for kw in matched:
                    if kw not in catalysts.setdefault(th, []):
                        catalysts[th].append(kw)
                if label and label not in reasons.setdefault(th, []):
                    reasons[th].append(label[:55])

    for es in news_data.get("editor_summary") or []:
        sig = str(es.get("signal") or "")
        w = 6.5 if ("加速" in sig or "政策红利" in sig or "🚀" in sig or "🟢" in sig) else 4.0
        txt = " ".join([
            str(es.get("theme") or ""),
            str(es.get("plain") or ""),
            " ".join(es.get("impacts") or []),
        ])
        _scan_block(txt, w, str(es.get("theme") or "").split("、", 1)[-1])

    lianbo = news_data.get("lianbo") or {}
    for hl in (lianbo.get("headlines") or []) + (lianbo.get("briefs") or []) + (lianbo.get("analysis") or []):
        _scan_block(str(hl), 3.0, f"联播:{str(hl)[:38]}")

    for it in news_data.get("items") or []:
        imp = str(it.get("importance") or "")
        w = 3.2 if imp == "high" else 1.8
        txt = f"{it.get('title', '')} {it.get('summary', '')} {it.get('analysis', '')}"
        _scan_block(txt, w, str(it.get("title") or ""))

    bullish_list = []
    for th, raw_sc in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        if th not in STANDARD_THEMES:
            continue
        norm_sc = round(min(15.0, max(3.0, raw_sc)), 1)
        bullish_list.append({
            "theme": th,
            "score": norm_sc,
            "catalysts": catalysts.get(th, [])[:5],
            "reason": "；".join(reasons.get(th, [])[:2]),
        })

    macro_txt = str(news_data.get("editor_note") or "")
    macro_tone = (
        "偏多（政策稳市+科技催化）"
        if any(k in macro_txt for k in ("稳市", "流动性", "红利", "突破", "高增"))
        else ("中性偏震荡" if not risk_alerts else "结构分化（注意地缘/波动）")
    )
    return {
        "macro_tone": macro_tone,
        "bullish_themes": bullish_list[:6],
        "risk_alerts": risk_alerts[:4],
    }


def extract_news_bullish_themes(news_data: dict[str, Any], use_ai: bool = True) -> dict[str, Any]:
    """提取当日新闻早报利好板块（优先 AI，失败自动回退本地规则引擎）."""
    if not news_data.get("ok"):
        return {"ok": False, "error": news_data.get("error", "无有效新闻数据"), "bullish_themes": []}

    local_out = _extract_news_bullish_local(news_data)
    engine_label = "⚡ 本地产业语义引擎"

    if use_ai:
        digest_lines = [f"日期: {news_data.get('date')}", f"总览: {news_data.get('editor_note', '')}"]
        for es in news_data.get("editor_summary") or []:
            digest_lines.append(
                f"- [{es.get('signal','')}] {es.get('theme','')}: {es.get('plain','')} | 影响: {'；'.join(es.get('impacts') or [])}"
            )
        for it in (news_data.get("items") or [])[:12]:
            digest_lines.append(f"- ({it.get('category','')}/{it.get('importance','')}) {it.get('title','')}: {str(it.get('analysis',''))[:100]}")
        sys_p = (
            "你是资深 A 股题材与宏观情绪分析师。请严格基于提供的新闻早报，筛选真正有 A 股短线催化价值的利好板块，"
            "绝不编造新闻未提及的事件，只返回一个合法 JSON 对象。"
        )
        usr_p = (
            f"请把下面今日要闻映射到系统 16 大标准主线（theme 必须严格从以下列表选择）：\n{STANDARD_THEMES}\n\n"
            "输出严格 JSON：\n"
            '{"macro_tone": "一句话宏观情绪定调", '
            '"bullish_themes": [{"theme": "标准主线名", "score": 3到15的数值, "catalysts": ["关键词1","关键词2"], "reason": "30字内催化逻辑"}], '
            '"risk_alerts": ["利空或波动风险提醒(最多3条)"]}\n\n'
            "【今日要闻】\n" + "\n".join(digest_lines)
        )
        ai_obj, eng = _try_call_ai_json(sys_p, usr_p, timeout_sec=40)
        engine_label = eng
        if ai_obj and isinstance(ai_obj.get("bullish_themes"), list):
            valid_themes = []
            for item in ai_obj["bullish_themes"]:
                th = str(item.get("theme") or "").strip()
                if th in STANDARD_THEMES:
                    valid_themes.append({
                        "theme": th,
                        "score": round(min(15.0, max(1.0, float(item.get("score") or 6.0))), 1),
                        "catalysts": [str(x) for x in (item.get("catalysts") or [])[:5]],
                        "reason": str(item.get("reason") or "")[:90],
                    })
            if valid_themes:
                local_out = {
                    "macro_tone": str(ai_obj.get("macro_tone") or local_out["macro_tone"]),
                    "bullish_themes": sorted(valid_themes, key=lambda x: x["score"], reverse=True)[:6],
                    "risk_alerts": [str(x) for x in (ai_obj.get("risk_alerts") or local_out["risk_alerts"])[:4]],
                }

    return {
        "ok": True,
        "date": news_data.get("date"),
        "updated_at": news_data.get("updated_at"),
        "editor_note": news_data.get("editor_note"),
        "engine": engine_label,
        **local_out,
    }


# ==============================================================================
# 2. 大神盘前策略去水 & 锚定规则结构化拆解
# ==============================================================================

def _clean_premarket_text(raw_text: str) -> list[str]:
    """清理淘股吧链接并过滤水帖/推广段落."""
    txt = re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", r"\1", str(raw_text or ""))
    lines = []
    for ln in txt.splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        if len(s) < 4:
            continue
        if any(nw in s for nw in _NOISE_PATTERNS) and not any(
            k in s for k in ("晋级", "涨停", "反包", "秒板", "一字", "仓位", "大盘", "ETF", "核心")
        ):
            continue
        lines.append(s)
    return lines


def _find_stocks_in_line(line: str, stock_idx: dict[str, tuple[str, str]]) -> list[dict[str, str]]:
    """从文本行中精准提取 A 股真实代码与规范名称."""
    found: list[dict[str, str]] = []
    seen_syms: set[str] = set()
    norm_line = line.replace("Ａ", "A").replace("Ｂ", "B")

    # 1. 优先匹配显式别名（如 360 -> 三六零, 粤宏远A）
    for alias, target in STOCK_ALIASES.items():
        if alias in norm_line and target in stock_idx:
            # 避免把 360 匹配进 6 位代码中间
            if alias.isdigit() and re.search(rf"\d{alias}|{alias}\d", norm_line):
                continue
            sym, nm = stock_idx[target]
            if sym not in seen_syms:
                seen_syms.add(sym)
                found.append({"symbol": sym, "name": nm})

    # 2. 匹配 3~5 字真实股票简称（按名称长度降序，防子串截断）
    for key_nm, (sym, nm) in stock_idx.items():
        if key_nm.isdigit() or len(key_nm) < 3:
            continue
        if key_nm in norm_line and sym not in seen_syms:
            seen_syms.add(sym)
            found.append({"symbol": sym, "name": nm})
    return found


def _extract_etfs(text: str) -> list[str]:
    """提取盘前策略提及的 6 位 ETF 代码（159xxx / 51xxxx / 56xxxx / 58xxxx）."""
    etfs = []
    for code in re.findall(r"\b((?:159|51\d|56\d|588)\d{3})\b", text):
        if len(code) == 6:
            sfx = ".SZ" if code.startswith("159") else ".SH"
            sym = f"{code}{sfx}"
            if sym not in etfs:
                etfs.append(sym)
    return etfs


def _detect_sector_label(text: str) -> tuple[str, list[str]] | None:
    low = text.lower()
    for sec_name, kws, themes in SECTOR_TO_THEMES_RULES:
        if any(k in low for k in kws):
            return sec_name, list(themes)
    return None


def _parse_deadline_min(text: str) -> int:
    if "秒板" in text or "一字" in text:
        return 10
    m = re.search(r"(\d+)\s*分钟", text)
    if m:
        return int(m.group(1))
    if "半小时" in text or "半个小时" in text or "10点" in text or "10 点" in text:
        return 30
    return 20


def _parse_min_needed(text: str, total_stocks: int, is_group_any: bool) -> int:
    if total_stocks <= 1:
        return 1
    m = re.search(r"(\d+)\s*[-~～到]\s*\d+\s*个", text)
    if m:
        return max(1, min(total_stocks, int(m.group(1))))
    m2 = re.search(r"有\s*(\d+)\s*个", text)
    if m2:
        return max(1, min(total_stocks, int(m2.group(1))))
    if "一起" in text or "都" in text:
        return min(total_stocks, 2)
    if is_group_any or "或者" in text or "其中" in text or "只要有" in text:
        return 1
    return min(total_stocks, 2)


def _parse_market_anchor(full_clean: str, stock_idx: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """从盘前策略提取「全市场情绪先锋 + 情绪温度 + 上证指数支撑位/压力位」大盘总锚定."""
    pioneer: dict[str, str] | None = None
    m_pio = re.search(r"(?:全市场)?情绪先锋[：: ]*([^\s，,。；;（(]+)", full_clean)
    if m_pio:
        pio_seg = m_pio.group(1)
        stks = _find_stocks_in_line(pio_seg, stock_idx)
        if stks:
            pioneer = stks[0]

    premarket_temp: float | None = None
    m_tmp = re.search(r"情绪温度(?:依然是|还是|仍是|维持在|目前为|约为|为|是|[：:\s])*(\d+(?:\.\d+)?)\s*度?", full_clean)
    if m_tmp:
        premarket_temp = float(m_tmp.group(1))

    supports: list[float] = []
    m_sup = re.search(r"支撑位[：:，, ]*([\d.,，、/\s]+)", full_clean)
    if m_sup:
        nums = [float(x) for x in re.findall(r"\d{4}(?:\.\d+)?", m_sup.group(1))]
        supports = sorted(set(nums), reverse=True)[:3]  # 降序：第1支撑(近) -> 第2强支撑(深)

    resistances: list[float] = []
    m_res = re.search(r"压力位[：:，, ]*([\d.,，、/\s]+)", full_clean)
    if m_res:
        nums = [float(x) for x in re.findall(r"\d{4}(?:\.\d+)?", m_res.group(1))]
        resistances = sorted(set(nums))[:3]  # 升序：第1压力(近) -> 第2强压(高)

    return {
        "index_symbol": "000001.SH",
        "index_name": "上证指数",
        "pioneer": pioneer,
        "premarket_temp": premarket_temp,
        "supports": supports,
        "resistances": resistances,
    }


def _parse_premarket_local(raw_text: str) -> dict[str, Any]:
    """高精度本地确定性盘前策略拆解器（针对淘股吧/游资盘前锚定文体深度优化）."""
    lines = _clean_premarket_text(raw_text)
    stock_idx = _load_stock_name_index()
    full_clean = "\n".join(lines)
    market_anchor = _parse_market_anchor(full_clean, stock_idx)

    # 提取大盘/纪律要点
    market_notes: list[str] = []
    discipline_notes: list[str] = []
    for ln in lines:
        if any(k in ln for k in ("大盘", "指数", "120分钟", "钝化", "低9", "黄金分割", "仓位", "成仓")):
            if len(ln) >= 14 and len(market_notes) < 5:
                market_notes.append(ln[:160])
        elif any(k in ln for k in ("跨年龙", "辨识度", "异动", "首板", "预期差", "套牢盘")):
            if len(ln) >= 14 and len(discipline_notes) < 6:
                discipline_notes.append(ln[:140])

    # 按章节状态机分段，把「数字经济：」「锂电池：」「机器人概念：」等板块下的连续行聚在一起
    sector_map: dict[str, dict[str, Any]] = {}
    cur_sec_name: str | None = None

    def _ensure_sec(sec_name: str, themes: list[str]) -> dict[str, Any]:
        if sec_name not in sector_map:
            sector_map[sec_name] = {
                "sector_name": sec_name,
                "mapped_themes": themes,
                "priority": "观察",
                "priority_mult": 1.0,
                "etfs": [],
                "rules": [],
                "raw_lines": [],
            }
        return sector_map[sec_name]

    for ln in lines:
        # 显式板块标题行（例如 "数字经济：" / "算力 华为概念：" / "机器人概念：" / "芯片板块想回流："）
        is_header = bool(
            (ln.endswith(("：", ":")) and len(ln) <= 22)
            or any(ln.startswith(p) for p in ("数字经济", "算力", "芯片板块", "锂电池", "稀土永磁", "机器人概念", "而机器人", "那锂电池", "大消费", "如果喜欢大消费", "羊字辈"))
        )
        det = _detect_sector_label(ln)
        if is_header and det:
            cur_sec_name = det[0]
            _ensure_sec(det[0], det[1])
        elif det and not cur_sec_name and any(k in ln for k in ("晋级", "涨停", "反包", "秒板", "一字", "核心", "ETF", "etf")):
            cur_sec_name = det[0]
            _ensure_sec(det[0], det[1])
        elif det and len(ln) > 25 and any(k in ln for k in ("首先聊一下", "这个板块", "这个新东西", "核心就看", "核心在")):
            cur_sec_name = det[0]
            _ensure_sec(det[0], det[1])

        if not cur_sec_name:
            continue
        sec_obj = sector_map[cur_sec_name]
        sec_obj["raw_lines"].append(ln)

        # 检测主推度
        if any(k in ln for k in ("倾向于看", "市场第一", "大概率跨年龙", "最想的板块", "我会去的")):
            sec_obj["priority"] = "🔥 主推核心"
            sec_obj["priority_mult"] = 1.25
        elif any(k in ln for k in ("都不行", "才考虑", "配菜")):
            if sec_obj["priority"] != "🔥 主推核心":
                sec_obj["priority"] = "🛡️ 弱市备选"
                sec_obj["priority_mult"] = 0.85

        # 提取 ETF
        for e in _extract_etfs(ln):
            if e not in sec_obj["etfs"]:
                sec_obj["etfs"].append(e)

        # 按句号/分号细分同一行里的多条锚定条件（例如“三花智控红5助攻。机器人10点前8~10个涨停”）
        sub_clauses = [c.strip() for c in re.split(r"[。；;]", ln) if len(c.strip()) >= 4]
        for clause in sub_clauses:
            stks = _find_stocks_in_line(clause, stock_idx)
            if not stks:
                m_cnt = re.search(r"(\d+)\s*[-~～]\s*\d+\s*个涨停", clause)
                if m_cnt:
                    sec_obj["rules"].append({
                        "role": "sector_zt_count",
                        "target_type": "theme_zt_cnt",
                        "stocks": [],
                        "min_needed": int(m_cnt.group(1)),
                        "deadline_min": _parse_deadline_min(clause),
                        "weight": 8.0,
                        "condition_text": f"板块早盘涨停家数 ≥ {m_cnt.group(1)} 家",
                    })
                continue

            deadline = _parse_deadline_min(clause)
            if any(k in clause for k in ("不要再跌停", "不要大深水", "别跌停")):
                sec_obj["rules"].append({
                    "role": "risk_veto",
                    "target_type": "not_dt",
                    "stocks": stks,
                    "min_needed": len(stks),
                    "deadline_min": deadline,
                    "weight": 6.0,
                    "condition_text": f"{'、'.join(s['name'] for s in stks)} 企稳不跌停/不深水",
                })
            elif any(k in clause for k in ("红5", "红 5")) or ("中军" in clause and "助攻" in clause):
                sec_obj["rules"].append({
                    "role": "mid_army",
                    "target_type": "red5",
                    "stocks": stks,
                    "min_needed": 1,
                    "deadline_min": deadline,
                    "weight": 6.0,
                    "condition_text": f"中军 {'、'.join(s['name'] for s in stks)} 早盘大涨 ≥ +5% 助攻",
                })
            elif "反包" in clause:
                need = _parse_min_needed(clause, len(stks), is_group_any=True)
                sec_obj["rules"].append({
                    "role": "bonus_rebound",
                    "target_type": "zt",
                    "stocks": stks,
                    "min_needed": need,
                    "deadline_min": deadline,
                    "weight": 9.0,
                    "condition_text": f"辨识度反包（{deadline}分钟内≥{need}只涨停）：{'、'.join(s['name'] for s in stks[:6])}",
                })
            elif any(k in clause for k in ("晋级", "涨停", "一字", "秒板", "梯队", "核心", "走强")):
                is_tier = any(k in clause for k in ("只要有", "先晋级", "梯队")) and len(stks) >= 3
                need = _parse_min_needed(clause, len(stks), is_group_any=is_tier)
                role = "tier_upgrade" if is_tier else "core_upgrade"
                w = 10.0 if is_tier else 15.0
                sec_obj["rules"].append({
                    "role": role,
                    "target_type": "zt",
                    "stocks": stks,
                    "min_needed": need,
                    "deadline_min": deadline,
                    "weight": w,
                    "condition_text": f"{'梯队晋级' if is_tier else '核心晋级'}（{deadline}分钟内≥{need}只封板）：{'、'.join(s['name'] for s in stks[:6])}",
                })

    # 去重同一板块内完全重复的股票集合+角色规则（策略原文经常先总述再分点复述一遍）
    sector_anchors = []
    for sec in sector_map.values():
        dedup_rules = []
        seen_sig: set[tuple[str, tuple[str, ...]]] = set()
        for rl in sec["rules"]:
            sig = (rl["role"], tuple(sorted(s["symbol"] for s in rl["stocks"])))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            dedup_rules.append(rl)
        if not dedup_rules:
            continue
        sector_anchors.append({
            "sector_name": sec["sector_name"],
            "mapped_themes": sec["mapped_themes"],
            "priority": sec["priority"],
            "priority_mult": sec["priority_mult"],
            "etfs": sec["etfs"],
            "rules": dedup_rules,
        })

    # 按主推权重 + 规则数量排序
    sector_anchors.sort(key=lambda x: (x["priority_mult"], len(x["rules"])), reverse=True)

    # 收集全篇提到的核心辨识度股票池
    all_named = _find_stocks_in_line(full_clean, stock_idx)
    return {
        "market_anchor": market_anchor,
        "market_notes": market_notes[:5],
        "discipline_notes": discipline_notes[:6],
        "sector_anchors": sector_anchors,
        "all_named_stocks": all_named[:45],
    }


def parse_premarket_strategy(raw_text: str, use_ai: bool = True, save: bool = True) -> dict[str, Any]:
    """解析大神盘前策略为可执行早盘锚定清单（AI 优先，未配置自动降级本地精准拆解）."""
    local_plan = _parse_premarket_local(raw_text)
    engine_label = "⚡ 本地规则锚定解析器"
    stock_idx = _load_stock_name_index()

    if use_ai and len(raw_text.strip()) >= 40:
        clean_lines = "\n".join(_clean_premarket_text(raw_text))[:8000]
        sys_p = (
            "你是资深 A 股游资盘前策略结构化拆解引擎。请把盘前策略拆解成可量化的早盘锚定验证规则 JSON，"
            "严禁编造原文没有提及的股票。输出纯 JSON 对象。"
        )
        usr_p = (
            f"系统 16 大标准主线：{STANDARD_THEMES}\n\n"
            "请返回如下结构 JSON：\n"
            "{\n"
            '  "market_notes": ["大盘与仓位要点(2~4条)"],\n'
            '  "discipline_notes": ["选股/跨年龙纪律(2~5条)"],\n'
            '  "sector_anchors": [\n'
            '    {"sector_name": "板块名", "mapped_themes": ["标准主线名"], "priority": "🔥 主推核心|观察|🛡️ 弱市备选", '
            '"priority_mult": 1.25或1.0或0.85, "etfs": ["159590.SZ"], '
            '"rules": [{"role": "core_upgrade|tier_upgrade|bonus_rebound|mid_army|risk_veto", '
            '"target_type": "zt|red5|not_dt", "stock_names": ["恒宝股份","天融信"], '
            '"min_needed": 1, "deadline_min": 15, "weight": 15, "condition_text": "中文锚定条件"}]}\n'
            "  ]\n"
            "}\n\n【盘前策略原文】\n" + clean_lines
        )
        ai_obj, eng = _try_call_ai_json(sys_p, usr_p, timeout_sec=50)
        engine_label = eng
        if ai_obj and isinstance(ai_obj.get("sector_anchors"), list) and ai_obj["sector_anchors"]:
            valid_secs = []
            for sec in ai_obj["sector_anchors"]:
                m_themes = [t for t in (sec.get("mapped_themes") or []) if t in STANDARD_THEMES]
                if not m_themes:
                    det = _detect_sector_label(str(sec.get("sector_name") or ""))
                    m_themes = det[1] if det else []
                if not m_themes:
                    continue
                valid_rules = []
                for rl in sec.get("rules") or []:
                    stks = []
                    seen_s = set()
                    for nm in rl.get("stock_names") or []:
                        clean_nm = str(nm).replace(" ", "").replace("Ａ", "A")
                        hit = stock_idx.get(clean_nm) or stock_idx.get(STOCK_ALIASES.get(clean_nm, ""))
                        if hit and hit[0] not in seen_s:
                            seen_s.add(hit[0])
                            stks.append({"symbol": hit[0], "name": hit[1]})
                    if not stks and rl.get("target_type") != "theme_zt_cnt":
                        continue
                    valid_rules.append({
                        "role": str(rl.get("role") or "core_upgrade"),
                        "target_type": str(rl.get("target_type") or "zt"),
                        "stocks": stks,
                        "min_needed": max(1, int(rl.get("min_needed") or 1)),
                        "deadline_min": int(rl.get("deadline_min") or 20),
                        "weight": float(rl.get("weight") or 10.0),
                        "condition_text": str(rl.get("condition_text") or ""),
                    })
                if valid_rules:
                    valid_secs.append({
                        "sector_name": str(sec.get("sector_name") or m_themes[0]),
                        "mapped_themes": m_themes,
                        "priority": str(sec.get("priority") or "观察"),
                        "priority_mult": float(sec.get("priority_mult") or 1.0),
                        "etfs": [str(e) for e in (sec.get("etfs") or [])],
                        "rules": valid_rules,
                    })
            if valid_secs:
                local_plan["sector_anchors"] = valid_secs
                if ai_obj.get("market_notes"):
                    local_plan["market_notes"] = [str(x) for x in ai_obj["market_notes"][:5]]
                if ai_obj.get("discipline_notes"):
                    local_plan["discipline_notes"] = [str(x) for x in ai_obj["discipline_notes"][:6]]

    plan = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine": engine_label,
        "raw_text": raw_text,
        **local_plan,
    }
    if save:
        save_premarket_plan(plan)
    return plan


def save_premarket_plan(plan: dict[str, Any], path: Path = PREMARKET_PLAN_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")


def load_premarket_plan(path: Path = PREMARKET_PLAN_FILE) -> dict[str, Any]:
    """读取已保存的盘前锚定计划（优先 state/ 跨设备 Git 同步文件；若仅存在旧 data/ 文件则自动平滑迁移）."""
    for p_try, is_legacy in [(path, False), (LEGACY_PREMARKET_PLAN_FILE, True)]:
        if p_try.exists():
            try:
                data = json.loads(p_try.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("sector_anchors"):
                    if is_legacy and path == PREMARKET_PLAN_FILE:
                        save_premarket_plan(data, path=path)
                    return data
            except Exception:
                pass
    return parse_premarket_strategy(DEFAULT_PREMARKET_TEXT, use_ai=False, save=True)


# ==============================================================================
# 3. 次日早盘实时锚定核验 & 板块综合情绪加分计算
# ==============================================================================

def evaluate_anchors_and_sentiment_live(
    plan: dict[str, Any],
    news_analysis: dict[str, Any] | None = None,
    quote_source: str = "tencent",
    simulate_prev_close: bool = False,
) -> dict[str, Any]:
    """拉取 0 积分实时盘口，核验盘前锚定满足情况，并合成「新闻利好 + 锚定兑现」板块综合情绪分.

    时段保护：
    - 工作日 09:25 起（竞价/早盘/盘中/盘后）：实时按当日盘口判定锚定是否兑现；
    - 周末或工作日 09:25 前（尚未开盘）：默认不把上一交易日收盘涨停误判为今日已兑现，
      仅生效新闻利好分 + 主推板块轻度先验加分；若开启 `simulate_prev_close=True` 则允许用上日盘口模拟演练。
    """
    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))
    is_weekday = now_dt.weekday() < 5
    is_live_session = bool(is_weekday and hhmm >= 925)
    can_score_anchors = bool(is_live_session or simulate_prev_close)
    session_note = (
        "📡 实时盘口核验中（竞价/盘中/盘后）"
        if is_live_session
        else ("🧪 盘前模拟演练模式（使用上一交易日收盘快照）" if simulate_prev_close else "🕒 盘前未开盘（09:25 竞价后自动实时核验锚定；当前仅生效新闻催化分）")
    )
    sector_anchors = plan.get("sector_anchors") or []
    market_anchor = plan.get("market_anchor") or {}
    idx_sym = str(market_anchor.get("index_symbol") or "000001.SH")
    pioneer = market_anchor.get("pioneer") or {}
    all_syms: list[str] = [idx_sym]
    if pioneer.get("symbol") and pioneer["symbol"] not in all_syms:
        all_syms.append(pioneer["symbol"])
    for sec in sector_anchors:
        for e in sec.get("etfs") or []:
            if e not in all_syms:
                all_syms.append(e)
        for rl in sec.get("rules") or []:
            for s in rl.get("stocks") or []:
                sym = s["symbol"]
                if sym not in all_syms:
                    all_syms.append(sym)

    snaps = fetch_tencent_realtime_snapshots(all_syms) if all_syms else {}

    # 0. 大盘支撑/压力破位判定 + 全市场情绪先锋实时评估
    idx_sp = snaps.get(idx_sym, {})
    idx_now = float(idx_sp.get("Now", 0) or 0)
    idx_pre = float(idx_sp.get("LastClose", 0) or 0)
    idx_low = float(idx_sp.get("Min", 0) or 0)
    idx_pct = round((idx_now / idx_pre - 1.0) * 100.0, 2) if (idx_now > 0 and idx_pre > 0) else None
    supports = [float(x) for x in (market_anchor.get("supports") or [])]
    resistances = [float(x) for x in (market_anchor.get("resistances") or [])]
    sup1 = supports[0] if len(supports) >= 1 else None
    sup2 = supports[1] if len(supports) >= 2 else None
    res1 = resistances[0] if len(resistances) >= 1 else None
    res2 = resistances[1] if len(resistances) >= 2 else None

    index_level = "normal"  # "severe_break" | "support_break" | "box" | "breakout" | "premarket"
    if not can_score_anchors:
        index_status = f"🕒 盘前待开盘（昨收 {idx_now:.2f}）" if idx_now > 0 else "🕒 盘前待开盘"
        index_action = f"09:25 竞价后实时盯紧支撑 {supports or '—'} / 压力 {resistances or '—'}"
        index_level = "premarket"
    elif idx_now > 0:
        if sup2 is not None and idx_now < sup2:
            index_status = f"🚨 严重破位！跌破强支撑 {sup2:.0f}（现 {idx_now:.2f}）"
            index_action = "大盘有效击穿第二支撑位，严禁追高，优先防守/控仓观望，仅看逆指数抱团或等午后底部结构"
            index_level = "severe_break"
        elif sup1 is not None and idx_now < sup1:
            index_status = f"⚠️ 跌破第一支撑 {sup1:.0f}（现 {idx_now:.2f}，距强撑 {idx_now - (sup2 or sup1):+.1f}点）"
            index_action = "大盘失守第一支撑，收缩仓位、禁追高位股，聚焦逆势核心或等待企稳反抽"
            index_level = "support_break"
        elif res2 is not None and idx_now >= res2:
            index_status = f"🚀 突破强压力 {res2:.0f}（现 {idx_now:.2f}）"
            index_action = "大盘强势突破上方强压，积极顺势做多兑现主线与高辨识度核心"
            index_level = "breakout"
        elif res1 is not None and idx_now >= res1:
            index_status = f"🔥 突破第一压力 {res1:.0f}（现 {idx_now:.2f}）"
            index_action = "大盘转强突破第一压制，关注顺指数主线与形态新高票"
            index_level = "breakout"
        else:
            dist_s1 = f"距支撑{sup1:.0f}还有+{idx_now - sup1:.1f}点" if sup1 else ""
            dist_r1 = f"距压力{res1:.0f}差{res1 - idx_now:.1f}点" if res1 else ""
            index_status = f"🟡 区间震荡未破位（现 {idx_now:.2f}）"
            index_action = " / ".join(x for x in [dist_s1, dist_r1] if x) or "未破支撑，按板块锚定兑现度优中选优"
            index_level = "box"
    else:
        index_status = "⏳ 暂未获取指数盘口"
        index_action = "点击刷新重测"

    # 盘中最低价是否曾经破位（防盘中下探破位反抽漏看）
    intraday_touched_break = bool(can_score_anchors and idx_low > 0 and sup1 is not None and idx_low < sup1 and idx_now >= sup1)
    if intraday_touched_break:
        index_action = f"盘中曾下探 {idx_low:.2f} 破 {sup1:.0f} 后拉回（回踩承接） | " + index_action

    pio_eval: dict[str, Any] = {"name": pioneer.get("name") or "未配置", "symbol": pioneer.get("symbol") or ""}
    if pioneer.get("symbol"):
        psp = snaps.get(pioneer["symbol"], {})
        p_now = float(psp.get("Now", 0) or 0)
        p_pre = float(psp.get("LastClose", 0) or 0)
        p_pct = round((p_now / p_pre - 1.0) * 100.0, 2) if (p_now > 0 and p_pre > 0) else None
        pio_eval["now"] = p_now
        pio_eval["pct"] = p_pct
        if not can_score_anchors:
            pio_eval["status"] = f"🕒 盘前待核验（昨收 {p_now:.2f}）" if p_now > 0 else "🕒 盘前待核验"
        elif p_pct is None:
            pio_eval["status"] = "⏳ 待开盘"
        elif p_pct >= 9.4:
            pio_eval["status"] = f"🚀 先锋封板({p_pct:+.2f}%) · 情绪强修复"
        elif p_pct >= 3.0:
            pio_eval["status"] = f"🔥 先锋走强({p_pct:+.2f}%) · 情绪偏暖"
        elif p_pct > -4.0:
            pio_eval["status"] = f"🟡 先锋震荡({p_pct:+.2f}%) · 情绪中性"
        else:
            pio_eval["status"] = f"🚨 先锋大跌({p_pct:+.2f}%) · 情绪核按预警"

    market_anchor_eval = {
        "index_name": market_anchor.get("index_name") or "上证指数",
        "index_symbol": idx_sym,
        "index_now": idx_now,
        "index_pct": idx_pct,
        "index_low": idx_low,
        "supports": supports,
        "resistances": resistances,
        "index_level": index_level,
        "index_status": index_status,
        "index_action": index_action,
        "premarket_temp": market_anchor.get("premarket_temp"),
        "pioneer": pio_eval,
    }
    zt_pools = {}
    try:
        zt_pools = fetch_shortline_pools()
    except Exception:
        zt_pools = {}
    zt_df = zt_pools.get("zt_pool") if isinstance(zt_pools, dict) else pd.DataFrame()
    live_zt_codes: set[str] = set()
    if isinstance(zt_df, pd.DataFrame) and not zt_df.empty and "代码" in zt_df.columns:
        live_zt_codes = set(zt_df["代码"].astype(str).str.slice(0, 6))

    # 1. 新闻利好板块底分
    theme_news_score: dict[str, float] = {}
    theme_news_reason: dict[str, str] = {}
    if news_analysis and news_analysis.get("ok"):
        for item in news_analysis.get("bullish_themes") or []:
            th = item["theme"]
            sc = float(item.get("score") or 0.0)
            theme_news_score[th] = round(sc, 1)
            theme_news_reason[th] = f"📰新闻(+{sc:.0f}:{item.get('reason','')[:24]})"

    # 2. 逐板块核验盘前锚定条件
    sector_eval_rows: list[dict[str, Any]] = []
    rule_detail_rows: list[dict[str, Any]] = []
    theme_anchor_score: dict[str, float] = {}
    theme_anchor_reason: dict[str, list[str]] = {}
    anchor_boost_symbols: dict[str, str] = {}

    for sec in sector_anchors:
        sec_name = sec["sector_name"]
        m_themes = sec.get("mapped_themes") or []
        p_mult = float(sec.get("priority_mult") or 1.0)
        sec_score = 0.0
        met_cnt = 0
        warn_cnt = 0
        total_rules = len(sec.get("rules") or [])
        sec_highlights: list[str] = []

        # ETF 实时快照摘要
        etf_parts = []
        for esym in (sec.get("etfs") or [])[:4]:
            es = snaps.get(esym, {})
            ep, epc = float(es.get("Now", 0) or 0), float(es.get("LastClose", 0) or 0)
            if ep > 0 and epc > 0:
                epct = (ep / epc - 1.0) * 100.0
                etf_parts.append(f"{esym[:6]}({epct:+.1f}%)")

        for rl in sec.get("rules") or []:
            role = rl.get("role", "core_upgrade")
            ttype = rl.get("target_type", "zt")
            stks = rl.get("stocks") or []
            need = max(1, int(rl.get("min_needed") or 1))
            w = float(rl.get("weight") or 10.0)

            hit_stks: list[str] = []
            rush_stks: list[str] = []
            dump_stks: list[str] = []
            snap_parts: list[str] = []

            for s in stks:
                sym = s["symbol"]
                nm = s["name"]
                sp = snaps.get(sym, {})
                now_p = float(sp.get("Now", 0) or 0)
                pre_c = float(sp.get("LastClose", 0) or 0)
                pct = round((now_p / pre_c - 1.0) * 100.0, 2) if (now_p > 0 and pre_c > 0) else None
                is_20cm = sym.startswith(("300", "301", "688"))
                zt_line = 19.2 if is_20cm else 9.4
                dt_line = -19.0 if is_20cm else -9.4

                if pct is None:
                    snap_parts.append(f"{nm}(待开盘)")
                    continue
                snap_parts.append(f"{nm}({pct:+.1f}%)")
                is_zt_now = (sym[:6] in live_zt_codes) or (pct >= zt_line)

                if ttype == "zt":
                    if is_zt_now:
                        hit_stks.append(nm)
                        anchor_boost_symbols[sym] = f"🎯盘前锚定封板({sec_name})"
                    elif pct >= 4.5:
                        rush_stks.append(nm)
                        anchor_boost_symbols.setdefault(sym, f"🎯盘前点名走强({sec_name})")
                    elif pct <= -5.0:
                        dump_stks.append(nm)
                elif ttype == "red5":
                    if pct >= 5.0:
                        hit_stks.append(nm)
                        anchor_boost_symbols[sym] = f"🎯中军大涨助攻({sec_name})"
                    elif pct >= 2.5:
                        rush_stks.append(nm)
                    elif pct <= -4.0:
                        dump_stks.append(nm)
                elif ttype == "not_dt":
                    if pct > -5.0 and pct > dt_line:
                        hit_stks.append(nm)
                    else:
                        dump_stks.append(nm)

            # 判定该规则得分与状态
            rule_sc = 0.0
            if not can_score_anchors:
                status_str = "🕒 盘前待开盘"
                rule_sc = 0.0
            elif ttype == "theme_zt_cnt":
                status_str = "⏳ 盘中观摩"
                rule_sc = 0.0
            elif len(hit_stks) >= need:
                status_str = "✅ 已满足"
                rule_sc = round(w * p_mult, 1)
                met_cnt += 1
                sec_highlights.append(f"{','.join(hit_stks[:2])}达标")
            elif role == "core_upgrade" and len(dump_stks) >= max(1, len(stks) // 2 + (1 if len(stks) == 1 else 0)):
                status_str = "❌ 补跌背刺"
                rule_sc = -12.0
                warn_cnt += 1
                sec_highlights.append(f"⚠️{','.join(dump_stks[:2])}深水背刺")
            elif role == "risk_veto" and dump_stks:
                status_str = "❌ 触发否决"
                rule_sc = -10.0
                warn_cnt += 1
                sec_highlights.append(f"⚠️{','.join(dump_stks[:2])}跌停/深水")
            elif (len(hit_stks) + len(rush_stks)) >= need and rush_stks:
                status_str = "🔥 冲刺预热"
                rule_sc = round(w * 0.45 * p_mult, 1)
                sec_highlights.append(f"{','.join(rush_stks[:2])}冲刺")
            else:
                status_str = "⏳ 观察中"
                rule_sc = 0.0

            sec_score += rule_sc
            rule_detail_rows.append({
                "盘前板块": sec_name,
                "主线映射": " / ".join(m_themes),
                "锚定条件": rl.get("condition_text", ""),
                "实时盘口": " · ".join(snap_parts[:6]) if snap_parts else "—",
                "状态": status_str,
                "情绪加分": f"{rule_sc:+.1f}",
            })

        # 按板块主推权重动态封顶锚定分：主推核心最高+30，普通观察支线封顶+16，弱市备选封顶+14（防冷门支线反客为主）
        sec_cap = 30.0 if p_mult >= 1.2 else (14.0 if p_mult < 0.95 else 16.0)
        sec_score = round(max(-15.0, min(sec_cap, sec_score)), 1)
        # 盘前未开盘时，对大神明确主推板块给一个温和先验提示分（+4），待 09:25 后自动转为实盘核验
        if not can_score_anchors and p_mult > 1.1:
            sec_score = 4.0
            sec_highlights.append("盘前主推先验")
        # 汇总到对应 16 大标准主线（取最高/叠加并限制在 [-15, +30]）
        for th in m_themes:
            prev_s = theme_anchor_score.get(th, 0.0)
            if sec_score >= 0:
                theme_anchor_score[th] = round(min(30.0, prev_s + sec_score), 1)
            else:
                theme_anchor_score[th] = round(max(-15.0, prev_s + sec_score), 1)
            if sec_highlights:
                theme_anchor_reason.setdefault(th, []).append(f"{sec_name}({','.join(sec_highlights[:2])})")

        # 同时把该板块对应的所有盘前点名股做个温和标识（不强行过门槛，只作标注）
        for rl in sec.get("rules") or []:
            for s in rl.get("stocks") or []:
                anchor_boost_symbols.setdefault(s["symbol"], f"🎯盘前点名({sec_name})")

        news_sum_for_sec = max((theme_news_score.get(th, 0.0) for th in m_themes), default=0.0)
        tot_sec_sc = round(sec_score + news_sum_for_sec, 1)
        verdict = (
            "🚀 强兑现·重点加分" if tot_sec_sc >= 18
            else ("🔥 有效催化·加分" if tot_sec_sc >= 8
                  else ("⚠️ 锚定背刺·谨慎" if sec_score < 0 else "⏳ 待盘中确认"))
        )
        sector_eval_rows.append({
            "盘前板块": sec_name,
            "主推度": sec.get("priority", "观察"),
            "映射16大主线": " / ".join(m_themes),
            "锚定兑现": f"{met_cnt}/{total_rules}" + (f" (⚠️{warn_cnt})" if warn_cnt else ""),
            "新闻利好分": round(news_sum_for_sec, 1),
            "锚定兑现分": sec_score,
            "综合情绪分": tot_sec_sc,
            "早盘定调": verdict,
            "关联ETF盘口": " · ".join(etf_parts) if etf_parts else "—",
        })

    # 3. 合成最终 16 大主线 theme_bonus_map & theme_bonus_reasons
    theme_bonus_map: dict[str, float] = {}
    theme_bonus_reasons: dict[str, str] = {}
    all_touched_themes = set(theme_news_score.keys()) | set(theme_anchor_score.keys())
    for th in STANDARD_THEMES:
        if th not in all_touched_themes:
            continue
        ns = theme_news_score.get(th, 0.0)
        as_ = theme_anchor_score.get(th, 0.0)
        tot = round(max(-15.0, min(40.0, ns + as_)), 1)
        if abs(tot) < 0.1 and th not in theme_news_reason:
            continue
        theme_bonus_map[th] = tot
        parts = []
        if th in theme_news_reason:
            parts.append(theme_news_reason[th])
        if as_ != 0.0:
            r_txt = "；".join(theme_anchor_reason.get(th, [])[:2])
            parts.append(f"🎯锚定({as_:+.0f}:{r_txt})" if r_txt else f"🎯锚定({as_:+.0f})")
        theme_bonus_reasons[th] = " + ".join(parts)

    sector_eval_df = pd.DataFrame(sector_eval_rows)
    if not sector_eval_df.empty:
        sector_eval_df = sector_eval_df.sort_values(by=["综合情绪分", "新闻利好分"], ascending=False).reset_index(drop=True)

    return {
        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "is_live_session": is_live_session,
        "session_note": session_note,
        "market_anchor_eval": market_anchor_eval,
        "sector_eval_df": sector_eval_df,
        "rule_detail_df": pd.DataFrame(rule_detail_rows),
        "theme_bonus_map": theme_bonus_map,
        "theme_bonus_reasons": theme_bonus_reasons,
        "anchor_boost_symbols": anchor_boost_symbols,
        "boosted_themes": [th for th, sc in sorted(theme_bonus_map.items(), key=lambda x: x[1], reverse=True) if sc > 0],
    }


# ==============================================================================
# 4. 特殊利好重点监控股票池（独立持久化 + 0 积分实时盘口追踪）
# ==============================================================================

DEFAULT_CATALYST_POOL: list[dict[str, Any]] = [
    {"symbol": "603232.SH", "name": "格尔软件", "catalyst": "网安/量子利好", "tier": "1️⃣ 情绪先锋", "z": 1.53, "overhead": 0.0, "avg5_yi": 10.5, "note": "全市场情绪先锋·零套牢·看开盘秒板带情绪"},
    {"symbol": "002104.SZ", "name": "恒宝股份", "catalyst": "网安/量子利好", "tier": "1️⃣ 连板风向", "z": 2.87, "overhead": 0.0, "avg5_yi": 15.0, "note": "3板最高龙·09:45前看晋级4板(锚定用)"},
    {"symbol": "002212.SZ", "name": "天融信", "catalyst": "网安/量子利好", "tier": "1️⃣ 连板风向", "z": 2.70, "overhead": 0.0, "avg5_yi": 10.0, "note": "2板核心中军·09:45前看晋级3板(锚定用)"},
    {"symbol": "603138.SH", "name": "海量数据", "catalyst": "网安/量子利好", "tier": "1️⃣ 梯队风向", "z": 0.98, "overhead": 9.0, "avg5_yi": 2.6, "note": "首板低位Z=0.98·1进2梯队性价比高"},
    {"symbol": "600120.SH", "name": "浙江东方", "catalyst": "网安/量子利好", "tier": "1️⃣ 梯队风向", "z": 1.00, "overhead": 27.0, "avg5_yi": 6.0, "note": "首板低位Z=1.00·形态健康"},
    {"symbol": "003040.SZ", "name": "楚天龙", "catalyst": "网安/量子利好", "tier": "2️⃣ 重点实战", "z": 1.01, "overhead": 31.0, "avg5_yi": 10.0, "note": "✅健康无长阴·Z=1.01不透支·看分歧承接或放量突破"},
    {"symbol": "600536.SH", "name": "中国软件", "catalyst": "网安/量子利好", "tier": "2️⃣ 重点实战", "z": 0.63, "overhead": 36.0, "avg5_yi": 6.8, "note": "✅健康·缩量十字星蓄势·早盘+0.8%~+3.8%放量即标准场景2"},
    {"symbol": "000997.SZ", "name": "新大陆", "catalyst": "网安/量子利好", "tier": "2️⃣ 重点实战", "z": 0.91, "overhead": 3.0, "avg5_yi": 3.8, "note": "✅健康·头顶仅3%零套牢·稳健右侧趋势"},
    {"symbol": "600446.SH", "name": "金证股份", "catalyst": "网安/量子利好", "tier": "2️⃣ 重点实战", "z": 1.88, "overhead": 0.0, "avg5_yi": 6.5, "note": "✅健康·头顶0%套牢·Z略偏热忌追高仅看回踩低吸"},
    {"symbol": "002268.SZ", "name": "电科网安", "catalyst": "网安/量子利好", "tier": "3️⃣ 压制待破", "z": 1.82, "overhead": 10.0, "avg5_yi": 35.0, "note": "⚠️带长阴压制·54亿大中军·等放量过前高再看"},
    {"symbol": "601360.SH", "name": "三六零", "catalyst": "网安/量子利好", "tier": "3️⃣ 压制待破", "z": 1.61, "overhead": 23.0, "avg5_yi": 20.0, "note": "⚠️带长阴压制·看能否放量站稳均价反包"},
    {"symbol": "002017.SZ", "name": "东信和平", "catalyst": "网安/量子利好", "tier": "3️⃣ 压制待破", "z": 2.14, "overhead": 13.0, "avg5_yi": 25.0, "note": "⚠️带长阴压制·Z=2.14偏高·只看不追"},
    {"symbol": "002439.SZ", "name": "启明星辰", "catalyst": "网安/量子利好", "tier": "⚠️ 解禁风向", "z": 2.19, "overhead": 0.0, "avg5_yi": 15.0, "note": "🚨30日解禁红线·只看板块情绪风向不主买"},
    {"symbol": "003029.SZ", "name": "吉大正元", "catalyst": "网安/量子利好", "tier": "⚠️ 解禁风向", "z": 1.12, "overhead": 7.0, "avg5_yi": 9.0, "note": "🚨30日解禁红线·只看板块情绪风向不主买"},
]


def load_catalyst_pool(path: Path = CATALYST_POOL_FILE) -> list[dict[str, Any]]:
    """加载特殊利好重点监控池（首次自动初始化今日网安/量子利好池）."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    save_catalyst_pool(DEFAULT_CATALYST_POOL, path=path)
    return list(DEFAULT_CATALYST_POOL)


def save_catalyst_pool(items: list[dict[str, Any]], path: Path = CATALYST_POOL_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def add_to_catalyst_pool(
    new_items: list[dict[str, Any]],
    path: Path = CATALYST_POOL_FILE,
) -> list[dict[str, Any]]:
    """增量合并添加标的到特殊利好监控池（按 symbol 去重更新）."""
    cur = load_catalyst_pool(path)
    idx_map = {str(x["symbol"]).upper(): i for i, x in enumerate(cur)}
    stock_idx = _load_stock_name_index()
    for raw in new_items:
        raw_sym = str(raw.get("symbol") or "").strip().upper()
        if not raw_sym:
            continue
        if len(raw_sym) == 6 and raw_sym.isdigit():
            sym = f"{raw_sym}.SH" if raw_sym.startswith(("6", "5")) else f"{raw_sym}.SZ"
        elif "." not in raw_sym and raw_sym in stock_idx:
            sym = stock_idx[raw_sym][0]
        else:
            sym = raw_sym
        nm = str(raw.get("name") or "").strip()
        if not nm:
            hit = stock_idx.get(sym[:6])
            nm = hit[1] if hit else sym
        item = {
            "symbol": sym,
            "name": nm,
            "catalyst": str(raw.get("catalyst") or "特殊利好").strip(),
            "tier": str(raw.get("tier") or "2️⃣ 重点实战").strip(),
            "z": float(raw.get("z") or 0.0),
            "overhead": float(raw.get("overhead") or 0.0),
            "avg5_yi": float(raw.get("avg5_yi") or 0.0),
            "note": str(raw.get("note") or "").strip(),
        }
        if sym in idx_map:
            cur[idx_map[sym]] = item
        else:
            idx_map[sym] = len(cur)
            cur.append(item)
    save_catalyst_pool(cur, path=path)
    return cur


def remove_from_catalyst_pool(symbols: list[str], path: Path = CATALYST_POOL_FILE) -> list[dict[str, Any]]:
    rm = {str(s).strip().upper() for s in symbols}
    cur = [x for x in load_catalyst_pool(path) if str(x.get("symbol", "")).upper() not in rm]
    save_catalyst_pool(cur, path=path)
    return cur


def fetch_catalyst_pool_live(path: Path = CATALYST_POOL_FILE) -> pd.DataFrame:
    """拉取 0 积分实时盘口，生成特殊利好重点监控实时看板 DataFrame."""
    pool = load_catalyst_pool(path)
    if not pool:
        return pd.DataFrame()
    syms = [str(x["symbol"]).upper() for x in pool]
    snaps = fetch_tencent_realtime_snapshots(syms)

    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))
    is_live = bool(now_dt.weekday() < 5 and hhmm >= 925)
    if 925 <= hhmm < 930:
        day_frac = 0.05
    elif hhmm < 925 or hhmm >= 1500:
        day_frac = 1.0
    elif hhmm <= 1130:
        day_frac = min(1.0, max(5, (now_dt.hour - 9) * 60 + (now_dt.minute - 30)) / 240.0)
    elif hhmm < 1300:
        day_frac = 0.5
    else:
        day_frac = min(1.0, (120 + max(1, (now_dt.hour - 13) * 60 + now_dt.minute)) / 240.0)

    rows = []
    for it in pool:
        sym = str(it["symbol"]).upper()
        sp = snaps.get(sym, {})
        now_p = float(sp.get("Now", 0) or 0)
        pre_c = float(sp.get("LastClose", 0) or 0)
        opn_p = float(sp.get("Open", 0) or 0)
        avg_p = float(sp.get("Average", 0) or 0)
        amt_yi = float(sp.get("Amount", 0) or 0) / 1e4
        pct = round((now_p / pre_c - 1.0) * 100.0, 2) if (now_p > 0 and pre_c > 0) else None
        open_pct = round((opn_p / pre_c - 1.0) * 100.0, 2) if (opn_p > 0 and pre_c > 0) else None
        vs_vwap = round((now_p / avg_p - 1.0) * 100.0, 2) if (now_p > 0 and avg_p > 0) else None
        avg5_yi = float(it.get("avg5_yi") or 0)
        vr_est = round((amt_yi / day_frac) / avg5_yi, 2) if (is_live and amt_yi > 0 and avg5_yi > 0) else None

        if not is_live:
            sig = "🕒 待09:25开盘"
        elif pct is None:
            sig = "⏳ 无盘口"
        elif pct >= 9.4:
            sig = "🚀 强势封板"
        elif pct >= 4.5:
            sig = "🔥 放量冲板"
        elif 0.8 <= pct <= 3.8 and (vs_vwap is None or vs_vwap >= -0.3):
            sig = "✅ 黄金启动区"
        elif -3.5 <= pct < 0.8 and (vs_vwap is None or vs_vwap >= -1.5):
            sig = "🟢 分歧承接观察"
        elif pct <= -5.0:
            sig = "🚨 深水预警"
        else:
            sig = "🟡 震荡跟踪"

        rows.append({
            "利好主题": it.get("catalyst", "特殊利好"),
            "梯队定位": it.get("tier", "2️⃣ 重点实战"),
            "名称(代码)": f"{it['name']} ({sym[:6]})",
            "实时状态": sig,
            "现价": round(now_p, 2) if now_p > 0 else None,
            "实时涨跌(%)": pct,
            "开盘(%)": open_pct,
            "站分时均价(%)": vs_vwap,
            "成交额(亿)": round(amt_yi, 2) if amt_yi > 0 else 0.0,
            "预估量比": vr_est,
            "拉伸Z": round(float(it.get("z") or 0.0), 2),
            "20日套牢(%)": round(float(it.get("overhead") or 0.0), 0),
            "重点监控要点": it.get("note", ""),
            "_symbol": sym,
            "_name": it["name"],
        })
    return pd.DataFrame(rows)
