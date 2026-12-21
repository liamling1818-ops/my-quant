"""每日涨停原因总结与连板梯队复盘模块（东方财富公开涨停池 + 通达信官方涨停归因）.

数据来源（100% 真实，绝不编造）：
1. 东方财富公开涨停池（getTopicZTPool）：精准连板数、首次/最后封板时间、封单金额、炸板次数、换手率、所属行业。
2. 通达信官方 tdxAIDATA（经 TdxMetaCache 本地缓存，省积分）：官方 `最新涨停` 原因总结、所属概念、最新公告、减持排雷。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import httpx
import pandas as pd

from config import BASE_DIR
from monitor.market_scanner import TdxMetaCache

OVERRIDES_FILE = BASE_DIR / "data" / "custom_theme_overrides.json"
GURU_THEME_TAGS_FILE = BASE_DIR / "data" / "guru_theme_tags.json"

# 主线题材归并词典（严格按“游资热门优先级”从高到低排列，由当日涨停群体重合度自然投票决定）
THEME_MERGE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("AI应用/DeepSeek", ("DeepSeek", "deepseek", "智谱AI", "AIGC", "ChatGPT", "Sora", "AI智能体", "AI应用", "大模型", "词元经济", "腾讯混元", "文心一言", "豆包", "AI语料", "云计算", "算力租赁", "数据要素", "数据确权", "智慧政务", "东数西算")),
    ("华为概念", ("华为概念", "华为鸿蒙", "鸿蒙", "华为海思", "华为昇腾", "昇腾", "华为算力", "华为鲲鹏", "华为盘古", "华为汽车")),
    ("机器人", ("宇树", "机器人", "人形", "减速器", "丝杠", "机器视觉", "外骨骼", "传感器", "精密传动", "灵巧手")),
    ("量子科技/AI安全", ("量子", "后量子密码", "抗量子密码", "AI安全", "网安", "信息安全", "网络安全", "密码", "数据安全", "信创", "托管安全", "零信任", "数字认证", "信安", "加密")),
    ("海南自贸", ("海南", "自贸港")),
    ("AI终端/消费电子", ("AI眼镜", "端侧", "消费电子", "声学", "智能穿戴", "无线耳机", "苹果概念", "AI手机")),
    ("芯片/半导体", ("芯片", "半导体", "存储", "先进封装", "光刻", "晶圆", "PCB", "集成电路", "摩尔线程", "碳化硅", "MLCC")),
    ("5G/算力通信", ("5G", "6G", "光通信", "光纤", "算力", "CPO", "液冷", "通信设备", "数据中心", "服务器")),
    ("低空/商业航天", ("低空", "无人机", "飞行汽车", "商业航天", "卫星", "军工", "航空")),
    ("电力/储能", ("电力", "储能", "电网", "核电", "风电", "绿色电力", "充电桩", "特高压", "抽水蓄能", "虚拟电厂")),
    ("光伏/新能源", ("光伏", "锂电", "固态电池", "氢能", "新能源", "风能", "碳中和")),
    ("汽车/零部件", ("汽车", "零部件", "智能驾驶", "无人驾驶", "车联网", "特斯拉", "赛力斯", "换电")),
    ("新零售/大消费", ("零售", "百货", "免税", "餐饮", "旅游", "酒店", "食品", "白酒", "预制菜", "跨境电商", "纺织", "家电")),
    ("医药/医疗", ("医药", "医疗", "中药", "创新药", "生物疫苗", "眼科", "医美", "养老", "质子治疗")),
    ("有色/化工/周期", ("黄金", "有色", "稀土", "化工", "化纤", "煤炭", "钢铁", "石油", "天然气")),
    ("房地产/基建", ("房地产", "地产", "物业", "基建", "建材", "新型城镇", "水泥", "工程", "一带一路")),
]

STANDARD_THEMES: list[str] = [name for name, _ in THEME_MERGE_RULES]
THEME_HOT_PRIORITY: dict[str, int] = {
    name: len(THEME_MERGE_RULES) - i for i, (name, _) in enumerate(THEME_MERGE_RULES)
}
TRADITIONAL_THEMES = {"房地产/基建", "有色/化工/周期"}


def load_theme_overrides(path: Path = OVERRIDES_FILE) -> dict[str, str]:
    """读取用户手动纠偏的 {6位代码: 标准主线名} 字典."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        # 严格校验只保留标准主线类目内的值
        return {
            str(k).strip(): str(v).strip()
            for k, v in raw.items()
            if str(v).strip() in STANDARD_THEMES
        }
    except Exception:
        return {}


def save_theme_override(code6: str, theme: str, path: Path = OVERRIDES_FILE) -> dict[str, str]:
    """保存单只个股的主线纠偏（严格限制在 STANDARD_THEMES 选项内）."""
    clean_code = code6.strip().split(".")[0]
    if theme not in STANDARD_THEMES:
        raise ValueError(f"非法主线类目：{theme}，必须从标准主线选项中选择")
    data = load_theme_overrides(path)
    data[clean_code] = theme
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def delete_theme_override(code6: str, path: Path = OVERRIDES_FILE) -> dict[str, str]:
    """删除某只个股的手动纠偏，恢复自动归类."""
    clean_code = code6.strip().split(".")[0]
    data = load_theme_overrides(path)
    if clean_code in data:
        del data[clean_code]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def load_guru_theme_tags(path: Path = GURU_THEME_TAGS_FILE) -> dict[str, str]:
    """读取由每日大神复盘沉淀的 {6位代码: 标准主线名} 字典（第一顺位归类库）."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        out: dict[str, str] = {}
        for k, v in raw.items():
            theme = v.get("theme", "") if isinstance(v, dict) else str(v)
            theme = str(theme).strip()
            if theme in STANDARD_THEMES:
                out[str(k).strip().split(".")[0]] = theme
        return out
    except Exception:
        return {}


def save_guru_theme_tags(
    updates: dict[str, dict | str],
    source: str = "",
    path: Path = GURU_THEME_TAGS_FILE,
) -> dict[str, dict]:
    """增量合并保存大神复盘归类标签（严格校验标准主线名，幂等更新）."""
    existing: dict[str, dict] = {}
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                existing = raw
        except Exception:
            existing = {}

    for code, val in updates.items():
        c6 = str(code).strip().split(".")[0]
        if isinstance(val, dict):
            th = str(val.get("theme", "")).strip()
            nm = str(val.get("name", "")).strip()
            src = str(val.get("source", source)).strip()
        else:
            th = str(val).strip()
            nm = existing.get(c6, {}).get("name", "")
            src = source
        if th in STANDARD_THEMES and len(c6) == 6:
            existing[c6] = {"theme": th, "name": nm, "source": src}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return existing


def _get_candidate_themes_with_hits(
    zt_reason: str,
    concepts: list[str],
    industry: str = "",
    themes: list[str] | None = None,
) -> dict[str, int]:
    """提取单只股票具备的候选主线及其加权本色贴合分（zt_reason / 所属主题按 3 倍权重，泛概念按 1 倍权重）."""
    reason_text = str(zt_reason or "")
    themes_text = " ".join(list(themes or []))
    concepts_text = " ".join([industry] + list(concepts[:12]))

    hit_counts: dict[str, int] = {}
    for theme_name, kws in THEME_MERGE_RULES:
        r_hits = sum(1 for k in kws if k in reason_text)
        t_hits = sum(1 for k in kws if k in themes_text)
        c_hits = sum(1 for k in kws if k in concepts_text)
        weighted = r_hits * 3 + t_hits * 3 + c_hits
        if weighted > 0:
            hit_counts[theme_name] = weighted

    non_trad = {t: c for t, c in hit_counts.items() if t not in TRADITIONAL_THEMES}
    if non_trad:
        return non_trad
    if hit_counts:
        return hit_counts

    generic = {"股权激励", "业绩预增", "定增", "回购", "摘帽", "次新股", "重组", "扭亏"}
    if reason_text:
        parts = [p.strip() for p in reason_text.replace("＋", "+").split("+") if p.strip()]
        picked = next((p for p in parts if p not in generic), "")
        if picked:
            return {picked: 1}
    return {industry or "其他题材": 1}


def _get_candidate_themes(
    zt_reason: str,
    concepts: list[str],
    industry: str = "",
    themes: list[str] | None = None,
) -> list[str]:
    """提取单只股票具备的全部候选主线列表."""
    return list(_get_candidate_themes_with_hits(zt_reason, concepts, industry=industry, themes=themes).keys())


def _assign_themes_3tier(
    items_with_candidates: list[dict],
    overrides: dict[str, str],
    corr_lookup: dict[tuple[str, str], float] | None = None,
    theme_universe_size: dict[str, int] | None = None,
    guru_tags: dict[str, str] | None = None,
) -> list[str]:
    """4 层精准主线归类引擎：
    第 1 层（最高）：人工下拉纠偏（custom_theme_overrides.json）；
    第 2 层（大神复盘第一顺位）：每日大神复盘沉淀的个股板块归类（guru_theme_tags.json）；
    第 3 层（官方铁证）：通达信官方 `最新涨停` 原因明确命中的核心主线（按第一主因顺序）；
    第 4 层（自动兜底）：按「所属主题3倍加权 + 涨停浓度 + 近15日走势相关性 + 游资热门度」打分。
    """
    corr_map = corr_lookup or {}
    univ_size = theme_universe_size or {}
    guru_map = guru_tags if guru_tags is not None else load_guru_theme_tags()
    rules_dict = dict(THEME_MERGE_RULES)

    # 先统计当天各候选主线的涨停家数，用于计算「涨停浓度 = 当日涨停数 / 板块样本基数」
    day_counts: dict[str, int] = defaultdict(int)
    for it in items_with_candidates:
        for th in set(it["candidates"]):
            if th != "其他题材":
                day_counts[th] += 1

    assigned: list[str] = []
    for it in items_with_candidates:
        c6 = str(it.get("code6", "")).strip()
        # 第 1 层：人工下拉纠偏
        if c6 and c6 in overrides:
            assigned.append(overrides[c6])
            continue
        # 第 2 层：大神复盘第一顺位归类
        if c6 and c6 in guru_map:
            assigned.append(guru_map[c6])
            continue

        cands = it["candidates"]
        if not cands:
            assigned.append("其他题材")
            continue

        reason_text = str(it.get("zt_reason", "") or "")
        # 第 2 层：官方涨停原因明确命中（优先非传统主线，按“最早出现位置 -> 原因命中词数 -> 游资热门度”排序）
        if reason_text:
            reason_hits = [
                th for th in cands if th in rules_dict and any(k in reason_text for k in rules_dict[th])
            ]
            non_trad_hits = [th for th in reason_hits if th not in TRADITIONAL_THEMES]
            if non_trad_hits:
                def _reason_rank(th: str) -> tuple[int, int, int]:
                    matched_pos = [reason_text.find(k) for k in rules_dict[th] if k in reason_text]
                    first_pos = min(matched_pos) if matched_pos else 9999
                    # 位置越靠前（-first_pos 越大）、命中词数越多、游资优先级越高 -> 越优先
                    return (-first_pos, len(matched_pos), THEME_HOT_PRIORITY.get(th, 0))

                non_trad_hits.sort(key=_reason_rank, reverse=True)
                assigned.append(non_trad_hits[0])
                continue
            if reason_hits:
                assigned.append(reason_hits[0])
                continue

        # 第 3 层：走势相关性 + 个股本色贴合度(命中词数) + 温和涨停浓度(防虹吸) + 游资热门度
        cand_hits = it.get("cand_hits") or {}

        def _score_auto(th: str) -> float:
            corr = float(corr_map.get((c6, th), 0.0))
            base_sz = max(int(univ_size.get(th, 60)), 25)
            density = day_counts.get(th, 0) / base_sz
            hit_bonus = min(int(cand_hits.get(th, 1)), 9) * 0.045
            hot_bonus = THEME_HOT_PRIORITY.get(th, 0) * 0.008
            return corr * 1.0 + hit_bonus + density * 0.8 + hot_bonus

        best = max(cands, key=_score_auto)
        assigned.append(best)
    return assigned


def _extract_merged_themes(
    zt_reason: str,
    concepts: list[str],
    industry: str = "",
    themes: list[str] | None = None,
) -> list[str]:
    """单股归类兼容接口（用于单股查询测试，按游资热门优先级返回主线）."""
    cands = _get_candidate_themes(zt_reason, concepts, industry=industry, themes=themes)
    return cands[:2]


def _infer_daily_bar_style(
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    pre_close: float,
    fbt_str: str = "",
    zbc: int = 0,
) -> tuple[str, int, float]:
    """判断单只涨停股的封板形态与强弱评分（支持东财精确首封时间 & 历史日线形态代理）.

    返回: (板型短标签, 形态强弱分 0~4, 开盘涨幅%)
    """
    open_pct = ((open_p / pre_close - 1.0) * 100.0) if (pre_close > 0 and open_p > 0) else 0.0

    # 若有东财精确首封时间（最新交易日）
    if fbt_str and fbt_str != "—":
        if fbt_str == "09:25:00" and zbc == 0:
            return "一字", 4, open_pct
        if fbt_str == "09:25:00" and zbc > 0:
            return f"T字(炸{zbc})", 3, open_pct
        if fbt_str <= "09:35:00" and zbc == 0:
            return f"秒板({fbt_str[:5]})", 3, open_pct
        if fbt_str <= "10:15:00" and zbc == 0:
            return f"早盘({fbt_str[:5]})", 2, open_pct
        if zbc > 0:
            return f"回封(炸{zbc})", 1, open_pct
        return f"换手({fbt_str[:5]})", 1, open_pct

    # 历史交易日：使用日线 OHLC 精确识别一字/T字/高开秒板/换手板
    if high_p > 0 and abs(open_p - high_p) <= high_p * 0.001:
        if abs(low_p - high_p) <= high_p * 0.001:
            return "一字", 4, open_pct
        return "T字", 3, open_pct
    if open_pct >= 5.0:
        return "高开秒板", 3, open_pct
    if open_pct >= 2.0:
        return "高开强板", 2, open_pct
    return "换手板", 1, open_pct


def _dragon_sort_key(item: dict) -> tuple:
    """龙头硬排序键（降序排列，越大越靠前）：
    1. 连板高度 lbc（越高越强）
    2. 形态强弱分 style_rank（一字4 > T字/秒板3 > 早盘/高开2 > 换手/炸板1）
    3. 首封时间越早越强（有 fbt 则按时间反序；否则按开盘涨幅 open_pct 降序）
    4. 封单额(万) 或 成交额 降序
    """
    lbc = int(item.get("lbc", 1))
    style_rank = int(item.get("style_rank", 1))
    fbt = str(item.get("fbt", ""))
    # fbt 越小越早，转换为负整数方便降序
    if fbt and fbt != "—":
        fbt_score = -int(fbt.replace(":", ""))
    else:
        fbt_score = int(float(item.get("open_pct", 0.0)) * 100)
    fund_or_amt = float(item.get("fund_wan", 0.0)) or (float(item.get("amount", 0.0)) / 10000.0)
    return (lbc, style_rank, fbt_score, fund_or_amt)


def _fmt_hhmmss(raw_val) -> str:
    """将东财整数时间（如 92500 / 145612）格式化为 HH:MM:SS."""
    if raw_val is None or raw_val == "":
        return "—"
    s = str(int(raw_val)).zfill(6)
    return f"{s[0:2]}:{s[2:4]}:{s[4:6]}"


def _board_style(fbt_str: str, zbc: int) -> str:
    """根据首次封板时间与炸板次数归类板型."""
    if fbt_str == "09:25:00" and zbc == 0:
        return "一字板"
    if fbt_str == "09:25:00" and zbc > 0:
        return f"T字/一字回封(炸{zbc})"
    if fbt_str <= "09:35:00" and zbc == 0:
        return "早盘秒板"
    if zbc >= 3:
        return f"烂板回封(炸{zbc})"
    if zbc > 0:
        return f"分歧回封(炸{zbc})"
    if fbt_str >= "14:30:00":
        return "尾盘板"
    return "换手封板"


def fetch_eastmoney_zt_pool(trade_date_yyyymmdd: str | None = None) -> tuple[str, list[dict]]:
    """拉取指定交易日的东方财富公开涨停池；若当日非交易日则自动向前顺延寻找最近交易日."""
    url = "https://push2ex.eastmoney.com/getTopicZTPool"
    headers = {"User-Agent": "Mozilla/5.0"}

    if trade_date_yyyymmdd:
        candidates = [trade_date_yyyymmdd.replace("-", "")]
    else:
        today = date.today()
        candidates = [(today - timedelta(days=i)).strftime("%Y%m%d") for i in range(10)]

    for dt_str in candidates:
        params = {
            "ut": "7eea3edcaed734bea9cbfc24409ed989",
            "dpt": "wz.ztzt",
            "Pageindex": 0,
            "pagesize": 300,
            "sort": "lbc:desc",
            "date": dt_str,
        }
        try:
            resp = httpx.get(url, params=params, timeout=10.0, headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data") or {}
            pool = data.get("pool") or []
            if pool:
                qdate = str(data.get("qdate") or dt_str).replace("-", "")
                return f"{qdate[0:4]}-{qdate[4:6]}-{qdate[6:8]}", pool
        except Exception:
            continue

    return "", []


def build_daily_zt_summary(
    trade_date: str | None = None,
    manual_keywords: list[str] | None = None,
) -> dict:
    """构建媲美开盘啦风格的《每日涨停原因与连板梯队总结》.

    返回：
      - trade_date: 实际交易日
      - detail_df: 完整涨停个股明细表（连板、首封、封单额、炸板、板型、官方涨停原因、概念、公告）
      - theme_group_df: 按主线题材/行业分组的涨停梯队总结表
      - stats: 市场涨停生态概览（涨停家数、最高连板、一字板数、炸板回封数、总封单亿）
    """
    manual_kws = [k.strip() for k in (manual_keywords or []) if k.strip()]
    actual_date, pool = fetch_eastmoney_zt_pool(trade_date)
    if not pool:
        return {"trade_date": actual_date, "error": "未获取到该日涨停池数据（可能为非交易日或接口暂不可达）"}

    meta_cache = TdxMetaCache()
    detail_rows = []
    # 按核心归因主题分组（优先取通达信官方涨停原因的首词，缺失时回退行业）
    group_map: dict[str, list[dict]] = defaultdict(list)

    for it in pool:
        code6 = str(it.get("c", "")).strip()
        name = str(it.get("n", "")).strip()
        if not code6 or ("ST" in name.upper()):
            continue

        lbc = int(it.get("lbc") or 1)
        zbc = int(it.get("zbc") or 0)
        fbt = _fmt_hhmmss(it.get("fbt"))
        lbt = _fmt_hhmmss(it.get("lbt"))
        fund_wan = round(float(it.get("fund") or 0.0) / 10000.0, 1)
        price = round(float(it.get("p") or 0.0) / 1000.0, 2)
        pct = round(float(it.get("zdp") or 0.0), 2)
        turnover = round(float(it.get("hs") or 0.0), 2)
        industry = str(it.get("hybk") or "其他").strip()
        style = _board_style(fbt, zbc)

        meta = meta_cache.get_stock_meta(code6)
        zt_reason = meta.get("zt_reason", "") or ""
        concepts = meta.get("concepts", [])
        themes = meta.get("themes", [])
        notice = meta.get("notice", "")[:36] or "—"
        reduce_plan = meta.get("reduce_plan", "")[:20] or "—"

        # 提取东财自带的“几天几板”（如 6天3板）
        zttj = it.get("zttj") or {}
        zt_days = int(zttj.get("days") or lbc)
        zt_ct = int(zttj.get("ct") or lbc)
        streak_label = f"{lbc}连板" if (zt_ct == lbc) else f"{zt_days}天{zt_ct}板"

        # 收集候选主线及本色命中词数
        cands_map = _get_candidate_themes_with_hits(zt_reason, concepts, industry, themes=themes)

        kw_hit = any(
            (k in name) or (k in zt_reason) or (k in industry) or any(k in c for c in concepts)
            for k in manual_kws
        )

        row_obj = {
            "连板": lbc,
            "高度/频率": streak_label,
            "代码": code6,
            "code6": code6,
            "名称": f"⭐ {name}" if kw_hit else name,
            "原始名称": name,
            "主线归类": "",
            "candidates": list(cands_map.keys()),
            "cand_hits": cands_map,
            "zt_reason": zt_reason,
            "板型": style,
            "首封时间": fbt,
            "末封时间": lbt,
            "封单(万)": fund_wan,
            "炸板": zbc,
            "换手(%)": turnover,
            "现价": price,
            "涨幅(%)": pct,
            "涨停原因(通达信官方)": zt_reason or f"行业:{industry}",
            "所属行业": industry,
            "核心概念": "、".join(concepts[:4]) or "—",
            "最新公告": notice,
            "减持排雷": reduce_plan,
        }
        detail_rows.append(row_obj)

    meta_cache.save()

    # 3 层精准归类：人工下拉纠偏 > 官方涨停原因 > 涨停浓度 + 游资热门度
    overrides = load_theme_overrides()
    assigned_themes = _assign_themes_3tier(detail_rows, overrides=overrides)
    for row_obj, th in zip(detail_rows, assigned_themes):
        row_obj["主线归类"] = th
        row_obj.pop("candidates", None)
        row_obj.pop("cand_hits", None)
        row_obj.pop("zt_reason", None)
        row_obj.pop("code6", None)
        group_map[th].append(row_obj)

    detail_df = pd.DataFrame(detail_rows)
    if not detail_df.empty:
        detail_df = detail_df.sort_values(
            ["连板", "首封时间", "封单(万)"], ascending=[False, True, False]
        ).reset_index(drop=True)

    # 聚合按主线题材分组的梯队表
    group_rows = []
    for theme, items in group_map.items():
        items_sorted = sorted(items, key=lambda x: (-x["连板"], x["首封时间"]))
        max_lbc = max(x["连板"] for x in items)
        yizi_cnt = sum(1 for x in items if x["板型"] == "一字板")
        total_fund_yi = round(sum(x["封单(万)"] for x in items) / 10000.0, 2)
        kw_hit = any(k in theme for k in manual_kws)

        ladder_str = "、".join(
            f"{x['原始名称']}({x['高度/频率']}{'/一字' if x['板型'] == '一字板' else ''})"
            for x in items_sorted[:10]
        )
        group_rows.append(
            {
                "主线题材": f"⭐ {theme}" if kw_hit else theme,
                "涨停家数": len(items),
                "最高连板": max_lbc,
                "一字板数": yizi_cnt,
                "板块总封单(亿)": total_fund_yi,
                "连板梯队与代表股": ladder_str,
            }
        )

    theme_group_df = pd.DataFrame(group_rows)
    if not theme_group_df.empty:
        theme_group_df = theme_group_df.sort_values(
            ["涨停家数", "最高连板", "板块总封单(亿)"], ascending=[False, False, False]
        ).reset_index(drop=True)

    stats = {
        "total_zt": len(detail_df),
        "max_streak": int(detail_df["连板"].max()) if not detail_df.empty else 0,
        "yizi_cnt": int((detail_df["板型"] == "一字板").sum()) if not detail_df.empty else 0,
        "lianban_cnt": int((detail_df["连板"] >= 2).sum()) if not detail_df.empty else 0,
        "total_fund_yi": round(float(detail_df["封单(万)"].sum()) / 10000.0, 2) if not detail_df.empty else 0.0,
    }

    return {
        "trade_date": actual_date,
        "detail_df": detail_df.drop(columns=["原始名称", "主主线"], errors="ignore"),
        "theme_group_df": theme_group_df,
        "stats": stats,
    }


def _classify_single_day_stage(
    cur_count: int,
    cur_share: float,
    prev_count: int,
    prev_share: float,
    prev2_share: float,
    max_streak: int,
    prev_max_streak: int,
    rebound_cnt: int,
    first_board_ratio: float,
    dropoff_rate: float,
    broken_high_flag: bool,
    dt_cnt: int = 0,
    big_drop_cnt: int = 0,
) -> str:
    """按 A 股短线 4 维实战指标 + 亏钱效应一票否决，判定单日情绪阶段."""
    if cur_count == 0:
        return "💤 冰点" if prev_share >= 8.0 else "—"

    # 亏钱效应一票否决：当日内部出现 >=2 家跌停 或 大面股数 >= 涨停股数，绝不允许标“高潮”！
    heavy_loss_effect = (dt_cnt >= 2) or (big_drop_cnt >= max(cur_count, 3))

    # 1. 🔥 高潮：无严重亏钱效应 + 有高标(>=2板)或超强宽度，带动大批小弟涨停
    if (not heavy_loss_effect) and (cur_share >= 18.0 or cur_count >= 9) and (max_streak >= 2 or cur_count >= 10):
        return "🔥 高潮"

    # 若涨停很多但同时内部跌停/大面也很多 -> 强制标“分歧”
    if heavy_loss_effect and (cur_share >= 12.0 or cur_count >= 6):
        return "⚖️ 分歧"

    # 2. 🔄 回流：经历前日回落/分歧后，占比显著反弹 + 出现核心反包或低位首板高切低
    if (
        prev_share > 0
        and cur_share >= prev_share * 1.35
        and cur_share >= 8.0
        and (rebound_cnt >= 1 or (broken_high_flag and first_board_ratio >= 0.7))
    ):
        if rebound_cnt >= 1:
            return "🔄 回流(反包)"
        return "🔄 回流(高切低)"

    # 3. 🌱 启动：前 1~2 日沉寂，今日开始出现少量涨停试盘，或突然从冰点拉起
    if prev_share <= 4.0 and prev2_share <= 5.0:
        if cur_count <= 4 and cur_share < 12.0:
            return "🌱 启动"
        return "🚀 强启动"

    # 4. ⚖️ 分歧 / 📉 退潮：前一日较热(>=10%)，今日涨停明显减少或前排变弱/后排掉队/内部大面
    if prev_share >= 10.0 and (
        cur_share <= prev_share * 0.78 or broken_high_flag or dropoff_rate >= 0.55 or heavy_loss_effect
    ):
        if cur_share < 6.0 and rebound_cnt == 0:
            return "📉 退潮"
        return "⚖️ 分歧"

    # 5. 📈 发酵：连续走强、高度或宽度较昨日抬升，且无明显亏钱效应
    if (not heavy_loss_effect) and cur_share >= prev_share and cur_share >= 8.0 and dropoff_rate < 0.6:
        return "📈 发酵"

    # 6. 📉 退潮：前两日有热度，今日持续萎缩至低位且无反包
    if max(prev_share, prev2_share) >= 10.0 and cur_share < 8.0 and rebound_cnt == 0:
        return "📉 退潮"

    return "⚖️ 分歧" if (heavy_loss_effect or cur_share >= 8.0) else "🌱 试盘"


def build_weekly_zt_rotation(
    days: int = 5,
    top_n: int = 10,
    manual_keywords: list[str] | None = None,
) -> dict:
    """基于本地全 A 股数据湖（除 ST）按 4 维指标逐日判定近 N 个交易日各主线情绪周期.

    4 维真实指标（0 积分，全量计算）：
      1. 高度：当日最高连板数（max_streak）
      2. 宽度：当日涨停家数及占全市场涨停比例（count / share%）
      3. 承接/掉队：昨日该板块涨停股今日收跌或炸板断板的比例（dropoff_rate）+ 前排高标是否断板变弱
      4. 反包/高切低：近 5 日曾涨停的核心股断板后今日再次涨停反包（rebound_cnt）+ 首板占比
    """
    from monitor.market_scanner import ALL_LAKE_CONFIG, AllMarketThemeScanner

    manual_kws = [k.strip() for k in (manual_keywords or []) if k.strip()]
    scanner = AllMarketThemeScanner(ALL_LAKE_CONFIG)
    if not scanner.is_lake_ready():
        return {"error": "本地全市场数据湖尚未就绪，无法生成多日轮动视图"}

    df = scanner.load_all_recent_bars(lookback_calendar_days=45)
    if df.empty:
        return {"error": "本地全市场数据湖暂无日线数据"}

    trade_dates = sorted(df["trade_date"].unique())
    sorted_dates = trade_dates[-days:]
    if not sorted_dates:
        return {"error": "未找到有效交易日"}

    # 多取前 6 天用于计算连板数、昨日涨停今日承接、以及核心反包
    lookback_window = trade_dates[-min(len(trade_dates), days + 10):]
    sub_df = df[df["trade_date"].isin(lookback_window)].sort_values(["code6", "trade_date"])

    streak_lookup: dict[tuple[str, str], int] = {}
    rebound_lookup: dict[tuple[str, str], bool] = {}  # 当日涨停且前1日未涨停、前2~6日曾涨停（反包！）
    day_quote_lookup: dict[tuple[str, str], dict] = {}

    for code6, grp in sub_df.groupby("code6", sort=False):
        dates_arr = grp["trade_date"].to_numpy()
        zt_arr = grp["is_zt"].to_numpy(dtype=bool)
        pct_arr = grp["pct_chg"].to_numpy(dtype=float)
        high_arr = grp["high"].to_numpy(dtype=float)
        close_arr = grp["close"].to_numpy(dtype=float)
        limit_arr = grp["limit_th"].to_numpy(dtype=float)

        s = 0
        for i in range(len(dates_arr)):
            dt_s = str(dates_arr[i])
            is_zt = bool(zt_arr[i])
            # 盘中曾触及涨停但收盘未封住（炸板）
            touched_zt = False
            if i > 0 and close_arr[i - 1] > 0:
                high_pct = (high_arr[i] / close_arr[i - 1] - 1.0) * 100.0
                touched_zt = (high_pct >= limit_arr[i]) and (not is_zt)

            day_quote_lookup[(code6, dt_s)] = {
                "is_zt": is_zt,
                "pct_chg": float(pct_arr[i]) if not pd.isna(pct_arr[i]) else 0.0,
                "zha_ban": touched_zt,
            }

            if is_zt:
                s += 1
                streak_lookup[(code6, dt_s)] = s
                # 反包判定：今天涨停，昨天没涨停，但前 2~6 个交易日内曾涨停过
                if i >= 2 and (not zt_arr[i - 1]) and bool(zt_arr[max(0, i - 6):i - 1].any()):
                    rebound_lookup[(code6, dt_s)] = True
            else:
                s = 0

    # 取包含 sorted_dates 及前 2 个交易日的所有涨停事件（用于计算第一天的昨日对比与承接）
    ext_dates = trade_dates[-min(len(trade_dates), days + 2):]
    zt_events_ext = df[df["trade_date"].isin(ext_dates) & df["is_zt"]].copy()
    if zt_events_ext.empty:
        return {"error": f"最近 {days} 个交易日未检测到非 ST 涨停股"}

    market_zt_totals = {
        d: int((zt_events_ext["trade_date"] == d).sum()) for d in ext_dates
    }

    meta_cache = scanner.meta_cache
    for c in zt_events_ext["code6"].unique().tolist():
        meta_cache.get_stock_meta(c)
    meta_cache.save()

    # 拉取最新交易日的东财公开涨停池，用于补充精确首封时间 / 炸板 / 封单额（0 积分）
    em_latest_date, em_pool = fetch_eastmoney_zt_pool(sorted_dates[-1])
    em_detail_map: dict[str, dict] = {}
    if em_latest_date and em_pool:
        for it in em_pool:
            c6 = str(it.get("c", "")).strip()
            if c6:
                em_detail_map[c6] = {
                    "fbt": _fmt_hhmmss(it.get("fbt")),
                    "zbc": int(it.get("zbc") or 0),
                    "fund_wan": round(float(it.get("fund") or 0.0) / 10000.0, 1),
                    "hybk": str(it.get("hybk") or "").strip(),
                }

    # 为每日涨停事件补充前收价，便于精确判断历史日的一字/T字/高开秒板
    df_pre_close = df.groupby("code6")["close"].shift(1)
    df["calc_pre_close"] = pd.to_numeric(df.get("pre_close"), errors="coerce").combine_first(df_pre_close)
    zt_events_ext = df[df["trade_date"].isin(ext_dates) & df["is_zt"]].copy()

    theme_date_items: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    date_all_zt_items: dict[str, list[dict]] = defaultdict(list)

    # 先按交易日收集当日所有涨停股及候选主线，再逐日执行“群体重合度动态归类”
    raw_day_zt: dict[str, list[dict]] = defaultdict(list)
    for _, row in zt_events_ext.iterrows():
        code6 = str(row["code6"])
        name = str(row["name"])
        dt_str = str(row["trade_date"])
        lbc = streak_lookup.get((code6, dt_str), 1)
        is_rebound = rebound_lookup.get((code6, dt_str), False)

        meta = meta_cache.data.get("stock_meta", {}).get(code6, {})
        zt_reason = meta.get("zt_reason", "") or ""
        concepts = meta.get("concepts", [])
        themes = meta.get("themes", [])

        em_info = em_detail_map.get(code6, {}) if (dt_str == em_latest_date) else {}
        fbt_str = em_info.get("fbt", "")
        zbc = int(em_info.get("zbc", 0))
        fund_wan = float(em_info.get("fund_wan", 0.0))
        industry = em_info.get("hybk", "")

        style_tag, style_rank, open_pct = _infer_daily_bar_style(
            open_p=float(row.get("open", 0.0) or 0.0),
            high_p=float(row.get("high", 0.0) or 0.0),
            low_p=float(row.get("low", 0.0) or 0.0),
            close_p=float(row.get("close", 0.0) or 0.0),
            pre_close=float(row.get("calc_pre_close", 0.0) or 0.0),
            fbt_str=fbt_str,
            zbc=zbc,
        )

        cands_map = _get_candidate_themes_with_hits(zt_reason, concepts, industry=industry, themes=themes)
        raw_day_zt[dt_str].append(
            {
                "code6": code6,
                "name": name,
                "lbc": lbc,
                "is_rebound": is_rebound,
                "zt_reason": zt_reason,
                "candidates": list(cands_map.keys()),
                "cand_hits": cands_map,
                "style_tag": style_tag,
                "style_rank": style_rank,
                "fbt": fbt_str,
                "open_pct": open_pct,
                "fund_wan": fund_wan,
                "amount": float(row.get("amount", 0.0) or 0.0),
            }
        )

    # 预计算：各主线板块样本基数（用于涨停浓度分母）与近 15 日个股-板块走势相关系数
    overrides = load_theme_overrides()
    last15_dates = trade_dates[-min(len(trade_dates), 15):]
    piv_ret = df[df["trade_date"].isin(last15_dates)].pivot(
        index="trade_date", columns="code6", values="pct_chg"
    )
    theme_members_pool: dict[str, list[str]] = {name: [] for name in STANDARD_THEMES}
    for c6_m, m_info in meta_cache.data.get("stock_meta", {}).items():
        if c6_m not in piv_ret.columns:
            continue
        m_cands = _get_candidate_themes(
            m_info.get("zt_reason", ""),
            m_info.get("concepts", []),
            industry="",
            themes=m_info.get("themes", []),
        )
        for th in m_cands:
            if th in theme_members_pool:
                theme_members_pool[th].append(c6_m)

    theme_universe_size = {th: len(mems) for th, mems in theme_members_pool.items()}
    theme_avg_ret = {
        th: piv_ret[mems].mean(axis=1)
        for th, mems in theme_members_pool.items()
        if len(mems) >= 3
    }

    # 为本次涉及的涨停股与大面股批量计算与候选主线的近 15 日相关性
    corr_lookup: dict[tuple[str, str], float] = {}
    all_need_corr: dict[str, set[str]] = defaultdict(set)
    for day_items in raw_day_zt.values():
        for it in day_items:
            for th in it["candidates"]:
                all_need_corr[it["code6"]].add(th)

    for c6_k, th_set in all_need_corr.items():
        if c6_k not in piv_ret.columns:
            continue
        s_stk = piv_ret[c6_k]
        for th in th_set:
            if th in theme_avg_ret:
                val = s_stk.corr(theme_avg_ret[th])
                if not pd.isna(val):
                    corr_lookup[(c6_k, th)] = float(val)

    for dt_str, day_items in raw_day_zt.items():
        assigned = _assign_themes_3tier(
            day_items,
            overrides=overrides,
            corr_lookup=corr_lookup,
            theme_universe_size=theme_universe_size,
        )
        for item_obj, best_th in zip(day_items, assigned):
            item_obj["primary_theme"] = best_th
            date_all_zt_items[dt_str].append(item_obj)
            theme_date_items[best_th][dt_str].append(item_obj)

    # 先计算每日各主线的跌停与大面股（亏钱效应），同时供“最弱2板块”与“情绪周期一票否决”使用
    df_weak = df[df["trade_date"].isin(ext_dates) & (df["pct_chg"] <= -5.0)].copy()
    df_weak["is_dt"] = (df_weak["pct_chg"] <= -df_weak["limit_th"]) & (
        df_weak["close"] <= df_weak["low"] * 1.002
    )
    weak_meta_targets: list[str] = []
    for dt_full in sorted_dates:
        day_w = df_weak[df_weak["trade_date"] == dt_full].sort_values(
            ["is_dt", "pct_chg"], ascending=[False, True]
        )
        weak_meta_targets.extend(day_w["code6"].head(30).tolist())
    for c in list(dict.fromkeys(weak_meta_targets)):
        meta_cache.get_stock_meta(c)
    meta_cache.save()

    # theme -> dt_full -> {"dt_cnt": int, "big_drop_cnt": int}
    weak_stats_by_theme: dict[str, dict[str, dict]] = defaultdict(dict)
    daily_weak_boards: dict[str, list[dict]] = {}

    for dt_full in ext_dates:
        day_w = df_weak[df_weak["trade_date"] == dt_full]
        raw_w_items = []
        for _, wrow in day_w.iterrows():
            c6 = str(wrow["code6"])
            meta = meta_cache.data.get("stock_meta", {}).get(c6)
            if not meta:
                continue
            w_cands_map = _get_candidate_themes_with_hits(
                meta.get("zt_reason", ""),
                meta.get("concepts", []),
                industry="",
                themes=meta.get("themes", []),
            )
            w_cands = list(w_cands_map.keys())
            if c6 in piv_ret.columns:
                s_stk = piv_ret[c6]
                for th in w_cands:
                    if (c6, th) not in corr_lookup and th in theme_avg_ret:
                        val = s_stk.corr(theme_avg_ret[th])
                        if not pd.isna(val):
                            corr_lookup[(c6, th)] = float(val)
            raw_w_items.append(
                {
                    "code6": c6,
                    "name": str(wrow["name"]),
                    "pct_chg": round(float(wrow["pct_chg"]), 1),
                    "is_dt": bool(wrow["is_dt"]),
                    "zt_reason": meta.get("zt_reason", ""),
                    "candidates": w_cands,
                    "cand_hits": w_cands_map,
                }
            )
        w_assigned = _assign_themes_3tier(
            raw_w_items,
            overrides=overrides,
            corr_lookup=corr_lookup,
            theme_universe_size=theme_universe_size,
        )
        weak_theme_items: dict[str, list[dict]] = defaultdict(list)
        for w_obj, w_th in zip(raw_w_items, w_assigned):
            if w_th != "其他题材":
                weak_theme_items[w_th].append(w_obj)

        weak_list = []
        for th, witems in weak_theme_items.items():
            dt_cnt = sum(1 for x in witems if x["is_dt"])
            big_drop_cnt = len(witems)
            weak_stats_by_theme[th][dt_full] = {
                "dt_cnt": dt_cnt,
                "big_drop_cnt": big_drop_cnt,
            }
            severity = dt_cnt * 3 + big_drop_cnt
            witems_sorted = sorted(witems, key=lambda x: (not x["is_dt"], x["pct_chg"]))
            top_losers = "、".join(
                f"{x['name']}(跌停)" if x["is_dt"] else f"{x['name']}({x['pct_chg']:.1f}%)"
                for x in witems_sorted[:3]
            )
            weak_list.append(
                {
                    "theme": th,
                    "dt_cnt": dt_cnt,
                    "big_drop_cnt": big_drop_cnt,
                    "severity": severity,
                    "top_losers": top_losers,
                }
            )
        weak_list.sort(key=lambda x: (x["severity"], x["dt_cnt"], x["big_drop_cnt"]), reverse=True)
        if dt_full in sorted_dates:
            daily_weak_boards[dt_full[5:]] = weak_list[:2]

    # 逐日、逐主线计算 4 维指标与独立周期阶段
    all_themes = [t for t in theme_date_items.keys() if t != "其他题材"]
    theme_daily_stats: dict[str, dict[str, dict]] = defaultdict(dict)

    for theme in all_themes:
        dmap = theme_date_items[theme]
        for idx, dt_full in enumerate(ext_dates):
            items = dmap.get(dt_full, [])
            cnt = len(items)
            share = round((cnt / max(market_zt_totals.get(dt_full, 1), 1)) * 100.0, 1)
            max_st = max((x["lbc"] for x in items), default=0)
            rebound_list = [x["name"] for x in items if x["is_rebound"]]
            first_ratio = (sum(1 for x in items if x["lbc"] == 1) / cnt) if cnt > 0 else 0.0

            prev_dt = ext_dates[idx - 1] if idx >= 1 else None
            prev2_dt = ext_dates[idx - 2] if idx >= 2 else None
            prev_items = dmap.get(prev_dt, []) if prev_dt else []
            prev_cnt = len(prev_items)
            prev_share = (
                round((prev_cnt / max(market_zt_totals.get(prev_dt, 1), 1)) * 100.0, 1)
                if prev_dt
                else 0.0
            )
            prev2_share = (
                round((len(dmap.get(prev2_dt, [])) / max(market_zt_totals.get(prev2_dt, 1), 1)) * 100.0, 1)
                if prev2_dt
                else 0.0
            )
            prev_max_st = max((x["lbc"] for x in prev_items), default=0)

            # 计算昨日该板块涨停股今日的掉队率 & 前排高标是否断板/炸板变弱
            dropoff_rate = 0.0
            broken_high_flag = False
            if prev_items:
                drop_cnt = 0
                for px in prev_items:
                    q_today = day_quote_lookup.get((px["code6"], dt_full), {})
                    if (not q_today.get("is_zt", False)) and (
                        q_today.get("pct_chg", 0.0) < 0.0 or q_today.get("zha_ban", False)
                    ):
                        drop_cnt += 1
                    if px["lbc"] >= 2 and (not q_today.get("is_zt", False)):
                        broken_high_flag = True
                dropoff_rate = round(drop_cnt / len(prev_items), 2)

            w_stat = weak_stats_by_theme.get(theme, {}).get(dt_full, {})
            stage = _classify_single_day_stage(
                cur_count=cnt,
                cur_share=share,
                prev_count=prev_cnt,
                prev_share=prev_share,
                prev2_share=prev2_share,
                max_streak=max_st,
                prev_max_streak=prev_max_st,
                rebound_cnt=len(rebound_list),
                first_board_ratio=first_ratio,
                dropoff_rate=dropoff_rate,
                broken_high_flag=broken_high_flag,
                dt_cnt=int(w_stat.get("dt_cnt", 0)),
                big_drop_cnt=int(w_stat.get("big_drop_cnt", 0)),
            )

            theme_daily_stats[theme][dt_full] = {
                "count": cnt,
                "share": share,
                "max_streak": max_st,
                "rebounds": rebound_list,
                "dropoff_rate": dropoff_rate,
                "broken_high": broken_high_flag,
                "stage": stage,
                "items": sorted(items, key=_dragon_sort_key, reverse=True),
            }

    # 按 5 日综合热度 + “最新一日集中爆发强制保送”挑出独立追踪主线（绝不漏掉海南自贸等新启动主线）
    theme_records = []
    for theme in all_themes:
        shares = [theme_daily_stats[theme][d]["share"] for d in sorted_dates]
        counts = [theme_daily_stats[theme][d]["count"] for d in sorted_dates]
        stages = [theme_daily_stats[theme][d]["stage"] for d in sorted_dates]
        weight_score = sum(shares) + shares[-1] * 1.5
        kw_hit = any(k in theme for k in manual_kws)
        is_burst = (shares[-1] >= 10.0) or ("启动" in stages[-1]) or ("回流" in stages[-1])
        theme_records.append(
            {
                "theme": theme,
                "label": f"⭐ {theme}" if kw_hit else theme,
                "shares": shares,
                "counts": counts,
                "stages": stages,
                "weight_score": weight_score,
                "today_share": shares[-1],
                "today_stage": stages[-1],
                "is_burst": is_burst,
            }
        )

    theme_records.sort(key=lambda x: x["weight_score"], reverse=True)
    # 双轨入选：先把前 top_n 选出，再把未入围但最新一日集中爆发(is_burst)的主线强制保送进来
    picked = theme_records[:top_n]
    picked_names = {x["theme"] for x in picked}
    for rec in theme_records[top_n:]:
        if rec["is_burst"] and rec["theme"] not in picked_names:
            picked.append(rec)
            picked_names.add(rec["theme"])
    # 按“最新一日占比 + 5日热度”微调顺序，让当日爆红的新主线也能排在靠前显眼位置
    picked.sort(key=lambda x: (x["today_share"] * 2.0 + x["weight_score"] * 0.4), reverse=True)
    short_dates = [d[5:] for d in sorted_dates]

    # 0. 每日全市场空间总高标（按连板高度 > 一字/封板速度排序，取前 2 只展示）
    daily_market_leaders: dict[str, list[dict]] = {}
    for dt_full, dt_short in zip(sorted_dates, short_dates):
        all_items = sorted(date_all_zt_items.get(dt_full, []), key=_dragon_sort_key, reverse=True)
        if not all_items:
            daily_market_leaders[dt_short] = []
            continue
        top_lbc = all_items[0]["lbc"]
        # 展示达到最高连板的前 2 只高标（若最高连板只有 1 只，也把紧随其后的次高标列上）
        leaders = [x for x in all_items if x["lbc"] == top_lbc][:2]
        if len(leaders) == 1 and len(all_items) >= 2:
            leaders.append(all_items[1])
        daily_market_leaders[dt_short] = [
            {
                "name": x["name"],
                "code6": x["code6"],
                "lbc": x["lbc"],
                "style_tag": x["style_tag"],
                "theme": x["primary_theme"],
            }
            for x in leaders
        ]

    # 1. 构造每日热门主线榜（含龙1 / 龙2 / 龙3）
    daily_top_boards: dict[str, list[dict]] = {}
    medals = ["🥇龙1", "🥈龙2", "🥉龙3"]
    for dt_full, dt_short in zip(sorted_dates, short_dates):
        day_list = []
        for theme in all_themes:
            st_d = theme_daily_stats[theme][dt_full]
            if st_d["count"] <= 0:
                continue
            kw_hit = any(k in theme for k in manual_kws)
            dragons = [
                {
                    "rank_label": medals[i],
                    "name": x["name"],
                    "lbc": x["lbc"],
                    "style_tag": x["style_tag"],
                }
                for i, x in enumerate(st_d["items"][:3])
            ]
            day_list.append(
                {
                    "theme": f"⭐ {theme}" if kw_hit else theme,
                    "raw_theme": theme,
                    "share": st_d["share"],
                    "count": st_d["count"],
                    "max_streak": st_d["max_streak"],
                    "stage": st_d["stage"],
                    "rebounds": st_d["rebounds"],
                    "dragons": dragons,
                    "top_stocks": "、".join(
                        f"{x['name']}({x['lbc']}板·{x['style_tag']})" for x in st_d["items"][:3]
                    ),
                }
            )
        day_list.sort(key=lambda x: (x["share"], x["max_streak"]), reverse=True)
        daily_top_boards[dt_short] = day_list[:5]

    # 2. 构造每个主线的独立趋势数据与悬停明细
    share_data = {}
    hover_map: dict[str, list[str]] = {}
    stage_path_map: dict[str, str] = {}
    summary_rows = []

    for rec in picked:
        theme = rec["theme"]
        label = rec["label"]
        share_data[label] = rec["shares"]
        path_str = " → ".join(rec["stages"])
        stage_path_map[label] = path_str

        row_hover = []
        for dt_full in sorted_dates:
            st_d = theme_daily_stats[theme][dt_full]
            mkt_tot = market_zt_totals.get(dt_full, 0)
            items = st_d["items"]
            if not items:
                row_hover.append(
                    f"<b>{theme}</b> | {dt_full}（{st_d['stage']}）<br>涨停占比：0%（0/{mkt_tot}家）"
                )
            else:
                dragon_lines = " | ".join(
                    f"{medals[i]}:{x['name']}({x['lbc']}板·{x['style_tag']})"
                    for i, x in enumerate(items[:3])
                )
                reb_str = f"<br>反包核心：{'、'.join(st_d['rebounds'][:4])}" if st_d["rebounds"] else ""
                drop_str = f" ｜ 昨日掉队率：{st_d['dropoff_rate']*100:.0f}%" if st_d["dropoff_rate"] > 0 else ""
                row_hover.append(
                    f"<b>{theme}</b> | {dt_full}  <b>{st_d['stage']}</b><br>"
                    f"全市场涨停占比：<b>{st_d['share']:.1f}%</b>（{st_d['count']}/{mkt_tot}家，最高{st_d['max_streak']}板）{drop_str}"
                    f"<br>{dragon_lines}{reb_str}"
                )
        hover_map[label] = row_hover

        summary_rows.append(
            {
                "主线题材": label,
                "最新阶段": rec["today_stage"],
                "5日情绪演变路径": path_str,
                "最新占比(%)": rec["today_share"],
                "5日峰值(%)": max(rec["shares"]),
            }
        )

    share_df = pd.DataFrame.from_dict(share_data, orient="index", columns=short_dates)
    rotation_summary_df = pd.DataFrame(summary_rows)

    return {
        "dates": sorted_dates,
        "short_dates": short_dates,
        "market_zt_totals": {d[5:]: market_zt_totals[d] for d in sorted_dates},
        "daily_market_leaders": daily_market_leaders,
        "daily_top_boards": daily_top_boards,
        "daily_weak_boards": daily_weak_boards,
        "share_df": share_df,
        "hover_map": hover_map,
        "stage_map": {rec["label"]: rec["today_stage"] for rec in picked},
        "stage_path_map": stage_path_map,
        "rotation_summary_df": rotation_summary_df,
    }
