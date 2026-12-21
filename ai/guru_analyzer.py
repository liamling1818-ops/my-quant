"""每日高手复盘读取与结构化拆解模块（第 4 层 · ai/）.

能力说明：
1. 网页读取：支持抓取公开免登录复盘网页的正文；若检测到登录墙（如淘股吧 sso.tgb.cn），
   如实返回提示引导复制正文粘贴，绝不绕过鉴权或编造内容。
2. 去水与结构化拆解（0 API 费用也能用，配置外部 LLM_API_KEY 后自动增强）：
   - 自动剔除投票、点赞、催播、直播预约、龙粉互动等无关水帖段落；
   - 自动按 4 大实战维度拆解：
     ① 大盘与仓位纪律要点；
     ② 分板块锚定拆解表（板块 + 点名核心标的 + 明日验证/操作条件）；
     ③ 全部点名真实 A 股标的汇总（自动匹配 6 位代码）；
     ④ 战法与核心观点摘录。
3. 持久化存档：保存至 `data/guru_reviews.json`，方便随时按日期回看每日高手复盘总结。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import httpx

from config import BASE_DIR
from monitor.market_scanner import TdxMetaCache
from monitor.zt_summary import THEME_MERGE_RULES

GURU_REVIEWS_FILE = BASE_DIR / "data" / "guru_reviews.json"

# 常见水帖/推广段落过滤词
NOISE_KEYWORDS = (
    "点赞", "投票", "催播", "龙粉", "金粉", "银粉", "铁粉", "预约直播",
    "回关", "特别关注", "课代表", "爬楼", "点赞多", "积分兑现", "发财手",
    "以下内容都重复了", "点我头像", "直播回放",
)

# 复盘正文分板块识别词（覆盖大盘与常见短线题材）
REVIEW_SECTOR_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("量子科技/网安", ("量子", "网安", "网络安全", "数字经济", "信息安全", "密码")),
    ("海南自贸", ("海南", "自贸")),
    ("芯片/半导体", ("芯片", "半导体", "科创50", "存储", "先进封装")),
    ("机器人", ("机器人", "宇树", "三花智控", "人形")),
    ("算力/华为概念", ("算力", "华为", "鸿蒙", "荣联", "常山北明")),
    ("电力/核电", ("电力", "核电", "中广核", "华电辽能", "大连热电")),
    ("大消费/旅游", ("消费", "旅游", "零售", "西安饮食", "峨眉山")),
    ("端侧AI/光通信", ("端侧", "AI眼镜", "光通信", "国光电器", "汇源通信")),
    ("玄学/抱团", ("羊字辈", "海洋王", "三羊马", "抱团")),
    ("AI应用/DeepSeek", ("DeepSeek", "AI应用", "大模型", "浙大网新")),
    ("低空/商业航天", ("低空", "商业航天", "无人机", "卫星")),
    ("光伏/新能源", ("光伏", "锂电", "固态电池", "新能源")),
    ("汽车/零部件", ("汽车", "零部件", "智能驾驶")),
]


def fetch_public_article(url: str) -> dict:
    """尝试读取公开网页正文；如遇到登录重定向或反爬拦截，如实返回提示."""
    clean_url = url.strip()
    if not clean_url:
        return {"ok": False, "error": "请输入网页链接"}

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    try:
        resp = httpx.get(clean_url, headers=headers, timeout=15.0, follow_redirects=True)
    except Exception as exc:
        return {"ok": False, "error": f"网页请求失败：{exc}"}

    final_url = str(resp.url)
    html = resp.text or ""
    title_match = re.findall(r"<title[^>]*>(.*?)</title>", html, flags=re.S | re.I)
    title = re.sub(r"\s+", " ", title_match[0]).strip() if title_match else ""

    lower_final = final_url.lower()
    if any(k in lower_final for k in ("login", "sso.", "passport", "signin")) or (
        "登录" in title and len(title) < 20
    ):
        return {
            "ok": False,
            "need_login": True,
            "title": title,
            "final_url": final_url,
            "error": "该网页需要登录才能查看（如淘股吧），请在你已登录的浏览器中复制正文粘贴到下方文本框。",
        }

    cleaned = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", " ", html, flags=re.S | re.I)
    cleaned = re.sub(r"</?(p|div|br|li|h[1-6]|tr)[^>]*>", "\n", cleaned, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = re.sub(r"&nbsp;", " ", cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    body_lines = [ln for ln in lines if len(ln) >= 10]
    body_text = "\n".join(body_lines)

    if len(body_text) < 40:
        return {
            "ok": False,
            "title": title,
            "error": "未能从该页面提取到足够正文（可能为前端动态渲染或需登录），请直接复制正文粘贴到下方。",
        }

    return {
        "ok": True,
        "title": title or "网页复盘",
        "final_url": final_url,
        "text": body_text[:15000],
    }


def _clean_markdown_links(raw_text: str) -> str:
    """将淘股吧复制过来的 [海汽集团](https://...) 还原为干净纯文本 海汽集团."""
    return re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", r"\1", str(raw_text or ""))


def _is_noise_paragraph(para: str) -> bool:
    p = para.strip()
    if len(p) < 6:
        return True
    hit_cnt = sum(1 for kw in NOISE_KEYWORDS if kw in p)
    return hit_cnt >= 1 and not any(k in p for k in ("涨停", "晋级", "反包", "支撑", "仓位", "大盘", "板块"))


def parse_guru_review(raw_text: str) -> dict:
    """本地确定性去水 + 4 维结构化拆解（0 API 费用，立即可用）."""
    clean_text = _clean_markdown_links(raw_text)
    paragraphs = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
    useful_paras = [p for p in paragraphs if not _is_noise_paragraph(p)]

    meta_cache = TdxMetaCache()
    all_stocks = meta_cache.get_all_non_st_stocks()  # {code6: name}
    # 构造干净简称 -> 代码映射（兼容 峨眉山 -> 峨眉山Ａ、粤宏远 -> 粤宏远Ａ 等）
    name_to_code: dict[str, str] = {}
    for c6, nm in all_stocks.items():
        clean_nm = nm.replace(" ", "")
        name_to_code[clean_nm] = c6
        short_nm = clean_nm.rstrip("ＡA")
        if len(short_nm) >= 3 and short_nm not in name_to_code:
            name_to_code[short_nm] = c6

    def _find_stocks_in_text(txt: str) -> list[dict]:
        found = []
        seen = set()
        for code_m in re.findall(r"\b((?:00|30|60|68)\d{4})\b", txt):
            if code_m in all_stocks and code_m not in seen:
                seen.add(code_m)
                found.append({"code": code_m, "name": all_stocks[code_m].replace(" ", "")})
        for nm_key, c6 in name_to_code.items():
            if len(nm_key) >= 3 and (nm_key in txt) and (c6 not in seen):
                seen.add(c6)
                found.append({"code": c6, "name": all_stocks[c6].replace(" ", "")})
        return found

    # 1. 提取全局点名标的 & 匹配 16 大标准主线
    joined_useful = "\n".join(useful_paras)
    all_mentioned_stocks = _find_stocks_in_text(joined_useful)

    std_theme_hits: list[tuple[str, int]] = []
    for theme_name, kws in THEME_MERGE_RULES:
        cnt = sum(1 for k in kws if k in joined_useful) + (2 if theme_name in joined_useful else 0)
        if cnt > 0:
            std_theme_hits.append((theme_name, cnt))
    std_theme_hits.sort(key=lambda x: x[1], reverse=True)
    std_themes = [t[0] for t in std_theme_hits[:8]]

    # 2. 按段落分类拆解：大盘/仓位要点、战法要点、分板块锚定拆解
    market_points: list[str] = []
    strategy_points: list[str] = []
    sector_buckets: dict[str, list[str]] = {}

    for p in useful_paras:
        if any(k in p for k in ("大盘", "指数", "放量", "缩量", "头肩底", "仓位", "成仓", "背离", "支撑位")):
            if len(p) >= 15:
                market_points.append(p[:240] + ("..." if len(p) > 240 else ""))
        elif any(k in p for k in ("战法", "半路", "急杀", "共振板", "弱转强", "先于资金")):
            if len(p) >= 15:
                strategy_points.append(p[:220] + ("..." if len(p) > 220 else ""))

        # 归入具体板块锚定
        for sec_label, sec_kws in REVIEW_SECTOR_RULES:
            if any(k in p for k in sec_kws) and (
                any(k in p for k in ("晋级", "涨停", "反包", "一字", "秒板", "梯队", "核心", "看点", "回流", "配菜", "中军"))
                or len(_find_stocks_in_text(p)) >= 2
            ):
                sector_buckets.setdefault(sec_label, []).append(p)
                break

    sector_breakdown: list[dict] = []
    for sec_label, p_list in sector_buckets.items():
        merged_p = " ".join(p_list)
        sec_stocks = _find_stocks_in_text(merged_p)
        stock_str = "、".join(f"{s['name']}({s['code']})" for s in sec_stocks[:8]) or "—"
        # 提炼该板块最核心的锚定条件原文（去冗余截断）
        cond_summary = " / ".join(x[:130] for x in p_list[:2])
        sector_breakdown.append(
            {
                "板块": sec_label,
                "点名核心标的": stock_str,
                "明日锚定与操作要点": cond_summary,
                "stocks_raw": sec_stocks,
            }
        )

    return {
        "themes": std_themes,
        "stocks": all_mentioned_stocks[:40],
        "market_points": market_points[:5],
        "strategy_points": strategy_points[:5],
        "sector_breakdown": sector_breakdown,
    }


def get_llm_status() -> dict:
    """检查 .env 中已配置的 AI 引擎（优先 OpenAI 兼容接口，其次 Google Gemini）."""
    llm_key = os.getenv("LLM_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if llm_key:
        return {
            "enabled": True,
            "provider": "openai_compat",
            "model": os.getenv("LLM_MODEL", "deepseek-chat").strip(),
            "base_url": os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
        }
    if gemini_key:
        return {
            "enabled": True,
            "provider": "gemini",
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            "base_url": "https://generativelanguage.googleapis.com",
        }
    return {"enabled": False, "provider": "none", "model": "", "base_url": ""}


def is_llm_configured() -> bool:
    """检查 .env 中是否已配置外部 AI API Key."""
    return get_llm_status()["enabled"]


def _call_llm_raw(prompt: str) -> str:
    """统一底层 LLM 调用（原生兼容 DeepSeek/OpenAI/Ollama 与 Google Gemini）."""
    st_info = get_llm_status()
    if not st_info["enabled"]:
        raise RuntimeError("未在 .env 中配置 LLM_API_KEY 或 GEMINI_API_KEY")

    if st_info["provider"] == "openai_compat":
        api_key = os.getenv("LLM_API_KEY", "").strip()
        resp = httpx.post(
            f"{st_info['base_url']}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": st_info["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.15,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    # Google Gemini REST API
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = st_info["model"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = httpx.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.15},
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    cands = resp.json().get("candidates") or []
    parts = cands[0].get("content", {}).get("parts", []) if cands else []
    return "".join(p.get("text", "") for p in parts).strip()


def analyze_review_with_ai(raw_text: str, category: str = "每日复盘") -> dict:
    """用 AI 对复盘或盘前策略做真正深度结构化拆解（严格输出 JSON 填表 + 精炼总结）.

    失败时自动回退到本地确定性解析并附带错误提示，绝不崩溃、绝不编造。
    """
    local_res = parse_guru_review(raw_text)
    if not is_llm_configured():
        local_res["ai_summary"] = ""
        return local_res

    clean_text = _clean_markdown_links(raw_text)
    std_theme_list = [name for name, _ in THEME_MERGE_RULES]
    prompt = (
        f"你是资深 A 股短线复盘分析师。请严格基于下面这篇「{category}」原文，自动剔除点赞/拉票/催播/直播广告等水帖内容，"
        "绝不编造原文未提及的股票或逻辑，只输出一个合法 JSON 对象（不要用 markdown 代码块外的多余解释），字段严格如下：\n"
        "{\n"
        f'  "themes": ["从以下标准主线中挑出原文重点看好的(最多6个): {std_theme_list}"],\n'
        '  "market_points": ["大盘判断、量能锚点、仓位纪律，提炼成 2~4 条精炼中文要点"],\n'
        '  "strategy_points": ["核心战法、买卖节奏与风控提醒，提炼成 2~4 条精炼中文要点"],\n'
        '  "sector_breakdown": [\n'
        '    {"板块": "板块名", "点名核心标的": "标的1、标的2", "明日锚定与操作要点": "具体晋级/反包/分钟数/放弃条件"}\n'
        "  ],\n"
        '  "ai_summary": "用 3~5 句话给出最核心的明日盯盘主线结论"\n'
        "}\n\n"
        f"原文如下：\n{clean_text[:9500]}"
    )

    try:
        raw_out = _call_llm_raw(prompt)
        # 提取 JSON 主体（兼容模型返回 ```json ... ``` 包裹）
        m = re.search(r"\{.*\}", raw_out, flags=re.S)
        parsed_json = json.loads(m.group(0) if m else raw_out)

        # 用 AI 拆解结果升级结构化字段，同时保留本地全 A 股精准匹配的带 6 位代码股票清单
        return {
            "themes": parsed_json.get("themes") or local_res["themes"],
            "stocks": local_res["stocks"],
            "market_points": parsed_json.get("market_points") or local_res["market_points"],
            "strategy_points": parsed_json.get("strategy_points") or local_res["strategy_points"],
            "sector_breakdown": parsed_json.get("sector_breakdown") or [
                {k: v for k, v in item.items() if k != "stocks_raw"}
                for item in local_res["sector_breakdown"]
            ],
            "ai_summary": str(parsed_json.get("ai_summary", "")).strip(),
        }
    except Exception as exc:
        local_res["ai_summary"] = f"⚠️ AI 拆解调用异常（已自动回退本地拆解）：{exc}"
        return local_res


def summarize_with_llm(raw_text: str) -> str:
    """兼容旧调用入口."""
    res = analyze_review_with_ai(raw_text)
    return res.get("ai_summary", "")


def load_guru_reviews(path: Path = GURU_REVIEWS_FILE) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_guru_review(record: dict, path: Path = GURU_REVIEWS_FILE) -> list[dict]:
    records = load_guru_reviews(path)
    record.setdefault("saved_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    # 若同日期+同标题已存在则覆盖更新，避免重复堆积
    records = [
        r
        for r in records
        if not (r.get("review_date") == record.get("review_date") and r.get("title") == record.get("title"))
    ]
    records.insert(0, record)
    records = records[:30]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records


def delete_guru_review(idx: int, path: Path = GURU_REVIEWS_FILE) -> list[dict]:
    records = load_guru_reviews(path)
    if 0 <= idx < len(records):
        records.pop(idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    return records
