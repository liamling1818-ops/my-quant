"""大牛复盘网页读取与 AI/本地结构化提炼模块（第 4 层 · ai/）.

能力说明：
1. 网页读取：支持抓取公开免登录复盘网页的正文；若检测到登录墙（如淘股吧 sso.tgb.cn），
   如实返回提示引导粘贴正文，绝不绕过鉴权或编造内容。
2. 本地确定性提炼（0 API 费用，开箱即用）：
   - 对照全 A 股非 ST 清单，精准提取大牛复盘中点名的全部真实股票（代码+名称）；
   - 对照 16 大游资标准主线词典，自动归类大牛重点看好的主线题材；
   - 持久化保存至 data/guru_reviews.json，可一键联动晚间催化与明日观察池。
3. 可插拔 LLM API（预留接口）：
   - 后续在 .env 配置 LLM_API_KEY + LLM_BASE_URL + LLM_MODEL（兼容 DeepSeek / OpenAI / Gemini / Ollama），
     即可在网页内一键生成结构化 AI 总结归纳。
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


def fetch_public_article(url: str) -> dict:
    """尝试读取公开网页正文；如遇到登录重定向或反爬拦截，如实返回状态与提示."""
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

    # 检测常见登录墙
    lower_final = final_url.lower()
    if any(k in lower_final for k in ("login", "sso.", "passport", "signin")) or ("登录" in title and len(title) < 20):
        return {
            "ok": False,
            "need_login": True,
            "title": title,
            "final_url": final_url,
            "error": f"该网页（{final_url}）需要登录才能查看，请在自己已登录的浏览器中复制正文粘贴到下方文本框。",
        }

    # 清洗 HTML 提取纯文本段落
    cleaned = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", " ", html, flags=re.S | re.I)
    cleaned = re.sub(r"</?(p|div|br|li|h[1-6]|tr)[^>]*>", "\n", cleaned, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = re.sub(r"&nbsp;", " ", cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    # 过滤过短的导航碎片
    body_lines = [ln for ln in lines if len(ln) >= 10]
    body_text = "\n".join(body_lines)

    if len(body_text) < 40:
        return {
            "ok": False,
            "title": title,
            "error": "未能从该页面提取到足够正文（可能是前端动态渲染或需登录），请直接复制正文粘贴到下方。",
        }

    return {
        "ok": True,
        "title": title or "网页复盘",
        "final_url": final_url,
        "text": body_text[:12000],
    }


def extract_entities_from_review(raw_text: str) -> dict:
    """本地确定性提取：从复盘正文中精准识别提及的 A 股标的与 16 大标准主线题材."""
    text = str(raw_text or "").strip()
    if not text:
        return {"themes": [], "stocks": [], "key_sentences": []}

    # 1. 匹配标准主线题材（按命中词数降序）
    theme_hits: list[tuple[str, int, list[str]]] = []
    for theme_name, kws in THEME_MERGE_RULES:
        matched_kws = [k for k in kws if k in text]
        if theme_name in text and theme_name not in matched_kws:
            matched_kws.insert(0, theme_name)
        if matched_kws:
            theme_hits.append((theme_name, len(matched_kws), matched_kws[:4]))
    theme_hits.sort(key=lambda x: x[1], reverse=True)
    themes = [t[0] for t in theme_hits]

    # 2. 对照全 A 股非 ST 清单，精准识别正文中提及的个股名称与 6 位代码
    meta_cache = TdxMetaCache()
    all_stocks = meta_cache.get_all_non_st_stocks()  # {code6: name}
    found_stocks: list[dict] = []
    seen_codes: set[str] = set()

    # 先按 6 位代码匹配
    for code_m in re.findall(r"\b((?:00|30|60|68)\d{4})\b", text):
        if code_m in all_stocks and code_m not in seen_codes:
            seen_codes.add(code_m)
            found_stocks.append({"code": code_m, "name": all_stocks[code_m]})

    # 再按股票名称精确匹配（跳过长度 < 3 的极短名减少误匹配）
    for code6, name in all_stocks.items():
        clean_nm = name.replace(" ", "")
        if len(clean_nm) >= 3 and (clean_nm in text) and (code6 not in seen_codes):
            seen_codes.add(code6)
            found_stocks.append({"code": code6, "name": clean_nm})

    # 3. 提取含策略/操作关键词的核心句子（本地速览）
    action_kws = ("关注", "低吸", "反包", "龙头", "主线", "分歧", "高潮", "退潮", "回流", "核心", "接力", "格局", "兑现", "买点", "止损")
    sentences = re.split(r"[。\n！？!?]+", text)
    key_sentences = [
        s.strip()
        for s in sentences
        if len(s.strip()) >= 12 and any(k in s for k in action_kws)
    ][:8]

    return {
        "themes": themes,
        "theme_details": [
            {"主线": t[0], "命中关键词": "、".join(t[2])} for t in theme_hits
        ],
        "stocks": found_stocks[:30],
        "key_sentences": key_sentences,
    }


def is_llm_configured() -> bool:
    """检查 .env 中是否已配置外部 AI API Key."""
    return bool(os.getenv("LLM_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip())


def summarize_with_llm(raw_text: str) -> str:
    """调用 OpenAI 兼容格式 LLM API（支持 DeepSeek / OpenAI / 通义 / 本地 Ollama）做结构化总结."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "deepseek-chat").strip()

    if not api_key:
        return "⚠️ 尚未在 `.env` 中配置 `LLM_API_KEY`（当前可先使用本地确定性提取，或直接把正文发给对话里的 AI 助手帮你提炼）。"

    prompt = (
        "你是一位专注 A 股短线与波段复盘的资深投研助手。请严格基于下面这篇大牛复盘原文，"
        "做极简、客观、绝不编造的结构化归纳（只提取原文明确表达的观点）：\n"
        "1. **大盘与短线情绪判断**\n"
        "2. **看好的核心主线与题材逻辑**\n"
        "3. **重点点名的核心标的与对应角色（龙头/中军/低吸）**\n"
        "4. **明日操作策略与风控提醒**\n\n"
        f"原文如下：\n{raw_text[:8000]}"
    )
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        return f"❌ 调用外部 AI API 失败：{exc}"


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
    records.insert(0, record)
    records = records[:30]  # 保留最近 30 篇复盘档案
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records
