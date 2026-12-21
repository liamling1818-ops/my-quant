"""A+B 双结合消息面服务（真实财经快讯 + 用户手动催化输入，绝不编造任何新闻）.

A. 自动真实快讯：抓取新浪财经 7x24 滚动电报（公开接口，附精确时间与原文，可溯源）。
B. 手动催化输入：持久化保存你在页面输入的晚间利好题材关键词与复盘备注，
   自动对热点题材榜与次日盯盘关注度进行高亮与加权。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import httpx

from config import BASE_DIR

MANUAL_NEWS_FILE = BASE_DIR / "data" / "manual_news.json"


def fetch_sina_live_news(limit: int = 40) -> list[dict]:
    """抓取新浪财经 7x24 真实快讯电报（失败时返回空列表，绝不编造）."""
    url = "https://zhibo.sina.com.cn/api/zhibo/feed"
    params = {
        "page": 1,
        "page_size": min(max(limit, 10), 80),
        "zhibo_id": 152,
        "tag_id": 0,
        "dire": "f",
        "dpc": 1,
    }
    try:
        resp = httpx.get(
            url,
            params=params,
            timeout=10.0,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        raw_list = (
            resp.json()
            .get("result", {})
            .get("data", {})
            .get("feed", {})
            .get("list", [])
        )
    except Exception:
        return []

    items: list[dict] = []
    for it in raw_list:
        text = re.sub(r"<[^>]+>", "", str(it.get("rich_text", ""))).strip()
        if not text:
            continue
        tags = [t.get("name", "") for t in (it.get("tag") or []) if isinstance(t, dict)]
        items.append(
            {
                "time": str(it.get("create_time", "")),
                "text": text,
                "tags": ", ".join(t for t in tags if t),
                "source": "新浪7x24",
            }
        )
    return items


def load_manual_catalyst(path: Path = MANUAL_NEWS_FILE) -> dict:
    """读取用户手动输入的晚间催化关键词与复盘摘要."""
    default = {
        "updated_at": "",
        "focus_keywords": [],
        "raw_keywords_text": "",
        "notes": "",
    }
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        default.update(data)
        return default
    except Exception:
        return default


def save_manual_catalyst(
    raw_keywords_text: str,
    notes: str,
    path: Path = MANUAL_NEWS_FILE,
) -> dict:
    """保存用户手动输入的重点催化题材/个股关键词与复盘摘要."""
    parts = re.split(r"[,，、;；\n\s]+", raw_keywords_text.strip())
    keywords = [p.strip() for p in parts if p.strip()]
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "focus_keywords": list(dict.fromkeys(keywords)),
        "raw_keywords_text": raw_keywords_text.strip(),
        "notes": notes.strip(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def match_news_by_keywords(news_list: list[dict], keywords: list[str]) -> list[dict]:
    """根据题材/个股关键词筛选命中的真实快讯."""
    clean_kws = [k.strip() for k in keywords if k.strip()]
    if not clean_kws:
        return news_list
    matched = []
    for item in news_list:
        hits = [k for k in clean_kws if k in item["text"]]
        if hits:
            copy_it = dict(item)
            copy_it["matched_keywords"] = ", ".join(hits)
            matched.append(copy_it)
    return matched
