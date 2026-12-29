"""一键导出全选股清单高清 PNG 图片（突出 6 位代码 + 股票名称，方便手机存图或对照交易软件快速下单）."""

from __future__ import annotations

from io import BytesIO
import os
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def _load_cjk_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """跨平台自动加载清晰中文字体（Windows 微软雅黑 / macOS 苹方 / Linux Noto）."""
    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_picks_summary_png(
    sections: list[tuple[str, pd.DataFrame, str]],
    as_of_date: str = "",
    captured_at: str = "",
    subtitle: str = "",
) -> bytes:
    """将多个选股池（代码 + 名称 + 轻量主线/标签）渲染为一张高清简洁 PNG 字节流.

    sections: [(分组标题, DataFrame, 强调色Hex), ...]
    """
    # 整理非空分组，双列卡片排版，一眼扫清全部代码+名称
    valid_groups: list[tuple[str, list[dict[str, str]], str]] = []
    seen_total = 0
    for title, df, accent in sections:
        if df is None or df.empty or "symbol" not in df.columns:
            continue
        items: list[dict[str, str]] = []
        for r in df.to_dict(orient="records"):
            sym_raw = str(r.get("symbol") or "").strip().upper()
            code6 = sym_raw.split(".")[0][:6]
            name = str(r.get("name") or "").strip()
            if not code6:
                continue
            theme = str(r.get("主线板块") or r.get("所属板块") or "").strip()
            tag = str(r.get("类型标签") or r.get("分层") or r.get("执行指令") or "").strip()
            # 去掉部分 emoji 以免某些系统字体显示方框，保留纯净中文与数字
            clean_tag = "".join(ch for ch in tag if ord(ch) < 0x1F000).strip()
            items.append({"code": code6, "name": name, "theme": theme, "tag": clean_tag})
        if items:
            valid_groups.append((title, items, accent))
            seen_total += len(items)

    width = 960
    pad_x = 36
    header_h = 104
    footer_h = 44
    row_h = 46
    group_hdr_h = 42
    group_gap = 18

    # 双列展示，每个分组行数 = ceil(len / 2)
    body_h = 0
    for _, items, _ in valid_groups:
        n_rows = (len(items) + 1) // 2
        body_h += group_hdr_h + n_rows * row_h + group_gap
    if body_h == 0:
        body_h = 120

    height = header_h + body_h + footer_h
    img = Image.new("RGB", (width, height), "#0F172A")
    draw = ImageDraw.Draw(img)

    f_title = _load_cjk_font(28, bold=True)
    f_sub = _load_cjk_font(15, bold=False)
    f_grp = _load_cjk_font(19, bold=True)
    f_code = _load_cjk_font(22, bold=True)
    f_name = _load_cjk_font(20, bold=True)
    f_meta = _load_cjk_font(13, bold=False)
    f_foot = _load_cjk_font(13, bold=False)

    # 顶栏
    draw.rectangle([0, 0, width, header_h], fill="#1E293B")
    draw.rectangle([0, header_h - 3, width, header_h], fill="#38BDF8")
    draw.text((pad_x, 20), f"my_quant 选股清单（共 {seen_total} 只）", fill="#F8FAFC", font=f_title)
    sub_line = f"基准日: {as_of_date or '-'}   |   生成时间: {captured_at or '-'}"
    if subtitle:
        sub_line += f"   |   {subtitle}"
    draw.text((pad_x, 64), sub_line, fill="#94A3B8", font=f_sub)

    y = header_h + 18
    col_gap = 20
    card_w = (width - pad_x * 2 - col_gap) // 2

    if not valid_groups:
        draw.text((pad_x, y + 20), "当前暂无选股标的，请先运行选股后再导出。", fill="#CBD5E1", font=f_grp)
    else:
        for title, items, accent in valid_groups:
            clean_title = "".join(ch for ch in title if ord(ch) < 0x1F000).strip()
            # 分组条
            draw.rounded_rectangle([pad_x, y, pad_x + 6, y + 26], radius=3, fill=accent)
            draw.text((pad_x + 16, y + 1), f"{clean_title}  ({len(items)}只)", fill="#F1F5F9", font=f_grp)
            y += group_hdr_h

            for idx, it in enumerate(items):
                col = idx % 2
                row = idx // 2
                cx = pad_x + col * (card_w + col_gap)
                cy = y + row * row_h
                draw.rounded_rectangle(
                    [cx, cy, cx + card_w, cy + row_h - 8],
                    radius=8,
                    fill="#1E293B",
                    outline="#334155",
                    width=1,
                )
                # 序号 + 大号 6 位代码 + 股票名称 + 右侧轻量板块
                draw.text((cx + 12, cy + 7), it["code"], fill="#38BDF8", font=f_code)
                draw.text((cx + 114, cy + 8), it["name"], fill="#F8FAFC", font=f_name)
                meta_txt = it["theme"][:9] if it["theme"] else it["tag"][:9]
                if meta_txt:
                    draw.text((cx + card_w - 132, cy + 12), meta_txt, fill="#94A3B8", font=f_meta)

            n_rows = (len(items) + 1) // 2
            y += n_rows * row_h + group_gap

    # 页脚
    draw.text(
        (pad_x, height - 30),
        "纯主板 10cm 量化选股清单 · 仅作纪律参考，不构成投资建议",
        fill="#64748B",
        font=f_foot,
    )

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
