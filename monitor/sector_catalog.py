"""默认大盘风向标、行业板块 ETF 与核心观察标的池（轻量快启版，可随时增删）."""

from __future__ import annotations

DEFAULT_CATALOG = {
    # 1. 大盘风向标（用于次日开盘/盘中判断当日市场整体强弱）
    "market_benchmarks": [
        {"symbol": "510300", "name": "沪深300ETF"},
        {"symbol": "510500", "name": "中证500ETF"},
        {"symbol": "159915", "name": "创业板ETF"},
        {"symbol": "588000", "name": "科创50ETF"},
        {"symbol": "510880", "name": "红利ETF"},
    ],
    # 2. 核心行业/主题板块（用高流动性行业 ETF 代表板块热度与趋势）
    "sectors": {
        "AI算力/通信": {"etf": "515880", "name": "通信ETF"},
        "半导体/芯片": {"etf": "512480", "name": "半导体ETF"},
        "新能源/锂电": {"etf": "516160", "name": "新能源ETF"},
        "券商/金融": {"etf": "512880", "name": "证券ETF"},
        "白酒/消费": {"etf": "512690", "name": "酒ETF"},
        "医药/医疗": {"etf": "512010", "name": "医药ETF"},
        "军工/国防": {"etf": "512660", "name": "军工ETF"},
        "有色/黄金": {"etf": "518880", "name": "黄金ETF"},
        "银行/高股息": {"etf": "512800", "name": "银行ETF"},
    },
    # 3. 轻量核心标的池（覆盖各板块代表性龙头，后续可随时增删或扩充）
    "stocks": {
        "300308": {"name": "中际旭创", "sector": "AI算力/通信"},
        "002475": {"name": "立讯精密", "sector": "AI算力/通信"},
        "688981": {"name": "中芯国际", "sector": "半导体/芯片"},
        "002371": {"name": "北方华创", "sector": "半导体/芯片"},
        "300750": {"name": "宁德时代", "sector": "新能源/锂电"},
        "002594": {"name": "比亚迪", "sector": "新能源/锂电"},
        "600030": {"name": "中信证券", "sector": "券商/金融"},
        "300059": {"name": "东方财富", "sector": "券商/金融"},
        "601318": {"name": "中国平安", "sector": "券商/金融"},
        "600519": {"name": "贵州茅台", "sector": "白酒/消费"},
        "000858": {"name": "五粮液", "sector": "白酒/消费"},
        "000333": {"name": "美的集团", "sector": "白酒/消费"},
        "300760": {"name": "迈瑞医疗", "sector": "医药/医疗"},
        "600276": {"name": "恒瑞医药", "sector": "医药/医疗"},
        "600760": {"name": "中航沈飞", "sector": "军工/国防"},
        "601899": {"name": "紫金矿业", "sector": "有色/黄金"},
        "600036": {"name": "招商银行", "sector": "银行/高股息"},
        "600900": {"name": "长江电力", "sector": "银行/高股息"},
    },
}


def get_all_catalog_symbols(catalog: dict | None = None) -> list[str]:
    """返回目录内全部需要同步的去重 6 位代码列表."""
    cat = catalog or DEFAULT_CATALOG
    syms: list[str] = []
    for m in cat["market_benchmarks"]:
        syms.append(m["symbol"])
    for sec in cat["sectors"].values():
        syms.append(sec["etf"])
    for sym in cat["stocks"].keys():
        syms.append(sym)
    return list(dict.fromkeys(syms))
