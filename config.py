"""全局配置模块：使用 Pydantic 管理环境变量与默认参数."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings(BaseModel):
    watchlist: list[str] = Field(
        default_factory=lambda: [
            s.strip()
            for s in os.getenv("WATCHLIST", "510300,600519,300750").split(",")
            if s.strip()
        ]
    )
    db_path: Path = Field(
        default_factory=lambda: BASE_DIR / os.getenv("DB_PATH", "data/my_quant.db")
    )
    cnequity_config: Path = Field(
        default_factory=lambda: BASE_DIR
        / os.getenv("CNEQUITY_CONFIG", "data/cnequity/cnequity.toml")
    )
    tdx_aidata_token: str = Field(
        default_factory=lambda: os.getenv("TDX_AIDATA_TOKEN", "").strip()
    )


settings = Settings()
