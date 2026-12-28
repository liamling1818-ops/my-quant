"""统一 AI 接入引擎（第 4 层 · ai/provider_runtime.py）.

支持两类大脑，完全与 UI 解耦：
1. 本机订阅 CLI（免 API Key）：
   - `cli-antigravity` (`agy` — 优先推荐，直接复用本机 Antigravity 登录)
   - `cli-claude` (`claude`)
   - `cli-codex` (`codex`)
   - `cli-codebuddy` (`codebuddy`)
2. 模型 API（Chat Completions 兼容）：
   - `deepseek` / `qwen` / `kimi` / `glm` / `openai-compatible`

安全与防幻觉规则：
- 非敏感设置保存在 `data/ai_settings.json`（被 .gitignore 忽略）；
- API Key **绝不写入代码或 JSON 配置文件**，仅通过环境变量（`.env`）或内存传入；
- 内置 `verify_numeric_fidelity(text, facts_json)`，复核 AI 输出的关键数值是否可追溯。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time
from typing import Any

import httpx

from config import BASE_DIR

AI_SETTINGS_FILE = BASE_DIR / "data" / "ai_settings.json"

CLI_PROVIDERS: dict[str, dict[str, str]] = {
    "cli-antigravity": {
        "name": "Antigravity (agy)",
        "bin": "agy",
        "login_hint": "请在终端运行 agy 完成登录",
    },
    "cli-claude": {
        "name": "Claude Code",
        "bin": "claude",
        "login_hint": "请在终端运行 claude 完成 /login",
    },
    "cli-codex": {
        "name": "Codex CLI",
        "bin": "codex",
        "login_hint": "请在终端运行 codex login 完成登录",
    },
    "cli-codebuddy": {
        "name": "WorkBuddy / CodeBuddy",
        "bin": "codebuddy",
        "login_hint": "请在终端运行 codebuddy 完成登录",
    },
}

API_TEMPLATES: dict[str, dict[str, str]] = {
    "deepseek": {
        "name": "DeepSeek 官方 API",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "name": "通义千问（百炼）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-max",
        "env_key": "DASHSCOPE_API_KEY",
    },
    "kimi": {
        "name": "Kimi（月之暗面）",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "moonshot-v1-32k",
        "env_key": "MOONSHOT_API_KEY",
    },
    "glm": {
        "name": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-plus",
        "env_key": "ZHIPU_API_KEY",
    },
    "openai-compatible": {
        "name": "自定义 OpenAI 兼容 API",
        "base_url": "",
        "default_model": "",
        "env_key": "LLM_API_KEY",
    },
}

def _build_extra_bin_dirs() -> list[str]:
    dirs = [str(Path.home() / ".local" / "bin")]
    if platform.system() == "Windows":
        appdata = os.environ.get("APPDATA", "")
        localappdata = os.environ.get("LOCALAPPDATA", "")
        userprofile = os.environ.get("USERPROFILE", "")
        dirs.extend([
            os.path.join(localappdata, "agy", "bin") if localappdata else "",
            os.path.join(appdata, "npm") if appdata else "",
            os.path.join(localappdata, "Programs", "Antigravity", "bin") if localappdata else "",
            os.path.join(localappdata, "Programs", "Antigravity", "resources", "bin") if localappdata else "",
            os.path.join(localappdata, "Programs", "Antigravity") if localappdata else "",
            os.path.join(userprofile, ".cargo", "bin") if userprofile else "",
            os.path.join(userprofile, "scoop", "shims") if userprofile else "",
        ])
        # 自动探测 Microsoft Store / WindowsApps 版 OpenAI Codex CLI（按版本号降序优先最新）
        win_apps = Path(r"C:\Program Files\WindowsApps")
        if win_apps.exists():
            try:
                codex_dirs = sorted(win_apps.glob("OpenAI.Codex_*"), reverse=True)
                for cd in codex_dirs:
                    res_dir = cd / "app" / "resources"
                    if (res_dir / "codex.exe").exists():
                        dirs.append(str(res_dir))
            except Exception:
                pass
    else:
        dirs.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"])
    return [d for d in dirs if d]


EXTRA_BIN_DIRS = _build_extra_bin_dirs()


def _run_cli_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout: int,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """跨平台安全调用本地 CLI：强制 UTF-8 解码，Windows 下禁止弹出黑框并兼容 .cmd/.bat."""
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "env": env,
    }
    if input_text is not None:
        kwargs["input"] = input_text
    if platform.system() == "Windows":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(cmd, **kwargs)


@dataclass
class LocalAgentStatus:
    provider: str
    name: str
    installed: bool
    authenticated: bool
    available: bool
    version: str | None
    status: str  # "ready" | "not_installed" | "not_authenticated" | "probe_failed"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_cli_binary(bin_name: str) -> str | None:
    search_path = os.pathsep.join(
        [p for p in [os.environ.get("PATH", ""), *EXTRA_BIN_DIRS] if p]
    )
    return shutil.which(bin_name, path=search_path)


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    cur_path = env.get("PATH", "")
    parts = [p for p in [cur_path, *EXTRA_BIN_DIRS] if p]
    env["PATH"] = os.pathsep.join(dict.fromkeys(parts))
    return env


def probe_local_agent(provider: str) -> LocalAgentStatus:
    """检测单个本机 CLI 订阅 Agent 的安装与登录状态."""
    meta = CLI_PROVIDERS.get(provider)
    if not meta:
        return LocalAgentStatus(provider, provider, False, False, False, None, "probe_failed", "不支持的 CLI 类型")

    bin_path = _find_cli_binary(meta["bin"])
    if not bin_path:
        return LocalAgentStatus(
            provider, meta["name"], False, False, False, None, "not_installed",
            f"未检测到 {meta['bin']}；{meta['login_hint']}"
        )

    env = _cli_env()
    version = None
    try:
        v = _run_cli_subprocess([bin_path, "--version"], timeout=8, env=env)
        m = re.search(r"(\d+\.\d+\.\d+)", (v.stdout or "") + (v.stderr or ""))
        if m:
            version = m.group(1)
    except Exception:
        pass

    # Antigravity 专用快速登录探测（agy models）
    if provider == "cli-antigravity":
        try:
            r = _run_cli_subprocess([bin_path, "models"], timeout=12, env=env)
            out = (r.stdout or "") + "\n" + (r.stderr or "")
            if r.returncode == 0 and out.strip() and not re.search(r"not logged in|authentication required", out, re.I):
                return LocalAgentStatus(
                    provider, meta["name"], True, True, True, version, "ready",
                    "Antigravity CLI (agy) 已就绪，免 API Key"
                )
            return LocalAgentStatus(
                provider, meta["name"], True, False, False, version, "not_authenticated",
                "已安装 agy，请在终端运行 agy 完成登录"
            )
        except Exception as exc:
            return LocalAgentStatus(provider, meta["name"], True, False, False, version, "probe_failed", f"检测失败: {exc}")

    # Codex 登录探测
    if provider == "cli-codex":
        try:
            r = _run_cli_subprocess([bin_path, "login", "status"], timeout=8, env=env)
            out = (r.stdout or "") + "\n" + (r.stderr or "")
            if r.returncode == 0 and "Logged in" in out:
                return LocalAgentStatus(provider, meta["name"], True, True, True, version, "ready", "Codex CLI 已登录")
            return LocalAgentStatus(provider, meta["name"], True, False, False, version, "not_authenticated", meta["login_hint"])
        except Exception as exc:
            return LocalAgentStatus(provider, meta["name"], True, False, False, version, "probe_failed", f"检测失败: {exc}")

    # Claude / CodeBuddy 基础探测（存在可执行文件且能输出版本即标为已安装待测试）
    return LocalAgentStatus(
        provider, meta["name"], True, True, True, version, "ready",
        f"已检测到 {meta['name']}，点击测试对话确认登录态"
    )


def detect_local_agents() -> list[LocalAgentStatus]:
    return [probe_local_agent(pid) for pid in CLI_PROVIDERS]


def load_ai_settings() -> dict[str, Any]:
    """读取本地非敏感 AI 配置（绝不包含明文 API Key）."""
    if AI_SETTINGS_FILE.exists():
        try:
            return json.loads(AI_SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "provider": "cli-antigravity",
        "model": "antigravity",
        "base_url": "",
        "verified": False,
        "verified_at": None,
    }


def save_ai_settings(provider: str, model: str = "", base_url: str = "", verified: bool = True) -> dict[str, Any]:
    """保存非敏感 AI 配置到 data/ai_settings.json（不落盘 API Key）."""
    AI_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "provider": provider.strip(),
        "model": model.strip(),
        "base_url": base_url.strip(),
        "verified": bool(verified),
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S") if verified else None,
    }
    AI_SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _run_cli_prompt(provider: str, system_prompt: str, user_prompt: str, timeout_sec: int = 90) -> str:
    meta = CLI_PROVIDERS.get(provider)
    if not meta:
        raise RuntimeError(f"不支持的本地 CLI: {provider}")
    bin_path = _find_cli_binary(meta["bin"])
    if not bin_path:
        raise RuntimeError(f"本机未安装 {meta['name']}")

    env = _cli_env()
    combined = f"【系统指令】\n{system_prompt.strip()}\n\n【任务】\n{user_prompt.strip()}" if system_prompt.strip() else user_prompt.strip()

    if provider == "cli-antigravity":
        cmd = [
            bin_path,
            "--output-format", "json",
            "--disable-slash-commands",
            "--dangerously-skip-permissions",
            "-p", combined,
        ]
        proc = _run_cli_subprocess(cmd, timeout=timeout_sec, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Antigravity 调用失败 (code={proc.returncode}): {(proc.stderr or proc.stdout)[:200]}")
        raw = (proc.stdout or "").strip()
        try:
            obj = json.loads(raw)
            if obj.get("status") != "SUCCESS" and obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            text = str(obj.get("response") or "").strip()
        except json.JSONDecodeError:
            text = raw
        return re.sub(r"<think[^>]*>[\s\S]*?</think[^>]*>", "", text).strip()

    if provider == "cli-claude":
        cmd = [bin_path, "-p", "--output-format", "json", "--system-prompt", system_prompt, user_prompt]
        proc = _run_cli_subprocess(cmd, timeout=timeout_sec, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Claude Code 调用失败: {(proc.stderr or proc.stdout)[:200]}")
        obj = json.loads((proc.stdout or "{}").strip())
        return str(obj.get("result") or proc.stdout).strip()

    if provider == "cli-codex":
        cmd = [
            bin_path, "exec", "-",
            "--ephemeral",
            "--effort", "low",
            "--reasoning-summary", "none",
            "--no-subagents",
            "--no-read-memories",
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "--color", "never",
        ]
        proc = _run_cli_subprocess(cmd, input_text=combined, timeout=timeout_sec, env=env)
        if proc.returncode != 0:
            err_txt = (proc.stderr or proc.stdout or "").strip()
            if "401" in err_txt or "sign in again" in err_txt.lower() or "refresh token" in err_txt.lower():
                raise RuntimeError("Codex 登录态已过期 (401)，请打开 Codex 应用重新登录或在终端运行 codex login 后重试")
            raise RuntimeError(f"Codex 调用失败: {err_txt[:220]}")
        return (proc.stdout or "").strip()

    # codebuddy
    cmd = [bin_path, "-p", combined]
    proc = _run_cli_subprocess(cmd, timeout=timeout_sec, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"CodeBuddy 调用失败: {(proc.stderr or proc.stdout)[:200]}")
    return (proc.stdout or "").strip()


def _run_api_prompt(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    timeout_sec: int = 90,
) -> str:
    tpl = API_TEMPLATES.get(provider, API_TEMPLATES["openai-compatible"])
    key = api_key.strip() or os.getenv(tpl["env_key"], "").strip() or os.getenv("LLM_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"未提供 API Key（请填写或在 .env 中设置 {tpl['env_key']}）")
    url_base = (base_url.strip() or tpl["base_url"]).rstrip("/")
    if not url_base:
        raise RuntimeError("请填写自定义 API 的 Base URL")
    mdl = model.strip() or tpl["default_model"]
    if not mdl:
        raise RuntimeError("请填写模型名称（model）")

    endpoint = url_base if url_base.endswith("/chat/completions") else f"{url_base}/chat/completions"
    payload = {
        "model": mdl,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    resp = httpx.post(
        endpoint,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout_sec,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"API 返回错误 HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("API 未返回有效 choices")
    content = str(((choices[0].get("message") or {}).get("content")) or "").strip()
    return re.sub(r"<think[^>]*>[\s\S]*?</think[^>]*>", "", content).strip()


def call_ai(
    system_prompt: str,
    user_prompt: str,
    cfg: dict[str, Any] | None = None,
    api_key: str = "",
    timeout_sec: int = 90,
) -> str:
    """统一 AI 调用入口：自动路由至本机订阅 CLI 或模型 API."""
    conf = cfg or load_ai_settings()
    provider = str(conf.get("provider") or "cli-antigravity").strip()
    if provider.startswith("cli-"):
        return _run_cli_prompt(provider, system_prompt, user_prompt, timeout_sec=timeout_sec)
    return _run_api_prompt(
        provider=provider,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        api_key=api_key,
        base_url=str(conf.get("base_url") or ""),
        model=str(conf.get("model") or ""),
        timeout_sec=timeout_sec,
    )


def probe_ai_connection(cfg: dict[str, Any], api_key: str = "") -> dict[str, Any]:
    """真实对话探针：发一条极简指令，验证通道真正可用."""
    t0 = time.time()
    try:
        reply = call_ai(
            system_prompt="你是一个连通性测试助手，只回答 OK。",
            user_prompt="请只回复 OK 两个字母。",
            cfg=cfg,
            api_key=api_key,
            timeout_sec=40,
        )
        ok = "OK" in reply.upper() or len(reply) > 0
        return {
            "ok": ok,
            "duration_ms": int((time.time() - t0) * 1000),
            "reply": reply[:80],
            "error": None if ok else "模型未返回有效文本",
        }
    except Exception as exc:
        return {
            "ok": False,
            "duration_ms": int((time.time() - t0) * 1000),
            "reply": "",
            "error": str(exc),
        }


def verify_numeric_fidelity(ai_text: str, facts_payload: dict[str, Any]) -> dict[str, Any]:
    """防幻觉数字核对器：检查 AI 复盘文本里出现的百分比/金额数值是否都能在原始数据包里找到."""
    raw_facts = json.dumps(facts_payload, ensure_ascii=False)
    fact_nums = set(re.findall(r"\d+(?:\.\d+)?", raw_facts))
    # 提取 AI 文本中带单位的数值（% / 亿 / 家 / 连板）
    cited = re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|亿|家|连板|只)", ai_text)
    matched, unmatched = [], []
    for num in cited:
        # 允许四舍五入一位小数匹配
        if num in fact_nums or (num.endswith(".0") and num[:-2] in fact_nums):
            matched.append(num)
        else:
            unmatched.append(num)
    return {
        "total_checked": len(cited),
        "matched": len(matched),
        "unmatched": sorted(set(unmatched)),
        "pass_rate": round(len(matched) / len(cited) * 100.0, 1) if cited else 100.0,
    }
