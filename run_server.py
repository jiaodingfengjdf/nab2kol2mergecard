"""One-click Launcher for NBA2K Online 2 Tactical Breakthrough Agent V3.0.

Usage (in Windows PowerShell or CMD inside project root):
    python run_server.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))


def ensure_dependencies() -> None:
    required = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn[standard]"),
        ("httpx", "httpx"),
        ("pydantic", "pydantic"),
        ("numpy", "numpy"),
        ("multipart", "python-multipart"),
    ]
    missing_pkgs = []
    for mod_name, pkg_name in required:
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pkg_name)
    if missing_pkgs:
        print(f"[OL2-V3] 正在自动安装缺失依赖: {missing_pkgs} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing_pkgs])


def main() -> None:
    ensure_dependencies()
    os.chdir(str(BACKEND_DIR))
    from app.config import load_settings
    from app.db.database import init_db

    init_db()
    cfg = load_settings()
    host = cfg["server"]["host"]
    port = int(cfg["server"]["port"])
    url = f"http://{host}:{port}"

    print("=" * 68)
    print(" NBA2K ONLINE 2 · 幸运突破实时精算与 RAG 自进化战术终端 V3.0")
    print(f" 访问地址 : {url}")
    print(f" 数据库   : {cfg['database']['sqlite_path']} (8表全量自进化引擎已就绪)")
    print(f" DeepSeek : {'已内置激活 (' + cfg['deepseek']['default_model'] + ')' if cfg['deepseek'].get('api_key') else '离线确定性模式'}")
    print("=" * 68)

    def _open_browser():
        time.sleep(1.3)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open_browser, daemon=True).start()

    import uvicorn
    uvicorn.run("app.main:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    main()
