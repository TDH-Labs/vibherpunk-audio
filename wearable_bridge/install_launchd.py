"""Generate and install the ai.hermes.wearable-bridge launchd plist."""

from __future__ import annotations

import argparse
import os
import plistlib
from pathlib import Path

LABEL = "ai.hermes.wearable-bridge"
DEFAULT_WORKSPACE = str(Path(__file__).resolve().parent.parent)
DEFAULT_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
DEFAULT_LOG_DIR = Path.home() / ".gemini" / "antigravity" / "voice" / "logs-wearable"


def build_plist_dict(
    *,
    workspace_dir: str = DEFAULT_WORKSPACE,
    log_dir: Path = DEFAULT_LOG_DIR,
) -> dict:
    script_path = f"{workspace_dir.rstrip('/')}/wearable_bridge/run_wearable_bridge.sh"
    return {
        "Label": LABEL,
        "ProgramArguments": ["/bin/zsh", script_path],
        "WorkingDirectory": workspace_dir,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,
        "EnvironmentVariables": {
            "FACE_SYNC_ENABLED": "0",
            "HERMES_SHARED_MEMORY_DIR": workspace_dir,
            "WEARABLE_BRIDGE_HOST": "127.0.0.1",
            "WEARABLE_BRIDGE_PORT": "8918",
            "PATH": f"/opt/homebrew/bin:{Path.home()}/.local/bin:/usr/local/bin:/usr/bin:/bin",
        },
        "StandardOutPath": str(log_dir / "launchd.out.log"),
        "StandardErrorPath": str(log_dir / "launchd.err.log"),
    }


def install_plist(
    *,
    workspace_dir: str = DEFAULT_WORKSPACE,
    plist_path: Path = DEFAULT_PLIST_PATH,
    log_dir: Path = DEFAULT_LOG_DIR,
) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_plist_dict(workspace_dir=workspace_dir, log_dir=log_dir)
    with open(plist_path, "wb") as f:
        plistlib.dump(data, f, sort_keys=True)
    os.chmod(plist_path, 0o644)
    return plist_path


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Install {LABEL} launchd plist")
    parser.add_argument("--workspace-dir", default=DEFAULT_WORKSPACE)
    parser.add_argument("--plist-path", default=str(DEFAULT_PLIST_PATH))
    args = parser.parse_args()
    out = install_plist(
        workspace_dir=args.workspace_dir,
        plist_path=Path(args.plist_path),
    )
    print(f"Installed {out}")


if __name__ == "__main__":
    main()
