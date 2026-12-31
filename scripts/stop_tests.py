import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


MAX_BLOCKS = 3
STATE_FILE = Path(tempfile.gettempdir()) / "kwml-stop-tests-state.json"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = PROJECT_ROOT / "logs" / "hook.log"


def read_hook_input() -> dict:
    try:
        content = sys.stdin.read()
        return json.loads(content) if content.strip() else {}
    except (json.JSONDecodeError, OSError):
        return {}


def task_key(hook_input: dict) -> str:
    task_id = (
        hook_input.get("taskId")
        or hook_input.get("sessionId")
        or hook_input.get("conversationId")
        or os.environ.get("COPILOT_SESSION_ID")
        or str(Path.cwd())
    )
    return hashlib.sha256(str(task_id).encode("utf-8")).hexdigest()


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def append_log(result: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(f"{timestamp} pytest={result}\n")


def failure_summary(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    useful = [
        line for line in lines
        if line.startswith("FAILED") or "failed" in line.lower() or "error" in line.lower()
    ]
    summary = " | ".join(useful[-8:] or lines[-8:])
    return summary[:2000] or "pytest가 실패했지만 출력된 요약이 없습니다."


def main() -> None:
    hook_input = read_hook_input()
    key = task_key(hook_input)
    state = load_state()
    block_count = int(state.get(key, 0))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    append_log("pass" if result.returncode == 0 else "fail")

    if result.returncode == 0:
        state.pop(key, None)
        save_state(state)
        return

    if block_count >= MAX_BLOCKS:
        return

    state[key] = block_count + 1
    save_state(state)
    reason = f"pytest 실패 ({block_count + 1}/{MAX_BLOCKS}회 차단): {failure_summary(result.stdout + result.stderr)}"
    print(json.dumps({"decision": "block", "reason": reason}, ensure_ascii=False))


if __name__ == "__main__":
    main()
