"""Start the portable teacher demo; download free LLM assets on first launch."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time
import webbrowser
from http.server import ThreadingHTTPServer

from demo_predictor import LLM_MODEL, PROJECT, llm_status, ollama_request
from experiment_view import DashboardHandler


def ensure_llm():
    try:
        ollama_request("/api/tags")
        running = True
    except OSError:
        running = False
    if not running:
        executable = shutil.which("ollama")
        if not executable:
            if os.name != "nt":
                raise RuntimeError("Install Ollama from https://ollama.com/download, then rerun this command.")
            from setup_local_llm import main as setup
            setup()
            executable = str(PROJECT / ".local-llm/runtime/ollama.exe")
        environment = os.environ.copy()
        environment["OLLAMA_MODELS"] = str(PROJECT / ".local-llm/models")
        environment["OLLAMA_HOST"] = "127.0.0.1:11434"
        environment["OLLAMA_NO_CLOUD"] = "1"
        environment["OLLAMA_NUM_PARALLEL"] = "1"
        log_directory = PROJECT / ".local-llm"
        log_directory.mkdir(exist_ok=True)
        with (log_directory / "ollama.log").open("a", encoding="utf-8") as log:
            subprocess.Popen(
                [executable, "serve"], env=environment, stdout=log, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        for _ in range(60):
            try:
                ollama_request("/api/tags", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("Ollama did not start. Check .local-llm/ollama.log.")
    if not llm_status()["ready"]:
        print(f"Downloading {LLM_MODEL} once. Future demos work offline.", flush=True)
        # Streaming progress avoids long, silent first-run setup.
        import json
        from urllib.request import Request, urlopen
        request = Request("http://127.0.0.1:11434/api/pull",
                          data=json.dumps({"model": LLM_MODEL}).encode(),
                          headers={"Content-Type": "application/json"})
        last_progress = None
        with urlopen(request, timeout=120) as response:
            for line in response:
                update = json.loads(line)
                if "error" in update:
                    raise RuntimeError(update["error"])
                percent = int(100 * update.get("completed", 0) / max(update.get("total", 1), 1))
                progress = (update.get("status"), percent // 10)
                if progress != last_progress:
                    print(update.get("status", ""), f"{percent}%" if update.get("total") else "", flush=True)
                    last_progress = progress
        if not llm_status()["ready"]:
            raise RuntimeError("The local LLM download did not finish.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    ensure_llm()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
        url = f"http://127.0.0.1:{args.port}/demo"
        print(f"Demo ready: {url}\nLocal LLM: {LLM_MODEL}. Press Ctrl+C to stop the web server.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
