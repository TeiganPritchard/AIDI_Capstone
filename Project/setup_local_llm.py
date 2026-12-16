"""Download the portable, free demo LLM into an ignored project directory."""

import json
import shutil
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent / ".local-llm"


def main():
    ROOT.mkdir(exist_ok=True)
    executable = ROOT / "runtime" / "ollama.exe"
    if executable.exists():
        print(f"Ollama already available: {executable}")
        return
    request = urllib.request.Request(
        "https://api.github.com/repos/ollama/ollama/releases/latest",
        headers={"User-Agent": "AIDI-Capstone-demo"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        release = json.load(response)
    asset = next(a for a in release["assets"] if a["name"] == "ollama-windows-amd64.zip")
    archive = ROOT / "ollama.zip"
    print(f"Downloading {release['tag_name']} ({asset['size'] / 1024**2:.0f} MB).", flush=True)
    with urllib.request.urlopen(asset["browser_download_url"], timeout=60) as response:
        with archive.open("wb") as destination:
            shutil.copyfileobj(response, destination, length=1024 * 1024)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            # The demo uses CPU inference; omit optional GPU libraries.
            if any(part in member.filename.lower() for part in ("cuda", "rocm", "vulkan", "mlx")):
                continue
            target = (ROOT / "runtime" / member.filename).resolve()
            if not target.is_relative_to((ROOT / "runtime").resolve()):
                raise ValueError("Unexpected archive path")
            bundle.extract(member, ROOT / "runtime")
    archive.unlink()
    (ROOT / "runtime_version.txt").write_text(release["tag_name"], encoding="utf-8")
    print(f"Portable runtime ready: {executable}", flush=True)


if __name__ == "__main__":
    main()
