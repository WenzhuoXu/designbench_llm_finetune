"""Fetch the one DBTune surrogate checkpoint the frontier needs (SYSBENCH_all.joblib).

Source: the Google Drive folder named in agentic-bbo bbo/tasks/dbtune/assets/README.md.
Usage: python fetch_dbtune_checkpoint.py OUT_DIR [FILE_NAME ...]
Prints the folder listing, downloads only the requested names, and writes SHA256SUMS.
"""
import hashlib
import sys
from pathlib import Path

import gdown

FOLDER = "https://drive.google.com/drive/folders/1qalYsF7fuCB6MewOTPvr8DDZzIj7tIRt?usp=sharing"


def main():
    out = Path(sys.argv[1]).resolve()
    wanted = set(sys.argv[2:]) or {"SYSBENCH_all.joblib"}
    out.mkdir(parents=True, exist_ok=True)
    listing = gdown.download_folder(url=FOLDER, skip_download=True, quiet=True)
    if not listing:
        raise SystemExit("Could not list the DBTune checkpoint folder")
    by_name = {}
    for item in listing:
        name = Path(item.path).name
        print(f"folder entry: {item.path}  id={item.id}")
        by_name[name] = item
    missing = wanted - by_name.keys()
    if missing:
        raise SystemExit("Not in folder: " + ", ".join(sorted(missing)))
    lines = []
    for name in sorted(wanted):
        target = out / name
        if not target.exists():
            gdown.download(id=by_name[name].id, output=str(target), quiet=False)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
        print(f"{name}: {target.stat().st_size} bytes sha256={digest}")
    (out / "SHA256SUMS.checkpoints").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
