"""Zip what the repository holds, the same files a clone gets, and write checksums of the deliverables.
Files that git ignores (environments, databases, caches, the crawled catalog, llm_api/) stay out, and so do our
working notes and the original zip of the slide theme, which slides/hust/ already holds.
Run: uv run python scripts/package.py"""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
DOCUMENTS = ["Group05_Finalreport.pdf", "Group05_Slide.pdf", "Group05_ProgressReport.pdf"]
LEFT_OUT = {"deliverables/manifest.json", "progress.md", "HUST_THEME_BEAMER.zip"}
KEY = re.compile(rb"nvapi-[A-Za-z0-9_\-]{20,}")


def repository_files():
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.splitlines()
    return [ROOT / f for f in listed if (ROOT / f).is_file() and f not in LEFT_OUT]


def main():
    paths = repository_files()
    missing = [name for name in DOCUMENTS if OUT / name not in paths]
    if missing:
        raise SystemExit(f"Build the documents first (make documents): {missing}")
    secrets = [p for p in paths if KEY.search(p.read_bytes())]
    if secrets or any("llm_api" in p.parts for p in paths):
        raise SystemExit(f"Refusing to package secrets: {secrets}")
    archive = OUT / "ResearchLens_Source.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(paths):
            z.write(path, Path("ResearchLens") / path.relative_to(ROOT))
    files = [OUT / name for name in DOCUMENTS] + [archive]
    manifest = {"files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                          for p in files},
                "source_files": len(paths)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
