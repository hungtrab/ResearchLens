"""Check every URL of the conference crawl against the robots.txt of its host, with the crawler's own rule.

The two APIs are recorded as well. Their hosts can disallow crawlers while the API terms invite programs, which is the
case for arXiv, so the report states which rule each client follows.

Run after a crawl: uv run python -m scripts.check_robots
"""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from scripts.crawl_conferences import AGENT, allowed
from scripts.crawl_neurips_reviews import INDEX, review_url

ROOT = Path(__file__).resolve().parents[1]
APIS = ["https://api.openalex.org/works", "https://export.arxiv.org/api/query"]


def audit(urls):
    return dict(urls=len(urls), hosts=dict(Counter(urlsplit(u).netloc for u in urls)),
                disallowed=[u for u in sorted(urls) if not allowed(u)])


def main():
    manifest = json.loads((ROOT / "data/conferences/manifest.json").read_text())
    catalog = {u for source in manifest["sources"] for u in source.get("urls", [])}
    reviews = [json.loads(line)["hash"] for line in (ROOT / "data/neurips_reviews.jsonl").open()]
    result = dict(checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), agent=AGENT,
                  catalog=audit(catalog), reviews=audit({INDEX} | {review_url(h) for h in reviews}),
                  api_endpoints={u: allowed(u) for u in APIS})
    (ROOT / "artifacts/robots_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
