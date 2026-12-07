"""Screenshots of the running app for the report and slides, taken with a fresh browser profile.

The first four follow the demo flow of the project plan: search for "deep learning", view a paper, explore
its citation neighborhood and get recommendations. The run fails when the browser reports an error, so it also
checks that the flow works from end to end.

Start the app first, on a throwaway database so the demo library stays out of your own:
    RESEARCHLENS_DB=/tmp/shots.db uv run uvicorn researchlens.api:app --port 8765
    uv run python -m scripts.screenshots"""
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/screenshots"
BASE = os.environ.get("RESEARCHLENS_BASE_URL", "http://127.0.0.1:8765").rstrip("/")
REVIEWED_PAPER = "PR336"


def chromium(p):
    path = Path(p.chromium.executable_path)
    if path.exists():
        return path
    found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
    if not found:
        raise SystemExit("Install a browser first: uv run playwright install chromium")
    return found[-1]


def settle(page, ms=900):
    page.evaluate("document.querySelector('#toast').classList.remove('show')")
    page.wait_for_timeout(ms)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(chromium(p)), headless=True, args=["--disable-gpu"])
        page = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        # 1. Search
        page.goto(f"{BASE}/#search?q=deep%20learning")
        page.locator("#results .paper-card").first.wait_for()
        settle(page)
        page.screenshot(path=OUT / "demo-1-search.png")
        # 2. View a paper, and save it to the library. Prefer one whose abstract came from the arXiv crawl, else the
        # most cited result that has an abstract, so that the paper view and its citation graph both have content.
        cards = page.locator("#results .paper-card")
        from_arxiv = cards.filter(has_text="arXiv abstract")
        if from_arxiv.count():
            chosen = from_arxiv.first
        else:
            texts = cards.all_inner_texts()
            cited = [(int(m.group(1).replace(",", "")) if (m := re.search(r"([\d,]+) local citations", t)) else 0, -i)
                     for i, t in enumerate(texts) if "No abstract available" not in t]
            chosen = cards.nth(-max(cited)[1]) if cited else cards.first
        chosen.locator(".paper-title").click()
        page.locator("#paper-body h2").wait_for()
        page.locator("#paper-body .detail-actions [data-save]").click()
        page.locator("#toast.show").wait_for()
        settle(page)
        page.screenshot(path=OUT / "demo-2-paper.png")
        # 3. Explore graph
        page.locator("#paper-body [data-network]").click()
        page.locator("#network .node").first.wait_for()
        page.wait_for_timeout(2500)  # let the force layout settle
        page.screenshot(path=OUT / "demo-3-graph.png")
        # 4. Get recommendations, after saving two more papers on the topic
        page.goto(f"{BASE}/#search?q=graph%20neural%20networks")
        page.locator("#results .paper-card").first.wait_for()
        for button in page.locator("#results [data-save]").all()[:2]:
            button.click()
            page.wait_for_timeout(300)
        page.goto(f"{BASE}/#library")
        page.locator("#recommendations .paper-card").first.wait_for(timeout=60000)
        page.locator(".section-head h2", has_text="Recommended").evaluate("e => e.scrollIntoView()")
        page.mouse.wheel(0, -30)
        settle(page)
        page.screenshot(path=OUT / "demo-4-recommendations.png")
        page.locator("#recommendations .annotation").first.evaluate("e => e.closest('.paper-card').scrollIntoView()")
        page.mouse.wheel(0, -60)
        settle(page)
        page.screenshot(path=OUT / "evidence.png")

        page.evaluate(f"openPaper('{REVIEWED_PAPER}')")
        page.locator("#paper-body .review-card").first.wait_for()
        page.evaluate("""() => {
            const heading = [...document.querySelectorAll('#paper-body h3')].find(h => h.textContent.startsWith('Reviewer'));
            heading.scrollIntoView({block: 'start'});
            document.querySelector('#paper-dialog').scrollBy(0, -70);
        }""")
        page.wait_for_timeout(400)
        page.screenshot(path=OUT / "paper.png")
        page.keyboard.press("Escape")

        page.goto(f"{BASE}/#graph")
        page.locator("#network .node").first.wait_for()
        page.wait_for_timeout(2500)
        page.screenshot(path=OUT / "network.png")

        page.goto(f"{BASE}/#reviews")
        page.locator("#opinion-form button").click()
        page.locator("#analysis-result strong").first.wait_for()
        settle(page)
        page.screenshot(path=OUT / "reviews.png")

        page.goto(f"{BASE}/#catalog?q=recommender%20systems")
        page.locator("#discovery-results .discovery-card").first.wait_for()
        settle(page)
        page.screenshot(path=OUT / "conferences.png")

        page.goto(f"{BASE}/#analytics")
        page.locator("#tests-table").wait_for()
        settle(page)
        page.screenshot(path=OUT / "dashboard.png")
        for name, heading in (("dashboard-links", "Link analysis"), ("dashboard-tests", "Evaluation")):
            page.locator(".section-head h2", has_text=heading).evaluate("e => e.scrollIntoView()")
            page.mouse.wheel(0, -30)
            settle(page, 400)
            page.screenshot(path=OUT / f"{name}.png")
        browser.close()
    if errors:
        raise SystemExit("Browser errors: " + "; ".join(errors))
    print("screenshots written to", OUT)


if __name__ == "__main__":
    main()
