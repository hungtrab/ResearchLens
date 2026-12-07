"""Screenshots of the running app for the report and slides, taken with a fresh browser profile.

Start the app first, ideally on a throwaway database so the demo library stays out of your own:
    RESEARCHLENS_DB=/tmp/shots.db uv run uvicorn researchlens.api:app --port 8765
    uv run python -m scripts.screenshots"""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/screenshots"
BASE = os.environ.get("RESEARCHLENS_BASE_URL", "http://127.0.0.1:8765").rstrip("/")
QUERY = "graph neural networks recommendation"
REVIEWED_PAPER = "PR336"


def chromium(p):
    path = Path(p.chromium.executable_path)
    if path.exists():
        return path
    found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
    if not found:
        raise SystemExit("Install a browser first: uv run playwright install chromium")
    return found[-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(chromium(p)), headless=True, args=["--disable-gpu"])
        page = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        page.goto(f"{BASE}/#search?q={QUERY.replace(' ', '%20')}")
        page.locator("#results .paper-card").first.wait_for()
        page.screenshot(path=OUT / "discover.png")
        for button in page.locator("#results [data-save]").all()[:3]:
            button.click()
            page.wait_for_timeout(300)

        page.goto(f"{BASE}/#library")
        page.locator("#recommendations .paper-card").first.wait_for(timeout=60000)
        page.evaluate("document.querySelector('#toast').classList.remove('show')")
        page.wait_for_timeout(300)
        page.screenshot(path=OUT / "library.png")
        page.locator("#recommendations .annotation").first.evaluate("e => e.closest('.paper-card').scrollIntoView()")
        page.mouse.wheel(0, -60)
        page.wait_for_timeout(300)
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
        page.wait_for_timeout(2500)  # let the force layout settle
        page.screenshot(path=OUT / "network.png")

        page.goto(f"{BASE}/#reviews")
        page.locator(".review-card").first.wait_for()
        page.screenshot(path=OUT / "reviews.png")

        page.goto(f"{BASE}/#catalog?q=recommender%20systems")
        page.locator("#discovery-results .discovery-card").first.wait_for()
        page.screenshot(path=OUT / "conferences.png")

        page.goto(f"{BASE}/#analytics")
        page.locator(".experiment-table, .stat-strip").first.wait_for()
        page.screenshot(path=OUT / "analytics.png")
        browser.close()
    if errors:
        raise SystemExit("Browser errors: " + "; ".join(errors))
    print("screenshots written to", OUT)


if __name__ == "__main__":
    main()
