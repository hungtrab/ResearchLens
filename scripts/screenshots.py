"""Screenshots of the running app for the report and slides, taken with a fresh browser profile.

They follow the demo flow of the project plan: search, save papers, get recommendations with their evidence, open a
paper and its reviews, look at the citation graph, search the conference catalog and read the dashboard. The run fails when the browser reports
an error, so it also checks that the flow works from end to end.

Start the app first, on a throwaway database so the demo library stays out of your own:
    RESEARCHLENS_DB=/tmp/shots.db uv run uvicorn researchlens.api:app --port 8765
    uv run python -m scripts.screenshots"""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/screenshots"
BASE = os.environ.get("RESEARCHLENS_BASE_URL", "http://127.0.0.1:8765").rstrip("/")
# Three ICLR 2017 papers on reading comprehension and language models, which the search below returns among its first
# ten results. Their first suggestions are ICLR 2017 papers too, so they show the labels of their peer reviews.
LIBRARY = ("W2516930406", "W2548872772", "W2525332836")
REVIEWED_PAPER = "W2560592986"  # an ICLR 2017 paper with three test reviews and 4 citations in the corpus


def chromium(p):
    path = Path(p.chromium.executable_path)
    if path.exists():
        return path
    found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
    if not found:
        raise SystemExit("Install a browser first: uv run playwright install chromium")
    return found[-1]


def crop(page, card, last, name):
    """A card from its top to the bottom of one of its parts, for a slide."""
    card.evaluate("e => e.scrollIntoView()")
    top, end = card.bounding_box(), last.bounding_box()
    page.screenshot(path=OUT / f"{name}.png",
                    clip=dict(x=top["x"], y=top["y"], width=top["width"], height=end["y"] + end["height"] + 4 - top["y"]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(chromium(p)), headless=True, args=["--disable-gpu"])
        page = browser.new_context(viewport={"width": 1280, "height": 800}, device_scale_factor=2).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def shot(name, ready):
            page.locator(ready).first.wait_for(timeout=60000)
            page.wait_for_timeout(500)
            page.screenshot(path=OUT / f"{name}.png")

        page.goto(f"{BASE}/#search?q=pointer%20networks%20reading%20comprehension%20language%20model")
        page.locator("#results .paper").first.wait_for()
        for pid in LIBRARY:
            page.locator(f'#results [data-save="{pid}"]').click()
            page.wait_for_timeout(400)
        page.evaluate("window.scrollTo(0, 0)")
        shot("search", "#results .save.saved")

        page.goto(f"{BASE}/#library")
        page.locator("#recommendations .reason").first.wait_for(timeout=60000)
        page.locator(".section-head h2", has_text="What to read next").evaluate("e => e.scrollIntoView()")
        page.mouse.wheel(0, -20)
        shot("recommendations", "#recommendations .evidence")

        page.goto(f"{BASE}/#paper?id={REVIEWED_PAPER}")
        shot("paper", ".review .aspects")
        page.locator("h2", has_text="Peer reviews").evaluate("e => e.scrollIntoView()")
        shot("reviews", ".review .aspects")

        page.goto(f"{BASE}/#graph")
        shot("graph", "#network .node")

        page.goto(f"{BASE}/#search?q=citation%20recommendation&conference=ACL&source=catalog")
        shot("catalog_search", "#results .paper")

        page.goto(f"{BASE}/#dashboard")
        shot("dashboard", "#tests table")

        # A narrow window for the two slide images, so that their text stays large on a slide.
        page.set_viewport_size({"width": 560, "height": 1000})
        page.goto(f"{BASE}/#library")
        page.locator("#recommendations .evidence").first.wait_for(timeout=60000)
        card = page.locator("#recommendations .paper").first
        crop(page, card, card.locator("p.meta", has_text="Peer reviews"), "suggestion")
        page.goto(f"{BASE}/#paper?id={REVIEWED_PAPER}")
        page.locator(".review .aspects").first.wait_for(timeout=60000)
        review = page.locator(".review").first
        crop(page, review, review.locator(".aspects li").nth(1), "review")
        browser.close()
    if errors:
        raise SystemExit("Browser errors: " + "; ".join(errors))
    print("screenshots written to", OUT)


if __name__ == "__main__":
    main()
