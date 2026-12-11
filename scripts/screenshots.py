"""Screenshots of the running app for the report and slides, taken with a fresh browser profile.

They follow the demo flow of the project plan: search, save papers, get recommendations with their evidence, open a
paper with what citing papers say about it and its reviews, and search the conference catalog. Each image is one part of a page in a narrow window, so that
its text stays readable when printed. The run fails when the browser reports an error, so it also checks that the flow
works from end to end.

Start the app first, on a throwaway database so the demo library stays out of your own:
    RESEARCHLENS_DB=/tmp/shots.db uv run uvicorn researchlens.api:app --port 8765
    uv run python -m scripts.screenshots"""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/screenshots"
BASE = os.environ.get("RESEARCHLENS_BASE_URL", "http://127.0.0.1:8765").rstrip("/")
# Three papers on graph neural networks from 2018 and 2019, which the search below returns among its first ten
# results. All three cite the paper of the paper view, whose ICLR 2017 reviews then show in the first suggestion.
LIBRARY = ("W2965857891", "W2788512147", "W2787740662")
QUERY = "graph neural network attention heterogeneous link prediction semi-supervised"
REVIEWED_PAPER = "W2519887557"  # Semi-Supervised Classification with Graph Convolutional Networks, three test reviews
NARROW, WIDE = 480, 780  # window widths in CSS pixels: a half page and a full page of the report


def chromium(p):
    path = Path(p.chromium.executable_path)
    if path.exists():
        return path
    found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
    if not found:
        raise SystemExit("Install a browser first: uv run playwright install chromium")
    return found[-1]


def region(page, top, bottom, name, below=10):
    """The whole width of the window, from the top of one element to the bottom of another. The window is tall enough
    to hold the page, so the positions need no scrolling."""
    page.wait_for_timeout(500)
    start, end = top.bounding_box(), bottom.bounding_box()
    y = max(start["y"] - 10, 0)
    page.screenshot(path=OUT / f"{name}.png",
                    clip=dict(x=0, y=y, width=page.viewport_size["width"], height=end["y"] + end["height"] + below - y))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(chromium(p)), headless=True, args=["--disable-gpu"])
        page = browser.new_context(viewport={"width": NARROW, "height": 6000}, device_scale_factor=2).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        page.goto(f"{BASE}/#search?q={QUERY.replace(' ', '%20')}")
        page.locator("#results .paper").first.wait_for()
        for pid in LIBRARY:
            page.locator(f'#results [data-save="{pid}"]').click()
            page.wait_for_timeout(400)
        page.locator("#results .save.saved").first.wait_for()
        region(page, page.locator(".tabs"), page.locator("#results .paper").nth(1), "search")

        page.goto(f"{BASE}/#paper?id={REVIEWED_PAPER}")
        page.locator("aside h2", has_text="Link analysis").wait_for()
        region(page, page.locator("aside h2", has_text="Link analysis"),
               page.locator("aside a", has_text="Show its citations in the graph"), "paper")
        page.get_by_role("link", name="Peer reviews", exact=False).click()
        page.locator(".review .aspects").first.wait_for(timeout=60000)
        review = page.locator(".review").first
        region(page, review, review.locator(".aspects li").nth(1), "review", below=2)
        page.get_by_role("link", name="Citation sentences", exact=False).click()
        page.locator("ul.said li").first.wait_for()
        region(page, page.locator("h2", has_text="What citing papers say"), page.locator("ul.said li").nth(1), "said",
               below=4)  # the heading and two sentences, so that the slide can show them large

        page.goto(f"{BASE}/#search?q=citation%20recommendation&conference=ACL&source=catalog")
        page.locator("#results .paper").first.wait_for(timeout=60000)
        region(page, page.locator(".tabs"), page.locator("#results .paper").first, "catalog_search")

        page.goto(f"{BASE}/#library")
        card = page.locator("#recommendations .paper").first
        card.get_by_text("Why this paper?", exact=True).click()
        region(page, card, card.locator(".evidence:not(.direct-evidence) li").first, "suggestion", below=6)

        page.set_viewport_size({"width": WIDE, "height": 6000})
        region(page, page.get_by_role("heading", name="What to read next"), card, "recommendations", below=8)
        browser.close()
    if errors:
        raise SystemExit("Browser errors: " + "; ".join(errors))
    print("screenshots written to", OUT)


if __name__ == "__main__":
    main()
