"""The figure script a published page carries (``lightbox.js``): stepping through a set, zoom levels, and loading before a print."""

from pathlib import Path

import pytest
from PIL import Image

from mini import report_print
from mini.reports import DARK_SOURCE_MEDIA, mark_figures, set_lightbox

# Stamped CSS sizes; each PNG is saved at twice that, as themed figures are.
SIZES = [(640, 480), (1200, 500), (300, 300), (900, 1400)]


@pytest.fixture
def browser():
    """A headless Chromium, or skip (see ``test_report_print``)."""
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(executable_path=report_print.chromium_path())
        except Error as e:
            pytest.skip(f"no Chromium: {e}")
        yield browser
        browser.close()


@pytest.fixture
def page_url(tmp_path: Path) -> str:
    """A report-shaped page of themed figures, far enough apart that most start off screen."""
    assets = tmp_path / "_assets"
    assets.mkdir()
    figs = []
    for i, (w, h) in enumerate(SIZES):
        for theme, ink in (("light", (250, 250, 250)), ("dark", (20, 20, 20))):
            Image.new("RGB", (2 * w, 2 * h), ink).save(assets / f"f{i}-{theme}.png")
        figs.append(
            f'<p style="height: 2000px">Text {i}</p><figure class="mini-themed-figure"><picture>'
            f'<source media="{DARK_SOURCE_MEDIA}" srcset="_assets/f{i}-dark.png" width="{w}" height="{h}" />'
            f'<img class="mini-themed-img" src="_assets/f{i}-light.png" alt="Figure {i}" width="{w}" height="{h}"'
            f' style="max-width: 100%; height: auto;" /></picture><figcaption>Caption {i}</figcaption></figure>'
        )
    html = f"<!doctype html><html><head><meta charset=utf-8></head><body><main>{''.join(figs)}</main></body></html>"
    (tmp_path / "index.html").write_text(set_lightbox(mark_figures(html)))
    return (tmp_path / "index.html").as_uri()


_STATE = """() => {
  const d = document.querySelector('dialog.mini-lightbox'), img = d.querySelector('.mini-lightbox-stage img');
  return {open: d.open, src: img.src.split('/').pop(), width: Math.round(img.getBoundingClientRect().width),
          count: d.querySelector('.mini-lightbox-count').textContent, zoom: d.querySelector('.mini-lightbox-zoom').textContent,
          caption: d.querySelector('figcaption').textContent, first: d.querySelector('.mini-lightbox-prev').disabled};
}"""


def test_steps_through_the_figures_from_buttons_that_stay_put(browser, page_url):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(page_url)
    page.locator("main img").nth(1).click()
    assert page.evaluate(_STATE) | {"width": 0} == {
        "open": True, "src": "f1-light.png", "width": 0, "count": "2 / 4", "zoom": "Fit", "caption": "Caption 1", "first": False,
    }  # fmt: skip
    # Two clicks at one spot, with no mouse move between: the button is pinned to the window.
    box = page.locator(".mini-lightbox-next").bounding_box()
    assert box is not None
    for _ in range(2):
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert page.evaluate(_STATE)["count"] == "4 / 4"
    page.keyboard.press("ArrowLeft")
    assert page.evaluate(_STATE)["caption"] == "Caption 2"
    page.keyboard.press("Home")
    assert page.evaluate(_STATE)["first"]
    page.keyboard.press("End")
    # Closing leaves the page where it was; Go to figure moves it to the figure on show.
    y = page.evaluate("scrollY")
    page.click(".mini-lightbox-goto")
    page.wait_for_function("document.activeElement.alt === 'Figure 3'", timeout=2000)
    assert page.evaluate("scrollY") > y


@pytest.mark.parametrize(
    ("dpr", "levels"),
    [
        # On an ordinary screen one image pixel per screen pixel is 2x, so it is 2x's level.
        (1, [("Fit", 1168), ("1×", 1200), ("2×", 2400)]),
        (2, [("Fit", 1168), ("1×", 1200), ("2×", 2400)]),
        (1.5, [("Fit", 1168), ("1×", 1200), ("1.33×", 1600), ("2×", 2400)]),
    ],
)
def test_zoom_goes_from_fit_through_the_report_size(browser, page_url, dpr, levels):
    page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=dpr)
    page.goto(page_url)
    page.locator("main img").nth(1).click()  # 1200 CSS px wide, more than the window has room for
    page.wait_for_function("!document.querySelector('.mini-lightbox-loading')")
    seen = []
    for _ in levels:
        s = page.evaluate(_STATE)
        seen.append((s["zoom"], s["width"]))
        page.click(".mini-lightbox-zoom")
    assert seen == levels
    assert page.evaluate(_STATE)["zoom"] == "Fit"  # round again


def test_a_small_figure_opens_at_its_own_size(browser, page_url):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(page_url)
    page.locator("main img").nth(2).click()
    assert (page.evaluate(_STATE)["zoom"], page.evaluate(_STATE)["width"]) == ("1×", 300)


def test_print_key_waits_for_every_figure_in_its_light_variant(browser, page_url):
    """A dark screen shows the dark variants, and only those have loaded; paper takes the light ones."""
    page = browser.new_page(viewport={"width": 1280, "height": 800}, color_scheme="dark")
    page.add_init_script("window.print = () => { window.printed = [...document.querySelectorAll('main img')]"
                         ".map(i => i.complete && i.naturalWidth > 0 && i.currentSrc.split('/').pop()) }")  # fmt: skip
    page.goto(page_url, wait_until="domcontentloaded")
    page.keyboard.press("Control+p")
    page.wait_for_function("window.printed", timeout=15000)
    assert page.evaluate("window.printed") == [f"f{i}-light.png" for i in range(len(SIZES))]


def test_a_thumbnail_holds_the_box_open_while_the_full_size_figure_loads(browser, tmp_path: Path):
    """The stamped size fixes the panel before any bytes arrive, and the thumbnail stands in meanwhile."""
    Image.new("RGB", (64, 48), (200, 0, 0)).save(tmp_path / "thumb.png")
    Image.new("RGB", (1280, 960), (200, 0, 0)).save(tmp_path / "full.png")
    strip = (
        '<div class="fig-strip"><img src="thumb.png" alt="A" width="640" height="480" tabindex="0"'
        ' data-mini-zoom data-mini-full="full.png"></div>'
    )
    (tmp_path / "index.html").write_text(set_lightbox(f"<!doctype html><html><head></head><body>{strip}</body></html>"))
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    held = []
    page.route("**/full.png", lambda route: held.append(route))
    page.goto((tmp_path / "index.html").as_uri())
    page.click(".fig-strip img")
    s = page.evaluate(_STATE)
    assert (s["src"], s["width"], s["count"]) == ("thumb.png", 640, "")  # a set of one has no count
    assert page.locator(".mini-lightbox-stage img.mini-lightbox-loading").count() == 1
    held[0].continue_()
    page.wait_for_function("!document.querySelector('.mini-lightbox-loading')")
    assert page.evaluate(_STATE)["src"] == "full.png"


def test_each_click_on_the_figure_zooms_again(browser, page_url):
    """A press on a zoomed figure captures the pointer for a drag, so its click lands on the stage."""
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(page_url)
    page.locator("main img").nth(1).click()
    page.wait_for_function("!document.querySelector('.mini-lightbox-loading')")
    seen = []
    for _ in range(3):
        box = page.locator(".mini-lightbox-stage").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + 40, box["y"] + 40)
        seen.append(page.evaluate(_STATE)["zoom"])
    assert seen == ["1×", "2×", "Fit"]


def test_follows_a_change_of_colour_scheme_while_open(browser, page_url):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(page_url)
    page.locator("main img").nth(1).click()
    page.click(".mini-lightbox-zoom")
    page.emulate_media(color_scheme="dark")
    page.wait_for_function("document.querySelector('.mini-lightbox-stage img').src.endsWith('f1-dark.png')")
    assert page.evaluate(_STATE)["zoom"] == "1×"  # at the zoom it had


def test_tools_line_up_and_go_to_figure_hides_for_a_figure_in_view(browser, tmp_path: Path):
    thumbs = ""
    for i in range(3):
        Image.new("RGB", (64, 48), (200, 0, 0)).save(tmp_path / f"t{i}.png")
        thumbs += f'<img src="t{i}.png" alt="T{i}" width="640" height="480" tabindex="0" data-mini-zoom>'
    page_html = f'<!doctype html><html><head><style>.fig-strip img {{ height: 72px; width: auto }}</style></head><body><div class="fig-strip">{thumbs}</div></body></html>'
    (tmp_path / "index.html").write_text(set_lightbox(page_html))
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto((tmp_path / "index.html").as_uri())
    page.locator(".fig-strip img").nth(0).click()
    page.keyboard.press("ArrowRight")
    assert page.evaluate(_STATE)["count"] == "2 / 3"
    assert not page.is_visible(".mini-lightbox-goto")  # the thumbnail is on screen already
    boxes = page.evaluate(
        "[...document.querySelectorAll('.mini-lightbox-tools > :not([hidden])')]"
        ".map(e => { const r = e.getBoundingClientRect(); return [r.top, r.height]; })"
    )
    assert len({tuple(b) for b in boxes}) == 1, boxes  # one row: same top, same height
