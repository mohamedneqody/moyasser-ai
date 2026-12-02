"""
Capture 4 high-resolution (2x Retina) live screenshots of Moyasser AI v2.6 across all 4 tabs
for embedding into the official TAX-02 Hackathon Pitch Deck & Technical Dossier.
"""

import os
import time
from playwright.sync_api import sync_playwright

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(ROOT, "submission_pack", "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)
BASE_URL = "http://127.0.0.1:8080"


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            device_scale_factor=2,
            locale="ar-EG",
        )
        page = context.new_page()
        page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(1200)

        # 1. Tab 1: Killer Egyptian Dialect X-Ray + Action Bar + 3 Follow-ups + Onboarding
        page.locator(".chat-chip").first.click()
        page.wait_for_selector(".xray-box", timeout=15000)
        page.wait_for_timeout(700)
        page.evaluate("const cb = document.getElementById('chat-box'); if (cb) cb.scrollTop = cb.scrollHeight; window.scrollTo(0, 415);")
        page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(ASSETS_DIR, "screen_tab1_chat_xray.png"), full_page=False)

        # Also create an out-of-scope escalation ticket so Tab 3 shows a live pending ticket!
        page.locator(".chat-chip").last.click()
        page.wait_for_timeout(1200)

        # 2. Tab 2: HiGHS MILP Calculator + Lean 4 SHA-256 Proof + .ics Export
        page.locator(".tab-btn[data-tab='tab-calc']").click()
        page.wait_for_timeout(400)
        page.locator(".preset-btn[data-preset='restaurant']").click()
        page.wait_for_timeout(1000)
        page.evaluate("window.scrollTo(0, 185)")
        page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(ASSETS_DIR, "screen_tab2_milp_lean4.png"), full_page=False)

        # 3. Tab 3: ETA Investor Services Workbench + Rules-as-Code Conflict Detection (T2/T4/T6) + Draft Memo
        page.locator(".tab-btn[data-tab='tab-officer']").click()
        page.wait_for_timeout(500)
        page.locator("#btn-rac-preset-conflict").click()
        page.wait_for_selector("#rac-report-box .proof-panel.danger", timeout=10000)
        page.wait_for_timeout(500)
        draft_btns = page.locator(".btn-draft-esc")
        if draft_btns.count() > 0:
            draft_btns.first.click()
            page.wait_for_timeout(800)
        page.evaluate("""
            const rac = document.getElementById('rac-report-box');
            if (rac) rac.scrollIntoView({behavior: 'instant', block: 'end'});
            window.scrollBy(0, 40);
        """)
        page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(ASSETS_DIR, "screen_tab3_officer_rac.png"), full_page=False)

        # 4. Tab 4: MoF Policy Impact Simulator (full title + CAPMAS banner + KPIs) + Legislative Ambiguity Radar
        page.locator(".tab-btn[data-tab='tab-ministry']").click()
        page.wait_for_timeout(600)
        page.locator(".sim-preset").nth(1).click()
        page.wait_for_timeout(1000)
        page.evaluate("""
            const el = document.getElementById('sim-transparency-banner');
            if (el) el.scrollIntoView({behavior: 'instant', block: 'start'});
            window.scrollBy(0, -170);
        """)
        page.wait_for_timeout(400)
        page.screenshot(path=os.path.join(ASSETS_DIR, "screen_tab4_ministry_sim.png"), full_page=False)

        browser.close()

    for name in (
        "screen_tab1_chat_xray.png",
        "screen_tab2_milp_lean4.png",
        "screen_tab3_officer_rac.png",
        "screen_tab4_ministry_sim.png",
    ):
        fp = os.path.join(ASSETS_DIR, name)
        print(f"CAPTURED: {name} ({os.path.getsize(fp) // 1024} KB)")


if __name__ == "__main__":
    main()
