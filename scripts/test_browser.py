#!/usr/bin/env python3
"""Real-browser verification of the NeDO web bridge (FR-3 / Phase 4-5 evidence).

Drives headless Chrome (chromedriver) against the running bridge server and
verifies, with screenshots + live DOM/JS state:
  1. page loads, WebGL context available, WebSocket connects, hello geometry arrives
  2. Play  → solver frames stream, mesh deforms (vertex positions change)
  3. FPS   → measured browser FPS vs 30 target recorded
  4. Pause → frame stream stops
  5. Reset → frame returns to 0
  6. Iterations slider → live change reflected (HUD/status)
  7. Wind + Gust buttons → external force affects motion (x-drift while running)

Evidence: logs/browser_evidence/*.png + summary.json.

Usage: .venv/bin/python scripts/test_browser.py [--url http://127.0.0.1:8790/]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = REPO_ROOT / "logs" / "browser_evidence"
CHROMEDRIVER = Path.home() / ".local/share/nedo-tools/chromedriver-linux64/chromedriver"

from selenium import webdriver  # noqa: E402
from selenium.common.exceptions import TimeoutException  # noqa: E402
from selenium.webdriver.chrome.service import Service  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402
from selenium.webdriver.support import expected_conditions as EC  # noqa: E402
from selenium.webdriver.support.ui import WebDriverWait  # noqa: E402


def js(driver, expr):
    return driver.execute_script(f"return ({expr});")


def wait_js(driver, expr, timeout=15, poll=0.2):
    end = time.time() + timeout
    while time.time() < end:
        try:
            val = js(driver, expr)
        except Exception:  # noqa: BLE001
            val = None
        if val:
            return val
        time.sleep(poll)
    raise TimeoutException(f"condition never true: {expr} ({timeout}s)")


def shot(driver, name):
    path = EVIDENCE / name
    driver.get_screenshot_as_file(str(path))
    print(f"  [shot] {path.name}", flush=True)
    return str(path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8790/")
    p.add_argument("--keep-open", action="store_true")
    args = p.parse_args(argv)

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    summary: dict = {"url": args.url, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "checks": [], "measurements": {}}
    failed = False

    def check(name, ok, detail=""):
        nonlocal failed
        summary["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
        failed = failed or not ok

    options = webdriver.ChromeOptions()
    for a in ("--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
              "--enable-unsafe-swiftshader", "--window-size=1280,800",
              "--hide-scrollbars"):
        options.add_argument(a)
    service = Service(executable_path=str(CHROMEDRIVER))
    driver = webdriver.Chrome(service=service, options=options)
    driver.set_window_size(1280, 800)

    try:
        # -- 1) load + WS + geometry ------------------------------------------------
        driver.get(args.url)
        wait_js(driver, "window.__nedo && window.__nedo.wsReady === 1", timeout=20)
        check("page loaded + WebSocket connected", True)

        webgl = js(driver, """
            (() => { const c = document.createElement('canvas');
              return !!(c.getContext('webgl2') || c.getContext('webgl')); })()
        """)
        check("WebGL context available", webgl, f"webgl={webgl}")
        summary["measurements"]["webgl"] = webgl

        wait_js(driver, "window.__nedo && window.__nedo.hello !== null", timeout=15)
        hello = js(driver, "window.__nedo.hello && {n_verts: __nedo.hello.n_verts, "
                           "n_body: __nedo.hello.n_body, iterations: __nedo.hello.iterations, "
                           "gpu: __nedo.hello.gpu_name, params: __nedo.hello.network_params}")
        check("hello geometry received", hello and hello.get("n_verts", 0) > 0, json.dumps(hello))
        summary["measurements"]["hello"] = hello
        shot(driver, "01_initial_rest.png")

        # Idempotent session start: force paused + reset so measurements always
        # begin from the rest pose regardless of prior server state.
        c0 = js(driver, "window.__nedo.msgCounts.cloth")
        driver.find_element(By.ID, "btn-pause").click()
        time.sleep(0.4)
        driver.find_element(By.ID, "btn-reset").click()
        wait_js(driver, f"window.__nedo.msgCounts.cloth > {c0}", timeout=10)
        time.sleep(0.3)

        rest_mean = js(driver, "window.__nedo.meanPosition()")
        summary["measurements"]["rest_mean_position"] = rest_mean

        # -- 2) play → deformation ---------------------------------------------------
        driver.find_element(By.ID, "btn-play").click()
        wait_js(driver, "window.__nedo.frame > 20", timeout=20)
        frame_after_play = js(driver, "window.__nedo.frame")
        check("play: solver frames streaming", frame_after_play > 20, f"frame={frame_after_play}")

        time.sleep(2.0)
        mean1 = js(driver, "window.__nedo.meanPosition()")
        sample1 = js(driver, "window.__nedo.samplePositions(8)")
        time.sleep(2.0)
        mean2 = js(driver, "window.__nedo.meanPosition()")
        sample2 = js(driver, "window.__nedo.samplePositions(8)")
        moved = max(abs(a - b) for p, q in zip(sample1, sample2) for a, b in zip(p, q))
        fall = rest_mean[1] - mean1[1]
        check("mesh deforms (positions change over time)", moved > 1e-4,
              f"max sample Δ={moved:.5f} m")
        check("gravity-driven fall observable", fall > 1e-3,
              f"mean y dropped {fall:.5f} m from rest")
        summary["measurements"].update({"mean_after_2s": mean1, "mean_after_4s": mean2,
                                        "fall_m": fall, "sample_delta_m": moved})
        shot(driver, "02_playing_deforming.png")

        # -- 3) FPS measurement ------------------------------------------------------
        fps_samples = []
        for _ in range(6):
            time.sleep(1.0)
            fps_samples.append(js(driver, "window.__nedo.fps") or 0.0)
        fps_samples = [f for f in fps_samples if f > 0]
        fps_med = statistics.median(fps_samples) if fps_samples else 0.0
        summary["measurements"]["browser_fps_samples"] = fps_samples
        summary["measurements"]["browser_fps_median"] = fps_med
        check("browser FPS >= 30 target", fps_med >= 30.0,
              f"median {fps_med:.1f} FPS (samples {[round(f,1) for f in fps_samples]})")
        hud_fps = driver.find_element(By.ID, "hud-fps").text
        summary["measurements"]["hud_fps_text"] = hud_fps
        shot(driver, "03_running_fps.png")

        # -- 4) pause → stream stops ---------------------------------------------------
        driver.find_element(By.ID, "btn-pause").click()
        time.sleep(1.0)
        f1 = js(driver, "window.__nedo.frame")
        time.sleep(1.5)
        f2 = js(driver, "window.__nedo.frame")
        check("pause: frame stream stops", f1 == f2, f"frame {f1} → {f2}")
        shot(driver, "04_paused.png")

        # -- 5) reset → frame 0 + mesh back to rest pose -------------------------------
        c_before_reset = js(driver, "window.__nedo.msgCounts.cloth")
        driver.find_element(By.ID, "btn-reset").click()
        wait_js(driver, "document.getElementById('hud-frame').textContent === '0'", timeout=10)
        # wait for the pushed rest frame (state JSON can arrive before the C frame)
        wait_js(driver, f"window.__nedo.msgCounts.cloth > {c_before_reset}", timeout=10)
        time.sleep(0.3)
        reset_mean = js(driver, "window.__nedo.meanPosition()")
        drift = max(abs(a - b) for a, b in zip(rest_mean, reset_mean)) if reset_mean else 99
        check("reset: back to rest pose", drift < 1e-4, f"mean drift vs rest={drift:.2e} m")
        summary["measurements"]["reset_drift_m"] = drift
        shot(driver, "05_after_reset.png")

        # -- 6) iterations slider (real keyboard input on focused range) --------------
        slider = driver.find_element(By.ID, "iter-slider")
        driver.execute_script("document.getElementById('iter-slider').focus();")
        for _ in range(10):
            slider.send_keys(Keys.ARROW_LEFT)  # 15 → 5, step=1
        time.sleep(0.5)
        slider_value = js(driver, "document.getElementById('iter-slider').value")
        # HUD iterations updates via periodic status_request (≤2s cadence)
        end = time.time() + 8
        hud_iter = None
        while time.time() < end:
            hud_iter = driver.find_element(By.ID, "hud-iter").text
            if hud_iter == "5":
                break
            time.sleep(0.5)
        check("iterations slider → live solver change", slider_value == "5" and hud_iter == "5",
              f"slider={slider_value} hud={hud_iter}")
        summary["measurements"]["iterations_set"] = hud_iter
        # restore
        driver.execute_script("document.getElementById('iter-slider').focus();")
        for _ in range(10):
            slider.send_keys(Keys.ARROW_RIGHT)
        time.sleep(0.5)

        # -- 7) wind + gust → external force affects motion (differential test) --------
        # The scene's rotating sphere carries the drape around, so mean_x is
        # non-monotonic; we compare PEAK mean_x within each window. The
        # wind-OFF control run cancels the deterministic rotation dynamics.
        def run_window(seconds=3.0):
            driver.find_element(By.ID, "btn-reset").click()
            time.sleep(0.6)
            driver.find_element(By.ID, "btn-play").click()
            peak_x = -99.0
            samples = []
            end = time.time() + seconds
            while time.time() < end:
                time.sleep(0.25)
                m = js(driver, "window.__nedo.meanPosition()")
                if m:
                    peak_x = max(peak_x, m[0])
                    samples.append(m)
            return peak_x, (samples[-1] if samples else None)

        # control: wind OFF
        peak_off, mean_off = run_window()
        driver.find_element(By.ID, "btn-pause").click()
        time.sleep(0.4)

        # max wind strength via real keyboard input on the focused slider
        driver.execute_script("document.getElementById('wind-slider').focus();")
        slider_wind = driver.find_element(By.ID, "wind-slider")
        slider_wind.send_keys(Keys.END)  # range input: End → max (20)
        time.sleep(0.3)
        strength = js(driver, "document.getElementById('wind-slider').value")
        driver.find_element(By.ID, "wind-toggle").click()  # wind ON → sendForce
        time.sleep(2.2)  # let the periodic status_request deliver force state
        status = js(driver, "window.__nedo.lastStatus")
        server_ax = (status or {}).get("force", {}).get("ax")
        check("wind ON reflected server-side (status.force.ax)", server_ax is not None and server_ax > 0,
              f"slider={strength} server ax={server_ax}")

        peak_on, mean_on = run_window()
        driver.find_element(By.ID, "btn-gust").click()  # one-shot ×3 gust while running
        time.sleep(1.0)
        mean_gust = js(driver, "window.__nedo.meanPosition()")
        driver.find_element(By.ID, "btn-pause").click()
        time.sleep(0.4)

        dx_wind = peak_on - peak_off
        dx_gust = (mean_gust[0] - mean_on[0]) if (mean_gust and mean_on) else 0.0
        check("wind: +X peak drift vs wind-OFF control", dx_wind > 3e-3,
              f"Δpeak mean_x(wind-on vs off) = {dx_wind:.5f} m within 3s @ {strength} m/s²")
        check("gust: additional +X kick", dx_gust > 1e-4,
              f"Δmean_x(gust 1s after) = {dx_gust:.5f} m")
        summary["measurements"].update({
            "wind_strength": strength, "peak_x_wind_off": peak_off,
            "peak_x_wind_on": peak_on, "dx_wind_m": dx_wind, "dx_gust_m": dx_gust,
        })
        shot(driver, "06_wind_gust.png")

        # wind OFF cleanup
        driver.find_element(By.ID, "wind-toggle").click()

        # console errors?
        # (selenium log capture is limited; rely on __nedo sanity instead)
        final_frame = js(driver, "window.__nedo.frame")
        summary["measurements"]["final_frame"] = final_frame

    except Exception as exc:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        check(f"exception: {type(exc).__name__}", False, str(exc)[:300])
        try:
            shot(driver, "99_failure.png")
        except Exception:  # noqa: BLE001
            pass
    finally:
        summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        summary["verdict"] = "FAIL" if failed else "PASS"
        out = EVIDENCE / "summary.json"
        out.write_text(json.dumps(summary, indent=2))
        print(f"\nverdict: {summary['verdict']} → {out}", flush=True)
        if not args.keep_open:
            driver.quit()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())