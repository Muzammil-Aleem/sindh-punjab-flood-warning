"""Capture Phase 2 report screenshots into submission/phase2/evidence/.

Needs the docker compose stack running locally (make up, then make traffic) and,
for the live pages, LIVE_API_URL / LIVE_UI_URL in .env. The GitHub Actions page
is captured anonymously, so the repository must be public.
"""

import html
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "submission/phase2/evidence"


def terminal(page, command, output, path, width=1400):
    text = html.escape(f"$ {command}\n\n{output.rstrip()}")
    page.set_viewport_size({"width": width, "height": 400})
    page.set_content(
        "<html><body style='margin:0;background:#0f172a'>"
        "<pre style='margin:0;padding:22px 26px;color:#e2e8f0;font:15px/1.45 Menlo,monospace;"
        f"white-space:pre-wrap'>{text}</pre></body></html>"
    )
    page.locator("pre").screenshot(path=str(path))
    print("captured", path.name, flush=True)


def run(*command):
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout


def capture(page, url, path, wait=None, delay=4000, full_page=False, height=1000):
    page.set_viewport_size({"width": 1500, "height": height})
    page.goto(url, wait_until="domcontentloaded", timeout=180000)
    if wait:
        page.get_by_text(wait, exact=False).first.wait_for(timeout=180000)
    page.wait_for_timeout(delay)
    page.screenshot(path=str(path), full_page=full_page)
    print("captured", path.name, flush=True)


def main():
    load_dotenv(ROOT / ".env")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    origin = run("git", "remote", "get-url", "origin").strip().removesuffix(".git")
    repository = origin.split("github.com/")[-1].replace(":", "/")
    live_api = os.environ.get("LIVE_API_URL", "").rstrip("/")
    live_ui = os.environ.get("LIVE_UI_URL", "").rstrip("/")
    api = live_api or "http://localhost:8000"
    ui = live_ui or "http://localhost:8501"
    only = set(sys.argv[1:])

    def wanted(name):
        return not only or name in only

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(device_scale_factor=1.5)
        if wanted("ci"):
            capture(page, f"https://github.com/{repository}/actions/workflows/ci-cd.yml",
                    DESTINATION / "ci_runs.png", wait="workflow run", height=900)
            token = os.environ.get("GITHUB_TOKEN")
            request = urllib.request.Request(
                f"https://api.github.com/repos/{repository}/actions/workflows/ci-cd.yml/runs"
                "?branch=main&status=success&per_page=1",
                headers={"Authorization": f"Bearer {token}"} if token else {})
            runs = json.load(urllib.request.urlopen(request, timeout=60))["workflow_runs"]
            if runs:
                capture(page, runs[0]["html_url"], DESTINATION / "ci_jobs.png",
                        wait="Deploy to Render", height=900)
        if wanted("containers"):
            terminal(page, "docker compose ps",
                     run("docker", "compose", "ps", "--format",
                         "table {{.Name}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"),
                     DESTINATION / "containers.png", width=1700)
            terminal(page, "docker compose logs api --tail 12",
                     run("docker", "compose", "logs", "api", "--no-log-prefix", "--tail", "12"),
                     DESTINATION / "logs.png", width=1900)
        if wanted("grafana"):
            capture(page, "http://localhost:3000/d/flood-warning?orgId=1&kiosk&from=now-30m&to=now",
                    DESTINATION / "grafana.png", wait="Feature drift", delay=8000, height=1250)
        if wanted("prometheus"):
            capture(page, "http://localhost:9090/alerts", DESTINATION / "prometheus_alerts.png",
                    wait="flood-warning-service", height=800)
        if wanted("api"):
            body = json.dumps({"reach_id": "indus_kotri", "date": "2022-08-25"})
            request = urllib.request.Request(f"{api}/predict", data=body.encode(),
                                             headers={"content-type": "application/json"})
            prediction = json.load(urllib.request.urlopen(request, timeout=180))
            health = json.load(urllib.request.urlopen(f"{api}/health", timeout=180))
            terminal(page, f"curl {api}/health",
                     json.dumps(health, indent=2), DESTINATION / "api_health.png", width=1300)
            terminal(page, f"curl -X POST {api}/predict -d '{body}'",
                     json.dumps(prediction, indent=2), DESTINATION / "api_predict.png", width=1300)
            capture(page, f"{api}/docs", DESTINATION / "api_docs.png", wait="/predict", height=900)
        if wanted("ui"):
            capture(page, ui, DESTINATION / "ui.png", wait="Indus Flood Early Warning", delay=10000,
                    height=1150)
        browser.close()
    (DESTINATION / "capture.json").write_text(
        json.dumps({"api": api, "ui": ui, "repository": repository}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
