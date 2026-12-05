"""Send realistic forecast traffic (plus a few bad requests) to the API.

    python scripts/traffic.py --url http://localhost:8000 --requests 300
"""

import argparse
import datetime as dt
import random
import time

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    random.seed(arguments.seed)
    url = arguments.url.rstrip("/")
    reaches = requests.get(f"{url}/reaches", timeout=90).json()
    counts = {}
    for _ in range(arguments.requests):
        reach = random.choice(reaches)
        first = dt.date.fromisoformat(reach["archive_first_issue_date"])
        last = dt.date.fromisoformat(reach["archive_last_issue_date"])
        roll = random.random()
        if roll < 0.04:
            payload = {"reach_id": "indus_unknown", "date": str(first)}
        elif roll < 0.07:
            payload = {"reach_id": reach["id"], "date": "2015-01-01"}
        else:
            # Monsoon-heavy sampling, as an operational service would see.
            if random.random() < 0.6:
                start, end = dt.date(last.year, 6, 15), dt.date(last.year, 10, 15)
            else:
                start, end = first, last
            day = start + dt.timedelta(days=random.randint(0, (end - start).days))
            payload = {"reach_id": reach["id"], "date": str(day)}
        status = requests.post(f"{url}/predict", json=payload, timeout=90).status_code
        counts[status] = counts.get(status, 0) + 1
        time.sleep(arguments.delay)
    print("responses by status:", counts)
    drift = requests.get(f"{url}/monitoring/drift", timeout=90).json()
    print("drift:", {key: drift[key] for key in ["window", "drift_share", "dataset_drift"]})


if __name__ == "__main__":
    main()
