import json
import os
import sys
from datetime import datetime, timezone

import requests

import config
import data
import kelly
import stress_test

SUPABASE_URL = "https://ozucmxdtorvuaeqwuphf.supabase.co"
SUPABASE_ANON_KEY = "sb_publishable_368DneOW53RiYiP-DBGw5A_jDW-MeRD"
PUBLISH_ENDPOINT = "https://alexanderresearchlabs.com/api/qn8xzrpm4v"


def load_env():
    path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip()
            if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            os.environ[key.strip()] = value


def get_access_token(email, password):
    res = requests.post(
        f"{SUPABASE_URL}/auth/v1/token?grant_type=password",
        headers={"apikey": SUPABASE_ANON_KEY, "content-type": "application/json"},
        json={"email": email, "password": password},
        timeout=15,
    )
    res.raise_for_status()
    return res.json()["access_token"]


def build_snapshot():
    holdings = stress_test.load_holdings()
    portfolio = stress_test.portfolio_weights(holdings)
    weights, prices, total_value = portfolio
    params = data.load_params()
    risk_free_rate = data.risk_free_rate()

    portfolio_risk = {
        "10_day": stress_test.run_stress_test(weights, params, horizon_days=config.HORIZON_DAYS),
        "1_year": stress_test.run_stress_test(weights, params, horizon_days=config.HORIZON_DAYS_LONG),
    }

    try:
        with open(config.CANDIDATES_PATH) as f:
            candidates = json.load(f)
    except FileNotFoundError:
        candidates = []

    candidate_results = []
    for ticker in candidates:
        try:
            result = kelly.run(ticker, portfolio=portfolio, params=params, risk_free_rate=risk_free_rate)
            candidate_results.append({"ticker": ticker.upper(), **result})
        except Exception as e:
            candidate_results.append({"ticker": ticker.upper(), "error": str(e)})

    return {
        "holdings": holdings,
        "weights": weights,
        "prices": prices,
        "total_value": total_value,
        "portfolio_risk": portfolio_risk,
        "candidates": candidate_results,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def has_credentials():
    return bool(
        os.environ.get("ALR_PUBLISH_SECRET")
        or (os.environ.get("ALR_ADMIN_EMAIL") and os.environ.get("ALR_ADMIN_PASSWORD"))
    )


def publish_headers():
    secret = os.environ.get("ALR_PUBLISH_SECRET")
    if secret:
        return {"X-Publish-Secret": secret, "content-type": "application/json"}

    print("Signing in with the admin account (set ALR_PUBLISH_SECRET to avoid this)...")
    token = get_access_token(os.environ["ALR_ADMIN_EMAIL"], os.environ["ALR_ADMIN_PASSWORD"])
    return {"Authorization": f"Bearer {token}", "content-type": "application/json"}


def main():
    load_env()
    if not has_credentials():
        print("Set ALR_PUBLISH_SECRET in .env (preferred), or ALR_ADMIN_EMAIL and ALR_ADMIN_PASSWORD.")
        sys.exit(1)

    print("Running the full simulation for the portfolio and every candidate...")
    snapshot = build_snapshot()

    failed = [c for c in snapshot["candidates"] if "error" in c]
    for c in failed:
        print(f"Could not size {c['ticker']}: {c['error']}")
    if failed and len(failed) == len(snapshot["candidates"]):
        print("Every candidate failed, so nothing was published and the last report was kept.")
        sys.exit(1)

    headers = publish_headers()

    print("Publishing to Alexander Research Labs...")
    res = requests.post(
        PUBLISH_ENDPOINT,
        headers=headers,
        json=snapshot,
        timeout=30,
    )
    res.raise_for_status()
    print("Published:", res.json())


if __name__ == "__main__":
    main()
