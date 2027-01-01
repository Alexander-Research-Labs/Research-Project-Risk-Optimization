import json
import math
import sys

import config
import data


def prompt_entries(prompt_label):
    entries = []
    print(f"Enter {prompt_label}, one per line as 'TICKER SHARES'. Blank line to finish.")
    while True:
        line = input("> ").strip()
        if not line:
            break
        parts = line.split()
        if len(parts) != 2:
            print("  format: TICKER SHARES, e.g. AAPL 40")
            continue
        ticker, shares = parts[0].upper(), parts[1]
        try:
            shares = float(shares)
        except ValueError:
            print("  shares must be a number")
            continue
        if not math.isfinite(shares) or shares <= 0:
            print("  shares must be more than zero")
            continue
        try:
            price = data.latest_price(ticker)
        except Exception as e:
            print(f"  could not fetch {ticker}: {e}")
            continue
        print(f"  {ticker}: {shares} shares @ ${price:,.2f} = ${shares * price:,.2f}")
        entries.append({"ticker": ticker, "shares": shares})
    return entries


def prompt_candidates():
    print("\nEnter candidate tickers you're considering adding, one per line. Blank line to finish.")
    tickers = []
    while True:
        line = input("> ").strip().upper()
        if not line:
            break
        ticker = line.split()[0]
        try:
            price = data.latest_price(ticker)
        except Exception as e:
            print(f"  could not fetch {ticker}: {e}")
            continue
        print(f"  {ticker}: ${price:,.2f}")
        tickers.append(ticker)
    return tickers


def entered_or_saved(entries, path, label):
    if entries:
        return entries
    try:
        with open(path) as f:
            existing = json.load(f)
    except (FileNotFoundError, ValueError):
        existing = []
    if existing:
        print(f"\nNothing entered, so the {len(existing)} {label} in {path} were kept. Delete that file to start over.")
    return existing


def save(entries, path, label):
    with open(path, "w") as f:
        json.dump(entries, f, indent=1)
    print(f"\nWrote {len(entries)} {label} to {path}")


def main():
    holdings = entered_or_saved(prompt_entries("your current holdings"), config.HOLDINGS_PATH, "holdings")
    candidates = entered_or_saved(prompt_candidates(), config.CANDIDATES_PATH, "candidates")

    all_tickers = sorted(set([h["ticker"] for h in holdings] + candidates))
    if all_tickers:
        print(f"\nCalibrating {len(all_tickers)} tickers: {', '.join(all_tickers)}")
        try:
            params = data.calibrate_universe(all_tickers)
        except Exception as e:
            print(f"\nCalibration failed, so your saved portfolio was not changed: {e}")
            print("You entered: " + ", ".join(f"{h['ticker']} {h['shares']:g}" for h in holdings))
            sys.exit(1)
        data.save_params(params)
        print(f"Saved calibration to {config.PARAMS_CACHE_PATH}")
    save(holdings, config.HOLDINGS_PATH, "holdings")
    save(candidates, config.CANDIDATES_PATH, "candidates")

    print("\nRun `python stress_test.py` for VaR/CVaR, or `python kelly.py TICKER` to size a candidate.")


if __name__ == "__main__":
    main()
