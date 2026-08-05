"""
Download ACN-Data EV Charging Dataset for ST-Chronos framework.

ACN-Data: Adaptive Charging Network from Caltech/JPL (Lee et al., 2019)
  - Caltech site: 54 EVSE stations, May 2018 – Aug 2020
  - Free API key required: register at https://ev.caltech.edu

Output (saved to data/ACN-EV/):
  - raw_sessions_caltech.csv   — one row per charging session
  - raw_stations_caltech.csv   — station metadata (space IDs)

Usage:
  # Provide key via env var (recommended for DGX)
  export ACN_API_KEY="your_key_here"
  python scripts/download_acn.py

  # Or pass directly
  python scripts/download_acn.py --api-key YOUR_KEY

  # Custom date range (default: 2 years for sufficient ST coverage)
  python scripts/download_acn.py --api-key KEY --start 2018-05-01 --end 2020-05-01
"""

import os
import sys
import argparse
import json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "ACN-EV")

PAGE_SIZE = 1000   # sessions per API page


def _ensure_acnportal():
    try:
        from acnportal.acndata import DataClient
        return DataClient
    except ImportError:
        print("  acnportal not found — installing...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "acnportal", "-q"])
        from acnportal.acndata import DataClient
        return DataClient


def download_sessions(client, site_id, start, end):
    """Fetch all sessions between start and end. Returns list of dicts."""
    print(f"  Querying sessions: site={site_id}, {start} → {end}")
    # New acnportal API: filter via cond (Eve REST API where-clause, RFC 1123 dates)
    import json, datetime
    fmt = "%a, %d %b %Y %H:%M:%S GMT"
    start_rfc = datetime.datetime.strptime(start, "%Y-%m-%d").strftime(fmt)
    end_rfc   = datetime.datetime.strptime(end,   "%Y-%m-%d").replace(
        hour=23, minute=59, second=59).strftime(fmt)
    cond = json.dumps({"connectionTime": {"$gte": start_rfc, "$lte": end_rfc}})
    sessions = []
    try:
        for doc in client.get_sessions(site_id, cond=cond):
            sessions.append(doc)
            if len(sessions) % PAGE_SIZE == 0:
                print(f"    ... fetched {len(sessions)} sessions", end="\r")
    except Exception as e:
        print(f"\n  ✗ API error: {e}")
        raise
    print(f"\n  Total sessions fetched: {len(sessions)}")
    return sessions


def sessions_to_dataframe(sessions):
    """Convert raw session dicts to a clean DataFrame."""
    records = []
    for s in sessions:
        # ACN-Data API returns JSON docs; field names per Lee et al. 2019
        try:
            records.append({
                "session_id":        s.get("_id", ""),
                "station_id":        s.get("spaceID", ""),
                "user_id":           s.get("userID", ""),
                "arrival":           s.get("connectionTime", None),
                "departure":         s.get("disconnectTime", None),
                "done_charging_time":s.get("doneChargingTime", None),
                "kwh_delivered":     float(s.get("kWhDelivered", 0) or 0),
                "requested_energy":  float(s.get("requestedEnergy", 0) or 0),
            })
        except Exception:
            continue

    df = pd.DataFrame(records)

    # Parse timestamps (ACN API returns ISO-8601 strings)
    for col in ["arrival", "departure", "done_charging_time"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
        df[col] = df[col].dt.tz_convert("US/Pacific").dt.tz_localize(None)

    # Drop sessions with no arrival/departure
    before = len(df)
    df = df.dropna(subset=["arrival", "departure"])
    if len(df) < before:
        print(f"  Dropped {before - len(df)} sessions with missing timestamps")

    # Drop sessions with non-positive duration or energy
    df["duration_h"] = (df["departure"] - df["arrival"]).dt.total_seconds() / 3600
    df = df[df["duration_h"] > 0]
    df = df[df["kwh_delivered"] >= 0]

    print(f"  Clean sessions: {len(df)}")
    print(f"  Stations: {df['station_id'].nunique()}")
    print(f"  Date range: {df['arrival'].min().date()} → {df['departure'].max().date()}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Download ACN-Data EV charging dataset")
    parser.add_argument("--api-key", default=os.environ.get("ACN_API_KEY", ""),
                        help="ACN API key (or set env var ACN_API_KEY)")
    parser.add_argument("--site", default="caltech", choices=["caltech", "jpl"],
                        help="ACN site to download (default: caltech, 54 stations)")
    parser.add_argument("--start", default="2018-05-01",
                        help="Start date YYYY-MM-DD (default: 2018-05-01)")
    parser.add_argument("--end", default="2020-05-01",
                        help="End date YYYY-MM-DD (default: 2020-05-01, ~2 years)")
    args = parser.parse_args()

    # ── API key check ──────────────────────────────────────────────
    if not args.api_key:
        print("\n" + "=" * 60)
        print("  ACN API KEY REQUIRED")
        print("=" * 60)
        print("  1. Register (free) at: https://ev.caltech.edu")
        print("  2. After login, go to 'API Token' in your profile")
        print("  3. Set: export ACN_API_KEY='your_token_here'")
        print("  4. Re-run this script")
        print("=" * 60 + "\n")
        sys.exit(1)

    os.makedirs(DATA_DIR, exist_ok=True)

    # Output paths
    raw_sessions_path = os.path.join(DATA_DIR, f"raw_sessions_{args.site}.csv")
    raw_stations_path = os.path.join(DATA_DIR, f"raw_stations_{args.site}.csv")

    print("=" * 60)
    print(f"ACN-Data Download: {args.site.upper()}")
    print(f"Period: {args.start} → {args.end}")
    print("=" * 60)

    # ── Check if already downloaded ───────────────────────────────
    if os.path.exists(raw_sessions_path) and os.path.getsize(raw_sessions_path) > 10_000:
        print(f"  Raw sessions already exist: {raw_sessions_path}")
        print("  Delete the file to re-download.")
        df = pd.read_csv(raw_sessions_path, parse_dates=["arrival", "departure"])
        print(f"  Existing sessions: {len(df)}, stations: {df['station_id'].nunique()}")
        return

    # ── Download ───────────────────────────────────────────────────
    DataClient = _ensure_acnportal()
    client = DataClient(api_token=args.api_key)

    sessions = download_sessions(client, args.site, args.start, args.end)
    if not sessions:
        print("  ✗ No sessions returned — check API key and date range")
        sys.exit(1)

    df = sessions_to_dataframe(sessions)

    # Save sessions
    df.to_csv(raw_sessions_path, index=False)
    size_mb = os.path.getsize(raw_sessions_path) / (1024 * 1024)
    print(f"\n  ✓ Saved: {raw_sessions_path} ({size_mb:.1f} MB)")

    # Save unique station list
    stations = df[["station_id"]].drop_duplicates().sort_values("station_id").reset_index(drop=True)
    stations.to_csv(raw_stations_path, index=False)
    print(f"  ✓ Saved: {raw_stations_path} ({len(stations)} stations)")

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print(f"  Sessions: {len(df)}")
    print(f"  Stations: {df['station_id'].nunique()}")
    print(f"  Next step: python scripts/preprocess_acn.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
