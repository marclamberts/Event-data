"""
Impect API event data scraper.

Authenticates with the Impect platform (Keycloak OAuth2 password grant),
fetches match event data for all available competition iterations,
and saves results to CSV files and optionally to BigQuery.

Usage:
    python impect_scraper.py [--match-id ID] [--iteration-id ID] [--bq]

Environment variables:
    IMPECT_EMAIL    – Impect account email
    IMPECT_PASSWORD – Impect account password
    GCP_PROJECT     – Google Cloud project ID (required for BigQuery upload)
    BQ_DATASET      – BigQuery dataset name (default: event_data)
    BQ_TABLE        – BigQuery table name (default: impect_events)
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path

import requests
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# Impect uses Keycloak for auth and a versioned customer API
AUTH_URL = "https://login.impect.com/auth/realms/production/protocol/openid-connect/token"
BASE_URL = "https://api.impect.com/v4/customerapi"
ITERATIONS_URL = f"{BASE_URL}/scouting/competitionIterations/"
ITERATION_URL  = f"{BASE_URL}/scouting/competitionIterations/{{iteration_id}}"
EVENTS_URL     = f"{BASE_URL}/matches/{{match_id}}/events"
KPIS_URL       = f"{BASE_URL}/matches/{{match_id}}/kpis"

# Rate limit: 8 requests per second — keep a small safety margin
REQUEST_INTERVAL = 0.15  # seconds between requests

OUTPUT_DIR = Path(__file__).parent / "impect_output"


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def get_token(email: str, password: str) -> str:
    """Obtain a bearer token via Keycloak password grant."""
    log.info("Authenticating as %s", email)
    resp = requests.post(
        AUTH_URL,
        data={
            "client_id": "api",
            "grant_type": "password",
            "username": email,
            "password": password,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError(f"No access_token in auth response: {resp.text[:200]}")
    log.info("Authentication successful")
    return token


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Accept": "application/json"}


# ---------------------------------------------------------------------------
# Generic API helper with rate limiting and retries
# ---------------------------------------------------------------------------

_last_request_time: float = 0.0


def _get(url: str, headers: dict, params: dict | None = None, retries: int = 4) -> dict | list:
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < REQUEST_INTERVAL:
        time.sleep(REQUEST_INTERVAL - elapsed)

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=60)
            _last_request_time = time.monotonic()
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            if code == 429:
                wait = 2 ** attempt
                log.warning("Rate limited — waiting %ds (attempt %d/%d)", wait, attempt, retries)
                time.sleep(wait)
            elif code == 401:
                raise RuntimeError("Token expired or invalid — re-authenticate") from exc
            else:
                raise
    raise RuntimeError(f"Failed after {retries} retries: {url}")


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------

def list_iterations(headers: dict) -> list[dict]:
    """Return all competition iterations available to the customer."""
    data = _get(ITERATIONS_URL, headers)
    items = data.get("data", data) if isinstance(data, dict) else data
    return items if isinstance(items, list) else []


def list_matches_for_iteration(iteration_id: int, headers: dict) -> list[dict]:
    """Return all matches for a given competition iteration."""
    url = ITERATION_URL.format(iteration_id=iteration_id)
    data = _get(url, headers)
    payload = data.get("data", {}) if isinstance(data, dict) else {}

    matches: list[dict] = []
    # Matches are nested inside competitionIterationSteps → matches
    for step in payload.get("competitionIterationSteps", []):
        for match in step.get("matches", []):
            match.setdefault("iterationId", iteration_id)
            matches.append(match)
    return matches


def fetch_events(match_id: int, headers: dict) -> list[dict]:
    url = EVENTS_URL.format(match_id=match_id)
    data = _get(url, headers)
    items = data.get("data", data) if isinstance(data, dict) else data
    return items if isinstance(items, list) else []


def fetch_kpis(match_id: int, headers: dict) -> dict[str, float]:
    """Return a flat {kpiName: value} dict for the match (best-effort)."""
    try:
        url = KPIS_URL.format(match_id=match_id)
        data = _get(url, headers)
        items = data.get("data", data) if isinstance(data, dict) else data
        kpis: dict[str, float] = {}
        for entry in (items if isinstance(items, list) else []):
            name = entry.get("kpiName") or entry.get("name") or str(entry.get("id", ""))
            val  = entry.get("value")
            if name:
                kpis[name] = val
        return kpis
    except Exception as exc:
        log.debug("Could not fetch KPIs for match %s: %s", match_id, exc)
        return {}


# ---------------------------------------------------------------------------
# Data processing
# ---------------------------------------------------------------------------

def events_to_dataframe(events: list[dict], match_id: int) -> pd.DataFrame:
    """Flatten a list of Impect event dicts into a tidy DataFrame."""
    if not events:
        return pd.DataFrame()

    rows = []
    for event in events:
        row: dict = {"matchId": match_id}
        for k, v in event.items():
            if isinstance(v, (dict, list)):
                # Flatten one level — e.g. player: {id, name} → playerId, playerName
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        row[f"{k}_{sub_k}"] = sub_v
                else:
                    row[k] = json.dumps(v)
            else:
                row[k] = v
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_csv(df: pd.DataFrame, match_id: int) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"match_{match_id}_events.csv"
    df.to_csv(path, index=False)
    log.info("Saved %d events → %s", len(df), path)
    return path


def upload_to_bigquery(df: pd.DataFrame, project: str, dataset: str, table: str) -> None:
    try:
        from google.cloud import bigquery
    except ImportError:
        log.error("google-cloud-bigquery not installed — run: pip install google-cloud-bigquery")
        return

    client = bigquery.Client(project=project)
    table_ref = f"{project}.{dataset}.{table}"
    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        autodetect=True,
    )
    job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
    job.result()
    log.info("Uploaded %d rows → BigQuery %s", len(df), table_ref)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape Impect match event data")
    p.add_argument("--match-id", type=int, help="Scrape a single match by ID")
    p.add_argument("--iteration-id", type=int, help="Scrape all matches for one competition iteration")
    p.add_argument("--list-iterations", action="store_true", help="List available iterations and exit")
    p.add_argument("--list-matches", action="store_true", help="List available matches and exit")
    p.add_argument("--bq", action="store_true", help="Also upload results to BigQuery")
    p.add_argument("--bq-project", default=os.getenv("GCP_PROJECT"), help="GCP project ID")
    p.add_argument("--bq-dataset", default=os.getenv("BQ_DATASET", "event_data"))
    p.add_argument("--bq-table", default=os.getenv("BQ_TABLE", "impect_events"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    email = os.getenv("IMPECT_EMAIL")
    password = os.getenv("IMPECT_PASSWORD")
    if not email or not password:
        log.error("Set IMPECT_EMAIL and IMPECT_PASSWORD environment variables before running.")
        sys.exit(1)

    token = get_token(email, password)
    headers = auth_headers(token)

    # --list-iterations
    if args.list_iterations:
        iterations = list_iterations(headers)
        print(json.dumps(iterations, indent=2))
        return

    # --list-matches
    if args.list_matches:
        if not args.iteration_id:
            log.error("--list-matches requires --iteration-id")
            sys.exit(1)
        matches = list_matches_for_iteration(args.iteration_id, headers)
        print(json.dumps(matches, indent=2))
        return

    all_dfs: list[pd.DataFrame] = []

    if args.match_id:
        match_ids = [args.match_id]
    elif args.iteration_id:
        matches = list_matches_for_iteration(args.iteration_id, headers)
        match_ids = [m.get("id") or m.get("matchId") for m in matches if m.get("id") or m.get("matchId")]
        log.info("Found %d matches in iteration %s", len(match_ids), args.iteration_id)
    else:
        # Scrape everything available
        iterations = list_iterations(headers)
        log.info("Found %d iterations", len(iterations))
        match_ids = []
        for it in iterations:
            it_id = it.get("id") or it.get("iterationId")
            if not it_id:
                continue
            try:
                matches = list_matches_for_iteration(it_id, headers)
                ids = [m.get("id") or m.get("matchId") for m in matches if m.get("id") or m.get("matchId")]
                match_ids.extend(ids)
            except Exception as exc:
                log.warning("Could not fetch matches for iteration %s: %s", it_id, exc)
        log.info("Total matches to scrape: %d", len(match_ids))

    for match_id in match_ids:
        log.info("Fetching events for match %s", match_id)
        try:
            events = fetch_events(match_id, headers)
            if not events:
                log.warning("No events for match %s — skipping", match_id)
                continue
            df = events_to_dataframe(events, match_id)
            save_csv(df, match_id)
            all_dfs.append(df)
        except Exception as exc:
            log.error("Error processing match %s: %s", match_id, exc)
            continue

    if not all_dfs:
        log.warning("No data was collected.")
        return

    if args.bq:
        if not args.bq_project:
            log.error("--bq-project or GCP_PROJECT env var required for BigQuery upload")
            sys.exit(1)
        combined = pd.concat(all_dfs, ignore_index=True)
        upload_to_bigquery(combined, args.bq_project, args.bq_dataset, args.bq_table)

    log.info("Done. Scraped %d matches total.", len(all_dfs))


if __name__ == "__main__":
    main()
