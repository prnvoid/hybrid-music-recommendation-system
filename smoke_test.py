"""HTTP smoke test for the local FMA music recommendation FastAPI app.

Run from the project root after copying the supplied API source to api/main.py:
    python -m pip install -r requirements-api.txt
    python smoke_test.py

This uses FastAPI TestClient; it does not require a separate Uvicorn process.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(os.environ.get("MUSIC_RECOMMENDER_ROOT", Path(__file__).resolve().parent)).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from fastapi.testclient import TestClient
    from api.main import app
except Exception as exc:
    raise SystemExit(
        "Could not import the API. Copy main.py to <project-root>/api/main.py and "
        f"install API dependencies first. Details: {type(exc).__name__}: {exc}"
    )

client = TestClient(app)


def require(response, expected_status: int, label: str):
    if response.status_code != expected_status:
        raise AssertionError(
            f"{label}: expected HTTP {expected_status}, received {response.status_code}; "
            f"body={response.text[:1000]}"
        )
    return response


def main():
    health = require(client.get("/health"), 200, "GET /health").json()
    if health.get("artifacts_loaded") is not True:
        raise AssertionError(f"API did not load all model artifacts: {health}")

    home = require(client.get("/"), 200, "GET /")
    if "Explore vs Similar" not in home.text:
        raise AssertionError("Homepage did not return the expected Explore vs Similar UI.")

    summary = require(client.get("/catalogue/summary"), 200, "GET /catalogue/summary").json()
    tracks = require(client.get("/catalogue/tracks", params={"limit": 5}), 200, "GET /catalogue/tracks").json()
    audio = require(client.get("/catalogue/audio-tracks", params={"limit": 5}), 200, "GET /catalogue/audio-tracks").json()
    users = require(client.get("/catalogue/users", params={"limit": 5}), 200, "GET /catalogue/users").json()
    track_search = require(
        client.get("/catalogue/tracks/search", params={"q": "Food", "limit": 5}),
        200,
        "GET /catalogue/tracks/search",
    ).json()
    audio_search = require(
        client.get("/catalogue/audio-tracks/search", params={"q": "Food", "limit": 5}),
        200,
        "GET /catalogue/audio-tracks/search",
    ).json()
    for path, label in [
        ("/catalogue/users/export.csv", "users CSV export"),
        ("/catalogue/tracks/export.csv", "metadata CSV export"),
        ("/catalogue/audio-tracks/export.csv", "audio CSV export"),
    ]:
        export = require(client.get(path), 200, label)
        if "text/csv" not in export.headers.get("content-type", ""):
            raise AssertionError(f"{label} did not return CSV content.")

    if tracks.get("returned", 0) < 1 or audio.get("returned", 0) < 1 or users.get("returned", 0) < 1:
        raise AssertionError("One or more catalogue endpoints returned no sample rows.")

    user_id = str(summary["example_user_id"])
    require(client.get(f"/catalogue/users/{user_id}"), 200, "GET /catalogue/users/{user_id}")
    sample_track_id = int(tracks["tracks"][0]["track_id"])
    require(client.get(f"/catalogue/tracks/{sample_track_id}"), 200, "GET /catalogue/tracks/{track_id}")
    recommendation = require(
        client.post("/recommend", json={"user_id": user_id, "top_n": 10}),
        200,
        "POST /recommend",
    ).json()
    recs = recommendation.get("recommendations", [])
    if not recs:
        raise AssertionError("Recommendation endpoint returned an empty list.")
    seen = set(
        int(x) for x in pd.read_csv(
            PROJECT_ROOT / "data" / "processed" / "history_synthetic.csv"
        ).query("user_id == @user_id")["track_id"].tolist()
    )
    recommended_ids = [int(x["track_id"]) for x in recs]
    if len(recommended_ids) != len(set(recommended_ids)) or seen.intersection(recommended_ids):
        raise AssertionError("Recommendations include duplicates or already-heard tracks.")

    seed_id = int(summary["example_track_id"])
    similar = require(
        client.get(f"/similar/{seed_id}", params={"top_n": 5}),
        200,
        "GET /similar/{valid-audio-track}",
    ).json()
    if not similar.get("similar_tracks"):
        raise AssertionError("Similar-track endpoint returned no neighbours.")

    unavailable_ids = summary.get("audio_unavailable_ids", [])
    if unavailable_ids:
        require(
            client.get(f"/similar/{int(unavailable_ids[0])}"),
            409,
            "GET /similar/{unavailable-audio-track}",
        )

    require(client.post("/recommend", json={"user_id": "not_a_real_user", "top_n": 10}), 404, "Unknown user handling")
    require(client.get("/similar/999999999"), 404, "Unknown track handling")

    print("FASTAPI SMOKE TEST: PASS")
    print("Homepage: PASS")
    print("Health/artifact loading: PASS")
    print("Catalogue pagination and metadata/audio search: PASS")
    print("All three catalogue CSV exports: PASS")
    print("Track/user detail endpoints: PASS")
    print("Synthetic-user recommendations/no-seen-item rule: PASS")
    print("Exact FAISS similar-track route: PASS")
    print("Unavailable audio and unknown ID handling: PASS")
    print("Default audio weight:", health.get("default_audio_weight"))
    print("Default exploration:", health.get("default_exploration"))


if __name__ == "__main__":
    main()
