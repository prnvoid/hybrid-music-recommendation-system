from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any
from io import StringIO

import faiss
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from scipy.stats import rankdata


# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_ROOT = Path(
    os.environ.get(
        "MUSIC_RECOMMENDER_ROOT",
        r"D:\music-recommendation-system",
    )
).resolve()
DATA_DIR = PROJECT_ROOT / "data" / "processed"
PHASE2_MANIFEST_PATH = DATA_DIR / "phase2_manifest.json"

# Values are written by Phase 2 after the inner-validation weight sweep.
# A legacy manifest remains readable, but the refined notebook adds the
# selected_audio_weight explicitly. API requests can still override both values.
try:
    _phase2_manifest_for_defaults = json.loads(PHASE2_MANIFEST_PATH.read_text(encoding="utf-8"))
except Exception:
    _phase2_manifest_for_defaults = {}
_tuning_defaults = _phase2_manifest_for_defaults.get("hybrid_tuning", {})
_svd_defaults = _phase2_manifest_for_defaults.get("svd_tuning", {})
_legacy_cf_defaults = _phase2_manifest_for_defaults.get("collaborative_filtering", {})
DEFAULT_AUDIO_WEIGHT = float(_tuning_defaults.get("selected_audio_weight", 0.50))
DEFAULT_EXPLORATION = float(_tuning_defaults.get("default_exploration", 0.0))
DEFAULT_CF_FACTORS = int(
    _svd_defaults.get(
        "selected_n_factors",
        _legacy_cf_defaults.get("factors", 50)
    )
)
if not 0.0 <= DEFAULT_AUDIO_WEIGHT <= 1.0:
    raise ValueError("phase2_manifest selected_audio_weight must be in [0, 1].")
if not 0.0 <= DEFAULT_EXPLORATION <= 1.0:
    raise ValueError("phase2_manifest default_exploration must be in [0, 1].")

EXPECTED_CATALOGUE_TRACKS = 8000
EXPECTED_AUDIO_TRACKS = 7997
EXPECTED_AUDIO_DIMENSIONS = 45
MAX_PAGE_SIZE = 500

app = FastAPI(
    title="FMA Small Music Discovery API",
    description=(
        "Hybrid music discovery using 45-dimensional Librosa audio features, "
        "exact FAISS cosine retrieval, synthetic-user collaborative filtering, "
        "and relative-popularity exploration. The metadata/CF catalogue has "
        "8,000 tracks; 7,997 have usable audio vectors."
    ),
    version="2.0.0",
)


class RecommendationRequest(BaseModel):
    """Personalized recommendation request for a known synthetic user."""

    user_id: str = Field(
        ...,
        min_length=1,
        description="Synthetic user ID, for example user_0001.",
        examples=["user_0001"],
    )
    top_n: int = Field(default=10, ge=1, le=100, examples=[10])
    audio_weight: float = Field(
        default=DEFAULT_AUDIO_WEIGHT,
        ge=0.0,
        le=1.0,
        description="Defaults to the Phase 2 validation-selected value; 0 = CF-only relevance; 1 = audio-profile-only relevance.",
        examples=[DEFAULT_AUDIO_WEIGHT],
    )
    exploration: float = Field(
        default=DEFAULT_EXPLORATION,
        ge=0.0,
        le=1.0,
        description="Defaults to relevance-first; 0 = relevance-first; 1 = relative-novelty-first.",
        examples=[DEFAULT_EXPLORATION],
    )


# =============================================================================
# GLOBAL STATE
# =============================================================================
artifacts_loaded = False
load_error: str | None = None

songs = pd.DataFrame()
history = pd.DataFrame()
audio_vectors = np.empty((0, EXPECTED_AUDIO_DIMENSIONS), dtype=np.float32)
audio_track_ids = np.empty(0, dtype=np.int64)
user_factors = np.empty((0, 0), dtype=np.float32)
item_factors = np.empty((0, 0), dtype=np.float32)
cf_track_ids = np.empty(0, dtype=np.int64)
cf_user_ids = np.empty(0, dtype=str)
audio_index: Any = None

user_to_row: dict[str, int] = {}
track_to_col: dict[int, int] = {}
audio_to_row: dict[int, int] = {}
audio_id_set: set[int] = set()
cf_track_id_set: set[int] = set()
user_histories: dict[str, pd.DataFrame] = {}
popularity_pct = np.empty(0, dtype=np.float32)
audio_popularity_pct = np.empty(0, dtype=np.float32)
unavailable_audio_ids: set[int] = set()


# =============================================================================
# STARTUP: LOAD AND VALIDATE SAVED PHASE 1 / PHASE 2 ARTIFACTS
# =============================================================================
try:
    required_files = [
        "songs_clean.csv",
        "history_synthetic.csv",
        "audio_embeddings_librosa_45d.npy",
        "audio_track_ids.npy",
        "cf_user_factors_synthetic.npy",
        "cf_item_factors_synthetic.npy",
        "cf_track_ids_synthetic.npy",
        "cf_user_ids_synthetic.npy",
        "faiss_audio_indexflatip.index",
        "audio_feature_exclusions.csv",
        "audio_feature_extraction_failures.csv",
        "phase2_manifest.json",
    ]
    missing_files = [name for name in required_files if not (DATA_DIR / name).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing required artifacts in {DATA_DIR}: {', '.join(missing_files)}"
        )

    phase2_manifest = json.loads((DATA_DIR / "phase2_manifest.json").read_text(encoding="utf-8"))
    manifest_tuning = phase2_manifest.get("hybrid_tuning", {})
    manifest_audio_weight = float(manifest_tuning.get("selected_audio_weight", 0.50))
    manifest_exploration = float(manifest_tuning.get("default_exploration", 0.0))
    if not np.isclose(manifest_audio_weight, DEFAULT_AUDIO_WEIGHT):
        raise ValueError("API default audio weight does not match phase2_manifest.json.")
    if not np.isclose(manifest_exploration, DEFAULT_EXPLORATION):
        raise ValueError("API default exploration does not match phase2_manifest.json.")

    songs = pd.read_csv(DATA_DIR / "songs_clean.csv", index_col="track_id")
    songs.index = pd.to_numeric(songs.index, errors="raise").astype("int64")
    songs.index.name = "track_id"
    if not songs.index.is_unique:
        raise ValueError("songs_clean.csv contains duplicate track IDs.")

    history = pd.read_csv(DATA_DIR / "history_synthetic.csv")
    required_history_columns = {"user_id", "track_id", "plays"}
    if not required_history_columns.issubset(history.columns):
        raise ValueError("history_synthetic.csv must contain user_id, track_id, and plays.")
    history["user_id"] = history["user_id"].astype(str)
    history["track_id"] = pd.to_numeric(
        history["track_id"], errors="raise"
    ).astype("int64")
    history["plays"] = pd.to_numeric(
        history["plays"], errors="raise"
    ).astype("float32")

    audio_vectors = np.load(
        DATA_DIR / "audio_embeddings_librosa_45d.npy", allow_pickle=False
    ).astype("float32", copy=False)
    audio_track_ids = np.load(
        DATA_DIR / "audio_track_ids.npy", allow_pickle=False
    ).astype("int64", copy=False)
    user_factors = np.load(
        DATA_DIR / "cf_user_factors_synthetic.npy", allow_pickle=False
    ).astype("float32", copy=False)
    item_factors = np.load(
        DATA_DIR / "cf_item_factors_synthetic.npy", allow_pickle=False
    ).astype("float32", copy=False)
    cf_track_ids = np.load(
        DATA_DIR / "cf_track_ids_synthetic.npy", allow_pickle=False
    ).astype("int64", copy=False)
    cf_user_ids = np.load(
        DATA_DIR / "cf_user_ids_synthetic.npy", allow_pickle=False
    ).astype(str)
    audio_index = faiss.read_index(str(DATA_DIR / "faiss_audio_indexflatip.index"))

    exclusions = pd.read_csv(DATA_DIR / "audio_feature_exclusions.csv")
    if "track_id" not in exclusions.columns:
        raise ValueError("audio_feature_exclusions.csv must contain track_id.")
    unavailable_audio_ids = set(
        pd.to_numeric(exclusions["track_id"], errors="raise")
        .astype("int64")
        .tolist()
    )
    failures = pd.read_csv(DATA_DIR / "audio_feature_extraction_failures.csv")
    if "track_id" not in failures.columns:
        raise ValueError("audio_feature_extraction_failures.csv must contain track_id.")
    failure_ids = set(
        pd.to_numeric(failures["track_id"], errors="raise")
        .astype("int64")
        .tolist()
    )
    if failure_ids != unavailable_audio_ids:
        raise ValueError("Audio exclusion IDs do not match the extraction failure report.")

    # Build ID -> row/column maps. The audio and CF arrays have different
    # populations (7,997 vs 8,000), so positional alignment is never assumed.
    user_to_row = {str(uid): row for row, uid in enumerate(cf_user_ids)}
    track_to_col = {int(tid): col for col, tid in enumerate(cf_track_ids)}
    audio_to_row = {int(tid): row for row, tid in enumerate(audio_track_ids)}
    audio_id_set = set(audio_to_row)
    cf_track_id_set = set(track_to_col)
    user_histories = {
        str(uid): group.copy()
        for uid, group in history.groupby("user_id", sort=False)
    }

    # Dimension and uniqueness checks.
    if len(user_to_row) != len(cf_user_ids):
        raise ValueError("Duplicate user IDs in cf_user_ids_synthetic.npy.")
    if len(track_to_col) != len(cf_track_ids):
        raise ValueError("Duplicate track IDs in cf_track_ids_synthetic.npy.")
    if len(audio_to_row) != len(audio_track_ids):
        raise ValueError("Duplicate track IDs in audio_track_ids.npy.")
    if user_factors.ndim != 2 or item_factors.ndim != 2:
        raise ValueError("CF factor arrays must be two-dimensional.")
    if user_factors.shape[0] != len(cf_user_ids):
        raise ValueError("User-factor rows do not match saved user IDs.")
    if item_factors.shape[0] != len(cf_track_ids):
        raise ValueError("Item-factor rows do not match saved track IDs.")
    if user_factors.shape[1] != item_factors.shape[1]:
        raise ValueError("User and item latent-factor dimensions do not match.")
    if user_factors.shape[1] != DEFAULT_CF_FACTORS:
        raise ValueError(
            "Saved CF factor arrays do not match the SVD factor count in phase2_manifest.json. "
            f"Manifest={DEFAULT_CF_FACTORS}, arrays={user_factors.shape[1]}."
        )
    if audio_vectors.ndim != 2 or audio_vectors.shape[1] != EXPECTED_AUDIO_DIMENSIONS:
        raise ValueError("Audio embeddings must have shape (n_audio_tracks, 45).")
    if audio_vectors.shape[0] != len(audio_track_ids):
        raise ValueError("Audio embedding rows do not match audio_track_ids.npy.")
    if audio_index.ntotal != len(audio_track_ids):
        raise ValueError("FAISS index size does not match audio_track_ids.npy.")
    if audio_index.d != EXPECTED_AUDIO_DIMENSIONS:
        raise ValueError(f"FAISS dimension must be {EXPECTED_AUDIO_DIMENSIONS}; got {audio_index.d}.")
    if audio_index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("FAISS index must use inner-product search (IndexFlatIP).")

    for name, array in [
        ("audio_vectors", audio_vectors),
        ("user_factors", user_factors),
        ("item_factors", item_factors),
    ]:
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or infinite values.")

    vector_norms = np.linalg.norm(audio_vectors, axis=1)
    if not np.allclose(vector_norms, 1.0, atol=1e-4):
        raise ValueError("Saved audio embeddings are not L2-normalized.")

    catalogue_ids = set(songs.index.astype("int64").tolist())
    if len(songs) != EXPECTED_CATALOGUE_TRACKS:
        raise ValueError(f"Expected {EXPECTED_CATALOGUE_TRACKS} metadata rows; found {len(songs)}.")
    if len(audio_track_ids) != EXPECTED_AUDIO_TRACKS:
        raise ValueError(f"Expected {EXPECTED_AUDIO_TRACKS} audio IDs; found {len(audio_track_ids)}.")
    if len(unavailable_audio_ids) != EXPECTED_CATALOGUE_TRACKS - EXPECTED_AUDIO_TRACKS:
        raise ValueError("The audio exclusion report does not contain exactly three IDs.")
    if cf_track_id_set != catalogue_ids:
        raise ValueError("CF track IDs do not cover the full metadata catalogue.")
    if not audio_id_set.issubset(catalogue_ids):
        raise ValueError("An audio ID is absent from songs_clean.csv.")
    if audio_id_set & unavailable_audio_ids:
        raise ValueError("A track is both audio-eligible and marked unavailable.")
    if audio_id_set | unavailable_audio_ids != catalogue_ids:
        raise ValueError("Audio IDs plus exclusion IDs do not cover all metadata IDs.")
    if not set(history["track_id"]).issubset(cf_track_id_set):
        raise ValueError("Synthetic history contains track IDs outside the CF catalogue.")
    if not set(history["user_id"]).issubset(set(user_to_row)):
        raise ValueError("Synthetic history contains user IDs absent from CF factors.")
    if history.duplicated(["user_id", "track_id"]).any():
        raise ValueError("Synthetic history contains duplicate user-track pairs.")
    if (history["plays"] <= 0).any() or not np.isfinite(history["plays"]).all():
        raise ValueError("Synthetic play counts must be positive and finite.")

    # The stored index and vector array must have identical row order. For a
    # flat index, reconstruct_n lets us verify this directly (not just by self-hit).
    if hasattr(audio_index, "reconstruct_n"):
        index_vectors = np.asarray(
            audio_index.reconstruct_n(0, len(audio_track_ids)), dtype=np.float32
        )
        if index_vectors.shape != audio_vectors.shape or not np.allclose(
            index_vectors, audio_vectors, atol=1e-6
        ):
            raise ValueError("FAISS stored vectors do not match the saved embedding row order.")
    else:
        sample_rows = np.unique(
            np.linspace(0, len(audio_track_ids) - 1, num=min(25, len(audio_track_ids)), dtype=int)
        )
        sample_scores, sample_positions = audio_index.search(
            audio_vectors[sample_rows].copy(), 1
        )
        if not np.isfinite(sample_scores).all() or np.any(sample_scores[:, 0] < 0.999):
            raise ValueError("FAISS index does not reproduce audio embedding self-similarity.")
        if not np.array_equal(sample_positions[:, 0], sample_rows):
            raise ValueError("FAISS row order does not match the saved audio embedding order.")

    # Popularity must come from FMA metadata, not simulated play counts.
    if "relative_popularity_percentile_small" in songs.columns:
        popularity_pct = (
            pd.to_numeric(songs["relative_popularity_percentile_small"], errors="coerce")
            .reindex(cf_track_ids)
            .to_numpy(dtype=np.float32)
        )
    elif "listens" in songs.columns:
        listens = pd.to_numeric(songs["listens"], errors="coerce").reindex(cf_track_ids)
        popularity_pct = listens.rank(pct=True, method="average").to_numpy(dtype=np.float32)
    else:
        raise ValueError(
            "songs_clean.csv needs relative_popularity_percentile_small or listens. "
            "Do not derive catalogue popularity from synthetic interactions."
        )

    if not np.isfinite(popularity_pct).all():
        raise ValueError("Popularity percentile contains missing or non-finite values.")
    if np.any((popularity_pct < 0.0) | (popularity_pct > 1.0)):
        raise ValueError("Popularity percentile values must be between 0 and 1.")

    audio_popularity_pct = np.asarray(
        [popularity_pct[track_to_col[int(tid)]] for tid in audio_track_ids],
        dtype=np.float32,
    )

    artifacts_loaded = True
    load_error = None

except Exception as exc:
    artifacts_loaded = False
    load_error = f"{type(exc).__name__}: {exc}"


# =============================================================================
# HELPERS
# =============================================================================
def _require_loaded() -> None:
    if not artifacts_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifacts are not ready: {load_error}",
        )


def _safe_text(value: Any, fallback: str = "Unknown") -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _song_payload(track_id: int) -> dict[str, Any]:
    song = songs.loc[int(track_id)]
    return {
        "track_id": int(track_id),
        "title": _safe_text(song.get("title"), "Unknown title"),
        "artist": _safe_text(song.get("artist_name"), "Unknown artist"),
        "genre_top": _safe_text(song.get("genre_top"), "Unknown genre"),
        "audio_available": int(track_id) in audio_id_set,
        "relative_popularity_tier": _safe_text(
            song.get("relative_popularity_tier_small"), "Unknown"
        ),
        "relative_popularity_percentile": float(
            popularity_pct[track_to_col[int(track_id)]]
        ),
    }


def _page_response(
    items: list[dict[str, Any]], total: int, limit: int, offset: int, item_key: str
) -> dict[str, Any]:
    """Build an explicit page envelope; limit is page size, never catalogue size."""
    returned = len(items)
    page_count = int(np.ceil(total / limit)) if total else 0
    page_number = (offset // limit) + 1 if returned else 0
    next_offset = offset + returned if offset + returned < total else None
    previous_offset = max(0, offset - limit) if offset > 0 and total else None
    return {
        "total": int(total),
        "limit": int(limit),
        "offset": int(offset),
        "returned": returned,
        "page_number": int(page_number),
        "page_count": int(page_count),
        "has_more": next_offset is not None,
        "next_offset": next_offset,
        "previous_offset": previous_offset,
        item_key: items,
    }


def _cf_percentiles_for_user(user_id: str) -> np.ndarray:
    raw_scores = user_factors[user_to_row[user_id]] @ item_factors.T
    # rankdata(method='average') assigns average ranks to ties. Dividing by N
    # maps the within-user ranking to (0, 1], where larger is better.
    return rankdata(raw_scores, method="average").astype(np.float32) / len(raw_scores)


def _hybrid_recommend(
    user_id: str,
    top_n: int,
    audio_weight: float,
    exploration: float,
) -> list[dict[str, Any]]:
    if user_id not in user_to_row:
        raise KeyError(user_id)

    events = user_histories.get(user_id)
    if events is None or events.empty:
        raise ValueError(f"No interaction history for user {user_id}.")

    seen_ids = set(events["track_id"].astype("int64").tolist())
    cf_percentiles = _cf_percentiles_for_user(user_id)

    # Build a listening-profile vector only from history items that have audio.
    events_with_audio = events[events["track_id"].isin(audio_id_set)]
    has_audio_profile = not events_with_audio.empty
    audio_percentiles = cf_percentiles.copy()  # Explicit CF-only fallback.
    audio_cosines = np.full(len(cf_track_ids), np.nan, dtype=np.float32)

    if has_audio_profile:
        audio_rows = events_with_audio["track_id"].map(audio_to_row).to_numpy(dtype=np.int64)
        play_weights = np.log1p(events_with_audio["plays"].to_numpy(dtype=np.float32))
        profile = np.average(audio_vectors[audio_rows], axis=0, weights=play_weights).astype(np.float32)
        profile_norm = float(np.linalg.norm(profile))

        if profile_norm > 1e-12:
            profile /= profile_norm
            cf_columns = np.asarray(
                [track_to_col[int(tid)] for tid in audio_track_ids], dtype=np.int64
            )
            similarities = audio_vectors @ profile
            audio_cosines[cf_columns] = similarities
            audio_percentiles[cf_columns] = (
                rankdata(similarities, method="average").astype(np.float32)
                / len(similarities)
            )
        else:
            has_audio_profile = False

    if has_audio_profile:
        relevance_score = (
            (1.0 - audio_weight) * cf_percentiles
            + audio_weight * audio_percentiles
        )
    else:
        relevance_score = cf_percentiles

    novelty_score = 1.0 - popularity_pct
    final_score = (1.0 - exploration) * relevance_score + exploration * novelty_score

    candidate_positions = np.fromiter(
        (i for i, tid in enumerate(cf_track_ids) if int(tid) not in seen_ids),
        dtype=np.int64,
    )
    if candidate_positions.size == 0:
        return []

    order = np.lexsort((cf_track_ids[candidate_positions], -final_score[candidate_positions]))
    chosen_positions = candidate_positions[order[: min(top_n, len(order))]]

    results: list[dict[str, Any]] = []
    for pos in chosen_positions:
        tid = int(cf_track_ids[pos])
        row = _song_payload(tid)
        audio_used = bool(has_audio_profile and audio_weight > 0.0 and tid in audio_id_set)
        if audio_used:
            method_label = "hybrid"
        elif audio_weight == 0.0 or not has_audio_profile:
            method_label = "collaborative_only"
        else:
            method_label = "cf_only_fallback"
        row.update(
            {
                "method": method_label,
                "ranking_score": float(final_score[pos]),
                "cf_score_percentile": float(cf_percentiles[pos]),
                "cf_score_percentile_percent": round(float(cf_percentiles[pos]) * 100.0, 2),
                "audio_profile_cosine": (
                    float(audio_cosines[pos]) if audio_used and np.isfinite(audio_cosines[pos]) else None
                ),
                "audio_profile_percentile": (
                    float(audio_percentiles[pos]) if audio_used else None
                ),
                "audio_profile_used": audio_used,
                "novelty_score": float(novelty_score[pos]),
                "cf_percentile_interpretation": (
                    "Higher means the CF model ranks this item above a larger share "
                    "of this user's 8,000-track CF catalogue. It is not a probability."
                ),
            }
        )
        results.append(row)

    return results


def _paginate_ids(ids: np.ndarray, limit: int, offset: int) -> tuple[list[int], int]:
    total = int(len(ids))
    page = ids[offset:offset + limit]
    return [int(tid) for tid in page], total


# =============================================================================
# SYSTEM AND CATALOGUE ENDPOINTS
# =============================================================================
@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    return {
        "status": "ok" if artifacts_loaded else "not_ready",
        "artifacts_loaded": artifacts_loaded,
        "error": load_error,
        "metadata_tracks": len(songs) if artifacts_loaded else None,
        "cf_tracks": len(cf_track_ids) if artifacts_loaded else None,
        "audio_index_tracks": len(audio_track_ids) if artifacts_loaded else None,
        "unavailable_audio_tracks": len(unavailable_audio_ids) if artifacts_loaded else None,
        "synthetic_users": len(cf_user_ids) if artifacts_loaded else None,
        "default_audio_weight": DEFAULT_AUDIO_WEIGHT,
        "default_exploration": DEFAULT_EXPLORATION,
        "cf_factors": DEFAULT_CF_FACTORS,
    }


@app.get("/catalogue/summary", tags=["catalogue"])
def catalogue_summary() -> dict[str, Any]:
    _require_loaded()
    example_track_id = int(audio_track_ids[0])
    example_user_id = str(cf_user_ids[0])
    return {
        "metadata_tracks": len(songs),
        "collaborative_filtering_tracks": len(cf_track_ids),
        "audio_eligible_tracks": len(audio_track_ids),
        "audio_unavailable_tracks": len(unavailable_audio_ids),
        "audio_unavailable_ids": sorted(unavailable_audio_ids),
        "synthetic_users": len(cf_user_ids),
        "default_audio_weight": DEFAULT_AUDIO_WEIGHT,
        "default_exploration": DEFAULT_EXPLORATION,
        "cf_factors": DEFAULT_CF_FACTORS,
        "example_track_id": example_track_id,
        "example_track": _song_payload(example_track_id),
        "example_user_id": example_user_id,
        "pagination": {
            "max_page_size": MAX_PAGE_SIZE,
            "audio_pages_at_max_size": int(np.ceil(len(audio_track_ids) / MAX_PAGE_SIZE)),
        },
    }


@app.get("/catalogue/users", tags=["catalogue"])
def list_users(
    limit: int = Query(default=500, ge=1, le=500, description="Users returned in this page; maximum 500. The project has 500 synthetic users."),
    offset: int = Query(default=0, ge=0, description="Number of user IDs to skip."),
) -> dict[str, Any]:
    _require_loaded()
    ids = [str(uid) for uid in cf_user_ids]
    page = ids[offset:offset + limit]
    return _page_response(page, len(ids), limit, offset, "user_ids")


@app.get("/catalogue/users/export.csv", tags=["catalogue"])
def export_users_csv() -> Response:
    """Download all synthetic user IDs and basic interaction counts."""
    _require_loaded()
    counts = history.groupby("user_id").size().to_dict()
    frame = pd.DataFrame({
        "user_id": [str(uid) for uid in cf_user_ids],
        "interaction_count": [int(counts.get(str(uid), 0)) for uid in cf_user_ids],
        "synthetic": True,
    })
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    return Response(
        content="\ufeff" + buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="fma_small_synthetic_users.csv"'},
    )


@app.get("/catalogue/tracks", tags=["catalogue"])
def list_catalogue_tracks(
    limit: int = Query(default=500, ge=1, le=MAX_PAGE_SIZE, description="Page size (maximum 500). The full metadata catalogue contains 8,000 tracks."),
    offset: int = Query(default=0, ge=0, description="Use 0, 500, 1000, ... to browse the complete metadata catalogue."),
) -> dict[str, Any]:
    """Paginated list of all 8,000 metadata tracks, including three without audio."""
    _require_loaded()
    ids = songs.index.to_numpy(dtype=np.int64)
    page_ids, total = _paginate_ids(ids, limit, offset)
    tracks = [_song_payload(tid) for tid in page_ids]
    return _page_response(tracks, total, limit, offset, "tracks")


@app.get("/catalogue/tracks/export.csv", tags=["catalogue"])
def export_catalogue_tracks_csv() -> Response:
    """Download all 8,000 FMA Small metadata rows, including unavailable-audio tracks."""
    _require_loaded()
    frame = pd.DataFrame(
        [_song_payload(int(tid)) for tid in songs.index.to_numpy(dtype=np.int64)],
        columns=[
            "track_id", "title", "artist", "genre_top", "audio_available",
            "relative_popularity_tier", "relative_popularity_percentile",
        ],
    )
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    return Response(
        content="\ufeff" + buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="fma_small_full_metadata_catalogue.csv"'},
    )


@app.get("/catalogue/audio-tracks", tags=["catalogue"])
def list_audio_tracks(
    limit: int = Query(default=500, ge=1, le=MAX_PAGE_SIZE, description="Page size (maximum 500), not the total number of audio tracks. Use offset to reach subsequent pages, or download the full CSV."),
    offset: int = Query(default=0, ge=0, description="Use 0, 500, 1000, ... to browse all 7,997 audio-eligible tracks."),
) -> dict[str, Any]:
    """Paginated list of IDs that are genuinely present in the FAISS audio index."""
    _require_loaded()
    page_ids, total = _paginate_ids(audio_track_ids, limit, offset)
    tracks = [_song_payload(tid) for tid in page_ids]
    return _page_response(tracks, total, limit, offset, "tracks")


@app.get("/catalogue/audio-tracks/search", tags=["catalogue"])
def search_audio_tracks(
    q: str = Query(..., min_length=1, description="Search audio-eligible tracks by exact/prefix ID, title, artist or genre."),
    limit: int = Query(default=25, ge=1, le=MAX_PAGE_SIZE, description="Search result page size (maximum 500)."),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Search only audio-eligible tracks, so every returned ID works with /similar."""
    _require_loaded()
    query = q.strip().casefold()
    if not query:
        raise HTTPException(status_code=422, detail="Search query cannot be blank.")

    matches: list[int] = []
    unavailable_exact: dict[str, Any] | None = None
    if query.isdigit():
        exact_id = int(query)
        if exact_id in audio_id_set:
            matches = [exact_id]
        elif exact_id in songs.index:
            unavailable_exact = _song_payload(exact_id)
        else:
            matches = [
                int(tid) for tid in audio_track_ids
                if str(int(tid)).startswith(query)
            ]
    else:
        search_columns = [
            col for col in ("title", "artist_name", "genre_top")
            if col in songs.columns
        ]
        for raw_tid in audio_track_ids:
            tid = int(raw_tid)
            row = songs.loc[tid]
            if any(query in _safe_text(row.get(col), "").casefold() for col in search_columns):
                matches.append(tid)

    total_matches = len(matches)
    page = matches[offset:offset + limit]
    tracks = [_song_payload(tid) for tid in page]
    next_offset = offset + len(page) if offset + len(page) < total_matches else None
    return {
        "query": q,
        "total_matches": total_matches,
        "limit": limit,
        "offset": offset,
        "returned": len(tracks),
        "has_more": next_offset is not None,
        "next_offset": next_offset,
        "tracks": tracks,
        "unavailable_exact_match": unavailable_exact,
        "message": (
            "This track exists in FMA Small metadata, but its source audio is unavailable for similarity search. "
            "It may still be eligible for CF-only recommendations."
            if unavailable_exact is not None
            else None if total_matches
            else "No audio-eligible tracks matched. Try another ID, title or artist."
        ),
    }


@app.get("/catalogue/audio-tracks/export.csv", tags=["catalogue"])
def export_audio_tracks_csv() -> Response:
    """Download all 7,997 audio-eligible tracks in one CSV, independent of page size."""
    _require_loaded()
    buffer = StringIO()
    columns = [
        "track_id", "title", "artist", "genre_top", "audio_available",
        "relative_popularity_tier", "relative_popularity_percentile",
    ]
    frame = pd.DataFrame(
        [_song_payload(int(tid)) for tid in audio_track_ids],
        columns=columns,
    )
    frame.to_csv(buffer, index=False, encoding="utf-8")
    return Response(
        content="\ufeff" + buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="fma_small_audio_eligible_tracks.csv"'},
    )


@app.get("/catalogue/tracks/search", tags=["catalogue"])
def search_catalogue_tracks(
    q: str = Query(..., min_length=1, description="Search all FMA Small metadata tracks, including unavailable-audio exclusions."),
    limit: int = Query(default=25, ge=1, le=MAX_PAGE_SIZE, description="Search result page size (maximum 500)."),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    _require_loaded()
    query = q.strip().casefold()
    if not query:
        raise HTTPException(status_code=422, detail="Search query cannot be blank.")

    if query.isdigit():
        exact_id = int(query)
        matches = [exact_id] if exact_id in songs.index else [
            int(tid) for tid in songs.index if str(int(tid)).startswith(query)
        ]
    else:
        search_columns = [
            col for col in ("title", "artist_name", "genre_top")
            if col in songs.columns
        ]
        matches = []
        for tid, row in songs.iterrows():
            if any(query in _safe_text(row.get(col), "").casefold() for col in search_columns):
                matches.append(int(tid))

    total_matches = len(matches)
    page = matches[offset:offset + limit]
    tracks = [_song_payload(tid) for tid in page]
    next_offset = offset + len(page) if offset + len(page) < total_matches else None
    return {
        "query": q,
        "total_matches": total_matches,
        "limit": limit,
        "offset": offset,
        "returned": len(tracks),
        "has_more": next_offset is not None,
        "next_offset": next_offset,
        "tracks": tracks,
    }


@app.get("/catalogue/tracks/{track_id}", tags=["catalogue"])
def get_track(track_id: int) -> dict[str, Any]:
    _require_loaded()
    if track_id not in songs.index:
        raise HTTPException(
            status_code=404,
            detail=f"Track {track_id} is not in the FMA Small metadata catalogue.",
        )
    payload = _song_payload(track_id)
    if not payload["audio_available"]:
        payload["audio_unavailable_reason"] = (
            "Metadata exists, but the original FMA audio file has no usable audio vector. "
            "This track remains eligible for CF-only recommendations."
        )
    return payload


@app.get("/catalogue/users/{user_id}", tags=["catalogue"])
def get_user(user_id: str) -> dict[str, Any]:
    _require_loaded()
    if user_id not in user_to_row:
        raise HTTPException(
            status_code=404,
            detail={
                "message": f"User '{user_id}' was not found.",
                "hint": "Use GET /catalogue/users to browse valid synthetic user IDs.",
            },
        )
    events = user_histories.get(user_id, pd.DataFrame())
    return {
        "user_id": user_id,
        "interaction_count": int(len(events)),
        "distinct_tracks": int(events["track_id"].nunique()) if not events.empty else 0,
        "synthetic": True,
    }


# =============================================================================
# RECOMMENDATION ENDPOINTS
# =============================================================================
@app.post("/recommend", tags=["recommendations"])
def recommend(request: RecommendationRequest) -> dict[str, Any]:
    _require_loaded()
    if request.user_id not in user_to_row:
        raise HTTPException(
            status_code=404,
            detail={
                "message": f"User '{request.user_id}' was not found.",
                "hint": "Use GET /catalogue/users to browse valid user IDs.",
                "example_user_id": str(cf_user_ids[0]),
            },
        )
    try:
        results = _hybrid_recommend(
            request.user_id,
            request.top_n,
            request.audio_weight,
            request.exploration,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "user_id": request.user_id,
        "method": "hybrid_cf_audio_novelty",
        "top_n_requested": request.top_n,
        "recommendation_count": len(results),
        "audio_weight": request.audio_weight,
        "exploration": request.exploration,
        "recommendations": results,
        "evaluation_note": "The prototype's user profiles and interaction histories are synthetic, not real listener accounts.",
    }


@app.get("/similar/{track_id}", tags=["recommendations"])
def similar_tracks(
    track_id: int,
    top_n: int = Query(default=10, ge=1, le=100),
    exploration: float = Query(default=0.0, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Exact audio similarity with optional relative-novelty reranking."""
    _require_loaded()

    if track_id not in songs.index:
        raise HTTPException(
            status_code=404,
            detail={
                "message": f"Track {track_id} does not exist in FMA Small metadata.",
                "hint": "Search by title, artist or ID on the homepage, or use GET /catalogue/audio-tracks/search.",
            },
        )
    if track_id not in audio_to_row:
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"Track {track_id} exists in metadata but has no usable audio vector.",
                "hint": "Choose a seed from GET /catalogue/audio-tracks/search. It can still appear in CF-only recommendations.",
                "audio_available": False,
            },
        )

    query_vector = audio_vectors[audio_to_row[track_id]].reshape(1, -1).copy()
    all_scores, all_positions = audio_index.search(query_vector, audio_index.ntotal)
    positions = all_positions[0]
    scores = all_scores[0]
    valid = positions >= 0
    positions = positions[valid]
    scores = scores[valid]
    if len(positions) != len(audio_track_ids) or len(np.unique(positions)) != len(audio_track_ids):
        raise HTTPException(
            status_code=503,
            detail="The FAISS index did not return every eligible audio vector exactly once.",
        )

    similarity_by_row = np.empty(len(audio_track_ids), dtype=np.float32)
    similarity_by_row[positions] = scores
    similarity_percentile = (
        rankdata(similarity_by_row, method="average").astype(np.float32)
        / len(similarity_by_row)
    )
    novelty_score = 1.0 - audio_popularity_pct
    ranking_score = (
        (1.0 - exploration) * similarity_percentile
        + exploration * novelty_score
    )
    seed_row = audio_to_row[track_id]
    ranking_score[seed_row] = -np.inf

    ordered_rows = np.lexsort((audio_track_ids, -ranking_score))
    selected_rows = ordered_rows[: min(top_n, len(ordered_rows))]
    results: list[dict[str, Any]] = []
    for row in selected_rows:
        candidate_id = int(audio_track_ids[row])
        item = _song_payload(candidate_id)
        item.update(
            {
                "cosine_similarity": float(similarity_by_row[row]),
                "similarity_percentile": float(similarity_percentile[row]),
                "novelty_score": float(novelty_score[row]),
                "ranking_score": float(ranking_score[row]),
            }
        )
        results.append(item)

    return {
        "query_track_id": int(track_id),
        "query_track": _song_payload(int(track_id)),
        "top_n_requested": top_n,
        "recommendation_count": len(results),
        "exploration": exploration,
        "exploration_interpretation": (
            "similarity-first" if exploration == 0.0
            else "novelty-first" if exploration == 1.0
            else "blended similarity and relative novelty"
        ),
        "search_type": "FAISS IndexFlatIP exact cosine similarity with relative-novelty reranking",
        "similar_tracks": results,
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


# =============================================================================
# HOMEPAGE: MUSIC-DISCOVERY INTERFACE
# =============================================================================
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    """Serve a responsive interface with search, pagination and discovery sliders."""
    page = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#121212">
<title>Music Discovery · FMA Small</title>
<style>
:root{
  color-scheme:dark;
  --bg:#121212;--surface:#181818;--surface-2:#242424;--surface-3:#2b2b2b;
  --text:#ffffff;--muted:#b3b3b3;--line:#3a3a3a;--green:#1ed760;
  --green-hover:#3be477;--danger:#ff7777;--focus:#ffffff;
  font-family:Inter,"Helvetica Neue",Arial,sans-serif;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--text);line-height:1.5}
button,input,select{font:inherit}
button{cursor:pointer}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--focus);outline-offset:3px}
main{max-width:1180px;margin:0 auto;padding:34px 24px 64px}
.topline{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:11px;font-weight:800;letter-spacing:-.03em;font-size:18px}
.brand-mark{width:12px;height:12px;border-radius:50%;background:var(--green);box-shadow:0 0 20px #1ed76066}
.tag{border:1px solid #245a37;background:#14291c;color:#a7f3bd;border-radius:999px;padding:6px 11px;font-size:12px;font-weight:700}
.hero{padding:42px 0 24px}
.eyebrow{color:var(--green);font-size:12px;text-transform:uppercase;letter-spacing:.16em;font-weight:800}
h1{font-size:clamp(34px,5vw,58px);line-height:1.02;letter-spacing:-.055em;margin:10px 0 14px}
.hero p{max-width:760px;color:var(--muted);font-size:17px;margin:0}
.stats{display:flex;gap:10px;flex-wrap:wrap;margin-top:22px}
.stat{background:var(--surface-2);border-radius:8px;padding:9px 12px;color:var(--muted);font-size:13px}
.stat strong{color:var(--text);font-size:15px;margin-right:5px}
.layout{display:grid;grid-template-columns:1fr;gap:18px}
.panel{background:var(--surface);border-radius:12px;padding:26px;border:1px solid #252525;box-shadow:0 12px 32px #00000020}
.panel-head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:22px}
h2{font-size:23px;letter-spacing:-.025em;margin:0 0 5px}
.panel-desc{color:var(--muted);font-size:14px;margin:0;max-width:720px}
.badge{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:5px 9px;background:#25352a;color:#b9f6ca;font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:.06em}
.fields{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(160px,.6fr);gap:14px;align-items:end}
label{display:block;font-size:13px;font-weight:750;margin-bottom:8px;color:#f5f5f5}
input[type=search],input[type=number],select{width:100%;min-height:46px;border:1px solid #535353;border-radius:7px;background:#0f0f0f;color:var(--text);padding:10px 12px}
input::placeholder{color:#8d8d8d}
.input-row{display:flex;gap:8px}
.input-row input{flex:1;min-width:0}
.btn{border:0;border-radius:999px;padding:11px 19px;font-weight:800;min-height:42px;transition:background .15s,transform .15s,opacity .15s}
.btn-primary{background:var(--green);color:#07140b}
.btn-primary:hover{background:var(--green-hover);transform:translateY(-1px)}
.btn-secondary{background:#2a2a2a;color:white;border:1px solid #535353}
.btn-secondary:hover{background:#383838}
.btn-ghost{background:transparent;color:var(--muted);border:1px solid #454545}
.btn-ghost:hover{color:var(--text);border-color:var(--green)}
.btn:disabled{opacity:.45;cursor:wait;transform:none}
.btn-row{display:flex;gap:9px;flex-wrap:wrap;margin-top:13px}
.pager{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:13px;padding:12px;background:#202020;border-radius:8px}
.pager-text{color:var(--muted);font-size:12px}
.catalogue-actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:13px}
.download-link{color:var(--green);font-weight:750;font-size:13px;text-decoration:none}
.download-link:hover{text-decoration:underline}
.helper-inline{color:var(--muted);font-size:12px}
.range-live{color:#d9fbe4;font-size:13px;margin:10px 0 0}
.explain-details{margin-top:18px;padding:15px 16px;background:#202020;border:1px solid #303030;border-radius:9px;color:var(--muted);font-size:13px;line-height:1.65}
.explain-details summary{color:var(--text);font-weight:750;cursor:pointer}
.explain-details p{margin:10px 0 0}
.range-block{margin-top:25px;padding:18px;background:#202020;border-radius:9px}
.range-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px}
.range-head label{margin:0}
.range-value{font-weight:850;color:var(--green);font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--green);cursor:pointer;min-height:25px}
.range-ends{display:flex;justify-content:space-between;gap:10px;color:var(--muted);font-size:11px;margin-top:2px}
.range-copy{font-size:13px;color:var(--muted);margin:10px 0 0}
.presets{display:flex;gap:7px;flex-wrap:wrap;margin-top:12px}
.preset{border:1px solid #4b4b4b;background:#292929;color:#eee;border-radius:999px;padding:7px 12px;font-size:12px;font-weight:700}
.preset:hover,.preset.active{border-color:var(--green);color:var(--green);background:#193123}
.status{margin-top:14px;min-height:22px;font-size:13px;color:var(--muted);white-space:pre-wrap}
.status.ok{color:#9be9b4}.status.error{color:var(--danger)}
.results{margin-top:18px}
.result-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.result-head h3{font-size:17px;margin:0}
.result-count{color:var(--muted);font-size:12px}
.table-wrap{overflow-x:auto;border:1px solid #333;border-radius:8px}
table{width:100%;border-collapse:collapse;min-width:760px;font-size:13px}
th,td{text-align:left;padding:12px 13px;border-bottom:1px solid #303030;vertical-align:middle}
th{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#b7b7b7;background:#202020}
tr:last-child td{border-bottom:0}tbody tr:hover{background:#242424}
.track-title{font-weight:750;color:#fff}.track-sub{display:block;font-size:11px;color:var(--muted);margin-top:2px}
.score{font-variant-numeric:tabular-nums;font-weight:750}
.scorebar{width:80px;height:5px;background:#444;border-radius:99px;overflow:hidden;margin-top:5px}
.scorebar span{display:block;height:100%;background:var(--green);border-radius:99px}
.tier{display:inline-block;padding:4px 7px;border-radius:5px;background:#2b2b2b;color:#d7d7d7;font-size:11px}
.seed-btn{background:#253a2c;color:#d9ffe4;border:1px solid #286b40;border-radius:999px;padding:6px 10px;font-weight:750;font-size:11px;white-space:nowrap}
.seed-btn:hover{background:#1b5230;color:#fff}
.note{color:var(--muted);font-size:12px;line-height:1.6;margin:12px 0 0}
.divider{height:1px;background:#303030;margin:25px 0}
.two-ranges{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.user-controls{display:grid;grid-template-columns:minmax(180px,.8fr) minmax(180px,.6fr);gap:14px;align-items:end}
.footer{color:#818181;font-size:12px;padding-top:18px;text-align:center}
.footer a{color:#b3b3b3;text-decoration:none}.footer a:hover{color:var(--green)}
.loading-dot{display:inline-block;width:7px;height:7px;background:var(--green);border-radius:50%;margin-right:7px}
@media(max-width:720px){main{padding:22px 14px 44px}.panel{padding:18px}.fields,.user-controls,.two-ranges{grid-template-columns:1fr}.hero{padding-top:30px}.input-row{flex-direction:column}.input-row button{width:100%}.range-head{align-items:flex-start}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
</style>
</head>
<body>
<main>
  <div class="topline">
    <div class="brand"><span class="brand-mark" aria-hidden="true"></span><span>Music Discovery</span></div>
    <span class="tag" id="datasetTag">FMA SMALL · LOADING</span>
  </div>

  <header class="hero">
    <div class="eyebrow">Find the sound beyond the obvious</div>
    <h1>Go deeper into your music.</h1>
    <p>Start with a track you like. Keep the sound close, or turn up discovery to surface less-popular music from the FMA Small catalogue.</p>
    <div class="stats" aria-label="Catalogue statistics">
      <span class="stat"><strong id="audioCount">7,997</strong> audio-searchable tracks</span>
      <span class="stat"><strong id="catalogueCount">8,000</strong> catalogue tracks</span>
      <span class="stat"><strong id="userCount">500</strong> synthetic profiles</span>
    </div>
    <div id="health" class="status" role="status" aria-live="polite"><span class="loading-dot"></span>Loading recommendation artifacts…</div>
  </header>

  <div class="layout">
    <section class="panel" aria-labelledby="similarHeading">
      <div class="panel-head">
        <div>
          <h2 id="similarHeading">Similar tracks / Explore</h2>
          <p class="panel-desc">Search by title, artist or track ID. The picker only offers tracks that have valid audio vectors.</p>
        </div>
        <span class="badge">Audio discovery</span>
      </div>

      <div class="fields">
        <div>
          <label for="trackSearch">Find a track</label>
          <div class="input-row">
            <input id="trackSearch" type="search" placeholder="Try Food, AWOL or a track ID" autocomplete="off">
            <button class="btn btn-secondary" id="searchButton" type="button">Search</button>
            <button class="btn btn-ghost" id="clearSearchButton" type="button" aria-label="Clear track search">Clear</button>
          </div>
        </div>
        <div>
          <label for="topN">Recommendations</label>
          <input id="topN" type="number" min="1" max="100" value="10" inputmode="numeric">
        </div>
      </div>

      <div class="fields" style="margin-top:14px;grid-template-columns:minmax(0,1fr) minmax(160px,.35fr)">
        <div>
          <label for="trackId">Choose a valid audio track</label>
          <select id="trackId"><option value="">Loading tracks…</option></select>
        </div>
        <div>
          <label for="pageSize">Tracks per catalogue page</label>
          <select id="pageSize">
            <option value="25">25</option><option value="50">50</option>
            <option value="100">100</option><option value="250">250</option><option value="500" selected>500</option>
          </select>
        </div>
      </div>
      <div class="catalogue-actions">
        <a class="download-link" href="/catalogue/audio-tracks/export.csv">Download all 7,997 audio-eligible tracks (CSV)</a>
        <span class="helper-inline">The list below is paginated; the CSV contains every valid audio ID. <a href="/catalogue/tracks/export.csv" style="color:var(--green)">Download all 8,000 metadata tracks</a>.</span>
      </div>
      <div class="pager">
        <span class="pager-text" id="trackPageInfo">Loading catalogue page…</span>
        <div class="btn-row" style="margin:0">
          <button class="btn btn-secondary" id="prevPage" type="button" disabled>Previous</button>
          <button class="btn btn-secondary" id="nextPage" type="button" disabled>Next</button>
        </div>
      </div>
      <div id="trackInfo" class="status" role="status" aria-live="polite"></div>

      <div class="range-block">
        <div class="range-head"><label for="exploration">Explore vs Similar</label><strong class="range-value" id="explorationValue">0% explore</strong></div>
        <input id="exploration" type="range" min="0" max="1" step="0.05" value="0.25" aria-describedby="explorationHelp">
        <div class="range-ends"><span>0 · Most similar</span><span>Balanced</span><span>1 · Most novel</span></div>
        <div class="presets" aria-label="Exploration presets">
          <button class="preset" data-value="0" type="button">Similar</button>
          <button class="preset" data-value="0.5" type="button">Balanced</button>
          <button class="preset" data-value="1" type="button">Explore</button>
        </div>
        <p class="range-copy" id="explorationHelp">The system first ranks candidates by cosine similarity from the 45-dimensional audio vectors, then blends that similarity percentile with relative novelty based on FMA Small listen-count rank. “Explore” is relative within this subset; it does not mean fewer than 100 listens.</p>
        <p class="range-live" id="explorationExplanation" aria-live="polite">Balanced starting point: similarity and relative novelty both influence ranking.</p>
      </div>
      <div class="btn-row"><button class="btn btn-primary" id="similarButton" type="button">Find tracks</button></div>
      <div id="similarStatus" class="status" role="status" aria-live="polite"></div>
      <div id="similarResults" class="results"></div>
    </section>

    <section class="panel" aria-labelledby="userHeading">
      <div class="panel-head">
        <div>
          <h2 id="userHeading">Your listening profile</h2>
          <p class="panel-desc">Choose a simulated listening profile to see how the ranking changes. These 500 profiles are synthetic demonstrations, not real listener accounts.</p>
        </div>
        <span class="badge">Personalized demo</span>
      </div>
      <div class="user-controls">
        <div>
          <label for="userId">Choose a synthetic user</label>
          <select id="userId"><option value="">Loading users…</option></select>
        </div>
        <div>
          <label for="userTopN">Recommendations</label>
          <input id="userTopN" type="number" min="1" max="100" value="10" inputmode="numeric">
        </div>
      </div>
      <div class="two-ranges">
        <div class="range-block">
          <div class="range-head"><label for="audioWeight">Collaborative vs Audio</label><strong class="range-value" id="audioWeightValue">50% audio</strong></div>
          <input id="audioWeight" type="range" min="0" max="1" step="0.05" value="0.5">
          <div class="range-ends"><span>Collaborative</span><span>Audio profile</span></div>
        </div>
        <div class="range-block">
          <div class="range-head"><label for="userExploration">Relevance vs Discovery</label><strong class="range-value" id="userExplorationValue">20% explore</strong></div>
          <input id="userExploration" type="range" min="0" max="1" step="0.05" value="0.2">
          <div class="range-ends"><span>Relevance-first</span><span>Novelty-first</span></div>
        </div>
      </div>
      <div class="btn-row"><button class="btn btn-primary" id="userButton" type="button">Recommend for user</button></div>
      <div id="userStatus" class="status" role="status" aria-live="polite"></div>
      <div id="userResults" class="results"></div>
      <details class="explain-details">
        <summary>How to read CF percentile and ranking scores</summary>
        <p><strong>CF percentile</strong> is the user's SVD score rank divided by the 8,000-item catalogue size. A value of 0.80 means the model scores that track higher than approximately 80% of catalogue tracks for this user. A value of 0.20 means it scores higher than approximately 20%. It is a relative rank, not an 80% chance of liking the track.</p>
        <p><strong>Collaborative vs Audio</strong> changes the blend between the CF percentile and the user's audio-profile similarity percentile. <strong>Relevance vs Discovery</strong> then blends that relevance score with relative novelty (1 minus the FMA Small popularity percentile).</p>
        <p>For tracks without usable audio, the system uses a CF-only fallback. The three known audio exclusions remain in the 8,000-track metadata/CF catalogue.</p>
      </details>
    </section>
  </div>

  <footer class="footer">Independent FMA Small research prototype · not affiliated with Spotify · <a href="/docs">API documentation</a> · <a href="/health">System health</a> · <a href="/catalogue/summary">Catalogue summary</a> · <a href="/catalogue/tracks?limit=500&amp;offset=0">Browse metadata API</a> · <a href="/catalogue/tracks/export.csv">Download all 8,000 metadata rows</a> · <a href="/catalogue/audio-tracks/export.csv">Download 7,997 audio-eligible rows</a></footer>
</main>
<script>
'use strict';
const $ = id => document.getElementById(id);
const pct = v => `${Math.round(Number(v) * 100)}%`;
let currentTrackOptions = [];
let trackOffset = 0;
let trackLimit = 500;
let trackTotal = 0;
let browsingSearchResults = false;
let currentSearchQuery = '';

function safeError(data) {
  const detail = data && data.detail !== undefined ? data.detail : data;
  if (typeof detail === 'string') return detail;
  if (detail && typeof detail === 'object') return detail.message || JSON.stringify(detail);
  return 'An unexpected API error occurred.';
}
function showStatus(id, message, kind='') {
  $(id).textContent = message;
  $(id).className = `status ${kind}`.trim();
}
function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function validateTopN(id) {
  const value = Number($(id).value);
  if (!Number.isInteger(value) || value < 1 || value > 100) throw new Error('Choose between 1 and 100 recommendations.');
  return value;
}
function setExplore(value) {
  $('exploration').value = String(value);
  updateExploreLabel();
}
function updateExploreLabel() {
  const value = Number($('exploration').value);
  $('explorationValue').textContent = `${pct(value)} explore`;
  const explanation = value === 0
    ? 'Similarity-first: recommendations are ordered by cosine-similarity rank.'
    : value === 1
      ? 'Novelty-first: recommendations are ordered by relative novelty within FMA Small.'
      : `${Math.round((1-value)*100)}% cosine-similarity percentile + ${Math.round(value*100)}% relative-novelty percentile.`;
  $('explorationExplanation').textContent = explanation;
  $('exploration').setAttribute('aria-valuetext', `${Math.round(value*100)} percent exploration`);
  document.querySelectorAll('.preset').forEach(btn => btn.classList.toggle('active', Number(btn.dataset.value) === value));
}
function updateAudioWeightLabel() { $('audioWeightValue').textContent = `${pct($('audioWeight').value)} audio`; }
function updateUserExploreLabel() { $('userExplorationValue').textContent = `${pct($('userExploration').value)} explore`; }

function populateTrackSelect(tracks) {
  currentTrackOptions = tracks || [];
  const select = $('trackId');
  select.innerHTML = '';
  if (!currentTrackOptions.length) {
    select.add(new Option('No matching audio tracks', ''));
    $('trackInfo').textContent = '';
    return;
  }
  currentTrackOptions.forEach(track => {
    select.add(new Option(`${track.track_id} · ${track.title} — ${track.artist}`, String(track.track_id)));
  });
  select.selectedIndex = 0;
  updateTrackInfo();
}
function updateTrackInfo() {
  const id = Number($('trackId').value);
  const track = currentTrackOptions.find(item => item.track_id === id);
  showStatus('trackInfo', track ? `${track.title} — ${track.artist} · ${track.genre_top} · FMA Small ID ${track.track_id} · audio available` : '');
}
function updatePager() {
  const start = currentTrackOptions.length ? trackOffset + 1 : 0;
  const end = Math.min(trackOffset + currentTrackOptions.length, trackTotal);
  const pageNumber = currentTrackOptions.length ? Math.floor(trackOffset / trackLimit) + 1 : 0;
  const pageCount = trackTotal ? Math.ceil(trackTotal / trackLimit) : 0;
  $('trackPageInfo').textContent = browsingSearchResults
    ? `Search results · page ${pageNumber} of ${pageCount} · showing ${start.toLocaleString()}–${end.toLocaleString()} of ${trackTotal.toLocaleString()}`
    : `Audio catalogue · page ${pageNumber} of ${pageCount} · showing ${start.toLocaleString()}–${end.toLocaleString()} of ${trackTotal.toLocaleString()}`;
  $('prevPage').disabled = trackOffset <= 0;
  $('nextPage').disabled = trackOffset + currentTrackOptions.length >= trackTotal;
}

async function loadAudioPage(offset=0, autoRecommend=false) {
  browsingSearchResults = false;
  currentSearchQuery = '';
  trackLimit = Number($('pageSize').value);
  trackOffset = offset;
  $('prevPage').disabled = true;
  $('nextPage').disabled = true;
  showStatus('trackInfo', 'Loading valid audio tracks…');
  try {
    const response = await fetch(`/catalogue/audio-tracks?limit=${trackLimit}&offset=${trackOffset}`);
    const data = await response.json();
    if (!response.ok) throw new Error(safeError(data));
    trackTotal = data.total;
    populateTrackSelect(data.tracks);
    updatePager();
    if (autoRecommend && $('trackId').value) await getSimilar();
  } catch (error) {
    showStatus('trackInfo', `Could not load the track catalogue: ${error.message}`, 'error');
  }
}

async function loadSearchPage(offset=0) {
  if (!currentSearchQuery) return;
  browsingSearchResults = true;
  trackOffset = offset;
  trackLimit = Number($('pageSize').value);
  const limit = trackLimit;
  const response = await fetch(`/catalogue/audio-tracks/search?q=${encodeURIComponent(currentSearchQuery)}&limit=${limit}&offset=${trackOffset}`);
  const data = await response.json();
  if (!response.ok) throw new Error(safeError(data));
  trackTotal = data.total_matches;
  populateTrackSelect(data.tracks);
  updatePager();
  if (data.tracks.length) showStatus('trackInfo', `${data.total_matches.toLocaleString()} total match(es); showing ${trackOffset + 1}–${trackOffset + data.tracks.length}. Every result has a usable audio vector.`, 'ok');
  else showStatus('trackInfo', data.message || 'No valid audio tracks matched. Try a title or artist.', 'error');
}

async function searchTracks() {
  const query = $('trackSearch').value.trim();
  if (!query) {
    await loadAudioPage(0, false);
    showStatus('trackInfo', 'Showing the first page. Search by title, artist or exact track ID to narrow the list.');
    return;
  }
  $('searchButton').disabled = true;
  showStatus('trackInfo', 'Searching audio-eligible tracks…');
  try {
    currentSearchQuery = query;
    await loadSearchPage(0);
  } catch (error) {
    showStatus('trackInfo', error.message, 'error');
  } finally {
    $('searchButton').disabled = false;
  }
}

function renderRows(target, rows, mode) {
  if (!rows || !rows.length) {
    $(target).innerHTML = '<p class="note">No recommendations returned for these settings.</p>';
    return;
  }
  let heading, columns, body;
  if (mode === 'similar') {
    heading = 'Audio neighbours';
    columns = '<th>Track</th><th>Genre</th><th>Cosine</th><th>Similarity rank</th><th>Novelty</th><th>Popularity tier</th><th>Action</th>';
    body = rows.map(row => `
      <tr><td><span class="track-title">${escapeHtml(row.title)}</span><span class="track-sub">${escapeHtml(row.artist)} · ID ${row.track_id}</span></td>
      <td>${escapeHtml(row.genre_top)}</td>
      <td class="score">${Number(row.cosine_similarity).toFixed(3)}</td>
      <td><span class="score">${pct(row.similarity_percentile)}</span><div class="scorebar"><span style="width:${Math.max(0,Math.min(100,Number(row.similarity_percentile)*100))}%"></span></div></td>
      <td class="score">${Number(row.novelty_score).toFixed(3)}</td>
      <td><span class="tier">${escapeHtml(row.relative_popularity_tier)}</span></td>
      <td><button class="seed-btn" type="button" data-use-seed="${Number(row.track_id)}">Use as seed</button></td></tr>`).join('');
  } else {
    heading = 'Personalized picks';
    columns = '<th>Track</th><th>Genre</th><th>Method</th><th>CF percentile</th><th>Audio</th><th>Popularity tier</th><th>Action</th>';
    body = rows.map(row => `
      <tr><td><span class="track-title">${escapeHtml(row.title)}</span><span class="track-sub">${escapeHtml(row.artist)} · ID ${row.track_id}</span></td>
      <td>${escapeHtml(row.genre_top)}</td><td>${escapeHtml(row.method)}</td>
      <td><span class="score" title="Within-user CF ranking position; not a probability">${Number(row.cf_score_percentile).toFixed(3)}</span><span class="track-sub">${Number(row.cf_score_percentile_percent).toFixed(1)}th percentile</span><div class="scorebar"><span style="width:${Math.max(0,Math.min(100,Number(row.cf_score_percentile_percent)))}%"></span></div></td>
      <td>${row.audio_profile_used ? 'Used' : 'CF fallback'} · ${row.audio_available ? 'available' : 'unavailable'}</td>
      <td><span class="tier">${escapeHtml(row.relative_popularity_tier)}</span></td>
      <td>${row.audio_available ? `<button class="seed-btn" type="button" data-use-seed="${Number(row.track_id)}">Use as seed</button>` : '<span class="track-sub">No audio seed</span>'}</td></tr>`).join('');
  }
  $(target).innerHTML = `<div class="result-head"><h3>${heading}</h3><span class="result-count">${rows.length} tracks · ranked for these settings</span></div><div class="table-wrap"><table><thead><tr>${columns}</tr></thead><tbody>${body}</tbody></table></div>`;
}

async function getSimilar() {
  let id, topN;
  try {
    id = Number($('trackId').value);
    topN = validateTopN('topN');
    if (!Number.isInteger(id) || id <= 0 || !currentTrackOptions.some(track => track.track_id === id)) {
      throw new Error('Choose a track from the valid audio matches. Search by title, artist or ID if needed.');
    }
  } catch (error) {
    showStatus('similarStatus', error.message, 'error');
    return;
  }
  const exploration = Number($('exploration').value);
  $('similarButton').disabled = true;
  showStatus('similarStatus', 'Finding neighbours in the exact audio index…');
  $('similarResults').innerHTML = '';
  try {
    const response = await fetch(`/similar/${id}?top_n=${topN}&exploration=${exploration}`);
    const data = await response.json();
    if (!response.ok) throw new Error(safeError(data));
    showStatus('similarStatus', `Seed: ${data.query_track.title} — ${data.query_track.artist} · ${data.recommendation_count} results · ${data.exploration_interpretation}`, 'ok');
    renderRows('similarResults', data.similar_tracks, 'similar');
  } catch (error) {
    showStatus('similarStatus', error.message, 'error');
  } finally {
    $('similarButton').disabled = false;
  }
}

async function loadUsers() {
  const response = await fetch('/catalogue/users?limit=500&offset=0');
  const data = await response.json();
  if (!response.ok) throw new Error(safeError(data));
  $('userId').innerHTML = '';
  data.user_ids.forEach(userId => $('userId').add(new Option(userId, userId)));
  if (data.user_ids.includes('user_0001')) $('userId').value = 'user_0001';
  $('userCount').textContent = data.total.toLocaleString();
}

async function getUserRecommendations() {
  let topN;
  try { topN = validateTopN('userTopN'); }
  catch (error) { showStatus('userStatus', error.message, 'error'); return; }
  const body = {
    user_id: $('userId').value,
    top_n: topN,
    audio_weight: Number($('audioWeight').value),
    exploration: Number($('userExploration').value)
  };
  if (!body.user_id) { showStatus('userStatus', 'Select a synthetic user.', 'error'); return; }
  $('userButton').disabled = true;
  showStatus('userStatus', 'Building the selected synthetic-user ranking…');
  $('userResults').innerHTML = '';
  try {
    const response = await fetch('/recommend', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(safeError(data));
    showStatus('userStatus', `Returned ${data.recommendation_count} recommendations for ${data.user_id}. This is a synthetic-user demonstration.`, 'ok');
    renderRows('userResults', data.recommendations, 'user');
  } catch (error) {
    showStatus('userStatus', error.message, 'error');
  } finally {
    $('userButton').disabled = false;
  }
}

async function useAsSeed(trackId) {
  if (!Number.isInteger(trackId) || trackId <= 0) return;
  try {
    const response = await fetch(`/catalogue/tracks/${trackId}`);
    const data = await response.json();
    if (!response.ok) throw new Error(safeError(data));
    if (!data.audio_available) throw new Error(`Track ${trackId} has no usable audio vector and cannot be used as an audio seed.`);
    const existing = currentTrackOptions.some(item => Number(item.track_id) === trackId);
    if (!existing) {
      currentTrackOptions = [data, ...currentTrackOptions];
      $('trackId').add(new Option(`${data.track_id} · ${data.title} — ${data.artist}`, String(data.track_id)), 0);
    }
    $('trackId').value = String(trackId);
    updateTrackInfo();
    $('similarHeading').scrollIntoView({behavior: 'smooth', block: 'start'});
    await getSimilar();
  } catch (error) {
    showStatus('similarStatus', error.message, 'error');
  }
}

document.addEventListener('click', event => {
  const button = event.target.closest('[data-use-seed]');
  if (!button) return;
  const trackId = Number(button.dataset.useSeed);
  useAsSeed(trackId);
});

$('trackId').addEventListener('change', () => {
  const selected = currentTrackOptions.find(track => track.track_id === Number($('trackId').value));
  showStatus('trackInfo', selected ? `${selected.title} — ${selected.artist} · ${selected.genre_top} · ID ${selected.track_id}` : '');
});
$('searchButton').addEventListener('click', searchTracks);
$('trackSearch').addEventListener('keydown', event => { if (event.key === 'Enter') searchTracks(); });
$('clearSearchButton').addEventListener('click', async () => {
  $('trackSearch').value = '';
  currentSearchQuery = '';
  await loadAudioPage(0, false);
  $('trackSearch').focus();
});
$('prevPage').addEventListener('click', async () => {
  const previous = Math.max(0, trackOffset - trackLimit);
  if (browsingSearchResults) { try { await loadSearchPage(previous); } catch (error) { showStatus('trackInfo', error.message, 'error'); } }
  else await loadAudioPage(previous, false);
});
$('nextPage').addEventListener('click', async () => {
  const next = trackOffset + trackLimit;
  if (browsingSearchResults) { try { await loadSearchPage(next); } catch (error) { showStatus('trackInfo', error.message, 'error'); } }
  else await loadAudioPage(next, false);
});
$('pageSize').addEventListener('change', () => browsingSearchResults ? loadSearchPage(0).catch(error => showStatus('trackInfo', error.message, 'error')) : loadAudioPage(0, false));
$('similarButton').addEventListener('click', getSimilar);
$('userButton').addEventListener('click', getUserRecommendations);
$('exploration').addEventListener('input', updateExploreLabel);
$('audioWeight').addEventListener('input', updateAudioWeightLabel);
$('userExploration').addEventListener('input', updateUserExploreLabel);
document.querySelectorAll('.preset').forEach(button => button.addEventListener('click', () => setExplore(button.dataset.value)));

async function initializeApp() {
  try {
    const healthResponse = await fetch('/health');
    const health = await healthResponse.json();
    if (!healthResponse.ok || !health.artifacts_loaded) throw new Error(health.error || 'Saved recommendation artifacts did not load.');
    $('audioCount').textContent = health.audio_index_tracks.toLocaleString();
    $('catalogueCount').textContent = health.metadata_tracks.toLocaleString();
    $('userCount').textContent = health.synthetic_users.toLocaleString();
    $('datasetTag').textContent = `FMA SMALL · ${health.audio_index_tracks.toLocaleString()} AUDIO TRACKS`;
    showStatus('health', 'Ready · models and audio index loaded.', 'ok');
    await Promise.all([loadUsers(), loadAudioPage(0, false)]);
    // Generate one useful result immediately, using the first ID returned from FAISS.
    if ($('trackId').value) await getSimilar();
  } catch (error) {
    showStatus('health', `Application could not initialize: ${error.message}`, 'error');
  }
}

updateExploreLabel();
updateAudioWeightLabel();
updateUserExploreLabel();
initializeApp();
</script>
</body>
</html>'''
    page = page.replace(
        'id="exploration" type="range" min="0" max="1" step="0.05" value="0.25"',
        f'id="exploration" type="range" min="0" max="1" step="0.05" value="{DEFAULT_EXPLORATION:.2f}"',
    )
    page = page.replace(
        'id="audioWeight" type="range" min="0" max="1" step="0.05" value="0.5"',
        f'id="audioWeight" type="range" min="0" max="1" step="0.05" value="{DEFAULT_AUDIO_WEIGHT:.2f}"',
    )
    page = page.replace(
        'id="userExploration" type="range" min="0" max="1" step="0.05" value="0.2"',
        f'id="userExploration" type="range" min="0" max="1" step="0.05" value="{DEFAULT_EXPLORATION:.2f}"',
    )
    return HTMLResponse(page)
