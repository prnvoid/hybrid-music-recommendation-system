# Hybrid Music Recommendation & Discovery System

A research-oriented music recommendation prototype built on the [Free Music Archive (FMA)](https://github.com/mdeff/fma) dataset. It combines direct audio-feature extraction, exact vector retrieval, synthetic-feedback collaborative filtering, and user-controlled novelty to study the trade-off between recommendation relevance and music discovery.

**Research areas:** Music Information Retrieval · Recommender Systems · Hybrid Ranking · Item Cold Start · Long-Tail Exposure · User-Controlled Exploration

> **Current implementation:** A working research prototype with direct audio-feature extraction, exact vector retrieval, validation-guided collaborative ranking, user-controlled exploration, and a local FastAPI interface. The current interaction experiments use a controlled synthetic-feedback dataset; real-listener evaluation is a planned next research stage.

## At a glance

| Component | Current implementation |
|---|---|
| Dataset | FMA Small; 8,000 metadata tracks across 8 top-level genres |
| Audio representation | 7,997 usable direct-Librosa feature vectors; 45 dimensions each |
| User-feedback data | 500 simulated users; 14,993 synthetic interactions |
| Collaborative model | TruncatedSVD; 20 factors selected through inner validation |
| Audio retrieval | FAISS `IndexFlatIP`; exact search over L2-normalized vectors |
| Hybrid ranking | Percentile rank fusion, metadata-derived popularity novelty, CF-only fallback for tracks without audio |
| Interface | Local FastAPI application with browser-based Music Discovery UI |

## Why this project?

Collaborative filtering can learn useful preference patterns from interaction histories, but tracks with little or no interaction data can be difficult to recommend. Audio content provides a second signal that can help retrieve acoustically related tracks independently of a track's listening history.

This project investigates how those signals can be combined, how recommendations change when novelty is introduced, and how users can control the balance between familiarity and discovery. It treats relevance and discovery as separate evaluation dimensions rather than assuming that a more diverse list is automatically a better one.

## Why Long-Tail Music Matters

Music is more than a form of entertainment or a collection of listening preferences. It can be a medium through which people explore identity, express emotions, connect with communities, and encounter cultural perspectives beyond their immediate environment.

Musical preferences are often intertwined with personal identity and self-expression. The genres, sounds and artistic movements people gravitate towards can reflect aspects of their experiences, values and evolving sense of self. Music also serves an emotional purpose: listeners use it to regulate moods, revisit memories, process difficult experiences and engage with feelings that may be difficult to articulate through language.

The cultural significance of music extends beyond its most commercially visible forms. Independent artists, regional scenes, underground movements and niche genres often represent distinctive aesthetics, histories and communities. Styles that receive limited mainstream exposure can still hold considerable artistic, cultural and personal meaning for the audiences who discover them. Their popularity is not necessarily a measure of their relevance or value.

This makes the long-tail problem particularly interesting in music recommendation. When recommendation systems repeatedly favour already popular artists and tracks, listeners may encounter a narrower representation of the musical landscape, while less-exposed creators and specialised genres receive fewer opportunities to reach relevant audiences. Discovery, therefore, is not simply about recommending something unfamiliar; it is also about creating pathways between listeners and music they might otherwise never encounter.

This project is motivated by the possibility of building recommendation systems that support more than the prediction of existing listening behaviour. It explores how musical similarity, personalised preference modelling and user-controlled exploration might help listeners move beyond familiar patterns while retaining a meaningful connection to their tastes.

**The broader objective is to investigate music recommendation as a tool for cultural discovery, personal exploration and access to a wider range of musical expression.**

## Dataset and experimental data

The project uses the [`fma_small`](https://github.com/mdeff/fma) subset. The full FMA metadata collection contains 106,574 tracks; the working FMA Small catalogue contains 8,000 tracks and 8 top-level genres.

### Current data snapshot

| Characteristic | Value |
|---|---:|
| FMA Small metadata catalogue | 8,000 tracks |
| Usable direct-Librosa audio vectors | 7,997 × 45 |
| Audio feature coverage | 99.9625% |
| Top-level genres | 8 |
| Simulated users | 500 |
| Synthetic user-track interactions | 14,993 |
| Tracks represented in synthetic interaction history | 6,605 |
| Phase 1 user-item matrix | 500 × 6,605; 99.55% sparse |
| Item-cold tracks in the synthetic history | 1,395 |

Three source MP3 files (FMA track IDs `99134`, `108925`, and `133297`) are present in the metadata catalogue but cannot be decoded by the extraction pipeline. They are explicitly recorded as audio-unavailable; no artificial audio vectors are generated for them. They remain in the metadata and collaborative-filtering catalogue, and the API/recommender uses a CF-only fallback when an item has no audio vector.

All 14,993 user-track interactions are simulated using a genre-preference procedure. They are useful for controlled pipeline development and evaluation, but they do **not** represent observed listening behaviour or establish real-user recommendation quality.

The project uses relative popularity tiers within FMA Small. The current split is 1,600 low-, 4,799 mid-, and 1,601 high-popularity tracks. **No FMA Small tracks fall below the absolute threshold of 100 recorded listens**, so “low popularity” in this project must not be interpreted as “fewer than 100 listens.” The full FMA metadata does contain tracks below that threshold, but they are not present in this FMA Small working subset. EchoNest descriptors are available for 1,294 FMA Small tracks (16.2% coverage) and are not used in the main 45-dimensional audio representation.

## System pipeline

### 1. Data preparation and synthetic interaction generation

The Phase 1 notebook loads and validates FMA metadata, builds the 8,000-track working catalogue, creates relative-popularity metadata, and generates synthetic user histories. It records explicit exclusions for the three unavailable audio files and saves a Phase 1 manifest alongside the processed artifacts.

### 2. Direct audio-feature extraction

Audio features are extracted from the FMA Small MP3 files using **Librosa 0.11.0**. Each usable track is represented by 45 dimensions:

| Feature family | Dimensions |
|---|---:|
| MFCC | 20 |
| Chroma CENS | 12 |
| Spectral contrast | 7 |
| Tonnetz | 6 |
| **Total** | **45** |

Each feature family is standardized independently, scaled to balance its contribution, concatenated, and L2-normalized. The notebook includes checkpointing and a reproducibility spot-check: 25 sampled tracks were re-extracted with a reported maximum absolute difference of 0.

### 3. Exact audio retrieval with FAISS

The audio retrieval index contains 7,997 eligible tracks. It uses FAISS `IndexFlatIP` over L2-normalized 45-dimensional vectors. For these normalized vectors, inner product is equivalent to cosine similarity. `IndexFlatIP` performs **exact exhaustive search**; it is not an approximate-nearest-neighbour index.

The ordered track-ID array is persisted separately so that FAISS result positions can be mapped back to FMA track IDs.

### 4. Collaborative filtering and validation-based rank selection

The synthetic user-item data is split per user into 12,005 outer-training interactions and 2,988 held-out interactions. A second 2,413-interaction validation split is carved out of the outer-training partition. The outer test is kept out of SVD-rank, audio-weight, and discovery-setting selection.

TruncatedSVD rank candidates are `[20, 35, 50, 65, 80]`. The current notebook selects **20 factors** using CF-only inner-validation NDCG@10. Audio-weight candidates are then evaluated at that selected rank, with separate relevance-oriented and discovery-constrained selection criteria. For this run, the validation procedure retains an audio weight of `0.0` and a default exploration value of `0.0`; a separate `0.20` exploration setting is also evaluated to examine how stronger novelty emphasis changes the recommendation profile.

### 5. Hybrid ranking and cold-start handling

The recommendation pipeline supports:

1. Audio-similar candidate retrieval for a valid audio-indexed seed track.
2. Personalized collaborative-filtering scores for synthetic users.
3. Percentile-based ranking fusion between CF and audio-profile scores.
4. A metadata-derived novelty component based on relative popularity.
5. CF-only fallback for catalogue items without usable audio vectors.

The browser interface exposes similarity-versus-exploration and personalized recommendation controls. Ranking scores are relative ranking values, not probabilities that a listener will like a track.

### 6. User-factor analysis and API

The Phase 3 notebook performs KMeans-based analysis of SVD user factors and validates the saved Phase 1/2 artifacts. The Phase 3/4 notebook output records 18 static release checks as passing, including catalogue alignment, FAISS/index alignment, listened-track exclusion, finite recommendation scores, cluster coverage, manifest configuration, and API source/route checks. Static notebook checks do not replace an HTTP runtime test.

The FastAPI application provides a local browser interface, health and catalogue endpoints, CSV exports, similar-track retrieval, and personalized recommendations. It loads saved artifacts from `data/processed/`; it does not depend on an active notebook kernel.

## Evaluation results

The project reports audio-retrieval and synthetic-interaction evaluation separately. These numbers answer different questions and should not be combined into a single claim of recommendation quality.

### Audio-retrieval holdout

The audio evaluation uses 6,397 reference tracks and 1,600 held-out query tracks. Reference and query track IDs do not overlap, and feature-family scalers are fitted on the reference tracks only. Top-level genre agreement is used as a broad-label proxy, **not** as ground-truth musical similarity.

| Metric | Result |
|---|---:|
| Genre Precision@10 proxy | 30.36% |
| Random expected genre precision | 12.50% |
| Lift over random expectation | 2.429× |
| Reference-catalogue retrieval coverage | 78.99% |
| Mean intra-list diversity | 0.3723 |
| Maximum FAISS vs. NumPy exact-score difference | 0.0 |

The result shows genre-label coherence above the random expectation in this split. It does not establish that listeners perceive the retrieved tracks as musically similar.

### Held-out synthetic-interaction evaluation

The outer test contains 2,988 held-out synthetic interactions across 500 users. Metrics are reported at top 10. The validation procedure selected 20 SVD factors and an audio weight of `0.0` for the primary configuration. A fixed-weight reference and a separate exploration setting are included to make the relevance–discovery trade-off visible under alternative ranking choices.

| Method | Precision@10 | Recall@10 | NDCG@10 | Catalogue coverage |
|---|---:|---:|---:|---:|
| Collaborative SVD baseline | 0.00240 | 0.004041 | 0.003592 | 6.06% |
| Validation-selected rank fusion (audio weight 0.0) | 0.00240 | 0.004041 | 0.003592 | 6.06% |
| Fixed 0.50 audio-weight reference | 0.00260 | 0.005125 | 0.004540 | 17.79% |
| Exploration comparison (exploration 0.20) | 0.00160 | 0.003186 | 0.002656 | 3.13% |
| Expected random baseline | 0.00075 | 0.001254 | 0.001011 | — |

The validation-selected configuration is retained as the primary result because rank and weight selection were completed on the inner validation partition, while the outer test remained untouched. The fixed 0.50 reference provides a useful comparison: in this particular split it returns stronger relevance metrics and broader catalogue coverage. The exploration 0.20 setting shifts the top-10 lists toward the relative low-popularity tier (99.84% in this run), illustrating how a stronger novelty preference changes the balance of the results. These are preliminary measurements from one held-out synthetic-interaction split; repeated-split analysis is the next step for assessing how consistently the patterns hold.

The collaborative-filtering metrics measure recovery of held-out **synthetic** interactions. They are useful for controlled comparisons during development; evaluation with real listening histories and human feedback remains future work.

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy, SciPy |
| Audio analysis | Librosa 0.11.0, SoundFile |
| Machine learning | Scikit-learn, TruncatedSVD, KMeans |
| Vector retrieval | FAISS `IndexFlatIP` |
| Ranking | Cosine similarity, percentile rank fusion, metadata-based novelty |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | FastAPI TestClient / HTTP smoke test |
| Development | Jupyter Notebook, VS Code, Git, GitHub |

## Repository structure

```text
.
├── api/
│   ├── __init__.py
│   └── main.py
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 3_collaborative_filtering.ipynb
├── requirements-api.txt
├── smoke_test.py
├── utils.py
├── README.md
├── .gitignore
├── obscure track percentage.png
├── track popularity distr.png
└── user interaction matrix.png
```

The FMA audio, raw metadata archives, processed CSVs, feature arrays, FAISS index, and fitted model artifacts are not stored in Git. They must be downloaded or regenerated locally. The `.gitignore` excludes the large data and generated model files.

## Setup

### 1. Get the dataset

Download the official FMA metadata and FMA Small audio subset from the [FMA dataset repository](https://github.com/mdeff/fma) and extract them into the expected `data/` layout. The audio archive requires several gigabytes of storage. Install FFmpeg and make it available on `PATH` if your environment needs it for MP3 decoding.

The notebooks use a configurable `PROJECT_ROOT`. Set that path in the notebook configuration cells to the directory that contains the `data/` folder (and the generated `reports/` directory).

### 2. Install notebook dependencies

Create and activate a Python virtual environment, then install the notebook stack. For example:

```bash
python -m venv .venv

# Windows Command Prompt
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

python -m pip install numpy pandas scipy scikit-learn joblib matplotlib seaborn librosa==0.11.0 soundfile faiss-cpu==1.16.0 jupyter ipykernel
```

Run the notebooks in order:

1. `notebooks/01_dataset_exploration.ipynb` — Phase 1 data foundation, feature extraction, audio retrieval, and Phase 2 validation/evaluation artifacts.
2. `notebooks/3_collaborative_filtering.ipynb` — Phase 3 user-factor analysis and Phase 3/4 artifact and API alignment checks.

Complete the relevant notebook cells to create the processed files and manifests before starting the API.

### 3. Install API dependencies

The repository's `requirements-api.txt` is specifically for the FastAPI application and its runtime dependencies:

```bash
python -m pip install -r requirements-api.txt
```

It pins `faiss-cpu==1.16.0` to match the current notebook/API configuration.

### 4. Point the API to your processed data

The API expects a directory structure containing `data/processed/`. Set `MUSIC_RECOMMENDER_ROOT` to the **parent directory that contains `data/`**, not to the `api/` folder. This same variable is used by the smoke test.

Windows Command Prompt example (replace the path with your own data root):

```cmd
set "MUSIC_RECOMMENDER_ROOT=C:\path\to\your\project-data-root"
```

Linux / macOS example:

```bash
export MUSIC_RECOMMENDER_ROOT="/path/to/your/project-data-root"
```

The API source has a Windows development-path fallback, so setting this variable is recommended when running from another machine or a different folder layout.

### 5. Run the HTTP smoke test

After the dataset and processed Phase 1/2 artifacts are present and the environment variable is set, run:

```bash
python smoke_test.py
```

The smoke test uses FastAPI's `TestClient` and does not require starting a separate Uvicorn process. It checks health/artifact loading, the homepage, catalogue and search endpoints, CSV exports, track/user details, recommendation behaviour, FAISS similar-track retrieval, and error handling. A successful Python syntax check alone is not a substitute for this runtime test.

### 6. Start the local API and browser interface

From the repository root:

```bash
python -m uvicorn api.main:app --reload
```

Open:

- Music Discovery interface: <http://127.0.0.1:8000/>
- API health: <http://127.0.0.1:8000/health>
- Interactive API documentation: <http://127.0.0.1:8000/docs>

## Useful API routes

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Runtime and loaded-artifact status |
| `GET` | `/catalogue/summary` | Catalogue and model summary |
| `GET` | `/catalogue/tracks` | Browse metadata catalogue |
| `GET` | `/catalogue/audio-tracks` | Browse audio-indexed tracks |
| `GET` | `/catalogue/tracks/search` | Search the metadata catalogue |
| `GET` | `/catalogue/audio-tracks/search` | Search audio-eligible tracks |
| `GET` | `/catalogue/users` | Browse synthetic users |
| `POST` | `/recommend` | Personalized synthetic-user recommendations |
| `GET` | `/similar/{track_id}` | Exact audio-similarity retrieval |

The API also exposes track/user detail routes and CSV exports for users, metadata tracks, and audio-indexed tracks.

## Roadmap

- [x] Phase 1 — FMA catalogue preparation, metadata validation, synthetic interaction generation, and direct audio-feature extraction.
- [x] Phase 2 — Family-balanced 45-D audio representation, exact FAISS retrieval, nested validation, and preliminary held-out evaluation.
- [x] Phase 3 — TruncatedSVD collaborative filtering and user-factor clustering.
- [x] Phase 4 — Saved-artifact validation and local FastAPI/browser-interface integration.
- [x] Hybrid ranking, relative-popularity novelty controls, and unavailable-audio fallback.
- [x] Repeated-seed and repeated-split robustness evaluation of the current selected configuration.
- [ ] More complete cold-start and long-tail exposure analysis.
- [ ] Human-centered listening study with real participants.
- [ ] Public deployment and deployment-level monitoring.

## Next research steps

The current prototype establishes a reproducible pipeline for comparing audio retrieval, collaborative ranking, and discovery-oriented ranking choices. The next stage will extend the evaluation along several complementary dimensions:

1. **Robustness:** repeat the held-out experiments across additional seeds and splits, and report variability alongside point estimates.
2. **Real listening behaviour:** evaluate with a suitable real interaction dataset or a small human-centered listening study.
3. **Perceptual relevance:** complement genre-label agreement with listening-based judgments of musical similarity.
4. **Long-tail exposure:** extend popularity analysis beyond relative tiers within FMA Small, while keeping subset-relative and absolute popularity definitions distinct.
5. **Discovery controls:** investigate how user-selected exploration settings affect relevance, catalogue coverage, and perceived usefulness.
6. **Deployment:** package the locally generated artifacts and API for a reproducible hosted demonstration once the runtime and infrastructure requirements are addressed.

These directions build on the current working implementation and provide a path from controlled experiments toward more robust, listener-centered evaluation.

---

**Author:** Pranav R Kumar  
**Project:** Integrated M.Tech AI/ML research prototype · 2026–present
