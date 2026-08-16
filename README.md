# lol-helper

A League of Legends champion recommendation system. It aggregates ranked match data into per-champion, per-role, and per-user feature sets, clusters champions by playstyle, and uses an LLM to generate semantic tags/descriptions for those clusters. A Streamlit app then recommends champions to a player through three methodologies: collaborative filtering, mathematical optimization (counter-picks / cluster similarity), and natural-language exploration.

## Architecture

```
Riot API                                                     AWS Bedrock (LLM)
   │                                                                │
   ▼                                                                ▼
data_collection/  ──►  data_processing/  ──►  clustering/  ──►  llm_integration/
 (scrape matches)      (PySpark/pandas          (KMeans per        (semantic tags,
                        aggregation on           role, residual     recommendation
                        SageMaker)               vectors)           logic)
                              │                                     │
                              ▼                                     ▼
                          S3 (parquet/csv, partitioned by patch) ◄──┘
                                          │
                                          ▼
                              front_end/streamlit_script.py
                              (RecommenderWizard UI)
```

## Pipeline

1. **Collection** (`data_collection/`) — pulls ranked ladder summoners, PUUIDs, match IDs, and match details from the Riot API for a fixed patch window. Uses batch processing with checkpoints to handle long duration data collection.
2. **Aggregation** (`data_processing/`) — computes per-champion-per-role and per-user-per-champion-per-role statistics (win rates, item usage, combat stats) via PySpark on AWS SageMaker, with a pandas fallback for on-demand single-user aggregation.
3. **Clustering** (`clustering/`) — standardizes features and runs KMeans per role (TOP/JUNGLE/MIDDLE/BOTTOM/UTILITY), producing cluster assignments and each champion's residual vector (deviation from its cluster centroid).
4. **Semantic tagging** (`llm_integration/`) — sends residual strengths/weaknesses to AWS Bedrock to generate human-readable tags and descriptions per champion and per cluster.
5. **Storage** — all processed artifacts live in S3 as parquet/CSV, partitioned by patch (e.g. `clusters/patch_15_6/{role}_clusters_df.parquet`).
6. **Recommendation** (`llm_integration/`, `rec_sys/`) — serves recommendations via three methods:
   - **Collaborative filtering** — cosine similarity between a user's feature vector and other players'.
   - **Mathematical optimization** — cosine distance over win-rate matchup matrices (counter-picks) or champion feature vectors (in/out-of-cluster similarity).
   - **Natural language exploration** — nearest-to-centroid residual distance for "most representative" champions, or LLM-scored semantic similarity between tags/descriptions.
7. **UI** (`front_end/`) — a Streamlit wizard (`RecommenderWizard`) walks the user through role selection, optional personal match data, and recommendation method.

## Project structure

| Path | Purpose |
|---|---|
| `data_collection/` | Riot API scraper for summoners, matches, and match details |
| `data_processing/` | Aggregation pipeline (SageMaker PySpark jobs + pandas fallback), item metadata/tags |
| `clustering/` | Per-role KMeans clustering and residual computation |
| `llm_integration/` | Recommender state machine, Bedrock LLM tagging, recommendation math |
| `rec_sys/` | Standalone CLI recommender (`recommend_cli.py`) and data access layer |
| `front_end/` | Streamlit app entry point |
| `web_app/` | In-progress Flask/React rewrite (full implementation on the `convert-to-typescript` branch) |
| `misc/` | One-off utilities (e.g. camelCase → snake_case key renaming) |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

> `requirements.txt` covers the local data-science stack (pandas, numpy, scikit-learn, scipy). Running the full pipeline also requires `boto3`, `streamlit`, and `pyspark`, which aren't yet pinned in the root file — install as needed per component.

### Configuration

Create a `.env` file in the project root (gitignored):

| Variable | Used for |
|---|---|
| `RIOT_API_KEY` | Riot API access for data collection |
| `AWS_KEY`, `AWS_SECRET`, `AWS_REGION` / `REGION` | AWS credentials for S3 and Bedrock |
| `BUCKET`, `PROCESSED_DATA_FOLDER`, `PATCH` | S3 location and patch of processed data |
| `PROFILE_ARN` | Bedrock inference-profile ARN for semantic tagging |
| `CHATBOT_LLM_ID` | Bedrock model ID used by the recommender wizard |

## Usage

```bash
# Launch the recommender UI
streamlit run front_end/streamlit_script.py

# Or use the CLI recommender directly
python rec_sys/recommend_cli.py
```

## Data

Processed data (aggregated stats, clusters, semantic tags, counter-stats) is stored in S3, partitioned by patch. A small local sample of raw collected data is checked into `data_collection/` (`match_ids_small.csv`, `summoner_and_puuids.csv`) for reference/testing without live API access.

## Status

- No automated test suite yet; `rec_sys/smoke_test.py` is a manual end-to-end smoke check.
- `web_app/` (Flask + React/TypeScript) is a work-in-progress replacement for the Streamlit UI, developed on the `convert-to-typescript` branch.
- Early LangGraph-based chatbot prototypes were explored and deprecated in favor of the current wizard-based flow.
- KMeans parameters decided through trial and error + logical evaluation of output in the "clustering_2.ipynb" notebook, other files in that directory are mostly prior attempts

### Potential areas to improve
1. Greatest need is on the API limitations side, current sample tooks 1 week long run to obtain, this is on 100 matches per summoner for a single patch of high elo plus apex divisions
2. Clustering parameter selection process should be revisited and made more systematic
3. Frontend serves its purpose but longer term can be redone with React 
