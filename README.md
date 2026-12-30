# Titanic Survival Prediction – Data Cleaning Studio

A deployment-grade web application implementing the data-science course assignments and **Mini Project 1 ("Titanic Survival Prediction – Data Cleaning Project")** from the authoritative specification screenshot (`Screenshot 2026-12-30 095140.png`).

---

## 1. Specification Mapping

| Requirement (Image / Spec) | Implementation |
| --- | --- |
| Load dataset with Pandas & summarize with `.info()`, `.describe()` | Built-in Kaggle `Titanic-Dataset.csv` loader **and** custom CSV upload; renders verbatim `df.info()` output plus numeric & categorical `df.describe()` tables for both raw and cleaned data |
| Detect & report missing data | Per-column missing counts, dtypes, percentages, and visual severity bars before and after cleaning |
| Handle missing data using mean/median imputation | Selectable **`median`** (default) or **`mean`** imputation for numeric `Age` (and `Fare` if present); mode imputation for categorical `Embarked` (and missing `Sex`); configurable handling for sparse `Cabin` |
| Encode categorical variables using `LabelEncoder` & `OneHotEncoder` | `sklearn.preprocessing.LabelEncoder` encodes `Sex` into `Sex_encoded` (`female -> 0`, `male -> 1`); `sklearn.preprocessing.OneHotEncoder` expands `Embarked` into `Embarked_C`, `Embarked_Q`, `Embarked_S` |
| Visualize age distribution (Matplotlib / Seaborn) | Thread-safe headless (`Agg`) Matplotlib + Seaborn 2-panel PNG chart: raw vs. imputed `Age` histogram + KDE with fill-value marker, paired with survival breakdown (when `Survived` is present) or raw vs. imputed boxplot |
| Export cleaned dataset as a new CSV | One-click streaming download (`GET /download`) producing `<dataset>_cleaned.csv` without an index column |
| Pure, testable data-cleaning module | Isolated in [`app/cleaning.py`](app/cleaning.py) with zero FastAPI/web imports |
| Production deployment artifacts | Pinned `requirements.txt`, slim non-root `Dockerfile`, `.dockerignore`, `.env.example`, `/health` endpoint, structured logging, input validation, and `uvicorn` production server |

---

## 2. Design Decisions & Assumptions

Where the assignment screenshot is silent or ambiguous, the following conventional production choices were made:

1. **Web Framework & Server (`FastAPI` + `Jinja2` + `uvicorn`)**:
   Server-rendered Jinja2 templates keep the UI lightweight with zero frontend build step, while FastAPI provides typed request handling, OpenAPI docs at `/docs`, native `TestClient` testing, and `uvicorn` runs identically on Windows, Linux, and Docker.
2. **Column Naming (`Embarked` / `Fare`)**:
   The prompt mentioned `"Embed"/"Fare"`. Per the authoritative screenshot and the Kaggle Titanic schema, this is implemented for **`Embarked`** and **`Fare`**.
3. **Imputation Defaults**:
   - `Age` and `Fare`: default to **`median`** (robust to right-skewed distributions in Titanic data: Age median `28.0` vs. mean `29.70`; Fare median `14.45` vs. mean `32.20`), switchable to **`mean`** in the UI or via query/form parameter.
   - `Embarked` (2 missing in the bundled dataset) and any missing `Sex` in custom uploads: imputed with the **mode** (most frequent value, e.g., `'S'` for `Embarked`), since mean and median are undefined for categorical strings.
   - `Cabin` (687 / 891 missing = 77.1%): selectable between **`drop`** (default so the exported dataset has zero missing values), **`fill_unknown`** (fills missing values with `"Unknown"` and adds binary indicator `HasCabin`), and **`keep`**.
4. **Encoding Retention (`drop_originals`)**:
   By default (`drop_originals=false`), original `Sex` and `Embarked` columns are kept alongside `Sex_encoded` and `Embarked_*` so learners can verify every mapping side by side. A checkbox (`Drop original raw Sex and Embarked columns`) exports strictly encoded features for ML training.
5. **Custom Dataset Flexibility (`Survived` & `Fare`)**:
   Required columns are `Age`, `Sex`, and `Embarked`. `Fare`, `Cabin`, and `Survived` are handled gracefully when present or absent so both Kaggle `train.csv` and `test.csv` work seamlessly.
6. **Multi-Worker Session Storage (No Database Required)**:
   Uploaded CSVs are validated first and stored under a random 32-hex UUID inside `UPLOAD_DIR` with automatic TTL cleanup (`SESSION_TTL_SECONDS`). The `/download` and `/chart` endpoints recompute deterministically from `(dataset_id, strategy, cabin_strategy, drop_originals)`. This avoids in-memory process state and works cleanly across multiple `uvicorn` workers sharing the same filesystem.
7. **Thread-Safe Plotting**:
   Uses Matplotlib's object-oriented `Figure` + `FigureCanvasAgg` API with explicit Seaborn `ax=...` arguments instead of the global `pyplot` state machine, preventing cross-request contamination under concurrent requests.
8. **Input Validation & Security**:
   - Only `.csv` extensions and non-binary text MIME types are accepted.
   - Uploads are streamed in chunks and rejected with HTTP `413` once `MAX_UPLOAD_MB` is exceeded.
   - Binary payloads (null-byte sniff), empty files, malformed CSVs, missing required columns, non-numeric `Age`/`Fare`, and all-null `Age` return clear HTTP `400` messages without exposing tracebacks.
   - Strict regex validation (`^[0-9a-f]{32}$` or `"sample"`) and resolved path containment prevent path traversal.
   - Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: same-origin`.

---

## 3. Project Structure

```text
titanic_Assignment/
├── Titanic-Dataset.csv        # Bundled Kaggle Titanic training dataset (891 rows, 12 cols)
├── app/
│   ├── __init__.py            # Package metadata & version
│   ├── config.py              # Environment-backed Settings dataclass
│   ├── logging_config.py      # Structured stdout logging configuration
│   ├── cleaning.py            # Pure Pandas/NumPy/scikit-learn/Matplotlib/Seaborn module
│   ├── main.py                # FastAPI routes, validation, middleware, error handlers
│   ├── templates/
│   │   ├── base.html          # Shared responsive layout
│   │   ├── index.html         # Interactive cleaning dashboard
│   │   └── error.html         # Friendly error page
│   └── static/
│       └── styles.css         # Modern, dependency-free CSS theme
├── tests/
│   ├── __init__.py
│   ├── test_cleaning.py       # Unit tests for pure cleaning logic
│   └── test_app.py            # End-to-end FastAPI TestClient route & validation tests
├── requirements.txt           # Pinned production dependencies
├── requirements-dev.txt       # Pinned test dependencies (pytest, httpx)
├── pyproject.toml             # Pytest configuration
├── Dockerfile                 # Slim Python 3.12 non-root container image
├── .dockerignore              # Container build exclusions
├── .env.example               # Example environment configuration
└── README.md                  # This documentation
```

---

## 4. Local Setup & Running

### Prerequisites
- Python **3.12+** (tested on Python 3.12.8)

### Installation

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt
cp .env.example .env   # Windows PowerShell: Copy-Item .env.example .env
```

### Run with Uvicorn (Production ASGI Server)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open:
- App UI: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/health`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

### Run the Test Suite

```bash
pytest
```

---

## 5. Running with Docker

### Build the Image

```bash
docker build -t titanic-cleaner:latest .
```

### Run the Container

```bash
docker run --rm -p 8000:8000 --env-file .env.example titanic-cleaner:latest
```

Verify health:

```bash
curl http://127.0.0.1:8000/health
```

> **Note:** For production multi-replica deployments (more than one container behind a load balancer), either enable sticky sessions for uploaded datasets or swap `UPLOAD_DIR` for shared object storage (e.g., S3 / GCS) so all replicas can access uploaded files by `dataset_id`.

---

## 6. Configuration Reference

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `production` | Environment label exposed in logs and `/health` |
| `LOG_LEVEL` | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `HOST` | `0.0.0.0` | Interface bound by `uvicorn` |
| `PORT` | `8000` | HTTP port bound by `uvicorn` |
| `MAX_UPLOAD_MB` | `5` | Maximum accepted CSV upload size in megabytes |
| `SESSION_TTL_SECONDS` | `3600` | Expiration window for temporary uploaded CSVs |
| `UPLOAD_DIR` | `.runtime_uploads` (Docker: `/tmp/titanic_uploads`) | Directory storing validated uploaded CSV files |
| `DEFAULT_DATASET_PATH` | `Titanic-Dataset.csv` (Docker: `/app/Titanic-Dataset.csv`) | Path to the built-in Kaggle Titanic CSV |

---

## 7. Deployment Notes

This image is ready to deploy on any container platform:
- **Render / Railway / Fly.io**: Point the service at the repository `Dockerfile`, expose port `8000`, set health check path to `/health`, and configure env vars as needed.
- **Google Cloud Run**:
  ```bash
  gcloud run deploy titanic-cleaner --source . --port 8000 --allow-unauthenticated
  ```
- **Reverse Proxy / TLS**: Terminate HTTPS at your load balancer or reverse proxy (Nginx, Caddy, Traefik, or platform ingress) and forward HTTP traffic to port `8000`.

### Deploy on Vercel

This repository includes [`api/index.py`](api/index.py) and [`vercel.json`](vercel.json) so Vercel can deploy FastAPI directly:

1. Import the GitHub repository in Vercel and keep the default root directory (`.`).
2. Add optional environment variables (`APP_ENV=production`, `LOG_LEVEL=INFO`). On Vercel, `UPLOAD_DIR` automatically defaults to `/tmp/titanic_uploads`, `MPLCONFIGDIR` to `/tmp/matplotlib`, and `MAX_UPLOAD_MB` to `4` (below Vercel's 4.5 MB payload limit).
3. If the Python bundle exceeds 500 MB with scientific wheels, add `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` in Vercel Project Settings → Environment Variables and redeploy.

> **Serverless caveat:** Vercel's `/tmp` directory is ephemeral per warm instance. For guaranteed multi-instance persistence of user-uploaded CSVs (beyond the built-in Kaggle Titanic dataset), deploy the `Dockerfile` to a persistent container host or back uploads with external object storage (e.g., S3 / Vercel Blob).

