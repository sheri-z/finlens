# Deployment

The API can run in a container on a cloud host. The container image holds the API, its
dependencies and the knowledge base. It does not hold any key.

**Status:** deployed on Google Cloud Run in region `asia-east1`. The project ID and the service
URL are not published here; `gcloud run deploy` prints the URL. The image was built by Cloud Build from the
`Dockerfile`, so Docker is not needed on this computer. The service needs the `X-API-Key` header
for everything except `/health`.

Checked on the deployed service `finlens` (Milvus Lite inside the image, 2 GiB): `/health` and `/ready`
return 200 (100 companies, 100 reports in the vector database), `/companies` returns 401 without the key or
with a wrong one and 200 with it, `POST /reload?parse=true` returns 501 (no Docling in the image), and
the RWE total assets question was answered from page 61 in 15.6 s (35,035 tokens, $0.0062), cold start
included. The log lines of that request reach Cloud Logging with their level (`severity`).

A mistake found on the first deployment: `.gcloudignore` follows gitignore rules, so its line `data`
also dropped every folder named `data` inside `milvus.db`, where Milvus keeps the vectors. The service
started and `/ready` passed, but every search returned nothing. The patterns now start with `/`, and
`/ready` runs a real search, so it fails with 503 when the vectors are missing.

The service that ran the older code (`rag-demo`) was deleted after this one was checked.

## What the image contains

| Part | Size | Why |
|---|---|---|
| Python dependencies without Docling, torch and RAGAS | 145 MB (the full environment is 1.5 GB) | The API never imports them. Checked by blocking those packages and importing `finlens.main` |
| Knowledge base: `milvus.db/` (vectors), `indexes/*.chunks.json` (chunk text), `pages_clean/`, `metadata.json` | 463 MB for 100 reports | What retrieval reads at run time |
| Not included: PDFs, `parsed/`, `pages/` | 1.3 GB | Only needed to build the knowledge base |

The split uses dependency groups in `pyproject.toml`: `build` (Docling) and `eval` (RAGAS).
Locally they are installed by default (`default-groups`). The image uses `--no-default-groups`.

## Build and run

```bash
scripts/package_kb.sh                    # copies the run-time files to deploy/kb
docker build -t finlens .
docker run --rm -p 8000:8000 --env-file .env finlens
```

`.env` must define `OPENAI_API_KEY` and `API_KEY`. The container listens on `0.0.0.0`
(`API_HOST`) and on the port in `PORT` (default 8000), which hosting platforms set.

## Hosting options

Facts below come from the providers' pages, read on the day this was written. Prices change.

| Option | Fits? | Notes |
|---|---|---|
| Google Cloud Run | Used. Best fit | Free tier per month with request-based billing: 2 million requests, 180,000 vCPU-seconds, 360,000 GiB-seconds ([pricing](https://cloud.google.com/run/pricing)). A request takes about 12 s, so 1 vCPU and 1 GiB give roughly 15,000 requests a month before any charge. Scales to zero. Needs a billing account |
| Render, free web service | Possible, with limits | 0.1 CPU and 512 MB RAM, spins down after 15 minutes without traffic and needs about a minute to start again, filesystem is erased on restart ([docs](https://render.com/docs/free)). The knowledge base is baked into the image, so the erased filesystem does not matter |
| Hugging Face Spaces | No | Docker and Gradio Spaces need a paid plan to create. Only static Spaces are free ([docs](https://huggingface.co/docs/hub/spaces-overview)) |
| This computer plus a Cloudflare tunnel | Works today | See [public-link.md](public-link.md). Not a cloud deployment |

Memory: Milvus Lite itself takes about 550 MB. Measured on a copy of the packaged knowledge base, the process
was at 570 to 700 MB whether 1 or all 100 reports had been searched, so the service is deployed with 2 GiB
(`--memory 2Gi`). With FAISS it was 70 MB; this is the price of the vector database. A search in a loaded
report takes about 2 ms, the first search of a report 10 to 30 ms, and `/ready` on a cold start 1.3 s.
OpenAI usage (about $0.007 per question) costs more than the hosting.

### Cloud Run, what was done

1. Upgraded the free-trial billing account to a pay-as-you-go account (the card is entered by the owner).
2. Created a budget with an enforced spend cap: `finlens-10usd`, $10 a month, scope Cloud Run in
   this project, email alerts at $5, $8 and $10. At the cap Google pauses Cloud Run. The cap is not
   instant, so the final cost can be slightly above $10. It resets at the start of each month.
3. Enabled the APIs: Cloud Run, Cloud Build, Artifact Registry, Secret Manager.
4. Stored the two keys in Secret Manager (`openai-key`, `api-key`) and let the default compute
   service account read them. The keys are not in the image or on the command line.
5. Deployed from this folder (`.gcloudignore` keeps `deploy/kb` in the upload):
   ```bash
   scripts/package_kb.sh
   gcloud run deploy finlens --source . --region asia-east1 \
     --set-secrets OPENAI_API_KEY=openai-key:latest,API_KEY=api-key:latest \
     --set-env-vars DAILY_REQUEST_LIMIT=100 \
     --max-instances 1 --memory 2Gi --cpu 1 --timeout 150 --allow-unauthenticated
   ```
   `--allow-unauthenticated` only means Google does not check the caller. The API still requires
   the `X-API-Key` header, and the daily cap is 100 requests.
6. Set `base_url` in the Postman collection to the service URL.

To update the knowledge base or the code, run the same `gcloud run deploy` command again.
To remove everything: `gcloud run services delete finlens --region asia-east1`.

## Updating the knowledge base of a deployed service

`POST /reports` (upload a PDF) and `DELETE /reports/{sha1}` work on the deployed service too, with three
parts beside the service:

| Part | What | Why |
|---|---|---|
| Zilliz Cloud, free plan | the vectors, in one collection `chunks` (`MILVUS_URI`, `MILVUS_TOKEN`) | the service and the job both reach it, and it survives restarts. The free plan allows 5 collections, so all reports share one, and a search filters on the report's sha1 |
| A Cloud Storage bucket (`KB_BUCKET`) | `kb/` (routing list, cleaned pages, chunk texts), `uploads/` (PDFs waiting), `reports/` (PDFs done), `status.json` | a Cloud Run disk is erased on every restart |
| A Cloud Run Job `finlens-update` | the image of `Dockerfile.job`: the full pipeline with Docling and CPU-only torch | parsing needs several GB of memory and Docling; the service image stays small |

The flow:
1. `POST /reports`: the service puts the PDF in `uploads/`, adds the report to `kb/subset.csv`, writes
   `status.json` ("running") and starts an execution of the job through the Cloud Run API.
2. The job copies `kb/` (with the upload times, so its stages skip the reports that did not change), parses,
   cleans, tags and embeds the new report, stores the vectors in Zilliz, uploads the new files to `kb/` in an
   order that keeps the skip rules right, moves the PDF to `reports/` and writes `status.json` ("done").
3. `GET /reload/status`: the service reads `status.json`. When it sees a finished update it has not loaded
   yet, it copies what changed in `kb/` and reloads. The next question can be about the new company.

At startup the service also copies what changed in `kb/` (the image holds a copy of the files from the last
deployment, so this is usually nothing).

**Tested on this computer** with the same code, a folder as the bucket (`KB_BUCKET=file:///...`) and Milvus
Lite: the 5-report knowledge base in the bucket, one new report queued, then `python -m
finlens.pipeline.cloud_job`: parse 59 s, clean 8 s, tag 4 s (only the new report went to the LLM), ingest 6 s
(492 vectors). The bucket then listed 6 companies, the PDF had moved to `reports/`, and `status.json` said
"done". The service side of the flow (upload, status, reload, delete) is covered by tests with a folder bucket
(`tests/test_bucket.py`).

**Set up on Google Cloud** (project `sunny-inn-474303-g3`, `asia-east1`; Zilliz cluster in AWS eu-central-1,
about 250 ms per search):
```bash
# the Zilliz endpoint and "user:password" as secrets
gcloud secrets create milvus-uri  --data-file uri.txt
gcloud secrets create milvus-token --data-file token.txt   # + secretAccessor for the compute service account
# the bucket, filled in the order of UPLOAD_ORDER (pages_clean, indexes, subset.csv, metadata.json)
gcloud storage buckets create gs://finlens-kb-931993566627 --location asia-east1 \
  --uniform-bucket-level-access --public-access-prevention
gcloud storage cp data/erc2_full/pages_clean/*.json gs://finlens-kb-931993566627/kb/pages_clean/
gcloud storage cp data/erc2_full/indexes/*.chunks.json gs://finlens-kb-931993566627/kb/indexes/
gcloud storage cp data/erc2_full/subset.csv data/erc2_full/metadata.json gs://finlens-kb-931993566627/kb/
# the compute service account: roles/storage.objectAdmin on the bucket, roles/run.developer (to start the job)
# the job image (5.5 min on the default Cloud Build machine) and the job
gcloud builds submit --config cloudbuild.job.yaml --ignore-file .gcloudignore.job \
  --substitutions _IMAGE=asia-east1-docker.pkg.dev/sunny-inn-474303-g3/cloud-run-source-deploy/finlens-update
gcloud run jobs create finlens-update --image asia-east1-docker.pkg.dev/sunny-inn-474303-g3/cloud-run-source-deploy/finlens-update \
  --region asia-east1 --memory 8Gi --cpu 4 --task-timeout 3600 --max-retries 0 \
  --set-secrets OPENAI_API_KEY=openai-key:latest,MILVUS_URI=milvus-uri:latest,MILVUS_TOKEN=milvus-token:latest \
  --set-env-vars KB_BUCKET=gs://finlens-kb-931993566627
# the service, without the Milvus Lite file
VECTORS=no scripts/package_kb.sh
gcloud run deploy finlens --source . --region asia-east1 \
  --set-secrets OPENAI_API_KEY=openai-key:latest,API_KEY=api-key:latest,MILVUS_URI=milvus-uri:latest,MILVUS_TOKEN=milvus-token:latest \
  --set-env-vars DAILY_REQUEST_LIMIT=100,KB_BUCKET=gs://finlens-kb-931993566627,GCP_PROJECT=sunny-inn-474303-g3 \
  --max-instances 1 --memory 2Gi --cpu 1 --timeout 150 --allow-unauthenticated
```

**Tested on Cloud Run** (revision `finlens-00004-x4d`, 2026-12-23): `/ready` listed 100 companies and 100
reports in Zilliz; a Weis Markets revenue question answered 4,695,943,000 from page 25 ($0.006). Then
`DELETE /reports/31a60b93` (99 companies) and `POST /reports` with the same PDF (534 KB). The execution
started about 2 minutes after the upload (job start and image pull), then: copy of `kb/` and parse 159 s,
clean 5 s, tag 3 s, ingest 36 s. Status "done" 6 minutes after the upload; `/ready` showed 100/100 again and the
same question gave the same answer. While a stage runs, `/reload/status` shows the last finished stage.

**Cost.** Zilliz Cloud free plan: $0 (5 GB, 5 collections). Cloud Storage: the free tier is only in the US
regions, the bucket is in `asia-east1` next to the service; 300 MB there is under $0.01 a month. Cloud Build
on its default machine is in the free tier (2,500 minutes a month). The job image is larger than the free
0.5 GB of Artifact Registry, so it costs some cents a month. A job run uses 4 vCPU and 8 GiB for a few
minutes, inside the Cloud Run free tier; OpenAI pays for tagging and embedding one report, about $0.002.

## Limits to know

- The rate limit and the daily cap are kept in memory per instance. `--max-instances 1` keeps
  them meaningful, and they reset when the instance restarts or scales to zero.
- Behind a platform proxy every connection comes from the proxy, so the per-address limit acts as
  one limit for everyone. The daily cap is global anyway.
- `API_HOST=0.0.0.0` makes the `cf-connecting-ip` header untrustworthy, so the API ignores it
  unless it listens on the loopback address (a change made together with this setup).
- A cold start loads Python and the libraries, which takes a few seconds. The first question
  about a company also loads its index.
- Without `KB_BUCKET` (Milvus Lite in the image), updating the knowledge base means rebuilding the
  image with a new `deploy/kb`. With it, use `POST /reports` (see above).
- One update at a time: a second `POST /reports` while the job runs gets 409.

## What was tested

Without Docker, using the same commands as the Dockerfile:

- `uv sync --frozen --no-default-groups --no-editable` into a clean environment: 145 MB.
  `finlens.main` and `finlens.service.web_search_server` import in it.
- That environment served the packaged knowledge base (`RAG_DATA_DIR=deploy/kb`), listened on all
  addresses with `API_HOST=0.0.0.0`, listed 100 companies and answered a question from the
  knowledge base (38,682 tokens, $0.0067, 19.6 s).

The Dockerfile itself was built and run by Cloud Build and Cloud Run, which is the test that
matters. Not tested: `docker build` on a local machine, and the `HEALTHCHECK` line (Cloud Run does
not use it).
