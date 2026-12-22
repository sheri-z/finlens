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

Locally, a report is added with `POST /reports` (an upload) and the service parses, indexes and reloads
by itself. On Cloud Run as it is deployed now this does not work, for three reasons:

1. The image has no Docling (it would grow from 145 MB to several GB and need 4 to 8 GB of memory to parse),
   so the endpoint answers 501.
2. The data is inside the image. A report added while the service runs would be lost when the instance
   restarts or a new one starts.
3. Milvus Lite is a file that one process opens, so a second instance cannot share it.

What works today: add the report on a computer with the full installation, run
`python -m finlens.pipeline.update add ...`, then `scripts/package_kb.sh` and `gcloud run deploy` again.
That is an update by deployment, not by API call.

To update a deployed service by API call, three parts are needed (not built, a design):

| Part | Choice | Why |
|---|---|---|
| Vectors | Zilliz Cloud (hosted Milvus, set `MILVUS_URI` and `MILVUS_TOKEN`) | shared by every instance, survives restarts. No code change: `vector_store.py` already takes a URI |
| Files (PDF, cleaned pages, chunks, metadata) | a Cloud Storage bucket | the service reads them from there instead of from the image |
| Parsing | a Cloud Run Job built from an image with Docling, started by `POST /reports` | keeps the serving image small and the heavy work off the request path |

This needs a Zilliz account, a bucket and a second image, and about a day of work with tests.

## Limits to know

- The rate limit and the daily cap are kept in memory per instance. `--max-instances 1` keeps
  them meaningful, and they reset when the instance restarts or scales to zero.
- Behind a platform proxy every connection comes from the proxy, so the per-address limit acts as
  one limit for everyone. The daily cap is global anyway.
- `API_HOST=0.0.0.0` makes the `cf-connecting-ip` header untrustworthy, so the API ignores it
  unless it listens on the loopback address (a change made together with this setup).
- A cold start loads Python and the libraries, which takes a few seconds. The first question
  about a company also loads its index.
- Updating the knowledge base means rebuilding the image with a new `deploy/kb`. `POST /reload`
  is for a server that has the files on its own disk.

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
