# MLOps Lab 5 – Docker: Multi-Stage ML Image with a Training Quality Gate

Lab submission for DADS7305 MLOps (Northeastern University), Docker topic.
Based on the course lab [Docker_Labs/Lab2](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab2)
(train a TensorFlow Iris model in one Docker stage, serve it with Flask in another).

This version rebuilds the **Docker side** of the lab: a five-stage Dockerfile where training is a
build step with a **quality gate** (a bad model fails `docker build`), a **10× smaller serving image**
that ships a TF Lite model and the LiteRT runtime instead of all of TensorFlow, **tests that run inside
the image during the build**, a non-root, read-only, capability-free container with a **healthcheck**, and
a compose file that builds from the Dockerfile and smoke-tests the running API.

The data is the [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine) dataset (bundled with
scikit-learn, so builds need no extra download): 178 wines from three grape cultivars grown in the same
region of Italy, described by 13 chemical measurements (alcohol, flavanoids, color intensity, proline, …).

## Source

`original/` contains the unmodified course lab (`dockerfile`, `docker-compose.yml`, `requirements.txt`, `src/`, `HOWTO`).

## Bugs in the original lab (reproduced)

I built and ran the original image before changing anything:

| Problem | Evidence |
|---|---|
| **Port mismatch** – the Dockerfile `EXPOSE`s 80 and compose maps `80:80`, but `main.py` listens on **4000** | Requests to container port 80: `connection failed`; the log says `Running on http://127.0.0.1:4000` |
| **Wrong predictions** – the model is trained on standardised features but the `StandardScaler` is never saved, so the server feeds it raw measurements | Three textbook flowers (5.1/3.5/1.4/0.2 Setosa, 7.0/3.2/4.7/1.4 Versicolor, 6.3/3.3/6.0/2.5 Virginica) → `Virginica`, `Virginica`, `Virginica` |
| **Huge image** | `docker image ls`: **4.15 GB** (full `python:3.10`, TensorFlow installed twice, TensorFlow shipped to serve a 4-input model) |
| **Compose ignores the Dockerfile** | Both services use the bare `python:3.10-slim` image and run `pip install` (including TensorFlow) **every time a container starts** |
| Not production-ready | Runs as root, Flask debug server, no healthcheck, no `.dockerignore`, unpinned versions, `--trusted-host` (skips TLS verification for PyPI) |

## My changes

### Docker changes (the core of the lab)

| | Original lab | This submission |
|---|---|---|
| **Stages** | 2 (`model_training` → `serving`), both on full `python:3.10` | 5 on `python:3.13-slim`: `base` → `trainer` → `runtime-deps` → `app` → `test`, with `serving` as the default target |
| **Training as a build step** | Trains at build time, keeps whatever comes out | `trainer` stage trains, exports TF Lite, re-checks accuracy **on the exported file**, and **exits non-zero if accuracy < `MIN_ACCURACY`** (build arg, default 0.9) – the build fails and no image is produced |
| **Serving image contents** | TensorFlow + Flask + scikit-learn + the model | Only a **pip-less virtualenv** (LiteRT runtime, NumPy, FastAPI, Uvicorn), the app code and the 20 KB model. **No TensorFlow, no compilers, no pip.** 4.15 GB → **387 MB** |
| **Build speed** | `pip install` without cache, TensorFlow installed in both stages | BuildKit **cache mounts** for pip (wheels reused across builds, never stored in a layer); stages ordered so code changes don't reinstall dependencies |
| **Tests** | None | `docker build --target test` runs 12 API tests **inside the shipped image** – a failing test fails the build |
| **Security** | Root user, `--trusted-host`, everything writable | Non-root user (uid 10001); compose adds **read-only root filesystem** (only `/tmp` writable), **all Linux capabilities dropped**, `no-new-privileges`; `.dockerignore` keeps `.git`, `.env`, venvs out of the build context |
| **Health** | None | `HEALTHCHECK` instruction (stdlib Python, no curl needed); compose waits for `healthy` before running the smoke test |
| **Ports / server** | EXPOSE 80, app on 4000, Flask debug server | EXPOSE **8000**, app on 8000; Uvicorn with 2 workers |
| **Compose** | Raw Python images, reinstalls on every start, shared volume to pass the model | `build:` with `target:` from the Dockerfile, CPU/memory limits, restart policy, hardening, and a `smoke-test` service under the `test` **profile** |
| **Traceability** | None | **OCI labels** (`version`, `revision`, `created`, `source`) from build args; `/model-info` returns the model version, accuracy and training date baked in at build time |
| **Reproducibility** | Unpinned (`keras`, `Flask`, `scikit-learn`) | Every package pinned in `requirements/{train,serve,dev}.txt`, fixed seed |
| **CI** | None | GitHub Actions: build test stage, build serving image, **image-size budget** (≤ 500 MB), check the image has no TensorFlow/pip and runs as non-root, **check a `MIN_ACCURACY=0.999` build fails**, compose up + smoke test |

### App, model and data changes

| | Original lab | This submission |
|---|---|---|
| **Dataset** | Iris (4 features) | **Wine** (13 features, 3 cultivars) |
| **Scaling** | `StandardScaler` fitted in training, lost at serving time (the bug above) | A Keras **`Normalization` layer inside the model** – the exported model scales its own inputs, so serving can't get it wrong |
| **Model format** | `.keras`, needs TensorFlow to load | **TF Lite** (20 KB), served with the LiteRT interpreter |
| **API** | Flask, form fields only, errors returned as HTTP 200 | **FastAPI**: JSON `POST /predict` with **validation** (all 13 fields required, numbers ≥ 0, unknown fields rejected, 1–1000 samples per request) → HTTP 422 on bad input; `GET /health`, `GET /model-info`, auto docs at `/docs`, and a simple web form at `/` |

## Project layout

| Path | What it is |
|---|---|
| `Dockerfile` | The five-stage build (see comments at the top) |
| `docker-compose.yml` | Hardened `api` service + `smoke-test` service (profile `test`) |
| `.dockerignore` | Keeps the build context small and secrets out |
| `requirements/train.txt` | Trainer stage only (TensorFlow, scikit-learn) – never shipped |
| `requirements/serve.txt` | Serving image (LiteRT, NumPy, FastAPI, Uvicorn, Jinja2) |
| `requirements/dev.txt` | Test stage (serving + pytest, httpx2) |
| `src/train.py` | Train → export TF Lite → quality gate |
| `src/app/main.py`, `src/app/templates/index.html` | The API and web form |
| `src/schema.py` | Feature and class names shared by trainer and API |
| `tests/test_api.py` | API tests (run inside the image at build time) |
| `tests/smoke_test.py` | HTTP test against a running container (standard library only) |
| `.github/workflows/docker.yml` | CI |
| `original/` | Unmodified course lab |

## 1. What you need to install

| Tool | Version | Notes |
|---|---|---|
| **Docker Desktop** | 4.x (tested with Docker Engine 29.9.2, Compose v5.6.1, BuildKit) | [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/). On first launch choose *Use recommended settings*. 4 GB of memory is plenty |
| Git | any | To clone the repo |
| Web browser | any | Optional, for the web form |

Nothing else – Python, TensorFlow and every package are installed **inside** the images. Internet is
needed for the first build (base image + TensorFlow wheels for the trainer stage).

> **Apple Silicon Macs:** if Docker Desktop shows *"Failed to install Rosetta"*, either install it
> (`sudo softwareupdate --install-rosetta --agree-to-license`) or untick *Settings → General → Use Rosetta*.
> All images here are native arm64.

Check Docker:

```bash
docker --version && docker compose version
docker run --rm hello-world          # prints "Hello from Docker!"
```

## 2. Build and run

```bash
git clone https://github.com/Vishwapujara/mlops-lab5-docker-wine-classifier.git
cd mlops-lab5-docker-wine-classifier

docker compose up -d --build         # first build: a few minutes (downloads TensorFlow for the trainer stage)
docker compose ps                    # wait for: api ... Up ... (healthy)
```

During the build, the trainer stage prints the model metadata and:

```
QUALITY GATE PASSED: test accuracy 0.9556 >= 0.9
```

To record the commit and build time in the image labels, use
`GIT_SHA=$(git rev-parse --short HEAD) BUILD_DATE=$(date -u +%FT%TZ) docker compose up -d --build`.

## 3. Use the API

- **Web form:** open **http://localhost:8000**, click *Fill example*, then *Predict* → `cultivar_1`.
- **Interactive docs:** **http://localhost:8000/docs**
- **curl:**

  ```bash
  curl -s localhost:8000/health
  # {"status":"ok","model_version":"1.0.0"}

  curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"instances":[{
    "alcohol":13.2,"malic_acid":1.78,"ash":2.14,"alcalinity_of_ash":11.2,"magnesium":100,
    "total_phenols":2.65,"flavanoids":2.76,"nonflavanoid_phenols":0.26,"proanthocyanins":1.28,
    "color_intensity":4.38,"hue":1.05,"od280_od315_of_diluted_wines":3.4,"proline":1050}]}'
  # {"model_version":"1.0.0","predictions":[{"cultivar":"cultivar_1",
  #   "probabilities":{"cultivar_1":1.0,"cultivar_2":0.0,"cultivar_3":0.0}}]}
  ```

  A negative or missing value returns **HTTP 422** with the reason (e.g. `Input should be greater than or equal to 0`).
- **Model info:** `curl -s localhost:8000/model-info` → version, test accuracy, training date, features, classes.

## 4. Test it

**Smoke test** (HTTP, from a container on the compose network – starts the API first if needed):

```bash
docker compose --profile test run --rm smoke-test
```

```
health: {'status': 'ok', 'model_version': '1.0.0'}
predict: ['cultivar_1', 'cultivar_2', 'cultivar_3'] (model 1.0.0)
invalid input -> HTTP 422: Input should be greater than or equal to 0
model-info: version 1.0.0, test accuracy 0.9556, trained 2026-11-30T14:17:26+00:00
SMOKE TEST PASSED
```

**API tests inside the image** (the build fails if a test fails):

```bash
docker build --target test -t wine-classifier-test .
# ... 12 passed
```

**Quality gate** – demand more accuracy than the model reaches:

```bash
docker build --build-arg MIN_ACCURACY=0.99 -t wine-classifier:too-strict .
# QUALITY GATE FAILED: test accuracy 0.9556 < MIN_ACCURACY 0.99
# ERROR: failed to build ... did not complete successfully    (exit code 1, no image created)
```

**Check the hardening** on the running container:

```bash
docker exec wine-classifier-api-1 id -un                      # app            (not root)
docker exec wine-classifier-api-1 touch /app/x                # Read-only file system
docker exec wine-classifier-api-1 grep CapEff /proc/1/status  # 0000000000000000 (no capabilities)
docker image ls wine-classifier                               # ~387 MB
```

## 5. Stop and clean up

```bash
docker compose down                                  # stop and remove the containers
docker image rm wine-classifier:1.0.0 wine-classifier-test:1.0.0
docker builder prune                                 # optional: free the build cache
```

## Results summary

| | Original lab | This submission |
|---|---|---|
| Serving image size | 4.15 GB | **387 MB** (10.7× smaller) |
| Works on the documented port | No (EXPOSE 80, app on 4000) | Yes (8000) |
| Correct on known samples | 1 of 3 (all predicted `Virginica`) | 3 of 3 (first wine of each cultivar) |
| Test accuracy | not checked | 0.9556, enforced ≥ 0.9 at build time |
| Runs as | root | uid 10001, read-only, no capabilities |
| Tests | none | 12 in-image tests + HTTP smoke test + CI |
