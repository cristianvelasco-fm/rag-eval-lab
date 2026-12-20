# ADR-0013: Fast PR CI with a nightly full evaluation

- **Status:** Accepted
- **Date:** 2026-12-19
- **Amends:** [ADR-0005](0005-per-row-ci-gate.md)

## Context

[ADR-0005](0005-per-row-ci-gate.md) made CI rebuild the full SciFact index and re-run the whole evaluation on every pull request. That job took between 29 and more than 60 minutes (its timeout is 90): three chunking profiles are indexed, and the cross-encoder reranks 300 queries. Every other job finishes in a few minutes, so this one set the length of each review cycle without adding more signal than a nightly run would. A pull request that only touches documentation waited as long as one that changes the retrieval SQL.

The gate itself is not the problem: it is the only thing that stops the results page from drifting. What has to change is when the expensive version of it runs.

## Decision

- **Every pull request runs a mini gate.** The `evals-mini` job in `ci.yml` runs `make eval-mini`: the whole evaluation CLI (main strategies, chunking ablation, answers, significance) on `tests/fixtures/mini_beir`, with the offline `hash` embedder and the token-overlap reranker, against `evals/baseline-mini.json` with `--check`. It needs no model download, takes seconds, and uploads its page as an artifact. It proves that the pipeline, the SQL and the gate work end to end; it does not measure retrieval quality.
- **The SciFact gate moves to `evals-full.yml`.** It is the same job as before (`make index`, `make eval` with `--check` against `evals/baseline.json`, 90-minute timeout, same artifact). It runs:
  - every night at 03:30 UTC, on `main`;
  - on demand (`workflow_dispatch`);
  - on pull requests that change `evals/baseline.json` or `docs/results.md`, because a change to the numbers must be checked by the numbers;
  - on pull requests with the `full-eval` label, which maintainers add to release pull requests and to changes that can move retrieval (chunking, SQL, embeddings, fusion, ranking).
- **The pull request paths are checked inside the workflow.** A `paths` filter on `pull_request` would also apply to the label trigger, so a small `changes` job compares the changed files and the `evals` job decides with an `if` on the files and the labels.
- **The index is cached.** The expensive step is indexing (about 21 minutes on a laptop CPU for three profiles), and it only depends on a few inputs. The workflow caches a `pg_dump -Fc` of the database after `make index`, with the key made of:
  - the hash of `migrations/**`, `src/rag_eval_lab/ingest/**`, `src/rag_eval_lab/embed/**`, `src/rag_eval_lab/datasets/**` and `src/rag_eval_lab/settings.py` (the model ids);
  - the sha256 of the pinned SciFact archive;
  - the fastembed version in `uv.lock`;
  - the ParadeDB image tag;
  - a manual `v1` prefix, bumped to discard a cache that turns out to be bad.

  On a hit the dump is restored with `pg_restore` instead of running `make index`. A failed restore resets the database and reindexes. A restored index that the evaluation reports as incomplete ("run `make index` first") is completed with `make index` and the evaluation is run once more. On a miss the index is built and dumped, and the dump is saved even if the evaluation then fails, because the index itself is valid.
- **The SciFact archive is cached for the Docker smoke test too.** The `docker` job in `ci.yml` restores the same `scifact-<sha256>` entry as `evals-full`, and `docker-compose.ci.yml` bind-mounts the workspace `data/` over the `seed` dataset volume. `seed` finds a valid copy (files plus a `.sha256` marker equal to the pinned checksum) and makes no request to the BEIR host; on a miss it downloads, with 5 attempts and a 2 to 16 second backoff, and the job saves the entry. The seed container runs as uid 10001, so the job opens the directory with `chmod -R a+rwX data` rather than changing the container user, which would break the other volumes. Plain `docker compose up` still uses the named volume.
- **`pg_dump` and `pg_restore` run inside the service container** (`docker exec`). They always match the server version; the client on the runner image is older than the server, and `pg_dump` refuses to dump a newer server. The restore goes into a database created from `template0`, because the image preinstalls `pg_search` and `pgvector` in the default one and the dump creates them itself. The restore rebuilds the indexes, and the service container's default `/dev/shm` of 64 MB is too small for the shared memory that parallel index builds ask for (the first cache hit failed with "could not resize shared memory segment ... No space left on device"). The database service therefore starts with `--shm-size 1g`, and the restore runs with `max_parallel_maintenance_workers=0`.
- **Concurrency and permissions.** Runs for the same pull request supersede each other; scheduled and manual runs queue. Both workflows have `contents: read` only.
- **Branch protection** changes from requiring `evals` to requiring `evals-mini`. That is a repository setting, applied by the owner after this change is merged.

## Alternatives considered

- **Keep the full gate on every pull request and make it faster** (reranker on fewer queries, fewer profiles). It changes what the gate measures, and the index still has to be built. Rejected.
- **Cache the index and keep the full gate on every pull request.** The cache removes indexing, but the reranker still needs about 20 minutes on a CPU runner, and a cold cache (any change to the indexing code) brings the full time back. Rejected on its own; the cache is used by the workflow that still has to index.
- **Drop the SciFact gate from CI and run it by hand.** Nothing would fail when a number moves. Rejected: the mini gate and the nightly run keep the gate automatic.
- **A paid or self-hosted runner.** Against the no-cost constraint ([ADR-0001](0001-own-pipeline-on-postgres.md)). Rejected.
- **Install a matching `postgresql-client` on the runner** instead of `docker exec`. It works, but adds an apt repository and a version to keep in step with the image. Rejected for the simpler option.

## Consequences

- A pull request that degrades SciFact is not red until the nightly run, up to a day later. The cost is mitigated, not removed: the label and path triggers run the full gate before merging when a change is likely to move the numbers (and always for a release); the nightly run fails on `main` the next night at the latest and writes its outcome and the results page to the run summary; and a release is not tagged without a green full run.
- The mini gate does not detect quality regressions that the hash embedder cannot show. On the fixture every strategy scores 1.000, so the gate catches a broken ranking (a row below 0.99) and any failure of the evaluation code, not a small drop in quality.
- The mini baseline is rewritten with the same `--update-baseline` flow as the SciFact one; `make eval-mini` fails when the numbers differ from it.
- A cache that restores but is wrong would hide an indexing bug. The key covers the code and data that build the index, and the evaluation verifies that the index is complete; a wrong cache that passes both is discarded by bumping the `v1` prefix.
- The full job still takes up to 90 minutes on a cold cache; nobody waits for it on a normal pull request.
- Branch protection must be updated by hand once, after merging.
