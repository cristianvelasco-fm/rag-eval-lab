# Terminal demo

`docs/demo.gif` is recorded with [VHS](https://github.com/charmbracelet/vhs) from `demo/demo.tape`, so it is reproducible and versioned. It shows `make eval` against a fully indexed SciFact (the table and the regression gate result) and a `curl` to `POST /search`.

Prerequisites:

- Docker.
- A database with the full SciFact index, as built by `make db && make index` (about 7.5 minutes on a laptop CPU). The demo reads from a database named `rag_scifact`; to use the default `rag` database instead, change the `DATABASE_URL` line in `demo/demo.tape`.
- The database must be reachable from containers at `host.docker.internal:5432` (the default compose port mapping).

Regenerate from the repository root:

```bash
docker build -f demo/Dockerfile -t raglab-demo .
docker run --rm --add-host=host.docker.internal:host-gateway \
  -v "$(pwd)":/repo -v raglab-demo-cache:/cache -w /repo raglab-demo demo/demo.tape
```

On Git Bash for Windows prefix the second command with `MSYS_NO_PATHCONV=1`.

Notes:

- The `raglab-demo-cache` volume keeps the SciFact download and the embedding model between runs; the first run downloads them (a few hundred MB).
- The tape runs `make eval` on a copy of the checkout (`/work`), so `docs/results.md` and `evals/baseline.json` in your working tree are never modified.
- The roughly 35 s of the eval run is cut from the GIF with `Hide`/`Show`; the output is the real, unedited output of the run.
- The eval only reads from the database. The API started in the background for the `curl` is read-only too, as long as nothing posts to `/documents`.
