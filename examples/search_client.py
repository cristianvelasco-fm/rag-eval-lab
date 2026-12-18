"""Query a running rag-eval-lab API with SciFact test queries.

The defaults are SciFact test queries whose relevant documents are among the first
500 corpus documents, which is what the compose stack seeds.

Standard library only: ``python examples/search_client.py --base-url http://localhost:8000``.
Pass ``--query`` (repeatable) to use your own questions instead of the defaults.
Exits non-zero if a call fails or a query returns no results.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

QUERIES = (
    "Vitamin D deficiency effects the term of delivery.",
    "Ivermectin is used to treat lymphatic filariasis.",
)
STRATEGIES = ("bm25", "hybrid_rrf")
SNIPPET_CHARS = 90


def search(base_url: str, query: str, strategy: str, k: int = 3) -> list[dict[str, Any]]:
    """POST /search and return the `results` list.

    Raises:
        OSError: on connection failures and non-2xx responses (`urllib.error.URLError`).
        ValueError: if the response is not the expected JSON.
    """
    payload = json.dumps({"query": query, "strategy": strategy, "k": k}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.load(response)
    results = body["results"]
    if not isinstance(results, list):
        raise ValueError("unexpected response: 'results' is not a list")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query a running rag-eval-lab API.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        metavar="TEXT",
        help="question to search for; repeatable (default: two SciFact test queries)",
    )
    parser.add_argument("-k", type=int, default=3, help="results per query (default: 3)")
    args = parser.parse_args(argv)

    for query in args.queries or QUERIES:
        print(f"\nquery: {query}")
        for strategy in STRATEGIES:
            try:
                hits = search(args.base_url, query, strategy, args.k)
            except (OSError, ValueError, KeyError) as exc:
                print(f"error: {strategy}: {exc}", file=sys.stderr)
                return 1
            if not hits:
                print(f"error: {strategy}: no results", file=sys.stderr)
                return 1
            print(f"  [{strategy}]")
            for hit in hits:
                snippet = " ".join(str(hit["snippet"]).split())[:SNIPPET_CHARS]
                print(f"    {hit['doc_id']:>10}  {hit['score']:.4f}  {snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
