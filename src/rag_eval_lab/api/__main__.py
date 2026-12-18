"""Run the API: `python -m rag_eval_lab.api`."""

import uvicorn

from rag_eval_lab.api.app import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)
