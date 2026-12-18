Output docs/demo.gif

Set Shell bash
Set FontSize 15
Set Width 1300
Set Height 880
Set Theme "Catppuccin Mocha"
Set Padding 20
Set TypingSpeed 35ms
Set Framerate 20

# Hidden setup: work on a copy of the checkout so the committed results stay untouched,
# point everything at the pre-built SciFact index and start the API in the background.
Hide
Type "unset NO_COLOR; export PS1='$ '; source /opt/venv/bin/activate"
Enter
Type "mkdir -p /work && tar -C /repo --exclude=.git --exclude=data -cf - . | tar -C /work -xf - && cd /work"
Enter
Type "export PYTHONPATH=/work/src PYTHON=python RAG_DATA_DIR=/cache/data FASTEMBED_CACHE_PATH=/cache/fastembed"
Enter
Type "export DATABASE_URL=postgresql+asyncpg://rag:rag@host.docker.internal:5432/rag_scifact"
Enter
Type "export RAG_DATABASE_URL=$DATABASE_URL"
Enter
Type "(python -m rag_eval_lab.api > /tmp/api.log 2>&1 &) ; until curl -fs localhost:8000/readyz > /dev/null; do sleep 1; done; clear; echo SETUP-$((1+1))"
Enter
Wait+Screen@120s /SETUP-2/
Type "clear"
Enter
Sleep 300ms
Show

Type `make -s eval; echo "gate exit code: $?"`
Sleep 400ms
Enter
# The full run takes about half a minute; the wait is cut from the recording.
Hide
Wait+Screen@180s /gate exit code: [0-9]/
Show
Sleep 7s

Type "clear"
Enter
Type `curl -s localhost:8000/search -H 'content-type: application/json' -d '{"query": "Vitamin D deficiency effects the term of delivery.", "strategy": "hybrid_rrf", "k": 3}' | jq -c '.results[] | {doc_id, score, snippet: .snippet[:70]}'`
Sleep 400ms
Enter
Sleep 6s
