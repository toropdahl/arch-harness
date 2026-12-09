#!/usr/bin/env bash
# Try the harness with your own OpenAI API key: three retail tasks on gpt-4o,
# by default with the single agent and the handoff arm, in LangGraph.
#
#   export OPENAI_API_KEY=sk-...
#   ./quickstart.sh                          # single and multi_handoff
#   ./quickstart.sh multi_homogeneous        # any arms that scripts/run.py knows
#
# Results go to results/quickstart_test_langgraph_<arm>/. To read an episode:
#   python scripts/tools/render_transcript.py \
#       results/quickstart_test_langgraph_single/episodes.jsonl --dry-run
set -euo pipefail
cd "$(dirname "$0")"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY to your OpenAI API key first}"
[ "$#" -gt 0 ] || set -- single multi_handoff
"${PYTHON:-python}" scripts/sweep.py configs/quickstart_openai.yaml \
    --arms "$@" --name-prefix quickstart_
