#!/bin/bash
# Refactor parity record. Run from a repo root in the protocol env, then compare each
# <out_dir>/<part>/summary.json with baseline/<part>.json (summarize.py --compare). The committed baseline
# was recorded on one RTX 4090. A part with a CUDA out-of-memory error in its trial records is invalid:
# rerun it. The wrist-verify crop-grid images depend on the opencv version, so compare code versions in
# one env.
#   bash src/spark_bench/tests/fixtures/parity/record.sh <out_dir> <part>
# part: nollm_a | nollm_b (object/position tasks 0-4 | 5-9, 3 trials, scripted plan, no LLM)
#       requests (object/position tasks 0-4, 1 trial, headline flags, fake LLM recording every request)
# RUNNER: python module of the LIBERO-PRO runner.
# sam3 must be importable (pip install -e of the pinned checkout, or its root on PYTHONPATH).
set -eu
OUT=$1; PART=$2
RUNNER=${RUNNER:-spark_bench.run_libero_pro}
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-18765}
mkdir -p "$OUT/$PART"
python "$HERE/fake_llm.py" $PORT "$OUT/$PART/llm.jsonl" & FAKE=$!
trap 'kill $FAKE' EXIT
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export SPARK_LLM_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=EMPTY SPARK_GEMINI_MODEL=fake
export SPARK_GEMINI_CACHE=0 SPARK_NO_ORACLE=1 SPARK_BT_FROZEN=1 SPARK_REQUIRE_PLANNER=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for _ in $(seq 30); do curl -s -o /dev/null localhost:$PORT && break; sleep 1; done
kill -0 $FAKE || { echo "fake LLM did not start on port $PORT"; exit 1; }
run() { python -m $RUNNER --suite object --perturbation position --output-dir "$OUT/$PART" --no-bddl-hints \
          --relation-bind "$@"; }
keep() { mv "$OUT/$PART/object.json" "$OUT/$PART/t$1.json"; rm -f "$OUT/$PART/object.partial.json"; }
case $PART in
  nollm_a) for t in 0 1 2 3 4; do run --num-trials 3 --only-task-id $t --no-gemini; keep $t; done ;;
  nollm_b) for t in 5 6 7 8 9; do run --num-trials 3 --only-task-id $t --no-gemini; keep $t; done ;;
  requests) for t in 0 1 2 3 4; do run --num-trials 1 --only-task-id $t --adaptive-prompts --wrist-verify; keep $t; done ;;
esac
python "$HERE/summarize.py" "$OUT/$PART" > "$OUT/$PART/summary.json"
