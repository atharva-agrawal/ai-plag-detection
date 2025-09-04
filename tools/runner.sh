# #!/usr/bin/env bash
# set -euo pipefail

# # ---------- Required env (HOST paths/values) ----------
# : "${PROJ:?Set PROJ to your host project dir (e.g. /home/you/plag_detect)}"
# : "${EX:?Set EX to your host extra data dir (e.g. /home/you/extradata)}"
# : "${SIF:?Set SIF to your Apptainer/Singularity image (e.g. docker://python:3.10-slim or /path/img.sif)}"
# : "${ES_URL:?Set ES_URL}"
# : "${ES_USER:?Set ES_USER}"
# : "${ES_PASS:?Set ES_PASS}"
# JOBS="${JOBS:-4}"  # parallel workers

# # Inside-container CA cert path (host must have $PROJ/certs/http_ca.crt if you need TLS verify)
# CA_CERT_CONT="/work/certs/http_ca.crt"

# # ---------- Find container runtime ----------
# if command -v apptainer >/dev/null 2>&1; then
#   CT="apptainer"
# elif command -v singularity >/dev/null 2>&1; then
#   CT="singularity"
# else
#   echo "ERROR: Neither 'apptainer' nor 'singularity' found in PATH."
#   exit 1
# fi

# # ---------- Host-side directories (create on HOST, not /work) ----------
# mkdir -p "$PROJ/out" "$PROJ/logs" "$PROJ/shards" "$PROJ/certs" "$PROJ/.cache"

# # Warn if cert missing (only matters if your ES needs TLS verification)
# if [[ ! -f "$PROJ/certs/http_ca.crt" ]]; then
#   echo "WARNING: $PROJ/certs/http_ca.crt not found. If your ES needs TLS verification, create it."
# fi

# # Accept docker:// refs or a local .sif file
# if [[ -z "$SIF" ]]; then
#   echo "ERROR: SIF not set. Example: export SIF='docker://python:3.10-slim'"
#   exit 1
# fi
# if [[ "$SIF" != docker://* ]] && [[ ! -f "$SIF" ]]; then
#   echo "ERROR: SIF image file not found at $SIF"
#   exit 1
# fi

# # ---------- Collect shards on HOST ----------
# shopt -s nullglob
# SHARDS=( "$PROJ"/shards/shard_*.jsonl )
# shopt -u nullglob

# if [[ ${#SHARDS[@]} -eq 0 ]]; then
#   echo "No shard files found in $PROJ/shards (expected shard_*.jsonl)."
#   exit 1
# fi

# echo "[runner] Found ${#SHARDS[@]} shard(s). Running with $JOBS parallel job(s)."

# run_one() {
#   local shard_host="$1"                         # e.g. /home/.../plag_detect/shards/shard_000.jsonl
#   local shard_base
#   shard_base="$(basename "$shard_host" .jsonl)" # shard_000

#   local log_host="$PROJ/logs/${shard_base}.log"

#   echo "[runner] Starting $shard_base"

#   # Command to run INSIDE container (use /work paths)
#   # Creates venv in /work/.venv (persists on host), installs reqs once, sets HF caches.
#   local inner_cmd="
#     set -euo pipefail
#     export PYTHONUNBUFFERED=1
#     export TOKENIZERS_PARALLELISM=false
#     export HF_HOME=/work/.cache/hf
#     export TRANSFORMERS_CACHE=/work/.cache/hf
#     export SENTENCE_TRANSFORMERS_HOME=/work/.cache/sentence_transformers

#     if [ ! -d /work/.venv ]; then
#       python -m venv /work/.venv
#     fi
#     . /work/.venv/bin/activate
#     python -m pip install --upgrade pip >/dev/null
#     python -m pip install -r /work/requirements.txt --no-cache-dir

#     python -u /work/plag_pipeline/run.py \
#       --es-url '$ES_URL' \
#       --es-user '$ES_USER' \
#       --es-pass '$ES_PASS' \
#       --ca-cert '$CA_CERT_CONT' \
#       --config /work/pipeline.yaml \
#       --inputs '/work/shards/${shard_base}.jsonl' \
#       --out '/work/out/${shard_base}.jsonl' \
#       --state '/work/out/${shard_base}.state.json'
#   "

#   # Execute container, binding HOST -> container
#   APPTAINERENV_PYTHONUNBUFFERED=1 \
#   "$CT" exec \
#     -B "$PROJ":/work \
#     -B "$EX":/ex \
#     "$SIF" \
#     bash -lc "$inner_cmd" \
#     > "$log_host" 2>&1

#   echo "[runner] Finished $shard_base"
# }

# # ---------- Simple parallel pool ----------
# active=0
# for shard in "${SHARDS[@]}"; do
#   run_one "$shard" &
#   ((active+=1))
#   if (( active >= JOBS )); then
#     wait -n
#     ((active-=1))
#   fi
# done
# wait
# echo "[runner] All shards complete."


#!/usr/bin/env bash
set -euo pipefail

# ------------ Required env on HOST ------------
: "${PROJ:?Set PROJ to your host project dir (e.g. /home/you/plag_detect)}"
: "${EX:?Set EX to your host extra data dir for caches (e.g. /home/you/extradata)}"
: "${SIF:?Set SIF to your Apptainer/Singularity image (e.g. docker://python:3.10-slim or /path/to/custom.sif)}"
: "${ES_URL:?Set ES_URL}"
: "${ES_USER:?Set ES_USER}"
: "${ES_PASS:?Set ES_PASS}"
JOBS="${JOBS:-4}"   # parallel workers (start with 1–2, then increase)
CA_CERT_CONT="/work/certs/http_ca.crt"

# ------------ Choose container runtime ------------
if command -v apptainer >/dev/null 2>&1; then
  CT="apptainer"
elif command -v singularity >/dev/null 2>&1; then
  CT="singularity"
else
  echo "ERROR: Neither 'apptainer' nor 'singularity' found." ; exit 1
fi

mkdir -p "$PROJ/out" "$PROJ/logs" "$PROJ/shards" "$PROJ/certs"

# ------------ Shards ------------
shopt -s nullglob
SHARDS=( "$PROJ"/shards/shard_*.jsonl )
shopt -u nullglob
if [[ ${#SHARDS[@]} -eq 0 ]]; then
  echo "No shards found in $PROJ/shards (expected shard_*.jsonl)." ; exit 1
fi

echo "[runner] Found ${#SHARDS[@]} shard(s). Will use $JOBS parallel job(s)."

# ------------ One-time env bootstrap inside container ------------
bootstrap_env() {
  # We do this ONCE to avoid concurrent pip installs into the same venv.
  # If you often rebuild, you can 'rm -rf $PROJ/.venv' and rerun.
  local guard_host="$PROJ/.venv/.boot_ok"
  if [[ -f "$guard_host" ]]; then
    echo "[runner] Virtualenv already bootstrapped. Skipping install."
    return
  fi

  echo "[runner] Bootstrapping virtualenv and dependencies (one-time)..."
  # If your SIF already has deps baked in, you can skip venv creation entirely.
  $CT exec -B "$PROJ":/work -B "$EX":/ex "$SIF" bash -lc "
    set -e
    python -m venv /work/.venv
    source /work/.venv/bin/activate
    python -m pip install --upgrade pip wheel setuptools

    # Install CPU-only PyTorch first to prevent CUDA nvidia-* packages:
    pip install --no-cache-dir --timeout 180 \
      --index-url https://download.pytorch.org/whl/cpu \
      torch torchvision

    # Then install the rest (ensure your requirements.txt does NOT also pin torch/torchvision)
    pip install --no-cache-dir --timeout 300 -r /work/requirements.txt

    # Create guard so parallel runs don't re-install
    mkdir -p /work/.venv
    touch /work/.venv/.boot_ok
  "
  echo "[runner] Virtualenv ready."
}

# ------------ Run one shard inside container ------------
run_one() {
  local shard_host="$1"
  local shard_base
  shard_base="$(basename "$shard_host" .jsonl)"
  local out_host="$PROJ/out/${shard_base}.jsonl"
  local state_host="$PROJ/out/${shard_base}.state.json"
  local log_host="$PROJ/logs/${shard_base}.log"

  echo "[runner] Start $shard_base"
  local inner_cmd="
    set -e
    source /work/.venv/bin/activate
    export PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false
    export HF_HOME=/ex/hf_cache
    export TRANSFORMERS_CACHE=/ex/hf_cache
    export SENTENCE_TRANSFORMERS_HOME=/ex/hf_cache
    export PYTHONPATH=/work

    python -u /work/plag_pipeline/run.py \
      --es-url '$ES_URL' \
      --es-user '$ES_USER' \
      --es-pass '$ES_PASS' \
      --ca-cert '$CA_CERT_CONT' \
      --config /work/configs/pipeline.yaml \
      --inputs '/work/shards/${shard_base}.jsonl' \
      --out '/work/out/${shard_base}.jsonl' \
      --state '/work/out/${shard_base}.state.json'
  "

  # Run and tee logs
  "$CT" exec -B "$PROJ":/work -B "$EX":/ex "$SIF" bash -lc "$inner_cmd" > "$log_host" 2>&1
  echo "[runner] Done  $shard_base"
}

# ------------ Kick off ------------
bootstrap_env

active=0
for shard in "${SHARDS[@]}"; do
  run_one "$shard" &
  ((active+=1))
  if (( active >= JOBS )); then
    wait -n
    ((active-=1))
  fi
done
wait
echo "[runner] All shards complete."
