#!/usr/bin/env bash
#
# Concurrency sweep with CUDA graphs (and eager for contrast): does LOW
# concurrency + graph-capture reveal an FT throughput win that high concurrency
# hid? For each (config, mode) we launch ONE server (startup+capture is the
# expensive part) and hit it with `vllm bench serve` at every concurrency, so a
# 2-rep sweep is cheap. Heavy-logprob payload (lp=20) = the FT-favorable case.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/logs/concsweep"; mkdir -p "$OUT"
VENV_PY="${VENV_PY:-/work/vllm-ft-build/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/work/vllm-ft-build/cache}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
IN_LEN=128; OUT_LEN=96
LOGPROBS="${LOGPROBS:-20}"
CONCS="${CONCS:-1 8 16 32 64 128 256}"
MODES="${MODES:-eager graphs}"
CFGS="${CFGS:-mp2 inproc2shard}"
REPS="${REPS:-2}"

np_for() { case "$1" in 1) echo 80;; 8) echo 240;; 16) echo 360;; 32) echo 480;;
                        64) echo 600;; 128) echo 600;; 256) echo 600;; *) echo 300;; esac; }

wait_health() { for _ in $(seq 1 150); do curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc 2>/dev/null || echo 9999; }
cleanup_gpu() {
    local p="$1"
    if [[ "$p" =~ ^[0-9]+$ ]]; then kill "$p" 2>/dev/null || true; fi
    for _ in $(seq 1 40); do [ "$(gpu_used)" -lt 400 ] 2>/dev/null && return 0; sleep 2; done
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        if [[ "$pid" =~ ^[0-9]+$ ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    sleep 3
}

launch() {  # $1=cfg $2=mode $3=port ; echoes PID
    local cfg=$1 mode=$2 port=$3 eflag
    if [ "$mode" = "eager" ]; then eflag="--enforce-eager"; else eflag="-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY"; fi
    local slog="$OUT/server_${cfg}_${mode}.log"
    case "$cfg" in
        mp2)
            env -u VIRTUAL_ENV PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --data-parallel-size 2 --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 & echo $! ;;
        inproc2shard)
            env -u VIRTUAL_ENV PYTHON_GIL=0 VLLM_FT_INPROC=1 VLLM_FT_INPROC_ENGINES=2 \
                VLLM_FT_PERDEVICE_CUDAGRAPH=1 VLLM_FT_FRONTEND_SHARDS=2 \
                CUDA_VISIBLE_DEVICES=0,1 HF_HOME="$HF_HOME" \
                "$VENV_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port "$port" \
                $eflag --max-model-len 2048 --gpu-memory-utilization 0.5 \
                --no-enable-log-requests --disable-log-stats \
                >"$slog" 2>&1 & echo $! ;;
    esac
}

bench() {  # $1=port $2=conc $3=np $4=outfile
    env -u VIRTUAL_ENV PYTHON_GIL=0 "$VENV_PY" -m vllm.entrypoints.cli.main bench serve \
        --backend openai --model "$MODEL" --port "$1" \
        --dataset-name random --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --num-prompts "$3" --max-concurrency "$2" --ignore-eos \
        --percentile-metrics ttft,tpot,itl,e2el --logprobs "$LOGPROBS" \
        > "$4" 2>&1
}

for rep in $(seq 1 "$REPS"); do
  for mode in $MODES; do
    for cfg in $CFGS; do
      port=$((8300 + RANDOM % 300))
      echo ">>> rep$rep $cfg $mode : launching (port=$port) $(date +%H:%M:%S)"
      pid=$(launch "$cfg" "$mode" "$port")
      if ! wait_health "$port"; then
          echo "!! $cfg $mode unhealthy — skipping"; tail -20 "$OUT/server_${cfg}_${mode}.log"
          cleanup_gpu "$pid"; continue
      fi
      # discard a warmup bench (covers first-call Triton JIT etc.)
      bench "$port" 32 64 "$OUT/_warmup.out"
      for conc in $CONCS; do
          np=$(np_for "$conc")
          echo "    rep$rep $cfg $mode conc=$conc np=$np $(date +%H:%M:%S)"
          bench "$port" "$conc" "$np" "$OUT/${cfg}_${mode}_c${conc}_rep${rep}.out"
      done
      echo "    rep$rep $cfg $mode : tearing down"
      cleanup_gpu "$pid"; sleep 3
    done
  done
done
echo "=== SWEEP DONE $(date +%H:%M:%S) ==="
