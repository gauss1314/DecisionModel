#!/usr/bin/env bash
# 一张 910B 卡跑一个种子：8 张卡同时跑 8 个种子，最后做种子集成和配对 bootstrap。
# 用法：
#   bash scripts/run_seeds_npu.sh <配置> <实验名> [卡数=8] [-- 传给 finetune.py 的其他参数]
# 例：
#   bash scripts/run_seeds_npu.sh configs/yambda5b_s7.yaml big 8 -- --set model.d_model=128 model.n_layers=4 finetune.epochs=8
# 日志：logs/<实验名>_s<种子>.log；结果目录：<output_dir>/finetune_<实验名>_s<种子>/
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; TAG="$2"; N="${3:-8}"
shift 3 || true
[[ "${1:-}" == "--" ]] && shift
PY="${PYTHON:-python}"
mkdir -p logs
# 预处理统计量（序列分位数、宽表分位数）所有种子共用：先等第 0 个种子写好再起其他卡，避免同时写同一个文件
OUT=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['paths']['output_dir'])" "$CONFIG")
pids=()
for i in $(seq 0 $((N - 1))); do
  CHURNSEQ_DEVICE="npu:$i" "$PY" scripts/finetune.py --config "$CONFIG" --inputs wide,seq --init scratch \
    --seeds "$i" --tag "$TAG" "$@" > "logs/${TAG}_s${i}.log" 2>&1 &
  pids+=($!)
  if [[ $i == 0 ]]; then
    until [[ -f "$OUT/pretrain/preproc.json" && -f "$OUT/pretrain/wide_preproc.json" ]]; do
      kill -0 "${pids[0]}" 2>/dev/null || { echo "种子 0 提前退出，见 logs/${TAG}_s0.log"; exit 1; }
      sleep 5
    done
  fi
  sleep 5   # 错开启动，避免同时读宽表把内存顶满
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[[ $fail == 0 ]] || { echo "有种子失败，见 logs/${TAG}_s*.log"; exit 1; }
echo "全部 $N 个种子完成"
