#!/usr/bin/env bash
# Run from any directory after building ch07_rope_transpose for the target GPU.
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo "Usage: CUDA_VISIBLE_DEVICES=<gpu> NCU=<path-to-ncu> bash $0 <new-output-dir>" >&2
  exit 2
fi
out=$(realpath -m -- "$1")
cd "$(dirname "$0")"
exe=.build/ch07_rope_transpose
[[ -x "$exe" ]] || { echo 'Build ch07 with build_tests.sh first.' >&2; exit 2; }
ncu=${NCU:-ncu}
metrics=l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
metrics+=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
metrics+=,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
metrics+=,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum
metrics+=,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
metrics+=,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
metrics+=,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum

mkdir -- "$out"
"$ncu" --version | tee "$out/ncu-version.txt"
for m in 2048 8192; do
  for variant in naive padded 4x0 4x1 4x2 4x4 2x1; do
    echo "=== M=$m variant=$variant ==="
    # Application replay repeats the three warmups before each counter pass.
    # Leave caches and clocks alone: the replayed application's warmups set the cache state.
    "$ncu" --devices 0 --kernel-name-base function --kernel-name regex:transpose \
      --launch-skip 3 --launch-count 1 --replay-mode application \
      --cache-control none --clock-control none --metrics "$metrics" \
      --page raw --csv --log-file "$out/$m-$variant.csv" \
      --export "$out/$m-$variant" "$exe" --profile "$m" "$variant"
  done
done
