# 归一化实验记录：RMSNorm 与 LayerNorm（ch06）

## 环境与复现

2026-12-07，NVIDIA A100-SXM4-80GB（GPU 7，`sm_80`，L2 40 MiB），驱动 `550.144.03`，CUDA 12.4（`nvcc V12.4.131`），GCC 11.4.0。基线使用 `a36694c` 的 `base.cuh` 和 `ch06_norm.cu`，未修改仓库中的 kernel；两项故障注入只在远端临时副本中进行。

从仓库根目录运行。若工具链已整体安装，可省略 `NVCC_PREPEND_FLAGS`，并按安装路径选择 `NVCC`。

```bash
root=/local/liujiale/ch07-run  # 复用之前独立安装的 CUDA 组件
export NVCC="$root/nvcc/bin/nvcc"
export NVCC_PREPEND_FLAGS="-I$root/cudart/include -I$root/cccl/include -I$root/cublas/include -L$root/cudart/lib"
export CUDA_VISIBLE_DEVICES=7
cd kernels/interview/book/tests
bash build_tests.sh --arch sm_80 --ch ch06
for run in 1 2 3; do
  .build/ch06_norm --bench
done
```

## 正确性

FP32 输入形状 `512 × 128`，与 CPU FP64 参考对比，最大绝对误差阈值 `1e-3`。四个 kernel 全部通过。

| Kernel | 最大绝对误差 |
| --- | ---: |
| `rms_norm` | `4.392e-07` |
| `rms_norm_vec4` | `4.392e-07` |
| `layer_norm` | `4.991e-07` |
| `layer_norm_vec4` | `5.318e-07` |

## 性能

固定 `K=128`，每种实现预热 3 次，CUDA event 测量 20 次并取最小值。下表是三轮中的第 1 轮原始数据；有效带宽按 `2 × N × K × sizeof(float) / 时间` 计算，不等于硬件实测 DRAM 带宽。

| N | 输入 + 输出工作集 | RMSNorm 标量（ms / GB/s） | RMSNorm Vec4（ms / GB/s） | LayerNorm 标量（ms / GB/s） | LayerNorm Vec4（ms / GB/s） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 8 MiB | 0.0154 / 546.1 | 0.0154 / 546.1 | 0.0164 / 512.0 | 0.0154 / 546.1 |
| 131072 | 128 MiB | 0.1300 / 1032.1 | 0.1280 / 1048.6 | 0.1669 / 804.1 | 0.1270 / 1057.0 |
| 524288 | 512 MiB | 0.4956 / 1083.2 | 0.4874 / 1101.4 | 0.6420 / 836.2 | 0.4864 / 1103.8 |

只有 8192 档的工作集能放入 A100 的 40 MiB L2；另外两档都超过 L2。按每轮的标量耗时除以 Vec4 耗时，`N=131072` 时，RMSNorm 的加速比约 `1.02–1.04×`，LayerNorm 约 `1.30–1.35×`；`N=524288` 时分别约 `1.02–1.04×` 和 `1.16–1.32×`。8192 档没有观察到稳定的 RMSNorm 加速。Vec4 同时把每行的 block 从 128 线程缩为 32 线程，因此不能把全部收益归因于向量化访存。

## 动手实验：跨行归约与同步

1. **RMSNorm 跨行归约**：在 `ch06_norm.cu` 临时副本中，将标量版 `rms_norm<<<N, 128>>>` 替换为 `rms_norm<256><<<N, 256>>>`，保留 `K=128`，运行无参数的正确性测试。标量 RMSNorm 失败：首个错误出现在索引 `0`，最大绝对误差 `1.032e+00`，测试退出码 `1`；其余三个实现仍通过。一个 block 现在把相邻两行的平方和合并，却仍按 `K=128` 求均方，破坏了一行一组统计量的约定。
2. **LayerNorm 缺少方差发布屏障**：恢复测试源码，只在 `base.cuh` 临时副本的标量 `layer_norm` 中删除 `s_variance = rsqrtf(...)` 后的 `__syncthreads()`，保留均值后的屏障。基线与变体均用下列命令编译（在各自副本的 `book/tests` 目录中运行）：

   ```bash
   "$NVCC" -arch=sm_80 -std=c++20 -O2 -lineinfo ch06_norm.cu -o ch06_norm
   "$root/sanitizer/compute-sanitizer/compute-sanitizer" \
     --tool racecheck --racecheck-report analysis --error-exitcode 99 ./ch06_norm
   ```

   Compute Sanitizer 基线报告 `0` 个 hazard。缺屏障变体报告一类 `s_variance` 的读写竞争（本次聚合了 `3160` 个 hazard 实例），退出码 `99`；同一次运行的标量 LayerNorm 数值测试也失败，最大绝对误差 `8.035e+01`。竞争出现的位置和数值误差可随调度变化。

## 远端命令与原始输出

以下 `$` 行为实际执行的远端 Bash 命令（多行输入用 `>` 表示），输出取自 `/local/liujiale/ch07-run` 中的原始日志。文件路径与退出状态保留自本次运行。

### 正确性与三轮基准

```console
$ root=/local/liujiale/ch07-run
$ cd "$root/src/kernels/interview/book/tests"
$ export NVCC="$root/nvcc/bin/nvcc" CUDA_VISIBLE_DEVICES=7
$ export NVCC_PREPEND_FLAGS="-I$root/cudart/include -I$root/cccl/include -I$root/cublas/include -L$root/cudart/lib"
$ bash build_tests.sh --arch sm_80 --ch ch06 | tee "$root/ch06-test.log"
== ch06_norm.cu (sm_80)
ch06 norm test: N=512 K=128 (CPU fp64 reference, tol=1e-03)
PASS rms_norm: max_abs_err=4.392e-07 (tol=1.0e-03)
PASS rms_norm_vec4: max_abs_err=4.392e-07 (tol=1.0e-03)
PASS layer_norm: max_abs_err=4.991e-07 (tol=1.0e-03)
PASS layer_norm_vec4: max_abs_err=5.318e-07 (tol=1.0e-03)
ch06 ALL PASS
ALL OK
$ {
>   date -Is
>   nvidia-smi -i 7 --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv
>   for run in 1 2 3; do
>     echo "=== run $run ==="
>     .build/ch06_norm --bench
>   done
> } | tee "$root/ch06-bench.log"
2026-12-07T20:00:25+08:00
name, driver_version, memory.used [MiB], utilization.gpu [%]
NVIDIA A100-SXM4-80GB, 550.144.03, 1 MiB, 0 %
=== run 1 ===
ch06 bench: K=128, cudaEvent min-of-20, warmup 3 (fp32, read+write)
| N        | rms_norm               | rms_norm_vec4          | layer_norm             | layer_norm_vec4        |
|          |   (ms / effective GB/s) |
| 8192     |  0.0154 ms  546.1 |  0.0154 ms  546.1 |  0.0164 ms  512.0 |  0.0154 ms  546.1 |
| 131072   |  0.1300 ms 1032.1 |  0.1280 ms 1048.6 |  0.1669 ms  804.1 |  0.1270 ms 1057.0 |
| 524288   |  0.4956 ms 1083.2 |  0.4874 ms 1101.4 |  0.6420 ms  836.2 |  0.4864 ms 1103.8 |
=== run 2 ===
ch06 bench: K=128, cudaEvent min-of-20, warmup 3 (fp32, read+write)
| N        | rms_norm               | rms_norm_vec4          | layer_norm             | layer_norm_vec4        |
|          |   (ms / effective GB/s) |
| 8192     |  0.0143 ms  585.1 |  0.0154 ms  546.1 |  0.0164 ms  512.0 |  0.0154 ms  546.1 |
| 131072   |  0.1300 ms 1032.1 |  0.1280 ms 1048.6 |  0.1669 ms  804.1 |  0.1280 ms 1048.6 |
| 524288   |  0.4956 ms 1083.2 |  0.4874 ms 1101.4 |  0.6420 ms  836.2 |  0.4864 ms 1103.8 |
=== run 3 ===
ch06 bench: K=128, cudaEvent min-of-20, warmup 3 (fp32, read+write)
| N        | rms_norm               | rms_norm_vec4          | layer_norm             | layer_norm_vec4        |
|          |   (ms / effective GB/s) |
| 8192     |  0.0133 ms  630.2 |  0.0133 ms  630.2 |  0.0143 ms  585.1 |  0.0133 ms  630.2 |
| 131072   |  0.1147 ms 1170.3 |  0.1106 ms 1213.6 |  0.1475 ms  910.2 |  0.1096 ms 1225.0 |
| 524288   |  0.4372 ms 1227.8 |  0.4188 ms 1281.9 |  0.5632 ms  953.3 |  0.4864 ms 1103.8 |
```

### 故障注入与 Racecheck

```console
$ work=$(mktemp -d "$root/ch06-variants.XXXXXX")
$ mkdir -p "$work/book/tests"
$ cp "$root/src/kernels/interview/"{base,common}.cuh "$work/"
$ cp "$root/src/kernels/interview/book/tests/"{ch06_norm.cu,common_test.h} "$work/book/tests/"
$ cd "$work/book/tests"
$ export CUDA_VISIBLE_DEVICES=7
$ nvcc="$root/nvcc/bin/nvcc"
$ san="$root/sanitizer/compute-sanitizer/compute-sanitizer"
$ flags=(-arch=sm_80 -std=c++20 -O2 -lineinfo -I"$root/cudart/include" -I"$root/cccl/include" -I"$root/cublas/include" -L"$root/cudart/lib")
$ "$nvcc" "${flags[@]}" ch06_norm.cu -o baseline
$ "$san" --tool racecheck --error-exitcode 99 ./baseline > "$root/ch06-race-baseline.log" 2>&1 || { rc=$?; echo "baseline status=$rc"; }
$ cp ch06_norm.cu original.cu
$ sed -i 's/rms_norm<<<N, 128>>>/rms_norm<256><<<N, 256>>>/g' ch06_norm.cu
$ "$nvcc" "${flags[@]}" ch06_norm.cu -o wide
$ ./wide > "$root/ch06-wide.log" 2>&1 || { rc=$?; echo "wide status=$rc"; test "$rc" -eq 1; }
wide status=1
$ cp original.cu ch06_norm.cu
$ sed -i '/__syncthreads();.*必须等待 s_variance/d' ../../base.cuh
$ "$nvcc" "${flags[@]}" ch06_norm.cu -o no-barrier
$ "$san" --tool racecheck --racecheck-report analysis --error-exitcode 99 ./no-barrier > "$root/ch06-race-no-barrier.log" 2>&1 || { rc=$?; echo "no-barrier status=$rc"; test "$rc" -eq 99; }
no-barrier status=99
$ cat "$root/ch06-wide.log"
ch06 norm test: N=512 K=128 (CPU fp64 reference, tol=1e-03)
FAIL rms_norm: max_abs_err=1.032e+00 (tol=1.0e-03)  first_bad_index=0
PASS rms_norm_vec4: max_abs_err=4.392e-07 (tol=1.0e-03)
PASS layer_norm: max_abs_err=4.991e-07 (tol=1.0e-03)
PASS layer_norm_vec4: max_abs_err=5.318e-07 (tol=1.0e-03)
ch06 FAILED: 1 case(s)
```

以下为上面两条 `racecheck` 命令重定向到日志的原始输出，按基线、缺屏障变体的顺序排列：

```text
========= COMPUTE-SANITIZER
ch06 norm test: N=512 K=128 (CPU fp64 reference, tol=1e-03)
PASS rms_norm: max_abs_err=4.392e-07 (tol=1.0e-03)
PASS rms_norm_vec4: max_abs_err=4.392e-07 (tol=1.0e-03)
PASS layer_norm: max_abs_err=4.991e-07 (tol=1.0e-03)
PASS layer_norm_vec4: max_abs_err=5.318e-07 (tol=1.0e-03)
ch06 ALL PASS
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
========= COMPUTE-SANITIZER
========= Error: Race reported between Write access at void layer_norm<(int)128>(float *, float *, float, float, int, int)+0x640 in /local/liujiale/ch07-run/ch06-variants.0FjZsm/base.cuh:753
=========     and Read access at void layer_norm<(int)128>(float *, float *, float, float, int, int)+0x670 in /local/liujiale/ch07-run/ch06-variants.0FjZsm/base.cuh:756 [3160 hazards]
=========
ch06 norm test: N=512 K=128 (CPU fp64 reference, tol=1e-03)
PASS rms_norm: max_abs_err=4.392e-07 (tol=1.0e-03)
PASS rms_norm_vec4: max_abs_err=4.392e-07 (tol=1.0e-03)
FAIL layer_norm: max_abs_err=8.035e+01 (tol=1.0e-03)  first_bad_index=224
PASS layer_norm_vec4: max_abs_err=5.318e-07 (tol=1.0e-03)
ch06 FAILED: 1 case(s)
========= Target application returned an error
========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)
```
