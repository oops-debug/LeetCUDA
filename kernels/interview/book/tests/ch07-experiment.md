# 第 7 章实验记录：RoPE、矩阵转置与 Bank Conflict

## 环境与复现

2026-12-07，在 NVIDIA A100-SXM4-80GB（GPU 7，`sm_80`，L2 40 MiB，MIG 关闭）上运行。驱动为 `550.144.03`，CUDA Toolkit 12.4（`nvcc V12.4.131`），宿主编译器为 GCC 11.4.0。`base.cuh` 使用 `a36694c` 的源码，未修改三个 kernel。测试程序在计时区间外初始化输入，两种转置实现使用同一份 FP32 数据。

在仓库根目录执行（`NVCC` 默认是 `/usr/local/cuda/bin/nvcc`；如使用独立工具链，先设置为对应的可执行文件路径）：

```bash
cd kernels/interview/book/tests
export CUDA_VISIBLE_DEVICES=7  # 按实际空闲卡调整
bash build_tests.sh --arch sm_80 --ch ch07
for run in 1 2 3; do
  .build/ch07_rope_transpose --bench
done
python3 ch07_bank_conflicts.py
```

本次远端使用拆分安装的 CUDA 组件，先设置了以下变量，再运行上述测试命令：

```bash
root=/local/liujiale/ch07-run
export NVCC="$root/nvcc/bin/nvcc"
export NVCC_PREPEND_FLAGS="-I$root/cudart/include -I$root/cccl/include -I$root/cublas/include -L$root/cudart/lib"
```

远端原始日志位于 `$root/ch07-test.log` 和 `$root/ch07-bench.log`，完整输出见下方「远端命令与原始输出」。

## GPU 正确性测试

CPU FP64 作为参考，最大绝对误差阈值为 `1e-3`。

| Kernel | 输入规模 | 最大绝对误差 | 结果 |
| --- | --- | ---: | --- |
| `rope` | 序列长度 128，每 token 64 对相邻分量 | `7.099e-06` | PASS |
| `mat_transpose` | 512 × 512 | `0.000e+00` | PASS |
| `mat_transpose_padded` | 512 × 512 | `0.000e+00` | PASS |

两种转置输出的逐元素一致性检查也通过。该测试使用对齐尺寸，不验证边缘 tile 或长序列 RoPE。

## A100 矩阵转置性能

每种实现每轮预热 3 次，用 CUDA event 采样 20 次单次 kernel 耗时并取最小值。下表取第 1 轮（四档的加速比都等于三轮加速比的中位数），并列出三轮范围。有效带宽按 `2 × M² × sizeof(float) / 时间` 计算，使用十进制 GB/s，不是硬件计数器测得的 DRAM 带宽。

| FP32 方阵边长 M | 输入 + 输出工作集 | Naive 耗时 / 有效带宽 | Padded 耗时 / 有效带宽 | 加速比（3 轮范围） |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 2 MiB | 0.0102 ms / 204.8 GB/s | 0.0082 ms / 256.0 GB/s | 1.25×（1.25–1.25×） |
| 1024 | 8 MiB | 0.0154 ms / 546.1 GB/s | 0.0102 ms / 819.2 GB/s | 1.50×（1.50–1.50×） |
| 2048 | 32 MiB | 0.0461 ms / 728.2 GB/s | 0.0256 ms / 1310.7 GB/s | 1.80×（1.80–1.80×） |
| 8192 | 512 MiB | 0.6328 ms / 848.4 GB/s | 0.3328 ms / 1613.2 GB/s | 1.90×（1.90–1.93×） |

前三档的工作集可容纳于 L2，8192 档远超 L2。A100 在 8192 档的加速比约为 1.90×，高于 2048 档的 1.80×；与正文 Blackwell 实测中大矩阵的加速比回落不同。未采集 Nsight Compute 计数器，不能从这些耗时确定缓存命中率，也不能把 naive 到 padded 的全部收益归因于 padding：两者还改变了全局写入模式和线程分工。

## Bank conflict 地址模拟

[模拟脚本](ch07_bank_conflicts.py)枚举 `block(16,16)` 的全部 warp。每个固定 `i` 或 `j` 对应一条标量指令，按 32 位字地址 `word % 32` 分组，统计每个 bank 上不同字地址的数量，取最大值作为该指令的冲突度。以下是 CPU 地址模型结果，并非 GPU profiler 计数。

| 每线程处理行数 | PAD | Tile | 写 shared memory | 转置读 shared memory |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 64 × 16 | 2-way | 16-way |
| 4 | 1 | 64 × 17 | 2-way | 2-way |
| 4 | 2 | 64 × 18 | 2-way | 4-way |
| 4 | 4 | 64 × 20 | 无冲突 | 8-way |
| 2 | 1 | 32 × 17 | 2-way | 无冲突 |

保持每线程 4 行时，转置读的相邻 `tx` 字步长为 `4 × (16 + PAD)`；模 32 后，`PAD=1/2/4` 分别为 4、8、16，padding 增大并不一定更好。改成每线程 2 行且保留 `PAD=1` 后，步长变为 `2 × 17 ≡ 2 (mod 32)`：同一 warp 内两组 `ty` 分别覆盖 16 个偶数和 16 个奇数 bank，所以转置读无冲突，但写侧仍为 2-way。变体只做了地址模拟，未编译或测量变体 kernel 的 GPU 性能。

## 远端命令与原始输出

以下 `$` 行为实际执行的远端 Bash 命令（多行输入用 `>` 表示）。正确性和基准输出取自原始日志，地址模拟输出取自同一脚本的现场复跑。

### 正确性与三轮基准

```console
$ root=/local/liujiale/ch07-run
$ cd "$root/src/kernels/interview/book/tests"
$ export NVCC="$root/nvcc/bin/nvcc" CUDA_VISIBLE_DEVICES=7
$ export NVCC_PREPEND_FLAGS="-I$root/cudart/include -I$root/cccl/include -I$root/cublas/include -L$root/cudart/lib"
$ bash build_tests.sh --arch sm_80 --ch ch07 | tee "$root/ch07-test.log"
== ch07_rope_transpose.cu (sm_80)
ch07 rope/transpose test (CPU fp64 reference, tol=1e-03)
PASS rope: max_abs_err=7.099e-06 (tol=1.0e-03)
PASS mat_transpose: max_abs_err=0.000e+00 (tol=1.0e-03)
PASS mat_transpose_padded: max_abs_err=0.000e+00 (tol=1.0e-03)
ch07 ALL PASS
ALL OK
$ {
>   date -Is
>   "$NVCC" --version
>   nvidia-smi -i 7 --query-gpu=name,driver_version,memory.used,utilization.gpu,mig.mode.current --format=csv
>   for run in 1 2 3; do
>     echo "=== run $run ==="
>     .build/ch07_rope_transpose --bench
>   done
> } | tee "$root/ch07-bench.log"
2026-12-07T19:57:36+08:00
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Thu_Mar_28_02:18:24_PDT_2024
Cuda compilation tools, release 12.4, V12.4.131
Build cuda_12.4.r12.4/compiler.34097967_0
name, driver_version, memory.used [MiB], utilization.gpu [%], mig.mode.current
NVIDIA A100-SXM4-80GB, 550.144.03, 1 MiB, 0 %, Disabled
=== run 1 ===
ch07 bench: square transpose, cudaEvent min-of-20, warmup 3 (fp32)
| M      | mat_transpose (naive)      | mat_transpose_padded       | speedup  |
| 512    |  0.0102 ms  204.8 GB/s |  0.0082 ms  256.0 GB/s |  1.25x |
| 1024   |  0.0154 ms  546.1 GB/s |  0.0102 ms  819.2 GB/s |  1.50x |
| 2048   |  0.0461 ms  728.2 GB/s |  0.0256 ms 1310.7 GB/s |  1.80x |
| 8192   |  0.6328 ms  848.4 GB/s |  0.3328 ms 1613.2 GB/s |  1.90x |
=== run 2 ===
ch07 bench: square transpose, cudaEvent min-of-20, warmup 3 (fp32)
| M      | mat_transpose (naive)      | mat_transpose_padded       | speedup  |
| 512    |  0.0102 ms  204.8 GB/s |  0.0082 ms  256.0 GB/s |  1.25x |
| 1024   |  0.0154 ms  546.1 GB/s |  0.0102 ms  819.2 GB/s |  1.50x |
| 2048   |  0.0461 ms  728.2 GB/s |  0.0256 ms 1310.7 GB/s |  1.80x |
| 8192   |  0.6339 ms  847.0 GB/s |  0.3287 ms 1633.3 GB/s |  1.93x |
=== run 3 ===
ch07 bench: square transpose, cudaEvent min-of-20, warmup 3 (fp32)
| M      | mat_transpose (naive)      | mat_transpose_padded       | speedup  |
| 512    |  0.0102 ms  204.8 GB/s |  0.0082 ms  256.0 GB/s |  1.25x |
| 1024   |  0.0154 ms  546.1 GB/s |  0.0102 ms  819.2 GB/s |  1.50x |
| 2048   |  0.0461 ms  728.2 GB/s |  0.0256 ms 1310.7 GB/s |  1.80x |
| 8192   |  0.6328 ms  848.4 GB/s |  0.3338 ms 1608.2 GB/s |  1.90x |
```

### Bank conflict 地址模拟

```console
$ cd /local/liujiale/ch07-run/src/kernels/interview/book/tests
$ python3 -I ch07_bank_conflicts.py
rows/thread  PAD  tile    store degree(s)  load degree(s)
          4    0  64x16              [2]  [16]
          4    1  64x17              [2]  [2]
          4    2  64x18              [2]  [4]
          4    4  64x20              [1]  [8]
          2    1  32x17              [2]  [1]
```
