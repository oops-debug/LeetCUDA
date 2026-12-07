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

远端原始日志均在 `/local/liujiale/ch07-run`：`ch06-test.log`、`ch06-bench.log`、`ch06-wide.log`、`ch06-race-baseline.log`、`ch06-race-no-barrier.log`。
