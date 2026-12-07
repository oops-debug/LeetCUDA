# 第6章 归一化：RMSNorm 与 LayerNorm

## 6.1 本章导读

在现代大语言模型（LLM）的结构中，归一化（Normalization）就像模型的“呼吸”一样频繁：每一个标准的 Transformer Block 至少包含两个归一化层（在 Pre-Norm 结构中分别置于 Attention 之前和 MLP 之前）。对 LLaMA、Mistral 等主流开源大模型而言，这两处全部采用 **RMSNorm**；对 GPT-2、BERT 以及大量多模态模型而言，采用的则是经典的 **LayerNorm**。在一次典型的 7B 模型前向推理中，归一化层的调用次数与 Attention 层完全同阶，是名副其实的超高频核心算子。

从计算结构上看，它们与第 4 章的 Softmax 属于同一个“行内协作”家族：**行内所有元素协同归约出一个全局统计量，再把统计量广播回所有线程做逐元素缩放**。但在工程实现上，归一化算子是极其典型的**访存受限（Memory-Bound）算子**——每个元素只需读 4 字节、写 4 字节，计算量仅有区区两三次浮点乘加，算术强度极低（$AI \approx 0.3 \sim 0.6$ FLOP/Byte）。在算力严重过剩、显存带宽紧绷的背景下，性能优化的唯一抓手非常明确：

1. **算法维度的依赖削减**：能不能从算法上斩断数据依赖，少做一次规约和线程同步？（1-pass 优于 2-pass）；
2. **访存维度的吞吐压榨**：能不能用 128 位向量化把显存带宽跑满？（vec4 将访存指令削减至 1/4）。

本章将坚守**严密的工程与数学逻辑，绝不删减任何优化原理，结合 4 个 CUDA Kernel 源码循序渐进推进**：

- 第一阶段 **标量基线：从 2-Pass 到 1-Pass**：从经典的 LayerNorm（均值方差双重归约，2-pass）讲起，深入分析其依赖链无法直接合并为单遍扫描的数值隐患（灾难性抵消）；进而通过能量分解恒等式，逻辑严密地推导出 RMSNorm 为什么能拿掉均值中心化（1-pass），将规约与同步开销直接腰斩；
- 第二阶段 **访存极限：128-bit 向量化**：引入 `float4` 向量化访存，将单线程访存宽度拓宽 4 倍；并深入剖析 2-Pass 向量化中极其关键的“跨 Pass 寄存器生命周期复用”机制。

## 6.2 为什么归一化是纯粹的访存受限算子？

**行内计算的三段式节拍：**

1. **第一段：行内归约（Reduce）**：对长度为 $K$ 的一行求统计量（LayerNorm 需求和 $S_1 = \sum x_k$ 与离均差平方和，RMSNorm 只需平方和 $S_2 = \sum x_k^2$）；
2. **第二段：统计量广播（Broadcast）**：0 号线程算好缩放系数标量，通过共享内存广播给所有存活线程；
3. **第三段：逐元素变换与写回（Elementwise Transform）**：各线程读原值，乘缩放、加偏置写回全局显存。

**One-Row-One-Block（一行一个 Block）的映射范式：**\
网格配置为 `grid(N)`（$N$ 为总行数），每个 block 独占一行 $K=128$ 列。在标量版中，`block(128)` 每线程一列，4 个 warp 内部执行两级归约；在向量化 vec4 版中，`block(32)` 每线程一条 `float4`，单 warp 直接退化为极速单级归约！

![One-Row-One-Block 行划分机制](../figures/ch06-norm-preview/fig-6-3.svg)

*图 6-3：One-Row-One-Block 行划分机制：矩阵行映射、标量版 4 Warp 规约与 vec4 单 Warp 向量化对比*

**核心解惑：既然已经一行一个 Block，为什么还要 Block Reduce？**

初学者常常会困惑：既然一行数据已经完整分配给了一个 Block，那为什么还需要兴师动众地做一次 `block_reduce`？\
答案在于 GPU 极其严苛的**线程私有存储模型**：

1. **处理一行的是“整个 Block 的几十上百个线程”，而不是“单个线程”**。在 $K=128$ 的标量版本中，线程 0 拿着 $x_0$，线程 1 拿着 $x_1$……线程 127 拿着 $x_{127}$。每个线程的寄存器是物理上严格隔离的信息孤岛！没有任何单个线程能直接看见其他兄弟线程手中的数据。
2. **归一化的数学本质要求跨越全部 $K$ 个元素计算全局统计量**（RMSNorm 的分母需要 $\sum_{k=0}^{K-1} x_k^2$，LayerNorm 的均值需要 $\sum_{k=0}^{K-1} x_k$）。此时每个线程手里仅持有私有平方值 $x_k^2$，为了算出这个全行总和，Block 内的所有线程**必须跨线程通信、通过树状折叠将分散的局部数值聚合为一个总和**——这就是 Block Reduce 的核心使命！
3. **为什么不能由单线程循环处理一整行？**如果让 1 个线程串行循环累加 128 个数，GPU 显存控制器将退化为单线程非合并访问，32 字节显存事务中仅有效利用 4 字节，总线带宽利用率瞬间暴跌至不足 $3\%$，且长达数百周期的访存延迟完全无法隐藏。
4. **为什么规约后还需要一次全块广播？**当 Block Reduce 结束的瞬间，全行统计量只汇聚在 0 号线程手中。0 号线程算出缩放标量 $s = 1/\mathrm{RMS}$ 后，必须通过共享内存与 `__syncthreads()` 将该标量分发给所有线程，每个线程才能各自完成手中的逐元素缩放（$y_k = x_k \cdot s$）。

简而言之：**One-Row-One-Block 解决的是数据如何在多线程间并发吞吐（“分”），而 Block Reduce 解决的是并发之后如何以对数复杂度重新聚合出全局统计量（“合”）。二者构成了并行计算不可分割的闭环。**

## 6.3 第一阶段：标量基线——从 LayerNorm 到 RMSNorm

### 1. LayerNorm 的定义式与 2-Pass 依赖锁死

$$
\mu = \frac{1}{K}\sum_{k=1}^{K} x_k, \qquad \sigma^2 = \frac{1}{K}\sum_{k=1}^{K}(x_k - \mu)^2, \qquad y_k = \frac{x_k - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot g + b
$$

想要算每一项的离均差平方 $(x_k - \mu)^2$，**必须先知道全行均值 $\mu$**！这构成了强依赖链：必须先跑一遍规约算出 $\mu$ 并同步广播，才能开始跑第二遍规约算方差 $\sigma^2$。LayerNorm 强制执行 2 次 block 归约和 4 次线程同步！

**深入剖析：LayerNorm 能否强行改造成 1-Pass？灾难性抵消的数值深渊**

数学上，方差可以展开为平方的均值减去均值的平方：

$$
\sigma^2 = \frac{1}{K}\sum_{k=1}^K x_k^2 - \mu^2 = \frac{S_2}{K} - \left(\frac{S_1}{K}\right)^2
$$

理论上，我们可以在一次扫描中同时累加一阶和 $S_1$ 与二阶和 $S_2$。**然而，在工业界工程实现中，这种做法是极度危险的禁忌！**\
其致命缺陷在于**灾难性抵消（Catastrophic Cancellation）**：当输入数据的均值远大于方差时（$|\mu| \gg \sigma$，例如数据在 1000 附近剧烈波动，而方差只有 0.1 甚至更小），$\frac{S_2}{K}$ 与 $\mu^2$ 会变成两个在有效数字高位完全重合的极大数（形如 $1000000.1 - 1000000.0$）。在 fp32 有限的 24 位尾数（约 7 位有效十进制数字）下，低位的真实波动信息会在浮点对齐阶段被硬件无情截断抹平！相减后不仅方差产生严重数值失真，甚至可能因为微小的浮点舍入差错直接算出一个负数，导致开根号产生无穷无尽的 `NaN`！\
因此，在 fp32 标量实现下，**2-Pass 是保证绝对数值正确性的最稳健工业解**。

```cpp
// base.cuh L733-758: layer_norm (2-pass 标准实现)
template <const int kNumThreads = 128>
__global__ void layer_norm(float *x, float *y, float g, float b, int N, int K) {
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float epsilon = 1e-5f;

  __shared__ float s_mean;
  __shared__ float s_variance;
  float value = (idx < N * K) ? x[idx] : 0.0f;

  // Pass 1: compute mean
  float sum = block_reduce_sum<kNumThreads>(value);
  if (tid == 0)
    s_mean = sum / (float)K;
  __syncthreads(); // 必须等待 s_mean 对所有线程可见

  // Pass 2: compute variance = (x - mean)²
  float variance = (value - s_mean) * (value - s_mean);
  variance = block_reduce_sum<kNumThreads>(variance);
  if (tid == 0)
    s_variance = rsqrtf(variance / (float)K + epsilon); // 1/std
  __syncthreads(); // 必须等待 s_variance 对所有线程可见

  if (idx < N * K)
    y[idx] = ((value - s_mean) * s_variance) * g + b;
}
```

### 2. 终极化简：能量分解恒等式与 RMSNorm（1-Pass 跃迁）

展开方差公式移项，便得到经典的**能量分解恒等式**：

$$
\frac{1}{K}\sum_{k=1}^{K} x_k^2 = \sigma^2 + \mu^2
$$

代入 RMSNorm 的均方根定义式：

$$
\mathrm{RMS}(x) = \sqrt{\frac{1}{K}\sum_{k=1}^{K} x_k^2 + \epsilon} = \sqrt{\sigma^2 + \mu^2 + \epsilon}
$$

![分母的能量分解](../figures/ch06-norm-preview/fig-6-2.svg)

*图 6-2：分母的能量分解：LayerNorm 只除交流波动，RMSNorm 除去直流与波动总和。深度网络中 μ≈0，去中心化精度无损，却换来从 2-pass 到 1-pass 的巨大飞跃。*

**三层深刻的物理与工程内涵**

1. **能量分解视角**：一个向量的总能量（平方和均值），严格等于它的**交流波动分量 $\sigma^2$** 加上它的**直流偏置分量 $\mu^2$**！LayerNorm 的分母只除以纯波动 $\sqrt{\sigma^2 + \epsilon}$；而 RMSNorm 的分母则除以总能量（波动 $+$ 直流）。
2. **精度无损的深层机理**：在深度 Transformer 模型的实际隐藏层中，特征分布的一阶矩（均值）高度对称于零点（$\mu \approx 0$），直流分量微乎其微。因此 $\sqrt{\sigma^2 + \mu^2 + \epsilon} \approx \sqrt{\sigma^2 + \epsilon}$。**拿掉中心化减均值操作，模型精度完全不掉点！**
3. **系统维度的彻底解放**：拿掉减均值操作，彻底打碎了等待均值 $\mu$ 的数据死锁！**每个线程读入数据的瞬间，立即可在私有寄存器中当场计算平方并直接累加！**整个算子直接跃迁为纯粹的 1-Pass，规约次数从 2 次减为 1 次，同步次数从 4 次腰斩为 2 次！

```cpp
// base.cuh L677-692: rms_norm (1-pass 标准实现)
template <const int kNumThreads = 128>
__global__ void rms_norm(float *x, float *y, float g, int N, int K) {
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float epsilon = 1e-5f;

  __shared__ float s_variance;
  float value = (idx < N * K) ? x[idx] : 0.0f;
  float variance = value * value; // 寄存器当场算平方！
  variance = block_reduce_sum<kNumThreads>(variance); // 仅需 1 次规约！
  if (tid == 0)
    s_variance = rsqrtf(variance / (float)K + epsilon); // 1/rms(x)
  __syncthreads(); // 仅需 1 次广播同步！
  if (idx < N * K)
    y[idx] = (value * s_variance) * g;
}
```

![RMSNorm 1-pass 与 LayerNorm 2-pass 的归约数据流全景对比](../figures/ch06-norm-preview/fig-6-1.svg)

*图 6-1：RMSNorm 1-pass 与 LayerNorm 2-pass 的归约数据流全景对比*

## 6.4 第二阶段：访存极限——向量化（vec4）将指令数削减 3/4

利用 `float4`（128-bit，16 字节），每个线程单指令搬运 4 个连续 float：

- **指令数削减至 1/4**：大幅缓解 SM 指令发射队列拥塞；
- **Block 线程数从 128 压缩为 32（单 Warp 极速退化）**：刚好构成单个完整 Warp！两级规约在编译期直接折叠抹去第二级共享内存中转，退化为 Warp 内蝶形单级规约！
- **对齐约束**：要求行宽 $K \% 4 == 0$ 且内存地址严格 16 字节对齐，否则硬件直接抛出 `misaligned address` 异常。

### RMSNorm 向量化：`rms_norm_vec4`

```cpp
// base.cuh L699-721: rms_norm_vec4
template <const int kNumThreads = 128 / 4>
__global__ void rms_norm_vec4(float *x, float *y, float g, int N, int K) {
  int tid = threadIdx.x;
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const float epsilon = 1e-5f;

  __shared__ float s_variance;
  float4 reg_x = FLOAT4(x[idx]); // 单指令搬 16 字节！
  float variance = (idx < N * K) ? (reg_x.x * reg_x.x + reg_x.y * reg_x.y +
                                    reg_x.z * reg_x.z + reg_x.w * reg_x.w)
                                 : 0.0f; // 寄存器内 FMA 快速折叠
  variance = block_reduce_sum<kNumThreads>(variance);
  if (tid == 0)
    s_variance = rsqrtf(variance / (float)K + epsilon);
  __syncthreads();
  float4 reg_y;
  reg_y.x = reg_x.x * s_variance * g;
  reg_y.y = reg_x.y * s_variance * g;
  reg_y.z = reg_x.z * s_variance * g;
  reg_y.w = reg_x.w * s_variance * g;
  if (idx < N * K)
    FLOAT4(y[idx]) = reg_y;
}
```

### LayerNorm 向量化与跨 Pass 寄存器生命周期复用：`layer_norm_vec4`

**高手的寄存器生命周期编排**

Pass 1 读完数据后，Pass 2 还要用到原值。如果重新从显存读一遍，访存带宽将遭到毁灭性破坏！\
源码的做法是**跨 Pass 寄存器复用**：\
1\. 初始阶段：`float4 reg_x = FLOAT4(x[idx])`（全局显存全生命周期仅读 1 遍）；\
2\. Pass 1 算完均值后，立即在寄存器中计算 `reg_x_hat = reg_x - s_mean`，**显式终结 `reg_x` 的生命周期释放寄存器**；\
3\. Pass 2 的方差累加与最终缩放写回，全部直接从 `reg_x_hat` 寄存器取数！数据自始至终在片上寄存器流转，彻底消除了显存重读开销。

```cpp
// base.cuh L765-800: layer_norm_vec4
  float4 reg_x = FLOAT4(x[idx]); // 全局显存仅读 1 次！
  float value = (idx < N * K) ? (reg_x.x + reg_x.y + reg_x.z + reg_x.w) : 0.0f;

  float sum = block_reduce_sum<kNumThreads>(value);
  if (tid == 0)
    s_mean = sum / (float)K;
  __syncthreads();

  // 跨 Pass 寄存器复用：reg_x - s_mean 存入 reg_x_hat，随后释放 reg_x
  float4 reg_x_hat;
  reg_x_hat.x = reg_x.x - s_mean;
  reg_x_hat.y = reg_x.y - s_mean;
  reg_x_hat.z = reg_x.z - s_mean;
  reg_x_hat.w = reg_x.w - s_mean;

  float variance = reg_x_hat.x * reg_x_hat.x + reg_x_hat.y * reg_x_hat.y +
                   reg_x_hat.z * reg_x_hat.z + reg_x_hat.w * reg_x_hat.w;
  variance = block_reduce_sum<kNumThreads>(variance);
  if (tid == 0)
    s_variance = rsqrtf(variance / (float)K + epsilon);
  __syncthreads();

  float4 reg_y;
  reg_y.x = reg_x_hat.x * s_variance * g + b;
  reg_y.y = reg_x_hat.y * s_variance * g + b;
  reg_y.z = reg_x_hat.z * s_variance * g + b;
  reg_y.w = reg_x_hat.w * s_variance * g + b;
  if (idx < N * K)
    FLOAT4(y[idx]) = reg_y;
```

## 6.5 硬件底座：rsqrtf 指令与 Block 规约复用

**单指令硬件倒数平方根（`rsqrtf`）：**\
CUDA 的 `rsqrtf` 被编译器直接映射到底层的 **MUFU.RSQ（特殊功能单元倒数平方根）** 硬件指令，单指令即可完成，最大误差仅约 2 ulp。手写 `1.0f / sqrtf()` 会被拆成开方加除法两条慢速指令，延迟高出数十周期。

**运算顺序与 $\epsilon$ 的相对扰动陷阱：**\
必须严格写为 `rsqrtf(variance / K + epsilon)`。如果误写成 `rsqrtf((variance + epsilon) / K)`，$\epsilon$ 实际上被除数放小了 $K$ 倍（在 $K=128$ 时被缩小至 $10^{-7}$ 以下），导致数值防除零保护完全失效，引发严重浮点漂移！

## 6.6 性能实测与深度剖析

在配备 72GB 显存的 NVIDIA RTX PRO 5000（Blackwell sm_120）上的实测数据：

| 矩阵规模 $N$（行数） | `rms_norm` | `rms_norm_vec4` | `layer_norm` | `layer_norm_vec4` |
| --- | --- | --- | --- | --- |
| 8,192 行（L2 纯驻留） | 0.0104 ms / 809 GB/s | 0.0101 ms / 832 GB/s | 0.0109 ms / 771 GB/s | 0.0107 ms / 783 GB/s |
| 131,072 行（中等规模，vec4 爆发区） | 0.1289 ms / 1041 GB/s | **0.1107 ms / 1212 GB/s** | 0.1384 ms / 970 GB/s | **0.1118 ms / 1201 GB/s** |
| 524,288 行（HBM 饱和） | 0.5019 ms / 1070 GB/s | 0.5059 ms / 1061 GB/s | 0.5369 ms / 1000 GB/s | 0.5084 ms / 1056 GB/s |

**三大规模背后的存储层次因果剖析**

1. **L2 纯驻留档（8K 行，8MB 数据）**：数据完全装在 96MB L2 缓存内，kernel 耗时仅 10 微秒。此时 Driver Launch 开销占主导，vec4 收益只有微弱的 2% 左右；
2. **中等规模档（130K 行，128MB 数据）——vec4 黄金爆发区**：输入数据（64MB）基本驻留在 L2，写回部分引起逐出。此时 SM 指令发射队列和片上 L1/L2 缓存控制器成为关键瓶颈。**向量化将指令数压缩至 1/4 后，极大地疏通了指令发射拥塞**，vec4 版本带宽直接暴拉至 **1201~1212 GB/s（性能提升 16.4% ~ 23.8%）**！
3. **HBM 饱和档（520K 行，512MB 数据）**：数据远超片上缓存，瓶颈彻底转移至片外 HBM 物理引脚总线。此时即使是标量版也能跑满总线，4 个 Kernel 全部收敛于 1000~1070 GB/s 的 DRAM 物理极限。
4. **1-Pass 收益的普遍性**：无论在 L2 档还是 HBM 档，`rms_norm` 相比 `layer_norm` 的耗时均稳稳降低 **6.5% ~ 7.0%**！证明归一化算子数据体积极小，省掉的那一次 block reduce 与两次全局同步自始至终位于硬件执行的关键路径上。

## 6.7 常见坑与避坑指南

**坑一：模板参数与行宽 K 强绑定**

标量版要求 `kNumThreads == K`。若行宽小于模板参数，一个 block 内多余的线程会直接侵入相邻行的数据区间，造成灾难性的跨行污染！

**坑二：vec4 访存的 16 字节对齐崩溃**

使用 `float4` 向量化加载的前提是行宽 $K$ 必须是 4 的倍数且首地址 16 字节对齐。直接在未对齐的张量切片上强转指针调用，会在硬件层触发 `misaligned address` 异常退出。

**坑三：写入共享标量后漏掉 \__syncthreads()**

0 号线程写入 `s_mean` 或 `s_variance` 之后必须显式同步。归约内部同步仅覆盖归约数组，新变量必须建立全新屏障，否则会偶发数据竞争导致计算错误。

**坑四：越界 Padding 必须填 0**

算平方和时越界线程必须填 0（$0^2=0$ 不污染求和）。若粗心填入大数或负无穷，平方后瞬间溢出为 `inf` 导致整行全毁！

## 6.8 面试要点速查

**Q1：LayerNorm 与 RMSNorm 的本质数学关系是什么？**

依据能量分解恒等式 $\frac{1}{K}\sum x_k^2 = \sigma^2 + \mu^2$。LayerNorm 只对波动方差 $\sigma^2$ 做归一化，具备平移不变性；RMSNorm 对总能量 $\sigma^2 + \mu^2$ 做归一化。在深度模型中特征均值 $\mu \approx 0$，因此去掉均值中心化后精度几乎完全不掉点。

**Q2：为什么 RMSNorm 比 LayerNorm 运行更快？**

归约量从两个（均值 $\mu$ 与离均差方差 $\sigma^2$ 的串联依赖链）直接缩减为一个（平方和 $S_2$）。Kernel 结构从 2-pass 跃迁为 1-pass，规约次数从 2 次减为 1 次，Block 级同步从 4 次腰斩为 2 次。在 Blackwell GPU 上实测耗时稳降约 7%。

**Q3：LayerNorm 能不能改造成 1-Pass？代价是什么？**

可以。利用公式 $\sigma^2 = S_2/K - \mu^2$，可以在单次归约中同时累加 $S_1$ 与 $S_2$。但代价是严重的数值稳定性风险：当数据均值远大于方差时（$|\mu| \gg \sigma$），两个极其相近的大数相减会引发灾难性抵消（Catastrophic Cancellation），导致算出的方差严重失真甚至为负数。

**Q4：向量化 vec4 版本为什么能将带宽拉高 20% 以上？**

使用 `float4` 单指令加载 16 字节，将访存指令数压降至 1/4，极大释放了发射队列和片上缓存压力；同时将 Block 线程规模压缩至 32 个（单 Warp），使 Block 归约直接退化为单级 Warp 蝶形规约，抹平了第二级共享内存同步开销。

**Q5：为什么 0 号线程写入 s_variance 之后必须另加一次 \__syncthreads()？**

因为归约模板内部的同步屏障只能保证归约中间数组的可见性。对外部新开辟的共享标量 `s_variance`，写-读之间必须建立全新的全 Block 内存可见性屏障，否则其他线程会偶发读到脏数据产生数据竞争。
