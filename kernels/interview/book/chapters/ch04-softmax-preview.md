# 第4章 Softmax 三级递进：从 naive 到 online

## 4.1 本章导读

Softmax 随处可见：语言模型输出头用它把 logit 变成概率分布，注意力机制 $\mathrm{softmax}(QK^{\top}/\sqrt{d})$（第 15 章的核心算子）用它给 token 动态打分，MoE 的门控网络也靠它分配专家权重。虽然数学定义只有简洁的一行，但在 GPU 上写出一个又快又不出错的 Softmax，要同时跨过两座大山：**数值稳定性**（$e^{x}$ 极易发生浮点上溢）与**访存与同步开销**（多扫一遍全局显存就多一轮同步和访存延迟）。

为了彻底解决这两个问题，工业界经历了清晰的“三级递进”演化路线。本章将告别脱节的纯理论推导，**以问题为驱动、结合 CUDA 源码逐步演进**，带你一行行吃透优化思路：

- Level 1 naive **按定义直译**（`softmax_per_token`）：直接照抄数学定义，单遍扫描最简实现，亲手验证为什么它在真实场景中“遇大数必死”；
- Level 2 safe **减 Max 2-Pass**（`safe_softmax_per_token`）：利用平移不变性减去全行 max，通过两次 block 归约换来绝对的数值安全，成为现代推理引擎的工业标配；
- Level 3 online **1-Pass 融合归约**（`online_safe_softmax_per_token`）：打破“必须先知全行 max 才能算指数和”的思维定势，引入 $(m,\ell)$ 双状态动态缩放与二元合并，用一次融合归约重回单遍扫描，奠定 FlashAttention 的数学基石。

## 4.2 问题与动机：GPU 上的 Softmax 难在哪？

**矛盾一：$e^{x}$ 极易发生浮点溢出（数值安全底线）**\
在 Transformer Attention 中，logit 是 $Q$ 与 $K$ 行向量的点积，数值随序列长度、训练阶段和位置编码大幅漂移，训练初期 logit 突破 100 屡见不鲜。然而，单精度浮点数（fp32）的最大能表示正数只有约 $3.4\times 10^{38}$。只要输入里的 $x > 88.72$，$e^{89}$ 就会瞬间打爆 fp32 上限，变成 `inf`。一旦分母变成 `inf`，溢出项输出 `inf/inf = NaN`，其他项被压成 0，整行概率全毁！因此防止溢出不是可选优化，而是正确性底线。

**矛盾二：每多一遍全局扫描，就多付出成倍的显存与同步代价（性能瓶颈）**\
为了解决溢出，教科书的 safe softmax 必须先遍历一遍找全行最大值 $m$，然后再遍历第二遍算指数和，最后做除法写回。在 GPU 上，每一次遍历都意味着一次全局内存读取或一次 block 线程同步屏障。Softmax 是极端的 memory-bound 算子，两次全局扫描对性能杀伤力极大。如何做到**既不溢出、又只扫描一遍数据**？

**矛盾三：行内独立性为单遍扫描提供了契机**\
Softmax 沿一行（一个 token）完全独立计算，不同行之间零数据依赖。单行数据可以直接装在一个 block 的寄存器和共享内存中处理。既然单行可以在片上自足，我们就有机会设计出在线更新机制，用极小的局部状态把两遍扫描压缩成单遍流式计算。

## 4.3 Level 1：从数学定义直译到 Naive Softmax

设输入行向量为 $x^{(1)}, x^{(2)}, \dots, x^{(n)}$，数学定义为：

$$
y^{(i)} = \mathrm{softmax}(x)^{(i)} = \frac{e^{x^{(i)}}}{\sum_{j=1}^{n} e^{x^{(j)}}}, \qquad i = 1, \dots, n
$$

按照定义，最直接的工程写法就是：每个线程算自己的 $e^{x^{(i)}}$，然后调用 block 级归约求分母，最后做除法写回显存：

```cpp
// base.cuh L540-552（Level 1：naive softmax，无 max 减法）
template <const int kNumThreads = 256>
__global__ void softmax_per_token(float *x, float *y, int N) {
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;

  float exp_val = (idx < N) ? expf(x[idx]) : 0.0f;
  float exp_sum = block_reduce_sum<kNumThreads>(exp_val);
  if (idx < N)
    y[idx] = exp_val / exp_sum;
}
```

**代码精讲与执行开销：**

- **算指数（L548）**：每个线程读入 $x^{(i)}$，越界补 0，直接调用硬件指令 `expf(x[idx])`。
- **求分母（L549）**：复用第 2 章的 `block_reduce_sum`，利用 warp 蝶形交换和共享内存把 256 个线程的指数累加成全行分母并广播。
- **写回（L551）**：做一次除法写回全局显存。

此时全局显存只读 1 遍（4 B）、写 1 遍（4 B），仅需 1 次 block 同步，性能非常轻快。

**翻车现场：为什么工业界绝不能直接用 Naive？**

fp32 的最大正规数 $\mathrm{FLT\_MAX} = (2 - 2^{-23}) \times 2^{127} \approx 3.4028 \times 10^{38}$，对自然指数而言：

$$
\ln(\mathrm{FLT\_MAX}) \approx 88.72
$$

只要输入中有任意一个元素超过 **88.72**（比如 $x=89$），$e^{89} \approx 4.49\times 10^{38}$ 就会瞬间溢出为 `inf`！分母也随之变成 `inf`：该溢出元素输出 `inf/inf = NaN`，其他正常元素被除成 0，整行概率彻底作废！在深度学习训练中，哪怕整个模型千亿 token 中出现一次，整个网络的 Loss 就会立刻变成 NaN 彻底报废。

## 4.4 Level 2：解决数值溢出——Safe Softmax（2-Pass 工业标配）

为了驯服指数溢出，我们借助 Softmax 的**平移不变性**：对任意常数 $c$，分子分母同时乘除 $e^{-c}$，结果严格不变：

$$
\frac{e^{x^{(i)} - c}}{\sum_{j=1}^{n} e^{x^{(j)} - c}} = \frac{e^{-c} e^{x^{(i)}}}{e^{-c} \sum_{j=1}^{n} e^{x^{(j)}}} = \frac{e^{x^{(i)}}}{\sum_{j=1}^{n} e^{x^{(j)}}}
$$

最自然的选择就是取全行最大值 $c = m = \max_{j} x^{(j)}$。这就是工业界的标准解法 Safe Softmax：

$$
m = \max_{j=1}^{n} x^{(j)}, \qquad y^{(i)} = \frac{e^{x^{(i)} - m}}{\sum_{j=1}^{n} e^{x^{(j)} - m}}
$$

**减去 Max 带来的绝对安全：**

1. 每个指数参数 $x^{(i)} - m \le 0$，所以分子 $e^{x^{(i)} - m} \le 1.0$，**分子被严格锁定在 (0, 1] 内，永不溢出**！
2. 分母是 $n$ 个不超过 1 的正数之和，最大也就是 $n$，距离 $10^{38}$ 差了数十个数量级，**分母也绝不溢出**！

```cpp
// base.cuh L563-578（Level 2：safe softmax，2 次 block reduce）
template <const int kNumThreads = 256>
__global__ void safe_softmax_per_token(float *x, float *y, int N) {
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;

  // Pass 1: block reduce max — 找最大值
  float val = (idx < N) ? x[idx] : -FLT_MAX;
  float max_val = block_reduce_max<kNumThreads>(val);

  // Pass 2: exp(x - max) → block reduce sum
  float exp_val = (idx < N) ? expf(x[idx] - max_val) : 0.0f;
  float exp_sum = block_reduce_sum<kNumThreads>(exp_val);

  if (idx < N)
    y[idx] = exp_val / exp_sum;
}
```

**代价与新瓶颈**

Safe Softmax 换来了“任何有限输入绝不出 NaN”的硬核可靠性，但付出了代价：

- **访存翻倍**：Pass 2 算 `expf(x[idx] - max_val)` 时又读了一次 `x[idx]`（全局内存读了 2 遍）；
- **同步翻倍**：两次 block 归约各需一次全局同步（共 2 次 `__syncthreads`）。

实测比 Naive 慢了约 21%。**能不能既消除溢出，又只读一遍数据、做一次同步？**

## 4.5 Level 3：终极优化——Online Softmax（1-Pass 双状态融合归约）

Safe Softmax 的逻辑死锁在于：**必须等全行都看完了拿到全局 max，才能开始算指数和**。NVIDIA 工程师 Milakov 与 Gimelshein 在 2018 年提出了 **Online Softmax**：不再死等全局 max，而是在流式遍历中维护一对动态状态 $(m, \ell)$，使其在任何时刻都严格等价于已见元素构成的 safe softmax 中间量：

$$
m^{(k)} = \max_{j \le k} x^{(j)}, \qquad \ell^{(k)} = \sum_{j=1}^{k} e^{x^{(j)} - m^{(k)}}
$$

### 单步递推推导与 Rescale 机制

新来一个元素 $x^{(k+1)}$，新最大值显然是 $m^{\mathrm{new}} = \max(m, x^{(k+1)})$。展开新的指数和：

$$
\begin{aligned} \ell^{\mathrm{new}} &= \sum_{j=1}^{k} e^{x^{(j)} - m^{\mathrm{new}}} + e^{x^{(k+1)} - m^{\mathrm{new}}} \\ &= \underbrace{\sum_{j=1}^{k} e^{x^{(j)} - m}}_{\text{这正是旧状态 } \ell} \cdot e^{m - m^{\mathrm{new}}} + e^{x^{(k+1)} - m^{\mathrm{new}}} \end{aligned}
$$

于是得到核心递推式：

$$
m^{\mathrm{new}} = \max(m, x^{(k+1)}), \qquad \ell^{\mathrm{new}} = \ell \cdot e^{m - m^{\mathrm{new}}} + e^{x^{(k+1)} - m^{\mathrm{new}}}
$$

- 若新元素没打破记录（$x^{(k+1)} \le m$）：修正因子 $e^{m - m^{\mathrm{new}}} = e^0 = 1$，旧 $\ell$ 原封不动直接加新项；
- 若新元素刷新了记录（$x^{(k+1)} > m$）：基准抬高了！旧 $\ell$ 整体乘衰减因子 $e^{m - m^{\mathrm{new}}} < 1$ 做一次**缩放（rescale）**，代价仅为一次乘法 $O(1)$！

### 走向 GPU 并行：二元合并与结合律证明

GPU 上多个线程并行计算，需要两个局部状态直接合并。定义二元合并运算：

$$
m = \max(m^{(1)}, m^{(2)}), \qquad \ell = \ell^{(1)} e^{m^{(1)} - m} + \ell^{(2)} e^{m^{(2)} - m}
$$

特别地，当 $m^{(1)} \ge m^{(2)}$ 时简化为：$\ell = \ell^{(1)} + \ell^{(2)} e^{m^{(2)} - m^{(1)}}$。**max 大的一方不动，只有较小的一方乘差值指数做 rescale！**

**结合律证明与 XOR 蝶形归约合法性**

合并操作 $\oplus$ 严格满足结合律 $(A \oplus B) \oplus C = A \oplus (B \oplus C)$。无论以什么顺序结合，最终收敛状态由全集唯一决定。因此 32 个 lane 携带各自的 $(m, d)$，按 **5 步 XOR 蝶形交换**任意两两合并，所有 lane 都能无差别拿到全局精确值！

```cpp
// base.cuh L603-625（MD 状态结构体与 warp_reduce_md 二元合并）
struct __align__(8) MD {
  float m; // running max
  float d; // running denominator (sum of exp(x - max))
};

template <const int kWarpWidth = kWarpSize>
__device__ __forceinline__ MD warp_reduce_md(MD md1) {
#pragma unroll
  for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1) {
    MD md2;
    md2.m = __shfl_xor_sync(0xffffffff, md1.m, mask, kWarpWidth);
    md2.d = __shfl_xor_sync(0xffffffff, md1.d, mask, kWarpWidth);

    MD b_m = (md1.m > md2.m) ? md1 : md2; // 大者不动
    MD s_m = (md1.m > md2.m) ? md2 : md1; // 小者 rescale

    md1.d = b_m.d + s_m.d * __expf(s_m.m - b_m.m);
    md1.m = b_m.m;
  }
  return md1;
}
```

```cpp
// base.cuh L631-664（Level 3：online safe softmax 主 kernel）
template <const int kNumThreads = 256>
__global__ void online_safe_softmax_per_token(const float *x, float *y, int N) {
  int tid = threadIdx.x;
  int idx = blockIdx.x * kNumThreads + threadIdx.x;
  const int kNumWarps = (kNumThreads + kWarpSize - 1) / kWarpSize;
  __shared__ MD shared[kNumWarps];

  float val = (idx < N) ? x[idx] : -FLT_MAX;
  int warp = tid / kWarpSize;
  int lane = tid % kWarpSize;

  // 初始化：每个线程打包成 (max, denom) 对
  MD md;
  md.m = idx < N ? val : -FLT_MAX;
  md.d = idx < N ? 1.0f : 0.0f;

  // 第一级规约：warp 内部 5 步蝶形
  md = warp_reduce_md<kWarpSize>(md);

  if (lane == 0)
    shared[warp] = md;
  __syncthreads();

  // 第二级规约：巧妙设计——所有 warp 同时各算一遍！省去广播与第二次同步！
  md = lane < kNumWarps ? shared[lane] : MD{-FLT_MAX, 0.0f};
  md = warp_reduce_md<kWarpSize>(md);

  // 算概率并写回（单遍扫描完成！）
  float d_inv = __fdividef(1.0f, md.d);
  if (idx < N) {
    y[idx] = __expf(val - md.m) * d_inv;
  }
}
```

**通向 FlashAttention：**在标准注意力中，如果要先物化完整分数矩阵 $S$ 再 Softmax，显存占用高达 $O(N^2)$。借助 Online Softmax，注意力可以分块计算，输出矩阵 $O$ 与 Softmax 状态 $(m, \ell)$ 步调一致地动态 rescale，**将显存占用直接打到线性的 $O(N)$**！

## 4.6 三级架构全景对比与性能实测

![Softmax 三级递进数据流](../figures/drawio/fig-4-1-softmax-flow/fig-4-1.png)

*图 4-1：Softmax 三级递进的数据流（naive 1-pass → safe 2-pass → online 1-pass）*

**算术强度：**每个元素有效显存传输为读 4 B + 写 4 B = 8 B。计算上除了一次超越函数 $e^{x}$（走 SFU 特殊功能单元）外只有零星乘加。算术强度只有 $AI \approx 2/8 = 0.25$ FLOP/B，远低于现代 GPU 上百 FLOP/B 的 Roofline 拐点，softmax 是最纯正的**访存受限算子**。优化的核心永远是**少扫一遍显存、少做一次线程同步**！

| 实现版本 | 耗时 (ms/iter) | 有效带宽 (GB/s) | 显存读取遍数 | Block 级同步 | 核心评价 |
| --- | --- | --- | --- | --- | --- |
| **naive**（按定义直译） | 0.0121 | 690.6 | 1 遍 | 1 次 | 最快但遇到 $x > 88.72$ 产生 NaN，生产不可用 |
| **safe**（2-pass 减 max） | 0.0146 | 572.9 | 2 遍 | 2 次 | 数值绝对安全，工业界稳定基准 |
| **online**（1-pass 融合归约） | 0.0142 | 591.6 | 1 遍 | 1 次 | 兼顾绝对安全与单遍扫描，FlashAttention 数学核心 |

## 4.7 常见坑与避坑指南

**坑一：$N$ 的含义传错，导致部分数据静默不写回**

多 token 启动 `grid(S)` 时，必须传总元素数 $N = S \times H$。若错传成每 token 长度 $H$，从 block 1 开始的线程全被 `idx < N` 过滤，输出缓冲残留旧脏数据！不报错不崩溃，纯静默逻辑错误。自测务必用 $S=2$ 且先 memset 填充特定值验证。

**坑二：边界填充的中性元必须和运算对齐**

加法归约填充必须是 0，求 max 填充必须是 `-FLT_MAX`（负无穷），online 版双状态填充是 `(-FLT_MAX, 0)`。若求 max 随手填 0，整行负数时 max 会被拔高到 0；当输入强负值（$x < -103.97$）指数全部舍入为 0 时，会导致 $0/0$ 的 `NaN` 崩溃！

**坑三：\__expf 和 \__fdividef 的精度妥协**

`__expf` 走硬件 SFU，误差约 2 ulp；软件版 `expf` 才是精确版。普通推理快速指令足够，但与精确版比对会有 $10^{-8}$ 级别微小差异，高精度基准验证记得切回 `expf`。

**坑四：fp16 输入必须转成 fp32 累加**

half 最大值仅 65504，只要 $x > 11.1$，$e^x$ 就会在 half 下溢出。fp16 softmax 必须：减 max 后升到 fp32 算指数和累加（F32Acc），最后写回显存再转回 fp16。

## 4.8 面试要点速查

**Q1：为什么 softmax 必须先减 max？不减会发生什么？**

数学上因为平移不变性，减去常数不影响最终概率。工程上单精度 float 表达范围有限，$e^{x}$ 只要 $x > 88.72$ 就会溢出成 `inf`，导致除法出现 `inf/inf` 算出 `NaN`。减去 max 之后每个指数参数都 $\le 0$，指数项 $e^{x-m} \le 1$，彻底封死了溢出可能。

**Q2：safe 版比起朴素 naive 版，额外付出了什么代价？**

多付出了一次 block 级归约（也就是多了一道全局线程同步关卡），以及在算指数和时把输入数据又读了一遍（虽然第二遍通常能在 L1 缓存命中）。实测速度慢了约 21%，但换来了生产环境下绝对不出 NaN 的数值稳定性。

**Q3：online softmax 到底维护了什么不变量？为什么可以直接上 warp 蝶形归约？**

它维护的不变量是：任何时刻手里的 $(m, \ell)$，都精确等于当前已扫描集合上的局部最大值与指数和。因为二元状态合并严格满足结合律，无论按什么树状拓扑两两合并，结果在数学上都是完全等价的。因此可以直接套用 5 步 XOR 蝶形交换，在 warp 内以最快速度完成全员状态同步。

**Q4：单元素递推公式和二元合并公式之间是什么关系？**

二元合并是更通用的形式，单元素更新只是它的一个特例（把新来的单元素看成 $(x, 1)$ 状态即可）。在两个状态合并时，谁的 max 大谁就不动，max 较小的一方只需按二者的差值乘一次 $e^{m_2 - m_1}$ 做缩放即可。

**Q5：为什么 FlashAttention 必须依赖 online softmax？**

在标准注意力机制中，如果先算出完整的打分矩阵 $S$ 再求 softmax，显存占用会是序列长度平方级 $O(N^{2})$，长文本直接撑爆显存。而借助 online softmax 的动态缩放性质，注意力可以按块边算边更新输出累加器，中间算出来的打分矩阵算完一块就扔掉，显存占用直接降到了线性的 $O(N)$。这就是 FlashAttention 的灵魂所在。
