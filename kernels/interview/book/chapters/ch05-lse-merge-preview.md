# 第5章 LSE 与分块合并：merge_attn_states

## 5.1 本章导读

在第 4 章的末尾，我们见证了 Online Softmax 如何借助 $(m, \ell)$ 双状态在单遍扫描中完成动态缩放。但在真实的大模型长序列推理系统中，还有一个更为严苛的现实问题：**当注意力上下文极长（几万甚至几十万 token）时，单张 GPU 的片上资源根本装不下全量 KV Cache，必须将其沿 KV 序列维度切割成多个独立分块（如 vLLM 的 Chunked Prefill、PagedAttention，以及 FlashDecoding 的 Split-KV 并行）**。

各个分块被分配到不同的 SM 甚至不同的计算核上独立执行 Attention。计算完成后，我们手里拿到了两份甚至多份局部的注意力输出结果。此时核心问题来了：**这些分块算出来的局部注意力结果，能不能直接相加？如果不能，怎么在几乎不增加通信量的前提下，将它们完美合并成与全局一次性算完绝对等价的结果？**

本章的核心主角是 **LSE（Log-Sum-Exp，对数求和指数）** 与高效合并内核 `merge_attn_states`（源码位于 `base.cuh L437` 起）。它承袭了 FlashInfer 论文（arXiv 2501.01005）的核心思想，是现代大模型推理框架中不可或缺的通用合并层。我们将结合 CUDA 源码循序渐进地展开推导与实战：

- 第一步 **破除误区**：阐明为什么分块后的 Attention 结果绝对不能直接相加（非线性归一化陷阱）；
- 第二步 **状态压缩**：推导为什么标量 $\mathrm{LSE} = m + \log \ell$ 能够以极窄的单 float 接口无损打包分块状态；
- 第三步 **等价性推导**：证明利用 LSE 计算出的凸组合权重 $\alpha, \beta$ 与全局 Attention 在数学上严格等价；
- 第四步 **CUDA 源码实战**：一行行剖析三维线程解包、128-bit 向量化访存（`uint4`）与空段防御，探究它跑出 1000+ GB/s 极速带宽的底层奥秘。

## 5.2 问题与动机：分块后的 Attention 为什么不能直接加？

在生产级长文本推理中，“分块计算”是一条必须遵守的工程铁律：

1. **显存容纳不下（Chunked Prefill）**：超长文本输入时，KV Cache 随着上下文急速膨胀，无法一次性塞入片上 SRAM，必须分成若干 chunk 分批灌入；
2. **多 SM 并行加速（FlashDecoding）**：在 Decode 阶段，虽然 Query 只有一个 token，但 KV Cache 有数万个 token。如果只用单个 SM 计算，计算资源严重闲置；必须将长长的 KV 沿序列切给数十个 SM 并行计算，以并行度强行压缩端到端延迟。

每个分块在各自的 SM 上跑完了标准 Attention 计算。很多初学者会本能地想：**既然注意力机制本质是对 Value 向量做加权求和，那把各个分块算出来的输出 $O^{A}$ 和 $O^{B}$ 直接加起来不就行了吗？**

**答案是：绝对不行！一加就彻底翻车！**

其根本原因在于：**Softmax 不是一个线性算子**！回顾 Attention 的数学表达式：

$$
O = \frac{\sum_{j} e^{s^{(j)} - m} v^{(j)}}{\sum_{j} e^{s^{(j)} - m}}
$$

分块 $A$ 算出的 $O^{A}$，其分母是该分块内部所有 token 的局部指数和 $\ell^{A}$，被它自己的局部最大值 $m^{A}$ 归一化过了；分块 $B$ 算出的 $O^{B}$，其分母是自己块内的 $\ell^{B}$，被自己的 $m^{B}$ 归一化过了。**两边的分母完全不同，打分的最大基准也完全不同！**这就好比把以美元结算后算出的比例与以日元结算算出的比例直接加在一起，完全是荒谬的。

要想把两份局部的输出 $O^{A}, O^{B}$ 正确合并，必须做到两件事：

1. 把各自被除掉的分母“还原”回来；
2. 找到全序列共同的基准，按真实的全局未归一化指数权重，给两份输出做一次加权混合（凸组合）。

## 5.3 状态压缩：把双状态 $(m,\ell)$ 打包成一个标量 LSE

分块 $A$ 独立跑完 Attention kernel 后，片上持有四个量：

$$
m^{A} = \max_{j \in A} s^{(j)}, \quad \ell^{A} = \sum_{j \in A} e^{s^{(j)} - m^{A}}, \quad O^{A} = \frac{1}{\ell^{A}} \sum_{j \in A} e^{s^{(j)} - m^{A}} v^{(j)}, \quad \mathrm{LSE}^{A} = m^{A} + \log \ell^{A}
$$

如果要求合并，最朴素的做法是把 $(m^{A}, \ell^{A})$ 两个 float 同时传出来。但对于多头、多 token 的大模型，每个 (token, head) 都多传一个 float，显存带宽与通信开销都会翻倍。能不能**只传递一个单精度 float**，就足以无损支撑合并？

**定义：LSE（对数求和指数）**

对集合 $S$ 上的所有打分 $\{s^{(j)}\}$，定义：

$$
\mathrm{LSE}(S) \triangleq \log \sum_{j \in S} e^{s^{(j)}} = m + \log \ell
$$

**为什么 LSE 是充分无损的？**观察核心还原性质：对**任意**指定的参考基准 $\tilde{m}$，未归一化的指数和都可以直接通过 LSE 还原：

$$
e^{\mathrm{LSE} - \tilde{m}} = e^{m + \log \ell - \tilde{m}} = \ell \cdot e^{m - \tilde{m}} = \sum_{j \in S} e^{s^{(j)} - \tilde{m}}
$$

这说明了一个颠覆性的事实：**LSE 完美保留了该集合在任意基准下“未归一化指数和”的完整尺度信息！**合并时我们根本不需要知道具体的 $m$ 和 $\ell$ 分别是多少，只需传递单个 float LSE，接口极简！

## 5.4 合并公式推导与等价性定理

如果把两块拼在一起做全局一次性 Safe Softmax，基准取 $m = \max(m^{A}, m^{B})$：

$$
O = \frac{\sum_{j \in A \cup B} e^{s^{(j)} - m} v^{(j)}}{\ell}, \qquad \ell = e^{m^{A} - m} \ell^{A} + e^{m^{B} - m} \ell^{B}
$$

把分子按 $A$、$B$ 两块拆开：

$$
\sum_{j \in A} e^{s^{(j)} - m} v^{(j)} = \underbrace{e^{m^{A} - m} \ell^{A}}_{\triangleq W^{A}} \cdot \underbrace{\left( \frac{1}{\ell^{A}} \sum_{j \in A} e^{s^{(j)} - m^{A}} v^{(j)} \right)}_{= O^{A}}
$$

于是全局输出可以写为两块输出的加权和：$O = \frac{W^{A} O^{A} + W^{B} O^{B}}{W^{A} + W^{B}}$。

**关键替换：直接用 LSE 算权重**\
定义 $L \triangleq \max(\mathrm{LSE}^{A}, \mathrm{LSE}^{B})$，计算临时权重：

$$
w^{A} \triangleq e^{\mathrm{LSE}^{A} - L} = e^{m - L} \cdot \underbrace{(e^{m^{A} - m} \ell^{A})}_{W^{A}}
$$

**奇迹出现了：直接用 LSE 算出的 $w^{A}$ 与真值权重 $W^{A}$ 仅仅差了一个对两块完全相同的常数因子 $e^{m - L}$！**在归一化权重时：

$$
\alpha \triangleq \frac{w^{A}}{w^{A} + w^{B}} = \frac{e^{m - L} W^{A}}{e^{m - L} W^{A} + e^{m - L} W^{B}} = \frac{W^{A}}{W^{A} + W^{B}}, \qquad \beta \triangleq \frac{w^{B}}{w^{A} + w^{B}} = 1 - \alpha
$$

常数因子 $e^{m - L}$ 直接被约掉！由此证明了核心定理：**以 $L = \max(\mathrm{LSE})$ 为基准计算的凸组合 $O = \alpha O^{A} + \beta O^{B}$，与全局全序列一次性计算逐元素严格相等！**

## 5.5 设计与实现：merge_attn_states 源码剖析

### Step 1：签名与布局转置陷阱

```cpp
// base.cuh L437-457
__global__ void merge_attn_states(
    float *output,              // [num_tokens, num_heads, head_size]
    const float *prefix_output, // [num_tokens, num_heads, head_size]
    const float *prefix_lse,    // [num_heads, num_tokens]
    const float *suffix_output, // [num_tokens, num_heads, head_size]
    const float *suffix_lse,    // [num_heads, num_tokens]
    int num_tokens, int num_heads, int head_size) {

  constexpr int kNumThreads = 128;
  constexpr int kPackSize = 16 / sizeof(float); // 4 floats = 128-bit
  using pack_t = uint4;

  const int threads_per_head = head_size / kPackSize;
  const int total_threads = num_tokens * num_heads * threads_per_head;

  const int global_idx = blockIdx.x * kNumThreads + threadIdx.x;
  if (global_idx >= total_threads)
    return;
```

**转置陷阱（灾难级静默 Bug）**

输出向量 $O$ 数组的形状是 `[T, H, D]`（Token 维在最外层）；而 LSE 数组是 `[H, T]`（Head 维在最外层）！\
同一个逻辑坐标 $(t, h)$，在 $O$ 中的偏移是 $t \cdot H \cdot D + h \cdot D$，但在 LSE 中的偏移却是 $h \cdot T + t$！一旦在寻址时粗心搞混，不会引发任何报错，但合并的完全是错位的 head 数据！

### Step 2：三维索引解包与合并访存

```cpp
// base.cuh L459-485
  const int token_head_idx = global_idx / threads_per_head;
  const int pack_idx = global_idx % threads_per_head;

  const int token_idx = token_head_idx / num_heads;
  const int head_idx = token_head_idx % num_heads;

  const int pack_offset = pack_idx * kPackSize;
  const int head_offset = token_idx * num_heads * head_size + head_idx * head_size;

  const float *prefix_head = prefix_output + head_offset;
  const float *suffix_head = suffix_output + head_offset;
  float *output_head = output + head_offset;

  // LSE 寻址: [num_heads, num_tokens]
  float p_lse = prefix_lse[head_idx * num_tokens + token_idx];
  float s_lse = suffix_lse[head_idx * num_tokens + token_idx];

  // inf 清洗：空段的 +inf 强制洗为 -inf，权重自然退化为 0
  p_lse = isinf(p_lse) ? -INFINITY : p_lse;
  s_lse = isinf(s_lse) ? -INFINITY : s_lse;
```

通过三维解包，保证同一个 warp 内连续的 32 个线程恰好访问显存中连续相邻的 128 位数据块，显存总线吞吐完全对齐（Coalesced Memory Access）！

### Step 3 & 4：权重计算与 128-bit 向量化合并

```cpp
// base.cuh L487-517
  // Step 1: max 归一化（防止 exp 上溢）
  const float max_lse = fmaxf(p_lse, s_lse);
  p_lse -= max_lse;
  s_lse -= max_lse;

  // Step 2-3: 混合比例 alpha, beta
  const float p_se = expf(p_lse);
  const float s_se = expf(s_lse);
  const float out_se = p_se + s_se;
  const float p_scale = p_se / out_se; // alpha
  const float s_scale = s_se / out_se; // beta

  // Step 4: 128-bit uint4 加权合并: uint4 load → FMA → uint4 store
  if (pack_offset < head_size) {
    pack_t p_pack = reinterpret_cast<const pack_t *>(prefix_head)[pack_idx];
    pack_t s_pack = reinterpret_cast<const pack_t *>(suffix_head)[pack_idx];
    pack_t o_pack;

#pragma unroll
    for (int i = 0; i < kPackSize; ++i) {
      const float p_v = reinterpret_cast<const float *>(&p_pack)[i];
      const float s_v = reinterpret_cast<const float *>(&s_pack)[i];
      const float o_v = p_v * p_scale + (s_v * s_scale); // 硬件 FMA 融合
      reinterpret_cast<float *>(&o_pack)[i] = o_v;
    }

    reinterpret_cast<pack_t *>(output_head)[pack_idx] = o_pack;
  }
```

## 5.6 性能分析：为什么它能干到 1000+ GB/s？

**算术强度剖析：**每个元素需要读入两份 $O$（各 4 B）、写出一份 $O$（4 B），基础显存流量为 12 B。平摊每个 head 的 LSE 读取后，每个元素的访存量约为 12.06 B；计算上做 2 次乘法 1 次加法（3 FLOP）。算术强度为：

$$
AI \approx \frac{3 \text{ FLOP}}{12.06 \text{ Byte}} \approx 0.25 \text{ FLOP/B}
$$

| 测试算子 | 耗时 (ms/iter) | 实测有效带宽 (GB/s) | 硬件理论带宽利用率 |
| --- | --- | --- | --- |
| **merge_attn_states**（128-bit 向量化） | 0.7849 | **1031.4 GB/s** | ~ 77% |

**为什么比第 4 章的 Softmax 快得多？**\
第 4 章 Softmax 算术强度同样是 0.25，但实测只有五六百 GB/s。差距在于**数据规模与同步开销**：这里一次性启动了 13 万个 block，完全摊平了 Driver 启动开销；更重要的是，本 kernel **内部完全零线程同步（Zero Synchronization）、零共享内存依赖**，硬件 DRAM 突发总线性能被彻底压榨！

## 5.7 常见坑与避坑指南

**坑一：输入 O 必须是已经归一化的**

公式推导建立在分块 $O$ 已除过各自的 $\ell$ 的前提下（FlashAttention 落盘标准）。若误传未归一化的累加向量，结果将产生严重数值失真。

**坑二：O[T, H, D] 与 LSE[H, T] 的转置陷阱**

排布互为转置。寻址公式一旦写反，不会有任何报错，但合并的是错位的 head，长文本生成全变成乱码！

**坑三：uint4 访存必须 16 字节对齐**

使用 `uint4` 向量化加载的前提是首地址必须严格 16 字节对齐（要求 $D \% 4 == 0$）。若直接在未对齐的张量切片上强转指针调用，会在运行时触发硬件级 `misaligned address` 崩溃。

**坑四：双空段防御**

若两个分块同时全为空段，两段 LSE 均为 $-\infty$，相减会产生 $\mathrm{NaN}$。真实推理场景中至少一段非空，但单元测试或泛化封装时需做兜底。

## 5.8 面试要点速查

**Q1：什么是 LSE？为什么它能代替 (m, l) 双状态？**

$\mathrm{LSE} = m + \log \ell$。对于任意指定的基准 $L$，$e^{\mathrm{LSE} - L}$ 能准确还原出以 $L$ 为基准的未归一化指数和。它保留了合并所需的充分尺度信息，将双状态成功压缩为单精度标量，使得长序列分块方案的跨 kernel 接口极度轻量。

**Q2：请口述两块 Attention 状态合并的完整 5 步流程。**

1\. 清洗（空段哨兵规整为 $-\infty$）；2. 求基准（$L = \max(\mathrm{LSE}^{A}, \mathrm{LSE}^{B})$）；3. 还原临时权重（$w = e^{\mathrm{LSE}-L}$）；4. 求归一化混合比例（$\alpha = \frac{w^A}{w^A+w^B}, \beta = 1-\alpha$）；5. 128 位向量化加权合并（$O = \alpha O^A + \beta O^B$）。

**Q3：为什么用 max(LSE) 做基准，最终结果仍然数学严格相等？**

因为在 LSE 域计算的权重 $w$ 与真实权重 $W$ 仅仅相差一个两块严格相同的常数因子 $e^{m - L}$。在计算混合系数 $\alpha = w^{A}/(w^{A}+w^{B})$ 时，分子分母的该因子被完全约掉。选取最大值仅为了确保指数参数非正（数值安全），不改变相对比例。

**Q4：这个合并算子的性能瓶颈是什么？如何优化？**

每个元素搬运约 12 字节显存，仅执行 3 次浮点操作，$AI \approx 0.25$ FLOP/B，属于极度访存受限（Memory-Bound）算子。优化的核心在于通过 `uint4` 实行 128 位对齐向量化搬运、设计三维解包保证 warp 内 100% 合并访存，并且全程零线程同步，使其实测带宽逼近硬件峰值的 77%（\>1000 GB/s）。

**Q5：它与 FlashAttention 内部的 online rescale 是什么关系？**

数学完全同源。本 kernel 是事后、落盘、elementwise 的分块拼接算子；而 FlashAttention 是在线、寄存器级、随 KV 分块循环实时流水推进的算子。前者对主 Attention 算子零侵入，后者省掉了中间显存读写往返。
