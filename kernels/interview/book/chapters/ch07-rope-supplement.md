# RoPE 章节补充：高维形式与分块对角旋转矩阵

> 对应 [《RoPE 与矩阵转置（Bank Conflict 专题）》中的「高维形式：分块对角旋转矩阵」](ch07-rope-transpose.tex#L62)。本补充可独立阅读，无需编译 LaTeX。

**高维 RoPE 把分量两两配对，每对独立做一次二维旋转。** 位置 $m$ 决定转了多少步，角频率 $\theta_i$ 决定第 $i$ 对每步转多少弧度。

## 1. 为什么是分块对角矩阵？

设参与旋转的维度 $d$ 为偶数。按本章源码的相邻配对，第 $i$ 对为 $(x_{2i}, x_{2i+1})$，其中 $i=0,\ldots,d/2-1$。在位置 $m$，这一对的两个输出是：

$$
\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}
=\underbrace{\begin{pmatrix}
\cos(m\theta_i)&-\sin(m\theta_i)\\
\sin(m\theta_i)&\cos(m\theta_i)
\end{pmatrix}}_{R(m\theta_i)}
\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix}.
$$

以 $d=8$ 为例，四对分量的旋转可以写成一个 $8\times8$ 矩阵：

$$
R_\Theta^8(m)=
\begin{pmatrix}
R(m\theta_0)&0&0&0\\
0&R(m\theta_1)&0&0\\
0&0&R(m\theta_2)&0\\
0&0&0&R(m\theta_3)
\end{pmatrix}.
$$

每个 $0$ 都是一个 $2\times2$ 零块。**非对角块为零意味着不同的对不会混合**：例如 $x'_0,x'_1$ 只由 $x_0,x_1$ 决定。每个旋转块都是正交矩阵，所以整个变换也是正交的。

## 2. 同一个位置，为什么各对转得不一样？

本章采用 $\theta_i=10000^{-2i/d}$。当 $d=8$ 时，位置 $m=2$ 的旋转角如下：

| 对编号 $i$ | 分量 | 每步角频率 $\theta_i$ | 实际旋转角 $m\theta_i$（弧度） |
| --- | --- | ---: | ---: |
| 0 | $(x_0,x_1)$ | 1 | 2 |
| 1 | $(x_2,x_3)$ | 0.1 | 0.2 |
| 2 | $(x_4,x_5)$ | 0.01 | 0.02 |
| 3 | $(x_6,x_7)$ | 0.001 | 0.002 |

高频对每步的相位变化更大，也更快绕完一圈；低频对每步变化小，周期更长。因此，同一个位置差会在多个尺度上表现为不同的相位差。最低频的精确值是 $10000^{-1+2/d}$，只有在 $d$ 较大时才接近 $10^{-4}$；上表的最低频是 $10^{-3}$。

## 3. 为什么 Attention 的点积只通过位置差引入位置信息？

设未旋转的 Q、K 向量分别为 $q,k$，位于 $m,n$，用 $q^{(i)},k^{(i)}$ 表示它们的第 $i$ 对分量。将旋转后的点积按配对拆开：

$$
\begin{aligned}
\langle R_\Theta^d(m)q, R_\Theta^d(n)k\rangle
&= \sum_{i=0}^{d/2-1} (q^{(i)})^\top R(m\theta_i)^\top R(n\theta_i) k^{(i)} \\
&= \sum_{i=0}^{d/2-1} (q^{(i)})^\top R\big((n-m)\theta_i\big) k^{(i)}.
\end{aligned}
$$

在每一块里，Q 的旋转取转置后变成反向旋转，再与 K 的旋转合成，角度变为 $(n-m)\theta_i$。所以，**固定 $q,k$ 时，同时平移 $m,n$ 不会改变点积**。这不意味着 Attention 分数只看距离：点积仍依赖 Q、K 的内容。

## 4. CUDA 为什么不需要构造这个矩阵？

在 [`base.cuh` 的 `rope` kernel](../../base.cuh#L817) 中，`N = d/2` 是每个 token 的配对数。一个线程负责一对：

- `idx / N` 得到 token 位置 $m$，`idx % N` 得到 token 内的对编号 $i$。
- 读取 `x[idx * 2]` 和 `x[idx * 2 + 1]`，按角度 $m\theta_i$ 旋转，并写回该对的两个输出。

同一个 token 的 $N$ 个线程合起来就完成了整个分块对角变换。每个 token 只需 $O(d)$ 的计算，不必分配或乘一个稠密的 $d\times d$ 矩阵。

## 5. `rope`：每线程一对元素

一个 CUDA 线程读取一对特征，同时算出旋转后的两个分量。书里的 `rope` 和原始 CUDA 实现 `rope_f32_kernel` 使用同样的索引和旋转公式。 [原始 CUDA 实现](../../../rope/rope.cu#L20)

### 5.1 数据布局与线程编号

假设 `seq_len` 是 token 数，`N` 是每个 token 的分量对数，那么 hidden size 为 $d=2N$，`x` 和 `out` 的逻辑形状都是 `[seq_len, 2N]`，但实际按一维数组存储。比如 `seq_len=2`、`N=4` 时：

```text
token 0: x[0],  x[1],  x[2],  x[3],  x[4],  x[5],  x[6],  x[7]
token 1: x[8],  x[9],  x[10], x[11], x[12], x[13], x[14], x[15]
```

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

`idx` 是全局线程编号，但在这个 kernel 中被解释为「全局第几个分量对」，有效范围是 `[0, seq_len * N)`。由于每个分量对包含两个连续的 `float`：

```cpp
float x1 = x[idx * 2];
float x2 = x[idx * 2 + 1];
```

例如 `idx=5` 时，线程读取 `(x[10], x[11])`，即 token 1 的第 1 对分量。这正是相邻配对：`(x0,x1), (x2,x3), ...`。

### 5.2 从全局对编号解码位置和对号

```cpp
int token_pos = idx / N;
int token_idx = idx % N;
```

整除得到 token 在序列中的位置 $m$，取余得到该 token 内的对编号 $i$。例如 `N=4` 时，`idx=0,1,2,3` 属于 token 0，`idx=4,5,6,7` 属于 token 1；`idx=5` 解码为 `token_pos=1`、`token_idx=1`。

### 5.3 频率、角度与二维旋转

```cpp
float exp_v = 1.0f / powf(10000.0f,
                           2 * token_idx / (N * 2.0f));
float sin_v = sinf(token_pos * exp_v);
float cos_v = cosf(token_pos * exp_v);
```

因为 $d=N\times2$，`exp_v` 实现的是

$$
\theta_i=10000^{-2i/d}.
$$

当前线程负责的旋转角度为 $m\theta_i$。其中 `2.0f` 确保指数计算使用浮点除法，而不是整数除法。之后的两行乘加：

```cpp
float out1 = x1 * cos_v - x2 * sin_v;
float out2 = x1 * sin_v + x2 * cos_v;
```

正好对应

$$
\begin{pmatrix}out_1\\out_2\end{pmatrix}
=R(m\theta_i)\begin{pmatrix}x_1\\x_2\end{pmatrix}.
$$

最后写回 `out[idx * 2]` 和 `out[idx * 2 + 1]`，所以输出布局与输入布局相同。一个 token 的 $N$ 个线程合起来，才完成该 token 的全部 RoPE 旋转。

### 5.4 线程组织、访存和边界

注释中的启动配置是：

```text
Grid:  ((seq_len * N + 255) / 256, 1, 1)
Block: (256, 1, 1)
```

相邻线程访问相邻的两个 `float`：thread 0 访问 `x[0:2]`，thread 1 访问 `x[2:4]`，因此一个 warp 读取 64 个连续 `float`，读写都可以合并。

启动配置把 block 数向上取整。如果 `seq_len * N` 不是 256 的倍数，最后一个 block 会启动多余的线程。原始 kernel 会让这些线程访问输入和输出范围以外的位置。第 7 章现有测试使用 128 个 token、每个 token 64 对，总计 8192 对，刚好整除 256。支持其他尺寸时，应在首次读取 `x` 前加上边界判断。 [CUDA 启动代码](../../../rope/rope.cu#L80) · [第 7 章测试尺寸](../tests/ch07_rope_transpose.cu#L263)

```cpp
int total_pairs = seq_len * N;
if (idx >= total_pairs) return;
```

这个检查不改变「每线程一对元素」的设计，只是保护最后一个不完整 block。每个 token 的总计算量仍为 $O(d)$。

### 5.5 从 Python 复数乘法到 CUDA 线程

把一对特征 $(a,b)$ 想成平面上一根小箭头。Python 的 `naive_rope` 用复数 $a+b\mathrm{i}$ 表示这根箭头。对于仓库示例的二维输入，`reshape` 把形状从 `[seq_len, d]` 变成 `[seq_len, d/2, 2]`，`view_as_complex` 把最后两个数合成一个复数。 [Python 参考实现](../../../rope/rope.py#L68)

`torch.outer(t, freqs)` 生成一张角度表。第 $m$ 行、第 $i$ 列的值是 $\alpha=m\theta_i$。接着，`torch.polar` 将每个角度变成单位复数 $\cos\alpha+\mathrm{i}\sin\alpha$。用它乘输入：

$$
(a+b\mathrm{i})(\cos\alpha+\mathrm{i}\sin\alpha)
=(a\cos\alpha-b\sin\alpha)
+\mathrm{i}(a\sin\alpha+b\cos\alpha).
$$

右边的实部和虚部就是旋转后的两个坐标，也对应 §5.3 的 `out1` 和 `out2`。Python 用 `view_as_real` 拆回两个数，再把二维输入的形状恢复为 `[seq_len, d]`。CUDA 线程直接计算自己用到的那一个角度，再展开成两行乘加。

沿用前面 $d=8$、`N=4` 的例子，假设全局编号为 `5` 的线程读到的两个数是 `(1, 0)`。从索引到写回的过程如下。

| 步骤 | 计算结果 |
| --- | --- |
| 找到 token 和配对 | `5 / 4 = 1`，`5 % 4 = 1`，是位置 1 的第二对特征 |
| 读取输入 | `x[10]` 和 `x[11]`，即 `(1, 0)` |
| 计算角度 | $\theta_1=10000^{-2/8}=0.1$，旋转角为 $1\times0.1=0.1$ 弧度 |
| 旋转并写回 | `out[10] ≈ 0.9950`，`out[11] ≈ 0.0998` |

这根箭头转过了 $0.1$ 弧度，长度仍然是 1。每个线程自己读取、旋转并写回一对特征，整个 kernel 无需线程间同步。

## 6. 什么是相邻配对和半分配对？

配对决定的是**同一个 token 向量里的哪两个分量一起做二维旋转**，不是给 token 配对。两种方式的旋转公式相同，区别只在于怎么选分量。以 8 维向量 `[x0, x1, x2, x3, x4, x5, x6, x7]` 为例：

| 配对方式 | 第 $i$ 对怎么选 | 8 维向量的四个旋转对 |
| --- | --- | --- |
| **相邻配对**（interleaved） | 每两个相邻分量组成一对：$(x_{2i},x_{2i+1})$ | `(x0, x1)`、`(x2, x3)`、`(x4, x5)`、`(x6, x7)` |
| **半分配对**（half-split） | 分成前后两半，取两半中下标相同的分量：$(x_i,x_{i+d/2})$ | `(x0, x4)`、`(x1, x5)`、`(x2, x6)`、`(x3, x7)` |

第一对都用角度 $m\theta_0$，但相邻配对让 `x0` 和 `x1` 一起转，半分配对让 `x0` 和 `x4` 一起转。因此，对同一份数组直接换配对方式，结果一般不同。本章 `rope` kernel 读取 `x[idx * 2]` 和 `x[idx * 2 + 1]`，用的就是相邻配对。

**什么时候等价？** 把半分布局重排成 `[x0, x4, x1, x5, x2, x6, x3, x7]`，再做相邻配对，就会用同样的角度旋转原来的四对。旋转后按逆顺序映射把各分量放回原下标，结果就与直接做半分配对相同。实际转换布局时，Q/K 投影的输出顺序和已缓存的 K 分量顺序也要与新的配对约定一致。

## 7. 用真实维度直观理解 RoPE

把每对数字想成平面上一根小箭头的横、纵坐标。**RoPE 不改变箭头的长度，只根据 token 的位置改变箭头的朝向。** 它对每个 token、每个 head 的 Q（查询）和 K（键）分别做这件事：在最后的 `head_dim` 维内两两配对，把旋转后的两个值写回原下标。它不重排维度，也不混合不同 token 或 head 的数据。

### 1 先看一个实际的形状

以 Llama 2 7B 的注意力维度为例：模型宽度为 4096，Q 和 K 各有 32 个头，所以每个头有 `4096 / 32 = 128` 个分量。假设这次输入 2 条序列，每条 128 个 token：

```text
batch   = 2       # 2 个样本
seq_len = 128     # 每个样本 128 个 token
n_head  = 32      # 32 个 attention head
head_dim = 128    # 每个 head 的向量长度
```

Q 或 K 的逻辑形状可以写成：

```text
[batch, seq_len, n_head, head_dim]
= [2, 128, 32, 128]
```

RoPE 通常只作用在最后的 `head_dim=128` 这一维（有些实现只旋转其中的前 `rotary_dim` 个维度）。因此：

- 一次 RoPE 计算的基本对象是一个长度为 128 的向量；
- 每个向量被分成 `128 / 2 = 64` 对；
- 每一对分量做一次二维旋转；
- batch、token 和 head 的其余坐标只是定位「当前是哪一个向量」。

整个张量共有：

```text
2 × 128 × 32 = 8192 个向量
```

如果一次处理全部 Q 或全部 K，就会做 `8192 × 64 = 524288` 次二维旋转，每次旋转两个 float 元素。

### 2 一个具体向量是怎样被计算的？

假设我们取出：

```text
batch = 0, position = 7, head = 3
```

它对应的 Q 向量是：

```text
q[0, 7, 3, :] = [q0, q1, q2, q3, ..., q126, q127]
```

这里借用 Llama 2 7B 的维度，配对方式则沿用本仓库教学 kernel 的相邻配对；实际接入模型权重时应匹配其布局约定。按相邻配对，得到：

```text
(q0, q1), (q2, q3), (q4, q5), ..., (q126, q127)
```

一共 64 对。第 `i` 对使用自己的频率：

```text
theta_i = 10000^(-2i / 128)
```

当前位置是 7，所以第 `i` 对的旋转角度是：

```text
angle_i = 7 × theta_i
```

前几对的数值如下：

| 对编号 `i` | 参与的维度 | `theta_i`（约） | position=7 时的角度 |
| ---: | --- | ---: | ---: |
| 0 | `(q0, q1)` | 1 | 7 |
| 1 | `(q2, q3)` | 0.866 | 6.062 |
| 2 | `(q4, q5)` | 0.7499 | 5.249 |
| 3 | `(q6, q7)` | 0.6494 | 4.546 |
| 63 | `(q126, q127)` | `1.155e-4` | `8.083e-4` |

第一对的具体计算是：

```text
new_q0 = q0 × cos(7) - q1 × sin(7)
new_q1 = q0 × sin(7) + q1 × cos(7)
```

例如，假设输入第一对是 `(q0, q1) = (1, 0)`，也就是一根朝右的单位箭头。在位置 7，它转过 7 弧度后变成 `(0.7539, 0.6570)`（四舍五入）；如果同一对数值出现在位置 0，旋转角为 0，结果还是 `(1, 0)`。向量形状和分量下标不变，改变的是这两个分量的值。

下一对 `(q2, q3)` 的计算是：

```text
new_q2 = q2 × cos(6.062) - q3 × sin(6.062)
new_q3 = q2 × sin(6.062) + q3 × cos(6.062)
```

最后一对也是同样的公式，只是角度很小。K 向量在相同 position 下使用完全相同的频率和角度表，但对 K 的内容单独计算，不能把 Q 的数值和 K 混在一起。

### 3 它到底修改了哪个维度？

如果把一个 Q 张量写成：

```text
Q[batch, position, head, head_dim]
```

那么 RoPE 的坐标关系是：

```text
输出[batch, position, head, 2i]   ← 输入[batch, position, head, 2i] 和输入[..., 2i+1]
输出[batch, position, head, 2i+1] ← 输入[batch, position, head, 2i] 和输入[..., 2i+1]
```

也就是说，RoPE 的计算发生在最后的 `head_dim` 维内部：

- 不会把 `position=7` 和 `position=8` 的向量相加；
- 不会把 `head=3` 和 `head=4` 的向量相加；
- 不会在 batch 维之间通信；
- 只会让同一个 `[batch, position, head]` 下的相邻两个 head-dim 分量互相组合。

在仓库的简化 kernel 中，`N` 是每个 token 的二维对数，hidden size 是 `2N`。例如上面的 `head_dim=128` 对应：

```text
N = 64
```

实际完整模型通常还要把 batch 和 head 纳入索引；当前 kernel 为了教学，只展示一个二维 `[seq_len, 2N]` 张量上的 RoPE 计算。

### 4 RoPE 的作用是什么？

单看 Q 和 K 的点积，公式里没有位置编号。RoPE 在计算点积之前，先按各自的位置旋转 Q 和 K；它通常不旋转 V（值向量）。做点积时，决定结果的是两根箭头的夹角，所以两边的旋转会留下一个**角度差**。例如，位置 7 的 Q 与位置 10 的 K，在第 $i$ 对上的旋转角之差为 $(10-7)\theta_i=3\theta_i$；如果 Q、K 的内容不变，把它们同时移到位置 17 和 20，点积不变。

因此，RoPE 的作用是**让注意力分数同时反映 Q/K 的内容和相对位置**。不是在原点积上另加一个「距离分」，也不是距离越近分数就一定越高。不同分量对转得快慢不同，相当于用多种刻度表示同一个位置差。

### 5 与当前 CUDA kernel 的对应关系

对简化输入 `[seq_len, 2N]`，一次线程对应一个 `(token, pair)`：

```cpp
int token_pos = idx / N;  // position
int token_idx = idx % N;  // head_dim 内的第 i 对
```

当 `head_dim=128` 时，`N=64`，所以：

```text
idx = 7 × 64 + 3 = 451
```

表示 position 7 的第 3 对，也就是维度 `(6,7)`。线程读取：

```cpp
x[451 * 2]     // q6
x[451 * 2 + 1] // q7
```

再用 `7 × theta_3` 旋转这两个值。这里假设传给 kernel 的是**固定一个 batch、一个 head 后按 token 连续存储**的输入；不能直接把 `[2, 128, 32, 128]` 展平后交给这个简化 kernel，否则 `idx / N` 会把 head 也算进位置编号。完整实现要分别解出 batch、token、head 和对编号：batch 和 head 用来定位数据，旋转角度则由 token 的位置编号和对编号决定。

## 8. `mat_transpose_padded`：shared memory 中转 + PAD

`mat_transpose` 的 baseline 能够合并读取，却会把转置结果按列跨步写回 global memory。`mat_transpose_padded` 的思路是：先把输入 tile 按行连续读入 shared memory，再以转置方向从 shared memory 读取，最后按行连续写回输出。这样把 global memory 的非合并写，转换成了 shared memory 内部的转置访问。

对应源码是 [`base.cuh` 中的 `mat_transpose_padded`](../../base.cuh#L871)。它使用 `block(16,16)`，每个线程负责同一列上的 4 个输入元素，因此一个 block 覆盖输入矩阵的 `64` 行和 `16` 列：

```text
输入 tile：64 行 × 16 列
线程布局：16 个 tx × 16 个 ty
每线程：1 列 × 4 行
shared memory：64 行 × (16 + 1) 列
```

### 1 为什么 shared memory 要写成 `[64][17]`？

```cpp
constexpr int TILE = 16;
constexpr int PAD = 1;
__shared__ float tile[TILE * 4][TILE + PAD];
```

逻辑数据仍然只有 `64×16` 个元素；第 17 列只是 padding，不承载有效矩阵数据。shared memory 有 32 个 bank，每个 bank 通常服务一个 32-bit word。地址为 `tile[r][c]` 时，bank 号可近似写成：

```text
bank = (r * stride + c) % 32
```

如果数组是 `[64][16]`，行 stride 为 16，转置读取时同一个 warp 的线程会以固定步长访问，部分访问会重复落在相同 bank 上，产生 bank conflict。把 stride 从 16 改成 17 后，bank 号变为：

```text
(r * 17 + c) % 32
```

由于 17 与 32 互质，连续访问的 bank 不再按 32 的周期整齐对齐，冲突被打散。padding 只增加每行一个 float 的存储，不改变有效数据的形状。

### 2 Step 1：按行从 global memory 读入 tile

```cpp
const int x_c = blockIdx.x * TILE + tx;
const int x_r = blockIdx.y * TILE + ty;

for (int i = 0; i < 4; ++i) {
  tile[ty * 4 + i][tx] = x[(x_r * 4 + i) * col + x_c];
}
```

`tx=threadIdx.x` 是输入列方向，`ty=threadIdx.y` 是输入 16 行组方向。线程 `(tx,ty)` 写入 shared memory 的第 `tx` 列和 4 个连续行：

```text
tile[ty*4+0][tx]
tile[ty*4+1][tx]
tile[ty*4+2][tx]
tile[ty*4+3][tx]
```

例如 `ty=2`、`tx=5` 的线程负责输入列 5 的第 8--11 行。相邻线程的 `tx` 连续，因此每次循环中，warp 从 global memory 读取的列地址连续，读访问可以合并。

### 3 `__syncthreads()` 为什么不可少？

```cpp
__syncthreads();
```

前面的写入由整个 block 的线程共同完成。写入完成之前，某个线程不能安全地读取由其他线程填入的 `tile` 元素。这个 barrier 同时保证：

1. block 内所有线程完成 shared memory 写入；
2. 后面的转置读取不会看到未完成的数据。

因此不能删除，也不能只让部分参与写入的线程经过 barrier。

### 4 Step 2：从 shared memory 按转置方向读取

```cpp
float4 reg_trans;
reg_trans.x = tile[tx * 4 + 0][ty];
reg_trans.y = tile[tx * 4 + 1][ty];
reg_trans.z = tile[tx * 4 + 2][ty];
reg_trans.w = tile[tx * 4 + 3][ty];
```

输入的 `tile[r][c]` 转置后对应输出的 `Y[c][r]`。这里线程 `(tx,ty)` 读取 shared memory 的第 `ty` 列、连续 4 个行位置：

```text
tile[tx*4+0][ty] ... tile[tx*4+3][ty]
```

由于 shared memory 的第二维实际 stride 是 17，这种列式访问不会像 `[64][16]` 那样整齐地撞在同一个 bank 周期上。读取出的四个值暂存在寄存器 `float4 reg_trans` 中，等待一次向量化写回。

### 5 Step 3：按行连续写回 transposed output

```cpp
const int y_r = blockIdx.x * TILE + ty;
const int y_c = (blockIdx.y * TILE + tx) * 4;
FLOAT4(y[y_r * row + y_c]) = reg_trans;
```

输入 tile 覆盖：

```text
x 行：blockIdx.y * 64 ... blockIdx.y * 64 + 63
x 列：blockIdx.x * 16 ... blockIdx.x * 16 + 15
```

转置后，输出 tile 覆盖：

```text
y 行：blockIdx.x * 16 ... blockIdx.x * 16 + 15
 y列：blockIdx.y * 64 ... blockIdx.y * 64 + 63
```

`y_r` 是输出行（也就是原输入列），`y_c` 是输出列（也就是原输入行）。每个线程一次写出连续的 4 个 `float`，所以同一行上的写入可以合并，并且 `FLOAT4` 将 4 次标量 store 合并成一次向量化写回。输出的行步长是原输入的 `row`，因此地址使用 `y_r * row + y_c`。

### 6 为什么这里没有线程间写冲突？

对固定的 `ty`，不同 `tx` 的线程写不同的输出行；对固定的输出行，线程负责的 `y_c` 区间按 4 个元素连续排列。不同线程的 4-float 区间互不重叠，因此不需要 atomic，也不需要额外同步来保护 output。同步只用于确保 shared memory tile 已经填充完成。

### 7 边界与适用条件

这个教学实现的注释已经说明，它最适合 `row` 能被 4 整除的情形，但代码还隐含了更强的边界假设：

- Step 1 的条件 `x_r * 4 < row` 只检查 4 行中的第一行；如果最后一个 tile 不完整，`i=1,2,3` 仍可能读过 `row` 边界。
- Step 2 的 `__syncthreads()` 位于条件分支内。如果同一个 block 中一部分线程进入分支、另一部分线程跳过，可能形成不一致的 barrier，行为不安全。
- Step 3 一次写 4 个元素，因此 `y_c+3` 也必须落在输出列范围内；使用 `FLOAT4` 还要求起始地址满足相应对齐条件。

因此当前版本适合测试中的方阵规模（例如 512、1024、2048、8192），这些规模同时满足 tile 和 4-float 写回的对齐要求。要支持任意 `row`、`col`，应让所有线程无条件执行 `__syncthreads()`，对 tile 越界输入填零或跳过无效元素，并在向量写回前检查每个元素的有效性；必要时对尾部改用标量 store。不能仅把外层 `if` 保留原样，否则边界不完整时既可能越界，也可能违反 barrier 使用规则。

### 8 与 naive 版本的完整对比

| 项目 | `mat_transpose` | `mat_transpose_padded` |
| --- | --- | --- |
| global memory 读 | 按行，合并 | 按行，合并 |
| global memory 写 | 按列，跨步 | 按行，合并 |
| shared memory | 无 | `64×17`，含 1 列 PAD |
| 每线程工作量 | 1 个 `float` | 4 个 `float` |
| bank conflict | 无 shared memory | 通过 PAD 打散 |
| 向量化写回 | 无 | `float4` |
| 适用性 | 任意尺寸，逻辑边界较完整 | 当前实现偏向 4 对齐、完整 tile |

这就是 `mat_transpose_padded` 的核心优化链路：

```text
global memory 合并读
        ↓
shared memory 按行存储
        ↓
+1 padding，避免转置读取的 bank 对齐
        ↓
寄存器中组装 float4
        ↓
global memory 合并写
```
