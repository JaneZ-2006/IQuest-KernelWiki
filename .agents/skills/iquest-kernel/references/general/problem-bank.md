<!-- kind: catalog; trust: extracted; scope: 公开题库的接口、容差、用例尺寸 -->
# 题库速查（Tensara 公开题库）

关键词 `Tensara` `模拟赛` `接口` `容差` `host pointer` `test case sizes`

比赛平台是 Tensara 的分支，模拟赛每天三题，目前出现过的题（all-pairs-shortest-path、argmax、argmin、edge-detect、elu、frobenius-norm、gelu、gemm-relu、hard-sigmoid）都在公开题库里。下表由题库的 `def.py` 和 `problem.md` 机械提取（commit 5adad3f，共 84 题）。比赛分支的用例和容差可能与公开版不同，已核对一致的只有 hard-sigmoid 的五个尺寸，其余以当天题面为准。 [tensara/problems](https://github.com/tensara/problems) · [评测引擎](https://github.com/tensara/tensara/tree/main/engine)

## 读表前要知道的接口约定

- 张量参数是设备指针。`get_extra_params` 里不带 `device` 的 `torch.tensor(...)` 是 CPU 张量，传进来的是**主机指针**，下表「主机指针」列标出了这些题（`shape` 数组）。在 kernel 里解引用它会报 illegal memory access，应在主机侧读出再按值传入。拿不准时用 `cudaPointerGetAttributes` 判断。
- `shape` 的元素类型不统一：argmax / argmin 是 `int*`，其余按维归约题是 `size_t*`。
- 容差列是 `torch.allclose(actual, expected, rtol, atol)` 的参数，「精确」表示逐元素相等或算法性校验。规则禁止利用容差做近似或抽样，容差只用来判断舍入顺序不同是否可接受。
- 尺寸列只列前几个用例。同族题大多共用一套尺寸（激活函数都是 4096×4096 到 8192×8192 五档），一份 harness 可以复用。


## 逐元素映射

做法见 [elementwise](elementwise.md)。

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| elu | `input* output* n m alpha` | 1e-4 / 5e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| gelu | `input* output* n m` | 1e-4 / 2e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| hard-sigmoid | `input* output* n m` | 1e-4 / 6e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| leaky-relu | `input* alpha output* n m` | 1e-4 / 1e-6 |  | 4096x4096, alpha=0.01 ; 4096x4096, alpha=0.05 ; 4096x4096, alpha=0.1 |
| relu | `input* output* n m` | 6e-5 / 3e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| selu | `input* output* n m` | 1e-4 / 8e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| sigmoid | `input* output* n m` | 1e-4 / 6e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| soft-plus | `input* output* n m` | 1e-4 / 9e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| swish | `input* output* n m` | 1e-4 / 4e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| tanh | `input* output* n m` | 1e-4 / 6e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| threshold | `input_image* threshold_value output_image* height width` | 精确 |  | 1024x768, threshold=64.0 ; 1024x768, threshold=128.0 ; 1024x768, threshold=192.0 |
| matrix-scalar | `input_matrix* scalar output_matrix* n` | 1e-4 / 7e-6 |  | 8192x8192 scalar=0.1 ; 8192x8192 scalar=0.2 ; 8192x8192 scalar=-0.3 |
| vector-addition | `d_input1* d_input2* d_output* n` | 2e-4 / 1e-4 |  | n = 2^20 ; n = 2^22 ; n = 2^23 |
| grayscale | `rgb_image* grayscale_output* height width channels` | 1e-5 / 1e-5 |  | 512x512 ; 1024x768 ; 1920x1080 |

## 全局归约与损失

做法见 [reduction](reduction.md)。

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| frobenius-norm | `X* Y* size` | 3e-3 / 1e-6 |  | shape=(4, 1024, 1024) ; shape=(32, 128, 128) ; shape=(8, 32, 256, 256) |
| mse-loss | `predictions* targets* output* shape* ndim` | 5e-5 / 1e-4 | shape | shape=(4096, 4096) ; shape=(8192, 8192) ; shape=(512, 512, 512) |
| huber-loss | `predictions* targets* output* n` | 2e-4 / 1e-4 |  | N=1048576 ; N=4194304 ; N=16777216 |
| hinge-loss | `predictions* targets* output* n` | 1e-4 / 1e-4 |  | N=1048576 ; N=4194304 ; N=16777216 |
| kl-loss | `predictions* targets* output* n` | 1e-5 / 1e-5 |  | N=1048576 ; N=4194304 ; N=16777216 |
| cosine-similarity | `predictions* targets* output* n d` | 1e-4 / 1e-4 |  | N=4096, D=4096 ; N=8192, D=4096 ; N=10240, D=4096 |
| triplet-margin | `anchor* positive* negative* loss* B E margin` | 6e-4 / 6e-4 |  | batch=128, embedding_dim=4096 ; batch=256, embedding_dim=8192 ; batch=256, embedding_dim=16384 |
| histogram | `image* num_bins histogram* height width` | 精确 |  | 2560x1440, bins=64 ; 2560x1440, bins=128 ; 2560x1440, bins=256 |

## 按维归约、归一化与前缀

做法见 [reduction](reduction.md)。

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| argmax | `input* dim output* shape* ndim` | 精确 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| argmin | `input* dim output* shape* ndim` | 精确 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| max-dim | `input* dim output* shape* ndim` | 1e-3 / 1e-3 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| min-dim | `input* dim output* shape* ndim` | 1e-3 / 1e-3 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| mean-dim | `input* dim output* shape* ndim` | 2e-4 / 7e-6 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| sum-dim | `input* dim output* shape* ndim` | 2e-4 / 9e-4 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| product-dim | `input* dim output* shape* ndim` | 2e-2 / 7e-3 | shape | shape=(16, 128, 256), dim=1 ; shape=(32, 512, 512), dim=0 ; shape=(8, 1024, 1024), dim=2 |
| softmax | `input* dim output* shape* ndim` | 2e-3 / 1e-4 | shape | shape=(16, 128, 256), dim=1, dist=normal ; shape=(32, 512, 512), dim=2, dist=uniform ; shape=(8, 1024, 1024), dim=1, dist=normal |
| log-softmax | `input* output* M N` | 1e-4 / 2e-5 |  | 4096x4096 ; 6144x4096 ; 4096x7168 |
| l1-norm | `X* Y* B D` | 7e-4 / 5e-5 |  | B=128, D=4096 ; B=256, D=4096 ; B=128, D=8192 |
| l2-norm | `X* Y* B D` | 1e-4 / 1e-6 |  | B=128, D=4096 ; B=256, D=4096 ; B=128, D=8192 |
| rms-norm | `X* Y* B N` | 2e-4 / 1e-4 |  | shape=(1024, 1024) ; shape=(1024, 4096) ; shape=(2048, 8192) |
| layer-norm | `X* gamma* beta* Y* B F D1 D2` | 2e-4 / 1e-4 |  | B=16, F=64, D1=32, D2=32 ; B=32, F=128, D1=64, D2=64 ; B=8, F=256, D1=128, D2=128 |
| batch-norm | `X* Y* B F D1 D2` | 1e-4 / 1e-4 |  | B=16, F=64, D1=256, D2=256 ; B=32, F=128, D1=128, D2=128 ; B=8, F=256, D1=64, D2=64 |
| cumsum | `input* output* N` | 3e-2 / 1e-2 |  | N=65536 ; N=131072 ; N=262144 |
| cumprod | `input* output* N` | 1e-2 / 2e-2 |  | N=65536 ; N=131072 ; N=262144 |
| running-sum-1d | `input* W output* N` | 5e-4 / 3e-2 |  | N=65536, W=8191 ; N=32768, W=8191 ; N=131072, W=8191 |

## 模板、卷积与池化

做法见 [stencil-conv-pool](stencil-conv-pool.md)。

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| edge-detect | `input_image* output_image* height width` | 1e-3 / 1e-3 |  | 1024x768 ; 1920x1080 ; 2048x2048 |
| box-blur | `input_image* kernel_size output_image* height width` | 1e-4 / 1e-4 |  | 1920x1080, kernel=15x15 ; 1920x1080, kernel=21x21 ; 1920x1080, kernel=27x27 |
| conv-1d | `A* B* C* N K` | 2e-4 / 5e-3 |  | N=65536, K=8191 ; N=32768, K=8191 ; N=131072, K=8191 |
| conv-2d | `A* B* C* H W Kh Kw` | 2e-4 / 1e-3 |  | H=4096, W=4096, Kh=9, Kw=9 ; H=8192, W=8192, Kh=11, Kw=11 ; H=16384, W=16384, Kh=13, Kw=13 |
| conv-square-3d | `A* B* C* size K` | 1e-3 / 1e-2 |  | D=H=W=64, K=3 ; D=H=W=32, K=9 ; D=H=W=96, K=11 |
| conv2d-relu-hardswish | `image* kernel* output* H W Kh Kw` | 9e-5 / 2e-4 |  | H=512, W=512, Kh=3, Kw=3 ; H=1024, W=1024, Kh=5, Kw=5 ; H=2048, W=2048, Kh=7, Kw=7 |
| avg-pool-1d | `input* kernel_size stride padding output* H` | 2e-4 / 4e-5 |  | H=2097152, K=7, S=4, P=3 ; H=4194304, K=2, S=1, P=0 ; H=8388608, K=3, S=2, P=1 |
| avg-pool-2d | `input* kernel_size stride padding output* H W` | 2e-4 / 2e-5 |  | H=8192, W=4096, K=2, S=2, P=0 ; H=8192, W=8192, K=3, S=2, P=1 ; H=16384, W=16384, K=4, S=4, P=2 |
| avg-pool-3d | `input* kernel_size stride padding output* H W D` | 2e-4 / 1e-5 |  | H=192, W=192, D=192, K=5, S=2, P=2 ; H=224, W=224, D=224, K=7, S=3, P=3 ; H=512, W=512, D=512, K=3, S=3, P=1 |
| max-pool-1d | `input* kernel_size stride padding dilation output* H` | 1e-4 / 7e-5 |  | H=2097152, K=7, S=4, P=3, d=1 ; H=4194304, K=2, S=1, P=0, d=1 ; H=8388608, K=3, S=2, P=1, d=1 |
| max-pool-2d | `input* kernel_size stride padding dilation output* H W` | 1e-4 / 8e-5 |  | H=4096, W=4096, K=2, S=2, P=0, D=1 ; H=8192, W=8192, K=3, S=2, P=1, D=1 ; H=16384, W=16384, K=4, S=4, P=2, D=1 |
| max-pool-3d | `input* kernel_size stride padding dilation output* H W D` | 9e-5 / 9e-5 |  | H=256, W=256, D=256, K=2, S=2, P=0, dilation=2 ; H=512, W=512, D=512, K=3, S=2, P=1, dilation=1 ; H=1024, W=1024, D=1024, K=4, S=4, P=2, dilation=1 |

## 稠密矩阵乘

做法见 [gemm](gemm.md)。

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| matrix-multiplication | `input_a* input_b* output_c* m n k` | 2e-4 / 5e-3 |  | 4096x4096 x 4096x4096 ; 8192x8192 x 8192x4096 ; 4096x4096 x 4096x8192 |
| square-matmul | `input_a* input_b* output_c* n` | 2e-4 / 5e-3 |  | 4096x4096 ; 6144x6144 ; 7168x7168 |
| matmul-3d | `A* B* C* n m k l` | 2e-4 / 3e-3 |  | 32x4096x4096 x 4096x4096 ; 16x8192x8192 x 8192x4096 ; 64x4096x4096 x 4096x8192 |
| matmul-4d | `A* B* C* b i j l k` | 2e-4 / 6e-4 |  | 16x256x512x256 x 256x768 ; 8x128x256x128 x 128x512 ; 32x64x128x64 x 64x256 |
| matrix-vector | `input_a* input_b* output_c* m k` | 2e-4 / 3e-3 |  | M=4096, K=4096 ; M=6144, K=4096 ; M=7168, K=4096 |
| diagonal-matmul | `diagonal_a* input_b* output_c* n m` | 1e-4 / 3e-5 |  | 2048 x 2048x2048 ; 4096 x 4096x4096 ; 6144 x 6144x6144 |
| lower-trig-matmul | `input_a* input_b* output_c* n` | 8e-4 / 2e-2 |  | 2048x2048 ; 4096x4096 ; 6144x6144 |
| upper-trig-matmul | `input_a* input_b* output_c* n` | 1e-4 / 1e-3 |  | 2048x2048 ; 4096x4096 ; 6144x6144 |
| symmetric-matmul | `input_a* input_b* output_c* n` | 1e-6 / 5e-3 |  | 4096x4096 ; 6144x6144 ; 7168x7168 |
| matrix-power | `input_matrix* n output_matrix* size` | 1e-4 / 1e-3 |  | 512x512 power=2 ; 512x512 power=4 ; 512x512 power=8 |
| gemm-relu | `A* W* b* C* B N M` | 3e-3 / 2e-4 |  | B=512, N=6144, M=1024 ; B=512, N=8192, M=1024 ; B=512, N=8192, M=2048 |
| gemm-multiply-leakyrelu | `A* B* C* alpha output* M N K` | 3e-4 / 1e-4 |  | 512x512 x 512x512 ; 1024x1024 x 1024x512 ; 512x512 x 512x1024 |
| matmul-swish | `input_matrix* weight_matrix* bias* scaling_factor output* batch_size in_features out_features` | 3e-4 / 1e-5 |  | B=128, In=1024, Out=512, Scale=2.0 ; B=256, In=2048, Out=1024, Scale=1.5 ; B=64, In=512, Out=256, Scale=0.5 |
| matmul-swish-scaling | `A* B* scale output* M N K` | 5e-4 / 2e-4 |  | 512x512 x 512x512 ; 1024x1024 x 1024x512 ; 512x512 x 512x1024 |
| matmul-sigmoid-sum | `A* B* output* M N K` | 5e-2 / 1e-2 |  | 512x512 x 512x512 ; 1024x1024 x 1024x512 ; 512x512 x 512x1024 |
| scaled-dot-attention | `Q* K* V* output* B H S E` | 2e-2 / 5e-3 |  | Batch=8, Heads=16, Seq_len=512, Embed_dim=64 ; Batch=16, Heads=32, Seq_len=256, Embed_dim=64 ; Batch=4, Heads=32, Seq_len=1024, Embed_dim=32 |

## 量化与低精度 GEMM

做法见 [gemm](gemm.md)。

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| mxfp8-quantize | `a* q* scale* m k` | 1e-3 / 1e-3 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 8192 |
| mxfp8-dequantize | `q* scale* out* m k` | 1e-3 / 1e-3 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 4096 |
| mxfp8-gemm | `q_a* scale_a* q_b* scale_b* c* m n k` | 2e-2 / 5e-2 |  | 1024 x 1024 x 1024 ; 2048 x 1024 x 2048 ; 4096 x 2048 x 4096 |
| mxfp4-quantize | `a* q* scale* m k` | 1e-3 / 1e-3 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 8192 |
| mxfp4-dequantize | `q* scale* out* m k` | 1e-3 / 1e-3 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 4096 |
| mxfp4-gemm | `q_a* scale_a* q_b* scale_b* c* m n k` | 2e-2 / 5e-2 |  | 1024 x 1024 x 1024 ; 2048 x 1024 x 2048 ; 4096 x 2048 x 4096 |
| nvfp4-quantize | `a* sf_g q* scale* m k` | 1e-3 / 1e-3 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 8192 |
| nvfp4-dequantize | `q* scale* sf_g out* m k` | 1e-3 / 1e-3 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 4096 |
| nvfp4-gemm | `q_a* scale_a* sf_g_a q_b* scale_b* sf_g_b c* m n k` | 2e-2 / 5e-2 |  | 1024 x 1024 x 1024 ; 2048 x 1024 x 2048 ; 4096 x 2048 x 4096 |
| nvfp4-gemv | `q_a* scale_a* sf_g_a q_x* scale_x* sf_g_x y* m k` | 2e-2 / 5e-2 |  | 1024 x 1024 ; 2048 x 2048 ; 4096 x 4096 |

## 图、排序与有限域

| 题 | 参数 | 容差 rtol / atol | 主机指针 | 用例尺寸（节选） |
| --- | --- | --- | --- | --- |
| all-pairs-shortest-path | `adj_matrix* output* n` | 1e-4 / 1e-3 |  | n = 512 ; n = 1024 ; n = 2048 |
| shortest-path | `d_adj_matrix* source d_distances* n` | 1e-4 / 1e-3 |  | n = 512 ; n = 2048 ; n = 4096 |
| min-spanning-tree | `A* min_weight* n` | 1e-4 / 1e-3 |  | n = 1024 ; n = 2048 ; n = 4096 |
| array-sort | `a* b* n` | 精确 |  | size = 16384 ; size = 32768 ; size = 65536 |
| poly-multiply-ff | `d_input1* d_input2* d_output* n` | 精确 |  | n = 2^6 ; n = 2^8 ; n = 2^10 |
| vector-multiply-ff | `d_input1* d_input2* d_output* n` | 精确 |  | n = 2^20 ; n = 2^22 ; n = 2^24 |
| ecc-point-negation | `xs* ys* p out_xy* n` | 精确 |  | N = 262,144 ; N = 524,288 ; N = 1,048,576 |

## 图、排序与有限域的要点

- **all-pairs-shortest-path** 朴素做法每个 k 一次 launch、每次扫一遍 n×n 矩阵，n=4096 时是 4096 遍 × 64 MB，内存受限。分块 Floyd-Warshall 把矩阵切成 64×64 的 tile 写成 min-plus 矩阵乘：对角块先闭包，行列面板和其余 tile 的更新在 k 之间无依赖，可共用一个 kernel，两个操作数 tile 放 shared memory，每线程在寄存器里持有 4×4 结果。全矩阵扫描次数从 n 降到 n/64，变成计算受限。在 RTX 4070 Ti SUPER 上四个规模合计 19.7 ms，朴素版 565.7 ms。公开题库的元素类型是 float，INF 的表示和 `output[i][i]` 以题面为准。 [Lund & Smith 2010](https://arxiv.org/abs/1001.4108)
- **array-sort** 规则禁用 Thrust、`std::sort`、`std::stable_sort`、`qsort`，平台按正则匹配源码，注释和字符串里出现也算。自己实现 radix sort 或 bitonic / merge。
- **有限域题** 输出是精确比较，64 位乘法和取模的指令数决定耗时，属于计算受限的逐元素题。
