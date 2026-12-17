# DeepGEMM-Ascend 实现分析与关键性能因素图解

本文基于本地源码 [DeepGEMM-Ascend](file:///Users/gj/Codes/DeepGEMM-Ascend) 分析其在华为昇腾平台（面向 **Ascend 950DT**，32 个 AIC + 64 个 AIV）上的核心实现，并在架构图与数据流图中直接标注影响实测性能的关键因素（以 `🔥` 标记）。

---

## 1. 整体架构与 JIT 编译寻优

DeepGEMM-Ascend 采用 **“Host 解析式代价模型 + DeepJIT 编译期模板特化 + Device 轻量级硬件原语抽象”** 的三层设计：

- **Host 启发式配置选择**（[heuristics.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp)）：针对 Ascend 950DT 建立精确的物理硬件模型 `HWDesc`（[heuristics.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L52-L71)），在运行前枚举合法的 `(BLOCK_M, BLOCK_N, BLOCK_K, MAD_M, MAD_N, MAD_K)` 及流水深度、L2 Cache Hint、数据驻留策略，按解析代价最小化选取最优配置。
- **DeepJIT 编译期特化**（[jit.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit/jit.hpp)、[fp8_gemm.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/fp8_gemm.hpp)）：将所有 tiling 尺寸、流水级数、L2 提示、Epilogue 类型及 `compiled_dims` 作为 C++20 模板参数传给 Bisheng 编译器，消除运行时分支和地址计算开销。
- **Device 硬件原语封装**（[ascend/](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/ascend)）：通过 `l1_ptr` / `l0a_ptr` / `l0b_ptr` / `l0c_ptr` / `ub_ptr` 和 `copy_*` / `asc_sync_*` 封装分形布局（NZ）、对齐约束与核间/管线同步。

```mermaid
flowchart TD
    A["Python / PyTorch API (BF16 / FP8 / FP4 / MoE / MQA)"] --> B["构建 GemmDesc (Shape / Major / Stride / Epilogue)"]
    B --> C["select_gemm_config() 解析式代价模型"]

    subgraph CostModel["Host 性能代价模型 (heuristics.hpp)"]
        C1["🔥 P1: Wave 利用率与尾块延迟 (num_waves / tail_memory_delay)"]
        C2["🔥 P2: GM/L2 读放大与 Cache 命中估算 (128B Sector / Swizzle)"]
        C3["🔥 P3: L1/L0 流水级数与指令发射开销 (issue_cycles / turnover)"]
        C4["🔥 P4: 精细化策略 refine_gemm_pipeline (DirectStore / Resident / DualAIV)"]
        C --> C1 --> C2 --> C3 --> C4
    end

    C4 --> D["DeepJIT (Bisheng C++20 编译与缓存)"]
    D1["🔥 P5: 编译期常量固化 (compiled_dims) + 禁用 UB 栈预留 (--cce-disable-vf-stack-reserved-ubuf)"]
    D1 -.-> D

    D --> E["Kernel 启动 (__mix__(1, 2) 或 __mix__(1, 0))"]
    E1["🔥 P6: 参数 8 份 512B 复制 (launch_replicated) 避免 96-core 冷 L2 争用"]
    E1 -.-> E

    E --> F["Persistent Kernel 执行 (32 AIC + 0/64 AIV)"]

    classDef perf fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#bf360c
    class C1,C2,C3,C4,D1,E1 perf
```

---

## 2. 片上存储层次、核心数据流与性能瓶颈图解

下图展示了单个 AI Core（1 AIC + 2 AIV）在执行 Dense / Grouped GEMM（包括原生 BF16/FP8/FP4 与混合精度 FP8×FP4 在线反量化）时的完整片上数据流，**橙色节点直接标出了最关键的性能决定因素**：

```mermaid
flowchart LR
    subgraph OffChip["片外与共享缓存"]
        GM["GM / HBM (3500 GB/s)"]
        L2["L2 Cache (128 MB, 4500 GB/s, 128B Sector)"]
        GM <--> L2
    end

    P_SWIZ["🔥 关键因素 1: Scheduler 块调度与 L2 Hint\nGROUP_M=4 + XOR_N + Snake Swizzle\nNOTALLOC_KEEP 防止大矩阵冲刷复用块"]
    P_SWIZ -.-> L2

    subgraph AIC["AIC (Cube Core @ 1650 MHz)"]
        L1["L1 Buffer (512 KB)\nA/B: 2~4 Stages, SF: 2 Stages\nND2NZ 分形转换"]
        L0AB["L0A (64 KB) + L0B (64 KB)\n严格 2-Stage 双缓冲"]
        CUBE["Cube MAD (PIPE_M)\nBF16: 8192 / FP8: 16384 / FP4: 32768 FLOPs/cycle"]
        L0C["L0C (256 KB FP32)\n≥2 Stage 重叠计算与写回"]

        L1 -->|"MTE1: AB 256 B/cycle\nSF 仅 32 B/cycle"| L0AB
        L0AB -->|"PIPE_M"| CUBE
        CUBE --> L0C
    end

    L2 -->|"MTE2: 256 B/cycle\nA/B + MX-SF (int16)"| L1

    P_RES["🔥 关键因素 2: L1/L0 驻留与 SF 批加载\n小 M/N/K 启用 resident_a/b/sf 零重复搬运\nkSFKBlocks 合并多个 K 块的 SF 加载"]
    P_RES -.-> L1

    P_MTE1["🔥 关键因素 3: MTE1 带宽与 SF/Issue 瓶颈\nSF 搬运仅 32 B/cycle 易成瓶颈\nMAD_K 过小会引起 MTE1 拷贝放大和指令发射开销"]
    P_MTE1 -.-> L0AB

    subgraph AIV_DEQ["AIV0 (可选 AIV1): FP8×FP4 混合精度在线解码"]
        UB_FP4["UB FP4 Staging"]
        VF_LUT["SIMD 256B LUT 解码\nasc_gather + asc_intlv + ND2NZ\n64 B/cycle per AIV"]
        UB_FP4 --> VF_LUT
    end

    L2 -->|"FP4 权重 B"| UB_FP4
    VF_LUT -->|"MTE3 (UB→L1): 128 B/cycle"| L1

    P_DEQ["🔥 关键因素 5: 混合精度解码吞吐\n单 AIV 解码 64 B/cycle 易受限\nDirectStore 下启用 dual_aiv_dequant 双 AIV 解码翻倍"]
    P_DEQ -.-> VF_LUT

    subgraph AIV_EPI["AIV0 / AIV1: Epilogue 后处理 (UB 256 KB × 2)"]
        UB_EPI["UB Epilogue 多 Stage 队列\nBias / FP8 量化 / SR 随机舍入 / Padding 置零"]
        UB_EPI -->|"MTE3 → GM/L2"| L2
    end

    L0C -->|"路径 A: Direct Store (PIPE_FIX)\n__mix__(1,0) 跳过 AIV/UB"| L2
    L0C -->|"路径 B: Fixpipe (L0C→UB)\n128 B/cycle, 2 AIV 轮转"| UB_EPI

    P_EPI["🔥 关键因素 4: L0C 双缓冲与 DirectStore 决策\nMAD 拆分使 L0C≥2 stage 掩盖 Fixpipe\n无复杂后处理时 DirectStore 省去 UB 搬运与核间同步"]
    P_EPI -.-> L0C

    classDef perf fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#bf360c
    class P_SWIZ,P_RES,P_MTE1,P_EPI,P_DEQ perf
```

---

## 3. 核内多管道与 AIC-AIV 异步流水时序

Ascend 的高性能核心在于 **让 `PIPE_MTE2`（GM→L1）、`PIPE_MTE1`（L1→L0）、`PIPE_M`（Cube MAD）、`PIPE_FIX`（L0C→UB/GM）以及 AIV 的 `PIPE_V` / `PIPE_MTE3` 完全并行**，依靠 8 个硬件 `event_t` 和 16 个核内 `intra_block` 信号量实现零空闲流水线（见 [fp8_gemm.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_gemm.hpp#L157-L260)、[epilogue.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/epilogue.hpp#L41-L128)）：

```mermaid
sequenceDiagram
    participant MTE2 as AIC PIPE_MTE2 (GM→L1)
    participant MTE1 as AIC PIPE_MTE1 (L1→L0)
    participant CUBE as AIC PIPE_M (Cube MAD)
    participant FIX as AIC PIPE_FIX (L0C→UB)
    participant AIV as AIV0/1 (PIPE_V + PIPE_MTE3)

    Note over MTE2,CUBE: 🔥 首块冷启动 (first_load_time_ns) 无法被计算掩盖
    MTE2->>MTE1: 加载 Block K=0 的 A/B 到 L1[0] (notify L1Event 0)
    MTE2->>MTE1: 批量加载 kSFKBlocks 个 K 块的 SF 到 L1_SF[0] (notify SFEvent 0)

    par 多级流水线并行 (稳态循环)
        MTE2->>MTE1: 预取 Block K=1 的 A/B 到 L1[1] (与当前 MAD 并行)
    and
        Note over MTE1: 🔥 先搬 A/B 到 L0，再 wait SF，隐藏 SF 加载延迟
        MTE1->>CUBE: copy_l1_to_l0a/b + copy_l1_to_l0a/b_mx (notify L0Event 0)
        CUBE->>CUBE: mad() 计算 L0C[s_cd] (同时 MTE1 填充 L0[1])
        CUBE->>MTE1: 释放 L0[0] (notify L0Event 0)
    end

    Note over CUBE,FIX: 最后一个 K 块完成 (ENABLE_UPDATE)
    CUBE->>FIX: L0C[s_cd] 就绪
    FIX->>AIV: copy_l0c_to_ub → UB[stage_idx] (set_intra_block)
    Note over CUBE,AIV: 🔥 AIC 立即切入下一个 MAD Tile 或下一个 Block，无需等待 AIV 写回 GM
    AIV->>AIV: PIPE_V 执行 Bias / FP8 量化 / SR，PIPE_MTE3 写回 GM
    AIV->>FIX: 释放 UB[stage_idx] (set_intra_block)
```

---

## 4. 关键性能影响因素拆解与源码对照

下表汇总了影响 DeepGEMM-Ascend 性能的 **8 大核心因素**及其在代码中的具体实现：

| 类别 | 关键性能因素 | 核心机理与影响 | 源码位置 |
| :--- | :--- | :--- | :--- |
| **1. L2 缓存局部性** | **Swizzle + XOR + Snake 调度** | `GROUP_M=4` 组成 32 核超行，配合 `n_local ^= m_local` 避免 bank/slice 冲突，奇数超行反向 Snake 复用上一行边界的 B 矩阵；小 M 尾块退化为行优先以共享 A。 | [scheduler.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/scheduler.hpp#L46-L84) |
| **2. L2 缓存控制** | **L2 Cache Hint & Sector 对齐** | 当某侧矩阵只读 1~2 次时标记 `NOTALLOC_KEEP` 绕过 L2 分配，保护另一侧高复用矩阵不被踢出；写回默认 `NOTALLOC_CLEAN` 避免污染 L2。代价模型精确计算 `128B` L2 Sector 对齐带来的读放大。 | [heuristics.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L205-L210), [L292-L305](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L292-L305) |
| **3. 片上驻留复用** | **L1 / L0 数据驻留 (`resident_a/b/sf`)** | 当 M 或 N 仅占 1 个 Block 且 K 能完整放进 L1（或 L0）多阶段缓冲时，跨 Wave 通过比较指针地址 (`a.addr == last_a`) 直接复用片上数据并回绕 stage 指针，省去全部 GM/L2 加载。 | [fp8_gemm.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_gemm.hpp#L141-L152), [bf16_gemm.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/bf16_gemm.hpp#L109-L145) |
| **4. 缩放因子优化** | **MX-SF 布局与延迟隐藏** | 昇腾要求每 64 个 K 元素打包一对 UE8M0 为 `int16` 且 **MN-major** 存储。由于实测 `L1→L0` SF 带宽仅 `32 B/cycle`（仅为数据的 1/8），代码采用 `kSFKBlocks` 一次预取多个 K 块的 SF，并在 `copy_l1_to_l0a/b` **之后**才等待 SF 就绪，实现延迟隐藏。 | [fp8_gemm.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_gemm.hpp#L173-L187), [L218-L224](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_gemm.hpp#L218-L224) |
| **5. MTE1 与指令发射** | **`MAD_M/N/K` 切分与拷贝放大** | `L0A/L0B` 固定 2-stage 双缓冲；`L0C` 拆分 `(1,1)/(1,2)/(2,1)` 保证 ≥2 stage 重叠写回。若 `MAD_K` 过小，单次 `L1→L0` 搬运不足 256B 会造成带宽浪费（拷贝放大），同时增加标量/管道发射周期（实测 BF16=64、FP4=40、FP8=116 cycles）。 | [heuristics.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L130-L155), [L444-L464](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L444-L464), [L604-L606](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L604-L606) |
| **6. 写回路径选择** | **DirectStore vs 双 AIV Epilogue** | 纯 GEMM（无 Bias/量化等后处理且满足对齐条件）使用 `kDirectStore=true`、`__mix__(1, 0)`，直接 `PIPE_FIX` 从 L0C 写回 GM；需要后处理时启用 `__mix__(1, 2)`，两个 AIV 轮转接收 MAD Tile，将向量计算与 `MTE3` 写回完全重叠在 AIC 计算背后。 | [heuristics.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/csrc/jit_kernels/heuristics.hpp#L542-L564), [epilogue.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/epilogue.hpp#L45-L51) |
| **7. 混合精度解码** | **FP4→FP8 LUT 查表与双 AIV 解码** | FP8×FP4 场景下，AIV 将 16 项 E2M1→E4M3 映射展开为 256B 寄存器表，通过 `asc_gather` + `asc_intlv` 一次解码 512 个 FP4 值并直接以带 stride 的 `asc_storealign_postupdate` 写出 NZ 布局，省去独立 ND2NZ 开销；DirectStore 下可启用 `dual_aiv_dequant` 让两个 AIV 各解一半行。 | [fp8_dequant_gemm.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_dequant_gemm.hpp#L42-L93), [L392-L417](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/fp8_dequant_gemm.hpp#L392-L417) |
| **8. MoE 与稀疏扩展** | **M/K-Grouped 负载均衡与 MegaMoE** | M-Grouped 在每个 Expert 内按 `FRAC_MN=16` 均匀分配各 M-block 行数减少尾块浪费，并由 AIV 异步对对齐补零行置零；MegaMoE 进一步将 URMA 通信（Pull/Push）、AIV0 权重反量化、AIC GEMM 与 AIV1 SwiGLU/量化全部融合进单核多级流水。 | [scheduler.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/scheduler.hpp#L251-L262), [mega_moe.hpp](file:///Users/gj/Codes/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_moe.hpp#L38-L100) |
