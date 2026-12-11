# Local LLM Infrastructure

> 面向 **12GB 显存笔记本（RTX 5070 Ti Laptop GPU，实际可用专用显存 11.7GB）** 的轻量级本地大模型推理与混合路由基础设施。
> 核心范式：**「Local Fast（本地极速） + Free Cloud Tier（个人免费云端主力） + Cloud Deep（重型工程旗舰）」** 三层协同架构。

---

## 目录

- [1. 设计理念与三层分工](https://www.google.com/search?q=%231-%E8%AE%BE%E8%AE%A1%E7%90%86%E5%BF%B5%E4%B8%8E%E4%B8%89%E5%B1%82%E5%88%86%E5%B7%A5)
- [2. 系统架构与路由流程图](https://www.google.com/search?q=%232-%E7%B3%BB%E7%BB%9F%E6%9E%B6%E6%9E%84%E4%B8%8E%E8%B7%AF%E7%94%B1%E6%B5%81%E7%A8%8B%E5%9B%BE)
- [3. 硬件基准与目录结构](https://www.google.com/search?q=%233-%E7%A1%AC%E4%BB%B6%E5%9F%BA%E5%87%86%E4%B8%8E%E7%9B%AE%E5%BD%95%E7%BB%93%E6%9E%84)
- [4. 实测性能基准与对比](https://www.google.com/search?q=%234-%E5%AE%9E%E6%B5%8B%E6%80%A7%E8%83%BD%E5%9F%BA%E5%87%86%E4%B8%8E%E5%AF%B9%E6%AF%94)
- [5. 从零搭建详细步骤](https://www.google.com/search?q=%235-%E4%BB%8E%E9%9B%B6%E6%90%AD%E5%BB%BA%E8%AF%A6%E7%BB%86%E6%AD%A5%E9%AA%A4)
- [Step 1：部署原生 CUDA 13 推理后端](https://www.google.com/search?q=%23step-1%E9%83%A8%E7%BD%B2%E5%8E%9F%E7%94%9F-cuda-13-%E6%8E%A8%E7%90%86%E5%90%8E%E7%AB%AF)
- [Step 2：配置 llama-swap 动态 64K 共享池](https://www.google.com/search?q=%23step-2%E9%85%8D%E7%BD%AE-llama-swap-%E5%8A%A8%E6%80%81-64k-%E5%85%B1%E4%BA%AB%E6%B1%A0)
- [Step 3：构建高可用免费云端池（避坑公共共享池）](https://www.google.com/search?q=%23step-3%E6%9E%84%E5%BB%BA%E9%AB%98%E5%8F%AF%E7%94%A8%E5%85%8D%E8%B4%B9%E4%BA%91%E7%AB%AF%E6%B1%A0%E9%81%BF%E5%9D%91%E5%85%AC%E5%85%B1%E5%85%B1%E4%BA%AB%E6%B1%A0)
- [Step 4：使用 Magpie CLI 重构两梯队路由组 group/free](https://www.google.com/search?q=%23step-4%E4%BD%BF%E7%94%A8-magpie-cli-%E9%87%8D%E6%9E%84%E4%B8%A4%E6%A2%AF%E9%98%9F%E8%B7%AF%E7%94%B1%E7%BB%84-groupfree)
- [Step 5：配置 Magpie 资源库（64K 省上下文关键优化）](https://www.google.com/search?q=%23step-5%E9%85%8D%E7%BD%AE-magpie-%E8%B5%84%E6%BA%90%E5%BA%9364k-%E7%9C%81%E4%B8%8A%E4%B8%8B%E6%96%87%E5%85%B3%E9%94%AE%E4%BC%98%E5%8C%96)

- [6. Harness 选型与客户端接入](https://www.google.com/search?q=%236-harness-%E9%80%89%E5%9E%8B%E4%B8%8E%E5%AE%A2%E6%88%B7%E7%AB%AF%E6%8E%A5%E5%85%A5)
- [7. Magpie CLI 日常运维速查](https://www.google.com/search?q=%237-magpie-cli-%E6%97%A5%E5%B8%B8%E8%BF%90%E7%BB%B4%E9%80%9F%E6%9F%A5)
- [8. 关键避坑与边界提醒](https://www.google.com/search?q=%238-%E5%85%B3%E9%94%AE%E9%81%BF%E5%9D%91%E4%B8%8E%E8%BE%B9%E7%95%8C%E6%8F%90%E9%86%92)

---

## 1. 设计理念与三层分工

在 12GB 显存笔记本上硬跑稠密大模型（14B/32B Dense）通常又卡又占显存，而把所有简单任务全扔给云端 API 又面临高延迟、限流和隐私暴露问题。本方案通过 **MoE 轻量本地模型 + 原生 CUDA 13 + 动态 KV 共享池 + Magpie 混合路由网关**，将不同算力精准分配给最合适的开发场景：

| 层级           | 算力底座                    | 典型速度 / 上下文 | 最佳 Harness / 客户端 | 核心职责 |
| -------------- | --------------------------- | ----------------- | --------------------- | -------- |
| **Local Fast** | `llama-swap/local-fast`<br> |

<br>(`MiniCPM5-15B-A2.5B-IQ4_XS`) | 短上下文 **140–179 tok/s**<br>

<br>30K 上下文 **64–74 tok/s**<br>

<br>动态 **64K** 共享池 | **Zed** / **Neovim**<br>

<br>**OpenCode** (WSL2) | 行内重构、报错解释、改文档、写脚本、Git 提交与变基、OpenCode `small_model` 杂活；**仅客户端直连，不加入 `group/free`** |
| **Free Cloud Tier** | `group/free` 路由组<br>

<br>（10 个人渠道 + 3 外部备份，无本地兜底） | 主力实测 **166 tok/s**<br>

<br>最大 **1M** 上下文 | **OpenCode** / **Codex**<br>

<br>**`omp`** (轻中度任务) | 常规编码开发、长文深度分析、规则严谨的 Skill（如去 AI 味三层检测） |
| **Cloud Deep** | 云端旗舰订阅 / 商业主力模型<br>

<br>（如 GitHub Copilot Pro，学生认证可享免费/优惠） | **200K+** 上下文 | **`omp` (oh-my-pi)**<br>

<br>多 Agent 工作台 | 跨文件大型重构、陌生代码库深潜、LSP 语义追踪与子 Agent 安全/代码审查 |

> [!NOTE]
> 除上述主线外，本机还并行试用了 **Strata + `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`**（见 4.4）：体感 **80–90 tok/s**，速度与能力都强于现有 MiniCPM5 方案，但分层卸载对内存 / 硬盘要求更高，待完成系统对比后再决定是否纳入路由架构。

---

## 2. 系统架构与路由流程图

### 2.1 端到端系统与混合路由全景

```mermaid
flowchart TB
    subgraph WSL ["WSL2 Arch Linux / Windows 客户端层 (Mirrored Networking)"]
        ZED["Zed / Neovim<br/>(Inline Assist · 2K–6K)"]
        OC["OpenCode<br/>(日常轻活 · 标准 Replace)"]
        OMP["omp / oh-my-pi<br/>(重型工程 · LSP + Hashline)"]
    end

    subgraph MAGPIE ["Magpie 统一路由与资源网关"]
        RES["资源库优化<br/>RTK 终端压缩 · MCP 按需加载 · Skill 路由"]
        DIRECT["直连通路<br/>llama-swap/local-fast"]
        GROUP["路由组 group/free<br/>routing=order · stays=session · listed=yes<br/>TTFT 30s 超时切换 · context=1M"]
    end

    subgraph FREECLOUD ["免费云端层 (Tier 1 & Tier 2)"]
        OFM["Tier 1: Our Free Model (:18900)<br/>个人独立账号渠道 (10 模型跨平台错开)<br/>TRAE · WorkBuddy · CodeArts · Buddy · LobsterAI"]
        EXT["Tier 2: 外部免费公共备份 (3 模型)<br/>OpenCode Zen · OpenRouter<br/>(双 Key 轮流 + 会话保持自动)"]
    end

    subgraph LOCAL ["Windows 宿主机本地推理层 (RTX 5070 Ti 12GB)"]
        SWAP["llama-swap (:8080)<br/>按需冷热启停 ttl: 300s"]
        SERVER["llama-server (llama.cpp-cu13 / CUDA 13)<br/>MiniCPM5-15B-A2.5B-IQ4_XS<br/>-c 65536 -np 2 -kvu (VRAM 10.5~10.7 / 11.7 GB)"]
        STRATA["Strata 一键部署（并行试跑）<br/>Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS<br/>待 4.4 对比测试"]
    end

    ZED --> DIRECT
    OC -->|日常轻活 / small_model| DIRECT
    OC -->|"/model 秒切云端"| GROUP
    OMP -->|主力编码 / 复杂任务| GROUP
    STRATA -.->|"对照测试 / 未来 local-strong"| OC

    RES -.->|注入精简上下文| OC
    RES -.->|注入精简上下文| OMP

    DIRECT --> SWAP
    GROUP -->|"优先 1~10"| OFM
    OFM -->|"限流 / 30s 无首字"| EXT
    SWAP --> SERVER

```

### 2.2 `group/free` 故障转移（无本地兜底）与本地直连分工

`group/free` 只保留云端成员：前几个 DeepSeek 渠道实测又快又足量，本地 64K 上下文相对太小、实际用不上，因此不再作为组成员兜底。

```mermaid
flowchart LR
    REQ["Agent 发起请求"] --> T1["尝试 Tier 1 个人账号主力<br/>(#1 TRAE → #2 WorkBuddy → ...)"]

    T1 --> OK1{"30 秒内正常吐字?"}
    OK1 -->|是| LOCK["stays=session<br/>锁定当前模型复用前缀缓存"]
    OK1 -->|"否 (429/超时)"| NEXT["被限流模型保持原位冷却<br/>立刻顺延下一渠道 (Tier 1 → Tier 2)"]

    NEXT --> OK2{"云端全部不可用?"}
    OK2 -->|否| LOCK
    OK2 -->|是| FAIL["直接报错<br/>稍后重试或手动切本地"]
```

本地 `local-fast` 的 64K 动态 KV 池仍服务于**客户端直连**场景（Zed / Neovim 行内、OpenCode `small_model`、离线兜底），与路由组解耦：

```mermaid
flowchart LR
    DIRECT["直连请求<br/>Zed · Neovim · small_model"] --> KV{"64K 动态 KV 池 (-np 2 -kvu)"}
    KV -->|"单并发"| S1["独享全部 64K 上下文"]
    KV -->|"双并发"| S2["动态弹性分配<br/>如 32K+32K / 50K+14K<br/>(总和 ≤ 65536 即零溢出)"]

```

---

## 3. 硬件基准与目录结构

### 实测宿主机环境

- **GPU**：NVIDIA GeForce RTX 5070 Ti Laptop GPU（12GB GDDR7，Windows 实际可用专用显存 **11.7 GB**，Blackwell 架构）
- **CPU / RAM**：Intel Core Ultra 9 / 32GB 双通道内存
- **系统架构**：Windows 11（宿主机跑原生 CUDA 13 推理与 Magpie）+ **WSL2 Arch Linux**（开启 Mirrored Networking，作为主力开发与终端 Agent 环境）

### 本地目录结构（`C:\Users\zion\Apps\llm`）

```text
C:\Users\zion\Apps\llm/          # WSL 内映射路径: /mnt/c/Users/zion/Apps/llm
├── bin/
│   ├── llama-swap.exe           # OpenAI 兼容网关，负责按需启停与内存回收
│   └── llama.cpp-cu13/          # 原生 CUDA 13 编译版 llama-server 与依赖 DLL
├── models/
│   └── MiniCPM5-15B-A2.5B-IQ4_XS.gguf
├── scripts/
│   └── download_model.ps1       # 模型自动化下载/校验脚本
├── config.yaml                  # llama-swap 核心模型与并发配置
└── README.md

```

---

## 4. 实测性能基准与对比

### 4.1 后端与显存压测（RTX 5070 Ti 12GB）

从通用 Vulkan 切换至 **Blackwell 原生 CUDA 13 (`llama.cpp-cu13`)** 后，推理吞吐实现跨越式提升，64K 满池配置下仍留有充足安全垫：

| 测试指标                         | 实测数据                  | 备注                                   |
| -------------------------------- | ------------------------- | -------------------------------------- |
| **Prompt Prefill（提示词处理）** | **~5,951 tok/s**          | 彻底消除长上下文首次载入卡顿           |
| **短上下文生成（2K–6K）**        | **140 – 179 tok/s**       | Zed / Neovim 行内编辑几乎瞬时刷完 Diff |
| **长上下文生成（28K–34.5K）**    | **54 – 74.3 tok/s**       | 上下文过半依然快于多数云端高峰期接口   |
| **首字延迟（TTFT，缓存命中）**   | **94 – 313 ms**           | 前缀缓存命中率实测 **97.9% – 99.82%**  |
| **专用 GPU 显存占用（64K 池）**  | **10.5 – 10.7 / 11.7 GB** | 保留 **1.0 – 1.2 GB** 显存余量         |
| **共享 GPU 内存占用**            | **0.2 – 0.3 / 17.9 GB**   | **零显存溢出（Zero Spillover）**       |

### 4.2 同一工程任务下 Harness 实测对比（`omp` vs `OpenCode`）

**测试任务**：给 `local-fast` 下达完全相同的 Prompt，要求读取本地项目 README、校验 GitHub 仓库真实性，并在个人主页 `README.md` 适当位置插入规范条目。

| 对比维度             | `omp` (oh-my-pi)                       | `OpenCode`                                                           |
| -------------------- | -------------------------------------- | -------------------------------------------------------------------- |
| **编辑工具协议**     | 自定义 `hashline edit`（`[PATH#TAG]`） | 标准 `oldString` / `newString` 替换                                  |
| **最终上下文占用**   | 34.5K（占 64K 的 53%）                 | **27.8K（占 64K 的 43%）**                                           |
| **编辑命中率**       | 连报错 3 次后才绕过*                   | **2 次编辑全部一次通过**（12 次请求 0 失败）                         |
| **任务尾声生成速度** | 54 – 59 tok/s                          | **64 – 67 tok/s**（全程均速 68 – 74.3 tok/s）                        |
| **首字延迟 (TTFT)**  | 156 – 241 ms                           | **105 – 313 ms**                                                     |
| **显存占用**         | 10.5 / 11.7 GB                         | 10.7 / 11.7 GB                                                       |
| **最终交付表现**     | 精准插入 6 行并 `git diff` 自检        | 全程 `1m 17s`；主动 `fetch` 验证仓库、新增独立章节并同步更新底部索引 |

> *** 报错根因分析**：`omp` 的 `hashline edit` 将顶格 `[PATH#TAG]` 视为文件头，当插入内容中出现顶格 Markdown 链接 `[Open the project ↗](...)` 时触发解析器误判，且 2.5B 激活参数小模型对小众 DSL 容错率较低，导致思考链多绕三轮弯路。

### 4.3 本地 Agent 自主排错实测（Git Push 冲突自愈）

在 `OpenCode + local-fast` 完成修改并执行 `commit`（`18.0s · 65.7 tok/s`）与 `push` 时，遇到远端已有 3 条自动刷新提交导致 `non-fast-forward` 拒推：

1. 模型没有盲目 `git pull` 制造难看的 Merge Commit，更没有危险地 `--force`。
2. 自主执行 `git fetch origin && git log` 核对远端与本地差异（思考仅 `1.0s + 2.1s + 3.0s`）。
3. 识别出无实质冲突后，**主动采用 `git rebase` 变基** 将本地提交干净拼接到最新基底并成功推送（总耗时 `56.0s` 含网络往返，生成速度 **67.4 tok/s**）。

相比上一代稠密本地编码模型（如 Qwen3 Coder 在长上下文下的严重掉速与工具调用僵化），新一代 **15B-A2.5B MoE + 原生 CUDA 13 + 低摩擦 Harness** 已经真正达到日常主力可用水准。

### 4.4 并行试跑：Strata + Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS

除手工搭建的 llama.cpp + llama-swap 主线外，本机同时安装了 [Strata](https://github.com/Niko1221/Strata)（Windows 版），并跑通了 **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`**。

- **Strata 的定位**：开源（MIT）的本地推理一体化应用，支持 Windows / Linux / macOS，覆盖 NVIDIA、AMD、Intel Arc 与 Apple Silicon；提供**一键部署、内置模型下载、按本机硬件自动微调推理配置**，并暴露 OpenAI / Anthropic 兼容 API，可被 OpenCode、Codex CLI、`omp` 等直接接入（`strata launch` 启动，`strata connect` 查看各客户端接入方式）。
- **模型规格**：`Qwen4-35B-A3B` 为 **35B 总参 / 3B 激活**的 MoE，`GSQ-RCO-IQ3_XXS` 是面向低显存场景的极端量化版本（`IQ3_XXS` 属 llama.cpp 的 3-bit 量化族）。相比 15B-A2.5B，它的知识底座更大，而激活参数相近，理论上速度不吃亏、能力上限更高。
- **实测体感**：生成速度约 **80–90 tok/s**（纯生成数字上低于 `local-fast` 的 140–179 tok/s 峰值），但**整体体感速度与能力都比现有方案更强**，日常编码与工具调用表现超出预期，具备成为本地主力或「本地强力档」的潜力。
- **资源代价（关键差异）**：Strata 会把不同层的权重分别放进 **显存 / 内存 / 硬盘** 做分层卸载，因此对**内存和硬盘空间要求明显更高**，不像 MiniCPM 方案那样节省资源。本机 32GB 内存跑它已经偏紧张，**64GB 内存跑大上下文会舒服很多**。
- **结论**：**目前仅作并行试跑，有待进一步对比测试**，暂不替换现有 `local-fast`；路由组已不含本地兜底，后续若纳入，更可能作为独立的 `local-strong` 档位而非 `group/free` 成员。

待补的对比项（后续实测后回填本节）：

| 对比维度 | 说明 |
| --- | --- |
| 短上下文生成速度 | 目前体感 **80–90 tok/s**，低于 `local-fast` 的 140–179 tok/s 峰值，但整体体感更快，需在同等任务下正式测一遍 |
| 长上下文生成速度 | 30K 以上是否仍能守住 50 tok/s |
| 首字延迟与缓存命中 | 前缀缓存复用率、TTFT 是否同样在百毫秒级 |
| 显存 / 内存 / 硬盘占用 | 分层卸载对内存与硬盘要求高：32GB 内存偏紧，64GB 内存跑大上下文更舒服 |
| Agent 工具调用 | OpenCode / `omp` 下多轮编辑命中率与自主排错能力 |
| 与 llama-swap 共存 | 两套后端同时常驻会争抢显存，需确认端口与显存调度策略 |
| 路由定位 | 替换 `local-fast`，还是新增 `local-strong` 档位按任务分流 |

> [!WARNING]
> 测试 Strata 时请先确认 llama-swap 的 `local-fast` 已因 `ttl: 300` 卸载，或临时停掉其中一个后端。两者同时加载模型会直接挤爆 11.7GB 专用显存，测出来的速度没有参考价值。

---

## 5. 从零搭建详细步骤

### Step 1：部署原生 CUDA 13 推理后端

1. 下载与本机驱动匹配的 **`llama.cpp` CUDA 13 (`cu13`)** 预编译包，解压至 `C:\Users\zion\Apps\llm\bin\llama.cpp-cu13\`。
2. 下载 **`llama-swap`** Windows 二进制文件至 `C:\Users\zion\Apps\llm\bin\llama-swap.exe`。
3. 拉取量化模型 **`MiniCPM5-15B-A2.5B-IQ4_XS.gguf`** 放至 `C:\Users\zion\Apps\llm\models\`。

> [!IMPORTANT]
> **RTX 50 系（Blackwell）避坑提醒**：务必使用原生 **CUDA 13** 构建版本，切勿为了省事使用 Vulkan 后端。实测 Vulkan 在 Blackwell 上会导致 Prompt 预填充和长上下文吞吐断崖式下跌。

---

### Step 2：配置 `llama-swap` 动态 64K 共享池

在 `C:\Users\zion\Apps\llm\config.yaml` 中写入如下核心配置（确保监听 `127.0.0.1:8080`）：

```yaml
healthCheckTimeout: 120
logLevel: info

models:
  "local-fast":
    proxy: "http://127.0.0.1:${PORT}"
    cmd: >
      C:\Users\zion\Apps\llm\bin\llama.cpp-cu13\llama-server.exe
      -m C:\Users\zion\Apps\llm\models\MiniCPM5-15B-A2.5B-IQ4_XS.gguf
      --port ${PORT}
      -ngl 99
      -c 65536
      -np 2
      -kvu
      -fa on
    ttl: 300
```

#### 核心参数拆解

- **`-c 65536 -np 2 -kvu`（动态共享 KV 池核心）**：
- **单任务时**：独享全部 **64K** 上下文，零浪费。
- **双并发时**：并非死板切死各 32K，而是动态共享 65536 Token 池——无论是 **32K + 32K**、**50K + 14K** 还是 **60K + 4K** 都能并行跑通。
- **唯一边界**：极端情况下同时涌入两条超过 32K 的重型请求（如 `40K + 30K = 70K > 64K`）仍会触发 500 溢出报错；但日常主对话 + 后台摘要/扫库远低于此上限。

- **`ttl: 300`**：闲置 5 分钟自动卸载模型并释放全部 10.5GB 显存，不影响日常游戏或视频剪辑（如 DaVinci Resolve）。
- **启动网关**：

```powershell
C:\Users\zion\Apps\llm\bin\llama-swap.exe -config C:\Users\zion\Apps\llm\config.yaml -listen 127.0.0.1:8080

```

> [!TIP]
> **不想手工调参？** 可以并行试用 [Strata](https://github.com/Niko1221/Strata)：一键安装、内置模型下载、按硬件自动微调配置，跑 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` 体感 **80–90 tok/s**，速度与能力都强于现有方案；代价是分层卸载对内存 / 硬盘要求更高（64GB 内存跑大上下文更舒服）。目前仅作为对照方案，实测对比见 [4.4](#44-并行试跑strata--qwen4-35b-a3b-gsq-rco-iq3_xxs)。注意它与 `local-fast` 会争抢显存，切换前先让 `ttl: 300` 把旧模型卸掉。

---

### Step 3：构建高可用免费云端池（避坑公共共享池）

免费云端渠道稳定性差异极大，以下是基于真实调用日志总结的**渠道分级避坑指南**：

| 渠道类型                 | 典型模型示例 | 实测表现 | 处置建议 |
| ------------------------ | ------------ | -------- | -------- |
| **个人独立账号渠道**<br> |

<br>(`Our Free Model` 绑定自家账号) | `trae/deepseek-v4.1-flash`<br>

<br>`workbuddy/deepseek-v4.1-flash`<br>

<br>`codearts/deepseek-v4.1-flash` | **TRAE 实测 194 万 Token 0 失败、166 tok/s**；WorkBuddy 显示 `x0.00→免费` | **强烈推荐，排入 Tier 1 核心主力** |
| **外部正规免费接口** | OpenCode Zen / OpenRouter `:free` | 偶发限流但整体可用，支持高达 1M 上下文 | **配置双 Key 轮流，排入 Tier 2 备份** |
| **EAC 协付共享池** | `opencode/deepseek-v4.1-flash-free` | GitHub Star 授权免配，但 600+ 人共享；**失败率 ~43%（28 败 12），仅 19 tok/s** | **不要放第一顺位** |
| **裸公共免费池** | 不带渠道前缀的 `*-free` | 极度不稳定（统计 120 回合失败 82 次，多数 4 次全败） | **彻底移出路由组** |
| **弱小模型 / 盲盒路由** | `LFM3-1.7B`、`Free Models Router`、`Nemotron 3 Nano` | 代码与工具能力远弱于主力云端模型 | **全部禁用，防止混进路由组抢占前排** |

#### 实操准备

1. 在 `Our Free Model` 面板的「免费账号渠道」中，登录并接入你自己的免费账号（**TRAE、WorkBuddy、CodeArts、Buddy、LobsterAI、Qoder** 等）。
2. 在 Magpie 中接入 `our-free-model`、`opencode-zen`、`openrouter` 和本地 `llama-swap`（`context` 设为 `64k`）。
3. **OpenRouter / OpenCode Zen 多 Key 优化**：若拥有多个免费 Key，在 Magpie 供应商多账号设置中开启 **`轮流` + `会话保持：自动**`，既平摊 RPM 限流，又避免中途切 Key 破坏缓存。

> [!TIP]
> **Cloud Deep 层省钱思路**：GitHub Copilot Pro 对**学生认证**有免费/优惠政策，认证通过后可作为云端旗舰的平价替代，接进 `omp` 处理跨文件重构、代码审查等重型任务，比直接订阅商业旗舰模型划算不少。

---

### Step 4：使用 Magpie CLI 重构两梯队路由组 `group/free`

> [!WARNING]
> **为什么在 Magpie UI 里搜不到个人渠道模型？**
> `our-free-model` 底层多达 713 个模型，Magpie 默认仅暴露 21 个公共模型，其余全隐藏在 `not shown` 中。必须先用 CLI 查出全量 ID 并显式暴露（`+model`）。

#### 1. 查询个人渠道真实模型 ID（PowerShell）

> [!CAUTION]
> **安全提醒**：执行下方命令时请替换为你自己的本地 Key，**切勿将真实 API Key 写入脚本或提交至公开 Git 仓库**。

```powershell
$headers = @{ Authorization = "Bearer <YOUR_OFM_API_KEY>" }
(Invoke-RestMethod "http://127.0.0.1:18900/v1/models" -Headers $headers).data.id |
    Select-String "^(trae|workbuddy|codearts|qoder|lobsterai|zcode|buddy)/" |
    Select-String "(deepseek|glm|claude|qwen|minimax|kimi|mimo)"

```

#### 2. 暴露精选个人渠道并一键构建 13 模型两梯队 `group/free`

跨平台穿插排列（TRAE / WorkBuddy / CodeArts / Buddy / LobsterAI），避免单平台临时维护导致连续雪崩；同时避开高倍率积分黑洞（如 WorkBuddy 里的旗舰 GPT/Gemini，留作按需单点调用）。**组内只放云端渠道**：前几个 DeepSeek 又快又足量，本地 `local-fast` 的 64K 上下文相对太小，已移出路由组，只在客户端直连使用。

```powershell
# 1. 在 our-free-model 中暴露 10 个精选个人渠道模型
$ofmModels = @(
    "trae/deepseek-v4.1-flash",
    "workbuddy/deepseek-v4.1-flash",
    "codearts/deepseek-v4.1-flash",
    "trae/glm-5.4",
    "buddy/deepseek-v4.1-flash",
    "trae/kimi-k3.1-pro-highspeed",
    "workbuddy/glm-5.4",
    "lobsterai/qwen4-max",
    "codearts/glm-5.3",
    "trae/minimax-m4"
)

foreach ($m in $ofmModels) {
    magpie.com provider models our-free-model "+$m"
}

# 2. 按两梯队顺序覆盖重构 group/free（自动清空杂乱的正则匹配规则）
$groupModels = @(
    # Tier 1：个人独立账号主力（跨平台错开，零失败高速主力）
    "our-free-model/trae/deepseek-v4.1-flash",          # #1 x0.12->x0.06, 实测 166 tok/s
    "our-free-model/workbuddy/deepseek-v4.1-flash",     # #2 x0.00->免费
    "our-free-model/codearts/deepseek-v4.1-flash",      # #3
    "our-free-model/trae/glm-5.4",                      # #4
    "our-free-model/buddy/deepseek-v4.1-flash",         # #5
    "our-free-model/trae/kimi-k3.1-pro-highspeed",      # #6 倍率较高(x1.91)，排中段防白烧
    "our-free-model/workbuddy/glm-5.4",                 # #7
    "our-free-model/lobsterai/qwen4-max",               # #8
    "our-free-model/codearts/glm-5.3",                  # #9
    "our-free-model/trae/minimax-m4",                   # #10

    # Tier 2：外部免费公共备份（含 1M 超大上下文）
    "opencode-zen/deepseek-v4.1-flash-free",            # #11
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",# #12 550B 强推理 + 1M 上下文
    "opencode-zen/mimo-v2.6-flash-free"                 # #13
) -join ","

magpie.com group set free models=$groupModels routing=order stays=session context= listed=yes
magpie.com group free

```

> [!TIP]
> **`listed=yes`**：让组内每个成员模型同时出现在 Agent 的模型列表里，既能整体走 `group/free` 自动调度，也能临时手动点名某个成员单独使用（如排查某个渠道、单点调用高倍率模型）。若想让下拉列表只留一个 `group/free` 入口，再改回 `listed=no`。

#### 3. Magpie 路由组高级决策参数（务必核对）

| 设置项                     | 推荐值                       | 原因与避坑说明                                                                                            |
| -------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------------- |
| **路由 (`routing`)**       | **`按顺序 (order)`**         | 免费渠道质量不均，按顺序先用最快的 DeepSeek；不要用 `按权重` 把请求随机分给弱渠道                       |
| **会话保持 (`stays`)**     | **`整个会话 (session)`**     | **最关键设置！** 若选 `一轮之内`，每次发言换模型会导致前缀缓存（Prompt Cache）彻底失效                    |
| **上下文窗口 (`context`)** | **`最大模型的 (留空)`**      | 对外暴露组内最大 1M；组内成员都支持长上下文，无需再为 64K 本地模型做长度过滤                              |
| **迟迟不出字**             | **`30 秒`（或 `15~20 秒`）** | 免费云端最常见假死排队，默认 60 秒过慢，调短后兜底体感极顺滑                                              |
| **被限流时**               | **`保持原位`**               | 配合 `整个会话`，当前对话会立刻锁死到 #2；等 #1 冷却恢复后，新会话自动用回最强 #1                         |
| **成员全都忙**             | **`1 分钟`**                 | 防止短暂并发拥堵直接报终态错                                                                              |
| **模型列表 (`listed`)**    | **`列出成员 (yes)`**         | 组内成员同时出现在 Agent 模型列表中：可走 `group/free` 自动调度，也可手动点名单个成员排查或单点使用        |
| **推理强度 (`effort`)**    | **`按 agent`**               | 免费组无需降级省钱；分类器仍不要用本地 `local-fast`（会频繁唤醒 `ttl` 已回收的本地显存并多跑思考链）      |

---

### Step 5：配置 Magpie 资源库（64K 省上下文关键优化）

本地 64K 池子寸土寸金，在 Magpie「资源库」中建议按以下极简原则开启：

1. **RTK（必开）**：自动压缩终端命令输出（如超长 `git log`、构建日志、测试输出），大幅降低上下文膨胀速度。
2. **MCP 服务器（必开三项优化）**：

- 勾选 **`MCP 路由` + `按需加载工具` + `代码模式**`。
- 例如 `github` 单个 MCP 就有 **46 个工具**，若直接全量注入会瞬间吃垮本地 64K 上下文；开启按需加载后，每次请求仅暴露「查找」和「运行」2 个元工具。
- 推荐最小黄金组合：`context7`（查最新库文档）、`github`（管仓库）、`magpie-web-search`（联网检索）。

3. **技能 / Skills（必开路由）**：

- 开启 **`Skill 路由`** + **`符号链接`**（一处更新全 Agent 同步，平时只占极短描述）。
- 实用推荐：`grill-me`（方案拷打）与 `lieflat-less-ai-tone`（基于 629 篇对照 + 270 对同题配对复测的三层实证去 AI 味工具，推翻了机械拉长短句/禁漂亮词等伪科学规则）。
- **Skill 模型选型提醒**：`lieflat-less-ai-tone` 需要连续调脚本并对 40–80 条 JSON 候选严格按封闭判据打标，**不要用 `local-fast` 跑**，务必切到 `group/free` 或云端旗舰执行；使用带外发提示的第三方技能前建议先检查其 `scripts/` 源码。

4. **全局指令（强烈建议）**：在「指令」中统一写入中文回复、简洁风格、Conventional Commits 等偏好，自动同步所有 Agent。
5. **暂不需要开启**：`billion-context`（超大单体仓库时再开）、`Hooks` / `子代理`（留给重型云端工程）。

---

## 6. Harness 选型与客户端接入

### 6.1 为什么终端 Agent 必须留在 WSL2 Arch Linux？

- **Shell 语料压倒性优势**：LLM 预训练与 Agentic 后训练中 90% 以上为 Linux POSIX Shell（`grep`、`sed`、`awk`、管道、heredoc）。在 Windows 原生 PowerShell 下，路径反斜杠、引号转义和缺失 Unix 工具会让本地小模型的工具失败率翻倍。
- **网络零折腾**：WSL2 开启 Mirrored Networking 后，直接通过 `[http://127.0.0.1:8080/v1](http://127.0.0.1:8080/v1)` 访问宿主机 `llama-swap` 及 Magpie。
- **文件系统 IO 提醒**：小型文档库放在 `/mnt/c/...` 影响不大，但**高频开发的大代码仓库务必放在 WSL 原生文件系统（`~/Projects`）下**，避免跨系统挂载 IO 拖慢 Agent 的 `grep` 和 `git status`。

### 6.2 OpenCode（`local-fast` 最佳终端拍档）

- **推荐用法**：在 Magpie 中同时给 OpenCode 挂载 `llama-swap/local-fast` 与 `group/free`。日常默认停在 `local-fast` 处理文档、脚本、Git 同步；遇到硬骨头敲 `/model` 无缝切到 `group/free` 接管同一会话。
- **三大神仙技巧**：

1. **`Tab` 键秒切 `Plan` / `Build**`：先用纯只读 `Plan` 模式理清思路，确认后再切 `Build` 动刀。
2. **配置 `small_model**`：在 `opencode.json` 中把 `small_model` 设为 `llama-swap/local-fast`，哪怕主会话在用云端模型，后台生成标题和摘要也自动白嫖本地算力。
3. **项目根目录维护 `AGENTS.md**`：写清构建命令与代码规范，显著减少小模型试错。

### 6.3 `omp` / oh-my-pi（云端旗舰的重型工程车）

- **定位认知**：`omp` 客户端轻（无 Electron），但 **Harness 极重**（开局自带 LSP、子 Agent、MCP 和 `hashline edit`，固定上下文吃掉 14K–16K），天生为云端旗舰设计。
- **Magpie 配置建议**：
- 协议 & 上下文窗口：**`各模型自己的`**。
- 顾问（Reviewer）：日常保持 **`关闭`**；若用小模型跑略复杂的改动可开 **`结束时`** 让云端强模型最后把关；**切忌开 `每轮**`（小模型多轮试错会拖慢速度并白烧额度）。

### 6.4 Zed 编辑器接入（发挥 180 tok/s 速度的终极主场）

Zed 内置的 Inline Assistant（行内重构、补注释、`@diagnostics` 修红线）上下文通常仅 **2K–6K**，正好落在 `local-fast` 最狂暴的 140–179 tok/s 区间。在 Zed `settings.json` 中添加：

```json
{
  "language_models": {
    "openai_compatible": {
      "llama-swap": {
        "api_url": "http://127.0.0.1:8080/v1",
        "available_models": [
          {
            "name": "local-fast",
            "display_name": "Local Fast (MiniCPM5)",
            "max_tokens": 65536,
            "max_output_tokens": 8192
          }
        ]
      }
    }
  }
}
```

配置后在 Agent 面板选中 `Local Fast (MiniCPM5)`，API Key 任意填写（如 `local`）即可启用。

### 6.5 Neovim 接入（`codecompanion.nvim`）

在 Lazy.nvim 插件配置中添加自定义 OpenAI 兼容 Adapter：

```lua
{
  "olimorris/codecompanion.nvim",
  dependencies = { "nvim-lua/plenary.nvim", "nvim-treesitter/nvim-treesitter" },
  opts = {
    adapters = {
      llama_swap = function()
        return require("codecompanion.adapters").extend("openai_compatible", {
          env = {
            url = "http://127.0.0.1:8080",
            api_key = "local",
            chat_url = "/v1/chat/completions",
          },
          schema = {
            model = { default = "local-fast" },
          },
        })
      end,
    },
    strategies = {
      chat = { adapter = "llama_swap" },
      inline = { adapter = "llama_swap" },
    },
  },
}

```

### 6.6 关于多 Agent 工作台（T3 Code / Orca）的混搭边界

T3 Code 与 Orca 本质上是套在外部 Agent 外的调度外壳（如多路 `git worktree` 并行）。受限于 12GB 显存与 `-np 2` 64K 池，**不建议拿本地 `local-fast` 同时跑 3～5 路并行开发**；最合理的混搭是主力分支走云端 Agent，顺手单开一个 worktree 跑 `OpenCode + local-fast` 补文档或写测试。

---

## 7. Magpie CLI 日常运维速查

```powershell
# 查看供应商暴露状态与隐藏模型数量
magpie.com provider our-free-model

# 暴露 / 隐藏单个个人渠道模型
magpie.com provider models our-free-model "+trae/deepseek-v4.1-flash"
magpie.com provider models our-free-model "-trae/deepseek-v4.1-flash"

# 查看路由组当前顺序、参数与成员列表
magpie.com group free

# 向路由组追加或移除模型
magpie.com group set free models+=our-free-model/workbuddy/glm-5.3-flash
magpie.com group set free models-=opencode-zen/mimo-v2.6-flash-free

# 让组内成员同时出现在 Agent 模型列表（可手动点名单个成员）
magpie.com group set free listed=yes

# 临时手动锁定路由组只走某个模型（排查故障用）
magpie.com group pick free our-free-model/trae/deepseek-v4.1-flash
# 恢复按顺序路由
magpie.com group set free routing=order

```

---

## 8. 关键避坑与边界提醒

- [ ] **盯紧「共享 GPU 内存」**：压测或调大 `-c` 时，在任务管理器 / Argus 中查看 GPU 面板。只要共享 GPU 内存超过 1GB，就意味着显存溢出到系统内存，推理速度会瞬间腰斩，请立即降回 `-c 65536` 或检查是否开启了 `-fa on`。
- [ ] **双并发总和上限**：`-c 65536 -np 2 -kvu` 下，同一瞬间两个并发请求的总 Token 不得超过 65536，否则触发 500 溢出。
- [ ] **勿把本地思考模型设为路由器分类器**：`group/free` 的推理强度保持 `按 agent`，不要用带思考链且带 `ttl` 卸载的 `local-fast` 去给云端对话做每轮难度打分。
- [ ] **保持会话锁死以吃满缓存**：`stays=session` 是长上下文百毫秒首字和 99% 缓存命中率的生命线，切勿改回 `turn` 或 `off`。
- [ ] **严格隔离敏感凭据**：`Our Free Model`、OpenRouter、OpenCode Zen 的 API Key 仅保留在本地 Magpie 配置或环境变量中，严禁硬编码进本仓库任何脚本或文档。
- [ ] **Strata 与 llama-swap 不要同时常驻**：`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` 与 `MiniCPM5-15B-A2.5B` 同时加载会挤爆 11.7GB 专用显存。做对比测试时先停掉一侧，或等 `ttl: 300` 把另一侧卸载后再压测。
- [ ] **Strata 吃内存和硬盘**：分层卸载会把部分权重放到系统内存与硬盘，32GB 内存跑大上下文偏紧张，**64GB 内存**才谈得上舒服；硬盘也要预留足够空间放模型。
