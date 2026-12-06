# Local LLM Infrastructure (`llama-swap` + `llama.cpp`)

面向 12GB 显存笔记本（RTX 5070 Ti Laptop GPU，实际专用显存 11.7GB）的轻量级本地大模型推理基础设施。
采用 **「Local Fast + Cloud Deep」** 混合架构：本地模型负责高频、低延迟、批量且注重隐私的轻中度任务，复杂长上下文与重型编码任务交由云端大模型处理。

---

## 架构总览

通过 `llama-swap` 将底层 `llama-server` 抽象为标准 OpenAI 兼容接口（角色名 `local-fast`），由 Magpie 统一调度本地与云端算力：

```mermaid
flowchart LR
    subgraph Clients["上层应用与工作流"]
        A1["omp / AI 编码助手"]
        A2["GitHub Stars Manager"]
        A3["Obsidian 知识库 (Copilot/Smart Connections)"]
        A4["Git Commit / 自动化脚本"]
    end

    subgraph Router["统一网关与调度"]
        M["Magpie (OpenAI/Anthropic 网关)"]
    end

    subgraph Local["本地极速推理 (RTX 5070 Ti · CUDA 13)"]
        LS["llama-swap (127.0.0.1:8080)<br/>角色抽象: local-fast | TTL: 300s"]
        SRV["llama-server (llama.cpp-cu13)<br/>-c 32768 -np 2 -kvu (动态 32K)"]
        MOD[("MiniCPM5-15B-A2.5B<br/>IQ4_XS (8.03 GiB)")]
    end

    subgraph Cloud["云端深度推理"]
        C1["OpenRouter / 商业 API<br/>(长上下文 / 重型编码 / 复杂 MCP)"]
    end

    Clients --> M
    M -- "高频 / 路由 / 批量 / 隐私任务<br/>(直连 Direct)" --> LS
    LS -- "按需拉起 & 闲置回收" --> SRV
    SRV --> MOD
    M -- "重型任务 / 超长上下文" --> C1
```

---

## 仓库目录结构

```text
.
├── .gitignore             # 忽略 *.gguf 与 *.aria2 临时文件
├── README.md              # 项目文档与性能实测
├── config.yaml            # llama-swap 网关与最优推理参数
├── download.ps1           # Windows (PowerShell) 国内镜像满速下载脚本
├── download.sh            # WSL / Linux 国内镜像满速下载脚本
├── setup-magpie.ps1       # Magpie CLI 一键注册与配置脚本
├── start-llama-swap.vbs   # Windows 免提权静默开机自启脚本
└── models/
    └── MiniCPM5-15B-A2.5B-IQ4_XS.gguf
```

---

## 前置软件与环境

> **避坑提示**：切勿使用 WinGet 默认安装的 `ggml.llamacpp`（默认打包通用 **Vulkan** 后端，在 NVIDIA 显卡上速度只有原生 CUDA 的 1/3）。请务必通过 Scoop 安装原生 **CUDA 13** 版本。

| 软件 | 作用 | 安装方式 (Windows Scoop) |
| :--- | :--- | :--- |
| **CUDA Toolkit 13.x** | 提供 NVIDIA Blackwell (RTX 50 系) 原生算力驱动 | 官网安装（若不想装全局 CUDA，下方直接装 `llama.cpp-cu13-dll`） |
| **`llama.cpp-cu13`** | 底层高性能 GGUF 推理引擎 (`llama-server` / `llama-bench`) | `scoop bucket add versions`<br>`scoop install versions/llama.cpp-cu13` |
| **`llama-swap`** | 轻量级本地网关，负责角色抽象、按需拉起进程与闲置自动释放显存 | `scoop install llama-swap` |
| **`aria2`** | 多线程满速下载 GGUF 模型权重 | `scoop install aria2` |
| **`Magpie`** | 统一 AI 网关与 Agent 模型管理工具 | 官网安装，提供 `magpie.com` CLI |

---

## 模型选型与 MiniCPM 家族

### 当前主力：`MiniCPM5-15B-A2.5B` (`IQ4_XS`)
* **架构优势**：MoE（混合专家）架构，总参数 15B，每次推理仅激活 **2.5B** 参数，兼顾高智力与极速吞吐；注意力层采用极省显存的 GQA 设计，配合 KV Cache 量化可轻松跑出 32K 上下文。
* **为什么选 `IQ4_XS`（8.03 GiB / 8.63 GB）**：
  * Windows 桌面、外接 2K 180Hz 显示器与虚拟屏会常驻占用 ~2GB 专用显存，实际留给模型的安全空间约 **9.7GB～10GB**。
  * `IQ4_XS` 采用带 imatrix 校准的非线性 4-bit 量化，精度非常接近 `Q4_K_M`（9.12 GB），却多省出 **0.5GB** 显存，确保 100% 运行在专用显存内，彻底杜绝溢出到共享显存导致的掉速雪崩。

### MiniCPM 其他系列（后续扩展方向）
* **MiniCPM-V / MiniCPM-o（多模态端侧系列）**：面壁智能的明星多模态线，支持高精度 OCR、图片理解、视频流甚至实时音视频交互。未来可在 `llama-swap` 中新增 `local-vision` 槽位挂载其 GGUF + `mmproj` 视觉投影文件，实现本地离线识图、PDF 图表解析与截图问答。

---

## 实测性能（RTX 5070 Ti Laptop 12GB）

### 1. `llama-bench` 理论基准：CUDA 13 vs Vulkan
测试命令：`llama-bench -m .\models\MiniCPM5-15B-A2.5B-IQ4_XS.gguf -ngl 99 -fa 1`

| 后端 | 测试项 | 速度 (tok/s) | 说明 |
| :--- | :--- | ---: | :--- |
| Vulkan (WinGet 默认) | `pp512` (读取) | 1522.05 | 通用图形接口，未吃满硬件算力 |
| Vulkan (WinGet 默认) | `tg128` (生成) | 61.15 | 仅为原生 CUDA 的 1/3 |
| **CUDA 13 (`llama.cpp-cu13`)** | **`pp512` (读取)** | **5951.28** | **翻近 4 倍，5000 字长文本 1 秒内读完** |
| **CUDA 13 (`llama.cpp-cu13`)** | **`tg128` (生成)** | **179.52** | **翻近 3 倍，满血 Blackwell 算力释放** |

### 2. 真实业务场景实测（批量分析 GitHub Stars）
* **端到端输出速度**：稳定在 **~140 tok/s**，单仓库分析平均耗时 **2.5～4.5 秒**。
* **显存与功耗表现**：专用显存 **9.8 / 11.7 GB**，共享显存 **0.2 GB**（零溢出），GPU 满载 **95% / 129W / 75°C**。
* **缓存命中率**：连续批量任务前缀缓存命中 **30%～40%**，多轮对话可达 **98%+**。

---

## 核心配置与参数逐项解析 (`config.yaml`)

采用 **`-c 32768 -np 2 -kvu`** 动态统一缓存池方案：
* **单请求不并发时**：独享全部 **32K** 上下文，不浪费任何显存（轻松应对挂载多个 MCP 工具的 Agent）。
* **2 并发同时运行**：动态瓜分 32K 池子（如 `2K + 2K` 批量扫库），大幅提升吞吐。

```yaml
healthCheckTimeout: 120

models:
  "local-fast":
    cmd: |
      llama-server
      -m ./models/MiniCPM5-15B-A2.5B-IQ4_XS.gguf
      --host 127.0.0.1
      --port ${PORT}
      -ngl 99
      -c 32768
      -np 2
      -kvu
      -fa on
      --jinja
      --cache-type-k q8_0
      --cache-type-v q8_0
    ttl: 300
```

| 参数 | 含义 | 调优依据 |
| :--- | :--- | :--- |
| `healthCheckTimeout: 120` | 启动超时时间（秒） | 等待 `llama-server` 冷启动加载权重并返回 `/health` 的最大时间。 |
| `"local-fast"` | 对外暴露的角色名 | **角色抽象层**。未来换模型只需改 `-m` 路径，上层应用零改动。 |
| `-m ./models/...` | 模型相对路径 | 配合 VBS 切换工作目录，方便整个仓库跨机器迁移。 |
| `--host 127.0.0.1` | 监听本地回环 | 仅本机与 WSL2（镜像网络）可访问，不暴露局域网。 |
| `--port ${PORT}` | 动态端口占位符 | 由 `llama-swap` 自动分配内部端口并反代，勿写死。 |
| `-ngl 99` | GPU 卸载层数 | 大于模型总层数，确保 100% 权重进显存，零 CPU 拖后腿。 |
| `-c 32768` | 总上下文缓存池 | 32K 总容量，配合下方 Q8 量化仅增加不到 0.4GB 显存。 |
| `-np 2` | 并行请求槽位数 | 允许 2 条请求同时计算，批量扫库吞吐更高。 |
| `-kvu` | 统一 KV 缓存池 | `--kv-unified` 简写，打破静态切分，实现单请求 32K / 双并发动态共享。 |
| `-fa on` | 开启 Flash Attention | 提速、省显存，且是开启 KV Cache 量化的前提。 |
| `--jinja` | Jinja2 完整模板引擎 | 精准支持工具调用、系统提示词与思考模式开关。 |
| `--cache-type-k/v q8_0` | KV Cache 8-bit 量化 | 上下文显存占用直接砍半且精度几乎无损。 |
| `ttl: 300` | 闲置自动回收（秒） | 5 分钟无请求自动杀掉 `llama-server`，显存占用归零。 |

---

## 快速开始

### 1. 下载模型（国内镜像满速）
* **Windows (PowerShell)**：
  ```powershell
  .\download.ps1
  ```
* **WSL / Linux**：
  ```bash
  ./download.sh
  ```

### 2. 启动网关与设置静默开机自启
* **手动启动测试**：
  ```powershell
  llama-swap --config .\config.yaml --listen 127.0.0.1:8080
  ```
  控制台面板：`http://127.0.0.1:8080/ui` | OpenAI 接口：`http://127.0.0.1:8080/v1`
* **Windows 静默开机自启（免 UAC 弹窗）**：
  1. 右键仓库里的 `start-llama-swap.vbs` → **创建快捷方式**。
  2. 按 `Win + R` 输入 `shell:startup` 回车，将快捷方式拖入启动文件夹即可。

### 3. 一键接入 Magpie
确保 `llama-swap` 已启动，运行：
```powershell
.\setup-magpie.ps1
```
脚本会自动完成：清理旧同名配置 → 注册 `llama-swap` (`local-fast`) → 设置 `context=32k` 与 `free=yes` → 并发限制为 `2` → 标记 `this-device yes`（防止云同步把本地 `127.0.0.1` 推给其他设备）→ 自动连通性测试。

> **⚠️ 重要提醒（防 502 报错）**：
> 1. **Magpie 代理设置**：运行脚本后，请打开 Magpie 界面进入 `llama-swap` 提供商设置，拉到最底部将 **连接 → 代理** 改为 **`直连 (Direct)`**。
> 2. **Clash / mihomo 规则**：若开启了 TUN 模式，请确保代理规则最顶部包含本地回环直连：
>    ```yaml
>    - IP-CIDR,127.0.0.0/8,DIRECT,no-resolve
>    - IP-CIDR6,::1/128,DIRECT,no-resolve
>    ```
> 3. **路由场景关闭思考**：当前默认开启思考（180 tok/s 下思考仅需 3~5 秒）。若用于 Magpie 意图路由追求毫秒级响应，可在额外请求体中添加：
>    `{"chat_template_kwargs": {"enable_thinking": false}}`

---

## 典型应用场景

* **Obsidian 个人知识库（隐私零泄露）**：配合 Obsidian 的 Copilot、Smart Connections 或 Text Generator 插件接入 `http://127.0.0.1:8080/v1`，对私密日记、学习笔记进行本地摘要、自动打标签（Tags）、双链推荐与本地 RAG 问答，数据 100% 不出本机。
* **无视限流的批量处理**：批量分析上千个 GitHub Stars 仓库的 README 生成中文简介与分类标签，彻底告别免费云端 API 的 429 限流。
* **Magpie 意图路由与高频开发辅助**：百毫秒级首字响应，胜任 Agent 意图分流、自动生成 Git Commit Message、编辑器轻量级代码补全（FIM）与报错初筛。
* **离线推理辅助**：开启思考模式下 1000 token 推导仅需 ~5 秒，断网环境下依然可辅助拆解高数/线代题或排查代码逻辑。

---

## 后续可优化方向

- [ ] **扩展多模态与嵌入槽位**：在 `config.yaml` 中利用 `llama-swap` 的多模型按需切换特性，新增 `local-vision`（MiniCPM-V/o 多模态识图）与 `local-embed`（本地 Embedding 模型，供 Obsidian 向量检索使用）。
- [ ] **混合显卡输出释放显存**：若笔记本从独显直连切回混合输出（核显接管桌面与外接屏），可额外腾出 ~1.5GB 独显显存，届时可平滑升级至 `Q5_K_S` 或 `OL-Q5_K-Q4_K` 更高精度量化版。
- [ ] **独立路由槽位**：若高频同时使用“极速路由（关思考）”与“深度推导（开思考）”，可在 Magpie 中配置双 Provider 指向同一 `llama-swap` 实例，实现零重载延迟的思考开关切换。