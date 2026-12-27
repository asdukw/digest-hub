# digest-hub

**digest-hub**（[`https://github.com/asdukw/digest-hub`](https://github.com/asdukw/digest-hub)）是一个基于 Google Colab 弹性 GPU 与 Google Drive 异步队列的内容消化流水线：把 Bilibili / YouTube 链接、本地录屏音频和 PDF 论文教材丢进 Google Drive 的 `inbox/`，启动 Colab 跑完后自动在 `outbox/` 产出结构化 Markdown 笔记，并在结束后自动释放 GPU 运行时。

零 API Key 即可完整运行：未配置任何大模型密钥时，流水线会无报错地输出带 YAML Frontmatter 和时间戳（或相对图片路径）的高质量 `raw.md`；配置 `GEMINI_API_KEY` 或 `OPENAI_API_KEY` 后，额外生成按模板整理好的 `note.md`。

## 架构概览

流水线以 Google Drive 目录作为持久化状态机，Colab 本地盘（`/content/work`）作为高速临时工作区，按需安装当前批次所需的 GPU 依赖，单任务失败不会中断整批队列：

- **视频链接（Bilibili / YouTube）**：先校验非空 `config/cookies.txt`（默认必填） -> `yt-dlp` 拉取音频与章节元数据 -> `faster-whisper` 转写 -> `raw.md`（可选 `note.md`）。
- **本地视频 / 音频**：先复制到本地临时目录 -> `ffmpeg` 提取并归一化为 16kHz 单声道音频 -> `faster-whisper` 转写 -> `raw.md`（可选 `note.md`）。
- **PDF 论文 / 教材**：先复制到本地临时目录 -> `mineru` 解析 -> 提取图片到 `assets/` 并重写 Markdown 中的图片为相对路径 `assets/...` -> `raw.md`（可选 `note.md`）。
- **可选 LLM 整理**：使用轻量级 `httpx` 直接调用 Gemini REST API 或 OpenAI 兼容接口，超长文本自动执行分块 Map-Reduce 汇总。

## Google Drive 目录结构

运行 `digest-worker init --root <path>` 会在根目录（默认 `MyDrive/digest-hub/`）下创建如下结构：

```text
MyDrive/digest-hub/
├── inbox/          # 投放任务：.pdf、音视频文件，或每行一个 URL 的 .txt/.url（支持 # 注释）
├── processing/     # 正在执行的任务锁与断点信息（Colab 意外断连后重跑会自动恢复）
├── outbox/         # 输出结果：<YYYY-MM-DD>_<slug>/raw.md、可选 note.md、assets/、meta.json
├── done/           # 已归档的原始文件与已完成 URL 清单（附带 .report.json）
├── failed/         # 失败任务副本与 error.log（单条失败不阻塞后续任务）
├── config/         # config.yaml、cookies.txt（URL 任务必填）、cookies.txt.example、可选自定义 prompts/
└── cache/          # 模型权重缓存（HF_HOME、TORCH_HOME、XDG_CACHE_HOME）
```

支持的输入扩展名：

| 任务类型 | 支持格式 | 处理引擎 |
| --- | --- | --- |
| PDF 文档 | `.pdf` | `mineru` |
| 本地音视频 | `.mp4` `.mkv` `.mov` `.webm` `.mp3` `.m4a` `.wav` `.flac` `.ogg` | `ffmpeg` + `faster-whisper` |
| 视频链接清单 | `.txt` `.url`（每行一个 `http(s)://` 链接，空行与 `#` 开头行忽略） | `yt-dlp` + `faster-whisper` |

## 三步日常使用

1. **准备配置（URL 任务必填）**：如果要处理 Bilibili / YouTube 链接，请先将浏览器导出的 Netscape 格式 `cookies.txt` 放到 `MyDrive/digest-hub/config/cookies.txt`（纯本地音视频 / PDF 任务不需要）。
2. **投放任务**：在电脑或手机上把 PDF、录屏/音频文件，或写有 Bilibili / YouTube 链接的 `.txt` 文件拖进 `MyDrive/digest-hub/inbox/`。
3. **启动 Colab Worker**：打开 [`colab/worker.ipynb`](colab/worker.ipynb)（默认已指向 `https://github.com/asdukw/digest-hub.git`），确认 Cell 1 中的 `DRIVE_ROOT`、`REPO_URL` 和 `AUTO_UNASSIGN = True`，依次运行 Cell 1 -> Cell 2 -> Cell 3（或直接「全部运行」）。若队列含 URL 任务但 `cookies.txt` 缺失或为空，Cell 2 会在安装 GPU 依赖前提前报错中止，避免浪费算力。
4. **收取笔记**：等待运行结束（可选 Webhook 推送通知）并自动释放 GPU 后，到 `MyDrive/digest-hub/outbox/` 查看每个任务目录下的 `raw.md`、`note.md`（如启用 LLM）与 `assets/`。

### 使用 VS Code 官方 Colab 扩展

除了浏览器访问 Colab，你也可以在 VS Code 中安装官方扩展 [`Google.colab`](https://marketplace.visualstudio.com/items?itemName=Google.colab)：

1. 在 VS Code 打开本仓库中的 `colab/worker.ipynb`。
2. 点击右上角内核选择，连接到 Google Colab GPU 运行时（如 L4 / T4）。
3. 运行 Cell 1-3；调试时可将 `AUTO_UNASSIGN` 设为 `False`，运行完后用 Cell 4 查看队列与失败日志。

## 必填与可选配置

### 1. Bilibili / YouTube `cookies.txt`（URL 任务**必填**）

由于 Bilibili 无 Cookie 几乎必然触发反爬/风控（如 412 错误），YouTube 在云端 GPU IP 下也常触发人机校验，因此默认开启 `ytdlp.require_cookies: true`：

- **仅对 URL 任务强制校验**：存在 Bilibili / YouTube 链接任务时，流水线会在执行前校验 `cookies.txt` 必须存在且包含有效 Cookie 行（忽略空行和注释行）；缺失或为空会直接快速报错（Colab Cell 2 也会在安装 GPU 依赖前提前中止）。
- **不影响本地音视频与 PDF**：纯本地音视频 / PDF 批次无需 `cookies.txt`，可正常处理。

**导出 Netscape 格式 `cookies.txt` 步骤：**

1. 在电脑浏览器（Chrome / Edge / Firefox）中登录你的 Bilibili / YouTube 账号。
2. 安装浏览器扩展（推荐 **Get cookies.txt LOCALLY**），在目标站点页面点击导出为 **Netscape** 格式的 `cookies.txt`（也可在本地用命令行 `yt-dlp --cookies-from-browser chrome --cookies cookies.txt --skip-download <任意视频链接>` 导出）。
3. 将非空的 `cookies.txt` 上传到 Google Drive：

```text
MyDrive/digest-hub/config/cookies.txt
```

> 提示：首次初始化会在 `config/` 下生成说明模板 `cookies.txt.example`（不会生成假的 `cookies.txt`）。也可通过环境变量 `YTDLP_COOKIES` 指定自定义路径；如确实需要临时跳过校验，可在 `config/config.yaml` 中设置 `ytdlp.require_cookies: false` 或设置 `YTDLP_REQUIRE_COOKIES=false`。**切勿把 `cookies.txt` 提交到 Git 仓库**（已在 `.gitignore` 中排除）。

### 2. Colab Secrets 配置（均可选）

在 Colab 左侧「钥匙（Secrets）」面板中按需添加并开启 Notebook 访问权限；未配置任何 Secret 时程序完全正常运行，仅跳过 `note.md` 或推送：

| Secret / 环境变量 | 作用 | 是否必填 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 启用 Gemini REST API 整理 `note.md`（默认 `gemini-2.5-flash`） | 否 |
| `OPENAI_API_KEY` | 启用 OpenAI 或兼容接口整理 `note.md`（默认 `gpt-4o-mini`） | 否 |
| `OPENAI_BASE_URL` | 自定义 OpenAI 兼容接口基址（如 DeepSeek、OpenRouter、本地代理） | 否 |
| `LLM_PROVIDER` | 强制指定 `gemini`、`openai` 或 `auto`（默认 `auto`） | 否 |
| `LLM_MODEL` | 覆盖默认模型名 | 否 |
| `NOTIFY_WEBHOOK` | 批处理完成通知地址（支持通用 JSON POST 与 Bark） | 否 |

### 3. LLM 笔记整理（默认零密钥可用）

- **零密钥模式**：不设置 `GEMINI_API_KEY` 和 `OPENAI_API_KEY` 时，每个任务仍会正常输出 `raw.md` 与 `meta.json`，不会报错。
- **临时关闭 LLM**：在 Colab Cell 1 勾选 `NO_LLM = True`，或命令行传入 `--no-llm`，或在 `config/config.yaml` 中设置 `llm.enabled: false`。
- **自定义提示词**：首次初始化会将 [`prompts/video.md`](prompts/video.md)、[`prompts/paper.md`](prompts/paper.md) 和 [`prompts/default.md`](prompts/default.md) 复制到 `MyDrive/digest-hub/config/prompts/`，直接修改 Drive 中的对应文件即可覆盖内置模板。

### 4. `config.yaml` 常用项

完整默认配置见 [`config.example.yaml`](config.example.yaml)。环境变量（包括 Colab Secrets）优先级高于 `config/config.yaml`。

## CLI 命令参考

本地开发或脚本调用可使用 `digest-worker`（或 `python -m digest_hub`）：

```bash
# 初始化目录、默认配置和提示词模板
digest-worker init --root /path/to/digest-hub

# 检查待处理队列与所需依赖（支持 JSON 输出）
digest-worker inspect --root /path/to/digest-hub --json

# 执行批处理（支持预览模式与禁用 LLM）
digest-worker run --root /path/to/digest-hub --workdir /tmp/digest-work
digest-worker run --root /path/to/digest-hub --dry-run
digest-worker run --root /path/to/digest-hub --no-llm
```

## GPU 选型与成本建议（L4 / T4）

- **按需安装依赖**：Cell 2 先运行 `digest-worker inspect --json`。如果 `inbox/` 为空则直接跳过 GPU 依赖安装；仅有音视频/链接任务时不安装 `mineru[full]`，仅有 PDF 任务时不安装 `faster-whisper` 与 `yt-dlp`。
- **权重持久化缓存**：Cell 1 将 `HF_HOME`、`TORCH_HOME`、`XDG_CACHE_HOME` 指向 `MyDrive/digest-hub/cache/`，二次启动免去重复下载大模型权重。
- **T4 vs L4**：
  - **T4（16 GB VRAM）**：适合日常 `faster-whisper` (`large-v3-turbo`, `float16`) 转写与常规 PDF 解析，单位算力成本更低。
  - **L4（24 GB VRAM）**：批量长视频转写或大量学术 PDF（MinerU）时速度更快、显存余量更充足。
- **防止忘记关机**：Cell 3 将批处理包裹在 `try ... finally` 中，只要 `AUTO_UNASSIGN = True`，无论正常结束还是意外报错都会执行 `runtime.unassign()` 自动回收 GPU。

## 本地开发与测试

```bash
git clone https://github.com/asdukw/digest-hub.git
cd digest-hub
uv venv
uv pip install -e ".[dev]"
pytest -v
```
