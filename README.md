# Puli-CUDA

Windows 原生、单 NVIDIA GPU 的 Loyal Puli 30B 文本推理实验。优化实现、测试与文档整理均由 AI 完成。非官方项目，不含权重。

在 RTX 5070 Ti Laptop 12 GB 上，使用相同的 4,097 token 输入，2-bit 三值重排、Triton 分块注意力和分层 KV 缓存将解码速度中位数从项目旧版的 **7.07 提高到 27.01 tok/s**。另一次 40,961 token 输入测试中，解码速度为 **25.7 tok/s**，首次读取耗时约 79 秒。

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai)

[实验文章](docs/article.zh-CN.md) · [逐次结果](results/README.md) · [上游模型](https://huggingface.co/LoyalAI/Loyal-Puli-30B)

## 测试配置

测试日期：2026-12-23。RTX 5070 Ti **Laptop** GPU（12 GB，12,227 MiB，sm_120；测试时 `nvidia-smi` 显示上限 100 W），i9-13900HX（24 核 32 线程），32 GB 内存（2 × 16 GB），Windows 11 专业教育版 build 26300，NVIDIA 驱动 621.40。Python 3.13.5、PyTorch 2.13.0+cu130、Transformers 5.27.1、triton-windows 3.9.0.post30。

仅在上述组合上实测。建议至少 12 GB 独显并关闭其他占显存的程序；不保证其他显卡、系统、驱动或模型可用。四档测试的 PyTorch 峰值分配约 10.19 GB，不等于整卡峰值占用。首次启动会编译内核。

## 复现步骤（PowerShell）

1. 解压到独立目录，在本目录打开 PowerShell。安装官方 64 位 CPython 3.13（带 `py` 启动器）和适用的 NVIDIA 驱动。执行：

```powershell
.\setup.cmd
```

脚本将新建 `.venv`，从 PyTorch cu130 索引和 PyPI 安装指定版本。若找不到对应 Windows wheel，请先核对 Python 版本、软件源和可用版本，勿同时安装普通 `triton` 和 `triton-windows`。这是直接依赖版本清单，不是完整的依赖锁文件。

2. 阅读[模型许可](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/LICENSE-NAL.txt)，确认适用后从官方仓库获取完整模型（约 7 GB）。下面的版本号取自本次下载的 Hugging Face 元数据。引擎导入该目录中的 Python 代码，务必先确认来源和内容。

```powershell
.\.venv\Scripts\hf.exe download LoyalAI/Loyal-Puli-30B --revision 4050012f91e3fb088446b4938b4fbb3553564bc0 --local-dir .\Puli
```

若已有完整模型，可跳过下载并在当前 PowerShell 设置 `$env:PULI_DIR = 'D:\Models\Puli'`。直接运行 Python 时默认先找项目根目录 `Puli`，再找用户下载目录中的 `Puli`。请勿把权重提交到 Git。

3. 验证并启动：

```powershell
.\.venv\Scripts\python.exe .\verify_weights.py
.\puli_web.cmd
```

校验脚本只检查 55 个 `.st` 文件是否匹配本地 `SHA256SUMS`，不能独立证明来源或校验 Python 代码。测试机之前为官方 CLI 改过本地 `fa.py` 的 `Flash.forward` 和 `unpack.py` 的 `check()`；本引擎用 `chat.load()` 和独立注意力路径，不调用那两个方法。发布包不含这些改动。尚未在另一台干净机器上完整验证安装流程。

浏览器访问 `http://127.0.0.1:8765/`，Ctrl+C 停止。服务无身份认证，仅供本机单用户使用。默认「自动」按模板后的输入和最大生成预算选择 8K、16K、32K、64K。手动选项只限制本轮总长度；内核按实际位置分块。要减少静态 KV 预留，重启时使用 `.\puli_web.cmd --ctx 32768`。原布局对照：`.\puli_web.cmd --legacy`，默认 8K。不要同时跑两个实例。

## 跑实验

关闭 Web 服务后依次运行，结果文件名不得已存在：

```powershell
.\.venv\Scripts\python.exe -B .\puli_app\bench_compare.py --legacy --out my-legacy.json
.\.venv\Scripts\python.exe -B .\puli_app\bench_compare.py --out my-adaptive.json
.\.venv\Scripts\python.exe -B .\puli_app\bench_tiers.py
```

最后一条可附加 `--lengths 4096 12288` 缩短测试。模型或浮点环境变化可能导致贪心输出分叉；脚本要求最终答案完全匹配。请报告实际 token 数、输出长度、复用量、功率模式和重复次数，不要只报窗口上限或一次最高速度。

## 本地 API

`GET /api/status` 检查 `graph`、`adaptive`、`tiers`。`POST /api/chat` 发送 JSON，例如 `{"messages":[{"role":"user","content":"17+25 等于多少？"}],"max_tokens":256,"context_limit":0,"session":"demo-1"}`。响应为 SSE，事件类型为 `prefill`、`text`、`done` 或 `error`。`text` 是当前完整文本而非增量。每个推理响应包含 `X-Model-Credit`。Powered by Loyal Puli 30B by [Loyal](https://loyal.ai)。

`context_limit` 为 0 时自动选档。仅最近一个会话的输入前缀有机会命中缓存，需传相同 `session` 并保留相同 token；此字段不是认证凭证。不同会话或不可恢复的旧位置会重新计算。响应 `stats.cached_tokens` 为实际复用量。

## 权利与来源

模型与加载代码从上游独立取得，适用其各自的许可和使用政策，特别注意 NAL v1.0 第 10、11 条。三值重排思路参考模型仓库的 `puli_mlx.py`，本项目实现 Windows CUDA/Triton 路径。未获上游背书。此发布包不代替上游模型许可，也未另行授予本项目代码的开源许可。
