# vlm-drag-eval — 纯 VLM 的 GUI 拖拽基线（DEX/ScreenDrag, Phase 1 离线 one-shot）

对标 ShowUI-π 论文（Table 1）中 "Action as Language" 基线的离线评测协议：
给 VLM 一张初始截图 + 任务指令 → 输出一个完整 drag 动作（JSON 路径点）→
预测**终点**落在 GT 终点 **20px** 内即成功（1920×1080 动作空间）。
任务集：DEX 测试集 5 域 × 每域 stride 抽 20 条 = **100 条**（`episode_subset.json`）。

与论文的两处有意偏离（报告中需注明）：
1. 论文各基线用自家动作格式；我们统一自定义 JSON schema，对所有模型一视同仁（受控对比）。
2. 模型清单换成 API 可调的通用/多模态模型，而非 computer-use 专用 agent。

实验结论见 [`REPORT.md`](REPORT.md)（纯 VLM vs ShowUI-π 的同集对比报告）。

---

## 在新机器上从零复现

本仓库**只含代码与配置**；数据集、模型权重、API key 都不入库，按下表另行获取。
以下路径与 `config/eval.yaml` 的 `data:` 段对应（默认沿用 `/opt/paper` 布局，
换机器时改这个文件即可）。

### 外部资源清单（不在 git 里）

| 资源 | 获取方式 | 目标路径 | 大小 | 何时需要 |
|---|---|---|---|---|
| DEX/ScreenDrag 上游 meta+首块 parquet | `hf download h-siyuan/ScreenDrag --repo-type dataset --include "test/parquet/meta/*" "test/parquet/data/*" --local-dir /tmp/screendrag && mkdir -p /opt/paper/data && mv /tmp/screendrag/test/parquet /opt/paper/data/dex` | `/opt/paper/data/dex` | ~1 GB | 数据准备前必须（`domain_map.json`/`tasks.parquet` 必需；`data/chunk-000/file-000.parquet` 可省，缺了就全量走流式下载） |
| 评测子集（100 集 × 全 21 帧） | `scripts/prepare_data.py` 生成（见下），或从旧机器 `rsync -avP old:/opt/paper/data/dex_stride100 /opt/paper/data/` | `/opt/paper/data/dex_stride100` | ~906 MB | 跑评测前必须 |
| API key（`api.openai-proxy.org` 代理） | `export OPENAI_PROXY_API_KEY=sk-xxxx`（或填入 `config/models.yaml`） | — | — | 调真实模型时必须；`--mock` 冒烟不需要 |
| ShowUI-π checkpoint（对照实验，可选） | `hf download showlab/ShowUI-pi --local-dir /opt/paper/ckpts/ShowUI-pi` | `/opt/paper/ckpts/ShowUI-pi` | ~859 MB | 只做同集对照时需要 |
| 姊妹仓库 `showui-pi`（对照实验，可选） | 另一复现仓库（含 `eval_dex_subset.py` 等脚本与其自身的依赖/权重说明） | `/opt/paper/showui-pi` | — | 只做同集对照时需要 |

### 复现步骤

```bash
# 0) 克隆
git clone https://github.com/Yelingyun-sudo/llmdrag.git
cd llmdrag

# 1) Python 环境（3.10+，在 3.12 验证过）。依赖很少，无需 GPU：
python3 -m venv .venv && source .venv/bin/activate
pip install httpx pyarrow pandas pillow pyyaml "huggingface_hub[cli]"
PY=python

# 2) 下载 DEX 上游 meta（见上表第一行；~1 GB）
#    之后 /opt/paper/data/dex 下应有 meta/（domain_map.json、tasks.parquet 等）
#    和 data/chunk-000/file-000.parquet。

# 3) 生成 100 集评测子集：stride 选 100 集 -> 流式下载缺失 parquet
#    （逐个 ~500 MB 下载->抽取->删除，峰值磁盘 ~2 GB，过境流量 ~5 GB，
#     最终落地 ~906 MB，含每集全部 21 帧）
$PY scripts/prepare_data.py            # 加 --dry_run 只看选了哪些集/会下哪些文件

# 4) 配置 key（不入库）
export OPENAI_PROXY_API_KEY=sk-xxxxxxxx

# 5) 冒烟（不调 API，GT+噪声 mock，走通解析/打分/出图全链路）
$PY scripts/run_eval.py --model deepseek-v4.1-flash --mock --limit 5

# 6) 正式跑 + 汇总（见下节"流程"）
$PY scripts/run_eval.py --model deepseek-v4.1-flash --prompt basic
$PY scripts/summarize.py
```

> 旧机器（原 `/opt/paper` 平台）复用了 showui-pi 的 venv，`PY` 曾指向
> `/opt/paper/showui-pi/.venv/bin/python`；新机器按上面自建 venv 即可，
> 依赖清单完全一样。当时为腾内存手动停过系统服务（`stop_services.sh`），
> 那是旧机器的 GPU 内存管理操作，与本仓库无关。

---

## 流程

```bash
# 跑评测（前台直接跑；控制台实时面板，同时自动写日志到
# results/<model>/<prompt>-oneshot/run.log，断点续跑时追加不覆盖）
$PY scripts/run_eval.py --model deepseek-v4.1-flash --prompt basic

#    运行中面板说明：每条任务一行实时结果；每 5 条一条状态行
#    （elapsed/ETA/总体SR/分域成功数/失败模式计数，--progress_every 可调）。
#    中断后重跑同命令自动续（已完成的任务标 cached，不重复计费）。

# 汇总对比（多模型 + ShowUI-π 同集对照行）
$PY scripts/summarize.py
$PY scripts/summarize.py --showui_glob '/opt/paper/showui-pi/outputs/eval_dex_stride100/*/per_episode.json'
```

## 配置

- `config/models.yaml` — 模型注册表。**仓库里的 `api_key` 是占位符**：
  `export OPENAI_PROXY_API_KEY=...`（或自行填真实 key，但别提交）。
  增删模型只改此文件；`openai_compatible` 一种协议覆盖 DeepSeek/Qwen(DashScope)/
  GLM/SiliconFlow/OpenRouter/本地 vLLM，`anthropic` 覆盖 Claude。
- `config/eval.yaml` — 数据路径（`data:` 段，换机器改这里）、
  采样（method/stride/n_per_domain）、20px 阈值、prompt 选择、纠错重试次数、
  请求间隔、图片缩放。
- `episode_subset.json` — 冻结的 100 集样本清单（两个实验共用，保证逐条可比）；
  `scripts/build_subset.py` / `scripts/prepare_data.py` 可重新生成（同参数下一致）。

## 产物（results/<model>/<prompt>-oneshot/）

| 路径 | 内容 | 入库？ |
|---|---|---|
| `run.log` | 运行日志（与控制台输出一致，跨会话追加，含 session 分隔头） | 否（*.log） |
| `raw/epXXXX.json` | 每条任务全量记录：任务/域/GT、模型原始回复、解析动作、误差、失败模式、耗时、token 用量 | 是（实验数据） |
| `overlays/epXXXX.png` | 截图 + GT 轨迹(蓝)/GT 终点(绿圈) + 预测(红) 叠加图 | 否（~43MB，重跑即生成） |
| `summary.json` / `summary.md` | 分域 + 总体指标（Acc@20px、误差 mean/median、起点误差、失败模式计数） | 是 |
| `../compare.md` / `compare.csv` | 跨模型对比表（论文 Table 1 风格，可挂 ShowUI-π 参考行） | 是 |

## 指标口径

- **Endpoint Acc@20px**（主指标）：预测终点 vs GT 终点（该集最后一帧 action）距离 ≤ 20px。
- **端点误差 mean/median px**：即论文对语言基线的 Trajectory Error。
- **失败模式**：`refusal`（安全拒绝，captcha 高发）/ `parse_failure`（格式不可解析，
  纠错重试后仍失败）/ `invalid_action`（<2 个点）/ `wrong_primitive`（输出 click 等）/
  `endpoint_miss`（动作合法但终点超差）。
- 解析失败与拒绝计为失败，但**不进 Acc% 和误差统计的分母**（`n_ok` = 解析出合法动作的
  条数；总样本 `n` 单列，解析失败/拒绝在 failure modes 列单独可见）。

## 与 ShowUI-π 的同集对照（实验后做）

`frames_all.arrow`（100 集 × 全部 21 帧）就是为这一步准备的：
用 `episode_subset.json` 里的集列表给 showui-pi 侧的 `eval_dex_lite.py`
加 `--episodes_from` 过滤，跑完把 `per_episode.json` 目录传给
`summarize.py --showui_glob` 即可并入对比表。具体命令见
[`REPORT.md`](REPORT.md) 第 8 节"复现信息"。
