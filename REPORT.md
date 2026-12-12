# 纯 VLM 与 ShowUI-π 在 GUI 拖拽任务上的同集对比实验报告

> 实验日期：2026-11-15 ～ 2026-11-16
> 实验平台：/opt/paper（vlm-drag-eval + showui-pi 两个项目，共用同一 Python 环境）
> 任务基准：DEX / ScreenDrag（`h-siyuan/ScreenDrag`，ShowUI-π 论文配套基准）

---

## 1. 实验背景与目的

ShowUI-π（CVPR 2026）提出用流匹配（flow matching）生成连续鼠标轨迹来做 GUI 拖拽，
并在 ScreenDrag 基准上与一批 "Action as Language" 的 GUI agent（Operator、
Gemini-2.5-CUA、Qwen3-VL 等）做了对比。这些论文基线都是 computer-use 微调过的
agent；而本实验关注一个更基础的问题：

**未经 agent 化微调的通用多模态大模型（纯 VLM），直接做 GUI 拖拽操作，
能达到什么水平？与专门的流式轨迹模型 ShowUI-π 相比，各自强在哪里、弱在哪里？**

为此，我们在完全相同的 100 个任务子集上，评测了：

| 侧 | 模型 | 形态 |
|---|---|---|
| 纯 VLM 基线 | **deepseek-v4.1-flash**（经 `api.openai-proxy.org` 调用） | 通用多模态推理模型，one-shot 输出动作 JSON |
| 专项模型 | **ShowUI-π-450M**（官方 checkpoint `/opt/paper/ckpts/ShowUI-pi`） | 流匹配 VLA，逐步闭环输出连续轨迹 |

---

## 2. 数据集与样本选取

### 2.1 基准概况

DEX（ScreenDrag）测试集共 **505 条拖拽轨迹**，均匀分布在 5 个域（每域 101 条）：
OS 桌面文件拖拽（desktop）、PowerPoint 元素操纵（powerpoint）、Premiere Pro 素材/
时间线操作（premiere）、验证码（captcha）、画布手写（handwriting）。
每条轨迹为一次完整拖拽的逐步录屏（平均 ~20.2 帧，1920×1080），每帧带有人类操作的
GT 动作 `(鼠标按键状态, x, y)`，坐标空间即 1920×1080 动作空间。

### 2.2 为什么不能直接用全部 505 条 / 为什么按"前 20 条"不好

控制 API 成本，我们每域抽 20 条、共 100 条。抽样方式经过专门考量：

- **captcha 域的数据是按子类型分块排列的**（前 20 条里滑块验证码只有 2 条，而 ep 20–26
  全是滑块），且 101 条分属两个采集批次（ep 0–26 一批、140–213 一批）——按"每域前
  20 条"取样会同时引入子类型偏差和批次偏差；
- 因此采用 **stride 采样**：每域按 episode 编号排序后，每隔 5 条取 1 条
  （取位置 0, 5, 10, …, 95），样本均匀铺满整个域。

### 2.3 实际样本构成（stride=5, n_per_domain=20）

| 域 | 条数 | episode 范围 | 说明 |
|---|---|---|---|
| captcha | 20 | 0 – 208 | 子类型均衡：拖图拼图 5 / 旋转 8 / 滑块 7，覆盖两个采集批次 |
| desktop | 20 | 27 – 259 | 文件/文件夹拖拽归档类任务，任务文本多样 |
| premiere | 20 | 77 – 499 | 素材拖入轨道、时间线对齐等 |
| handwriting | 20 | 265 – 360 | 画布书写单词/短语 |
| powerpoint | 20 | 366 – 461 | 元素旋转/缩放（拖旋转手柄）等 |

样本清单固化为 [`episode_subset.json`](episode_subset.json)，两个实验严格使用同一份
清单，保证逐条可比。数据以"流式下载→抽取→删除"方式从 HuggingFace 补全
（过境流量 ~5 GB，最终落地 906 MB，含每条全部 ~21 帧，存于
`/opt/paper/data/dex_stride100/`）。

---

## 3. 测试的具体形式

### 3.1 纯 VLM 基线：one-shot 离线评测

对应论文 Table 1 中对语言动作基线的处理方式（*"we use only their first predicted
action for offline evaluation"*）：

- **输入**：任务的**第 0 帧（初始）截图**（原图 1920×1080 PNG）+ 英文任务指令；
- **输出**：要求模型仅输出一个 JSON 动作
  `{"action": "drag", "points": [[x1,y1], …, [xN,yN]]}`，
  第一个点为按下位置、最后一个点为释放位置，直线拖拽 2 个点即可，弧线拖拽
  （如旋转）给中间点；
- **设置**：temperature=0，max_tokens=8192（该模型为推理模型，思考过程计入
  token 预算，1024 会被推理耗尽导致正文为空），基础提示模板（`--prompt basic`）；
- **纠错重试**：解析失败时附上原始回复做 1 次格式纠正重试；
- **评测判定只看第一个（唯一的）预测动作的终点**，无任何中途观察机会。

与论文基线的两点**有意偏离**（受控实验需要，报告引用时应注明）：
1. 论文各基线使用自家动作格式；我们统一为自定义 JSON schema，对所有模型一致；
2. 论文基线是 computer-use 专用 agent；我们测的是通用 VLM 的 zero-shot 能力，
   预期口径更"朴素"。

### 3.2 ShowUI-π：逐步闭环离线评测

与我们此前复现 ShowUI-π 的协议（`eval_dex.py` / `eval_dex_lite.py`）**完全一致**：

- 每条任务做 **~21 步闭环 rollout**：第 *t* 步输入**该步的 GT 录制帧** + 任务指令 +
  模型自己上一步的预测状态 `(btn, x, y)`（初始 `[0, -1, -1]`），前向一次预测下一个
  动作点；每步清空动作队列强制重新规划；
- 在 CPU 上以 bfloat16 autocast 推理（官方 checkpoint）；
- 每步预测点都与 GT 终点比距离。

> 注：论文官方 offline 数字（Endpoint Acc 78.55%）喂的是 **oracle 前一步状态**；
> 我们的复现（与用户既有复现一致）采用**自反馈状态**，误差会逐步累积，因此数字
> 低于论文——两侧行为解读时需记住这一口径差异。

---

## 4. 成功 / 失败判别标准

两側共用同一判别核心（与论文及 ShowUI-π 复现完全一致）：

- **GT 终点** = 该条轨迹**最后一帧**的 GT 动作坐标（即人类松开鼠标的位置）；
  GT 起点 = 第 0 帧 GT 动作坐标。坐标均在 1920×1080 动作空间。
- **任务成功** ⟺ 预测的拖拽终点与 GT 终点的欧氏距离 **≤ 20 px**（论文阈值 ϵ）。
  - 纯 VLM：终点 = 输出路径点的最后一个；
  - ShowUI-π：报两个口径——**best-step**（21 步预测中任一步 ≤20px 即成功）与
    **final-step**（只有最后一步 ≤20px 才成功）。本文对比主口径为 best-step。

纯 VLM 侧的**失败模式分类**（互斥）：

| 模式 | 含义 |
|---|---|
| `refusal` | 模型明确拒绝执行（安全策略等），无可解析动作 |
| `parse_failure` | 纠错重试后仍无法解析为合法动作 |
| `invalid_action` | 解析成功但路径点不足 2 个 |
| `wrong_primitive` | 输出了 click 等错误动作原语 |
| `endpoint_miss` | 动作合法但终点距 GT 终点 > 20px（默认失败类别） |

---

## 5. 指标含义

| 指标 | 定义 | 说明 |
|---|---|---|
| **Endpoint Acc@20px** | 终点误差 ≤20px 的任务占比（分母 = 解析出动作的任务数） | 主指标，与论文 Table 1 同口径 |
| **Endpoint Err mean / median (px)** | 全部任务终点误差的均值/中位数 | 均值对灾难性失败敏感，中位数反映典型水平；mean 即论文对语言基线的 Trajectory Error |
| **Err@Npx 敏感性** | 阈值取 10/30/50px 时的成功率 | 区分"差一点"与"错得离谱" |
| **Start Err (px)** | 预测拖拽起点 vs GT 起点距离（纯 VLM 诊断指标） | 大 → 找错了要拖的元素（定位失败）；小而终点大 → 找对元素放错位置 |
| **ATE (px)** | 逐步对齐的轨迹误差：每步预测点与本步 GT 路径点距离的均值（论文 Eq. 2） | 仅 ShowUI-π（有逐步预测）；纯 VLM 单次输出无逐步对应 |
| **失败模式计数** | 见上表 | 区分"能力失败"与"格式/合规失败" |
| **时延 / Token** | 单任务 API 时延与 token 消耗 | 效率参考 |

---

## 6. 实验结果

### 6.1 主表：Endpoint Acc@20px（%）

| 方法 | Desktop | PowerPoint | Premiere | Captcha | Handwriting | **Overall** |
|---|---|---|---|---|---|---|
| deepseek-v4.1-flash（one-shot） | **80.0** | **85.0** | 15.8 | **45.0** | 0.0 | **45.5** (45/99) |
| ShowUI-π-450M（best-step 闭环） | 50.0 | 55.0 | **50.0** | 25.0 | **35.0** | 43.0 (43/100) |
| ShowUI-π-450M（final-step 闭环，参考） | 10.0 | 10.0 | 15.0 | 0.0 | 15.0 | 10.0 (10/100) |

- 纯 VLM 的 100 条中 99 条解析成功（1 条 premiere 拒绝），格式遵循能力很好
  （纠错重试后 0 条 parse_failure）；
- 总体上纯 VLM（45.5%）与 ShowUI-π best-step（43.0%）几乎打平，但**域画像完全互补**
  （见 6.3）；
- ShowUI-π 的 best-step 与 final-step 差距巨大（43% vs 10%）：自反馈闭环下误差会
  累积，"21 步里总有一次踩中"与"最终停在正确位置"是两回事。

### 6.2 误差结构与阈值敏感性

| 统计 | VLM 终点误差 | π best-step 误差 | π final-step 误差 |
|---|---|---|---|
| mean | 204.6 px | **67.9 px** | 207.4 px |
| median | **23.5 px** | 25.3 px | 129.2 px |

| 阈值 | VLM acc | π best acc | π final acc |
|---|---|---|---|
| @10px | 22.2% | 17.0% | 3.0% |
| @20px | 45.5% | 43.0% | 10.0% |
| @30px | 50.5% | 52.0% | 15.0% |
| @50px | 56.6% | **68.0%** | 29.0% |

**解读**：两者中位数几乎相同（23.5 vs 25.3 px）——"能做对的任务"精度相当；差别在
**尾部**：VLM 失败时错得极远（mean 204.6，@30→@50 只涨 6 个点，失败大多离目标
几百 px），ShowUI-π 失败多为"差一点/轨迹偏离"（@30→@50 涨 16 个点，ATE 均值
155 px 但 best 误差 mean 仅 67.9）。这是"离散一次押注"与"连续逐步逼近"两种行为
模式的直接体现。

### 6.3 成败互补矩阵（核心发现）

| 域 | VLM✓ π✗ | VLM✗ π✓ | 双✓ | 双✗ | n |
|---|---|---|---|---|---|
| captcha | 7 | 3 | 2 | 8 | 20 |
| desktop | 8 | 2 | 8 | 2 | 20 |
| handwriting | **0** | **7** | 0 | 13 | 20 |
| powerpoint | 9 | 3 | 8 | **0** | 20 |
| premiere | **0** | **7** | 3 | 10 | 20 |
| **合计** | **24** | **22** | **21** | **33** | 100 |

- **两法并集可覆盖 67% 的任务**（任一方法成功），而各自只有 45%/43%——强互补性；
- **handwriting 与 premiere 完全单向互补**：VLM 在 handwriting **20 条全败**
  （书写任务无法用"一个起终点对"表达，VLM 的动作 schema 从根本上不匹配），而
  ShowUI-π 拿下 7 条；premiere 反之，VLM 全败于 ShowUI-π 的 7 条（时间线/轨道
  操作需要中途观察与持续微调——注意 VLM 是 one-shot，本就没有中途观察机会）；
- **powerpoint 是 VLM 的主场**（17/20，且双✗=0，即 VLM 失败的那 3 条恰好全被
  ShowUI-π 做对，没有任何一条是两边都做不出的）：旋转/缩放类任务在静态截图上
  目标明确（旋转手柄、目标角度），一次规划即可；desktop 同理
  （文件 → 文件夹，目标直观）；
- captcha 两法都弱（双✗ 8/20）：验证码需要像素级精确对位，20px 阈值下两边都难。

### 6.4 纯 VLM 的失败结构：定位失败是主因

99 条有效动作中：

- **67 条（67.7%）起点误差 > 20px** —— 首要失败模式是**找错/找不到要拖的元素**，
  而不是"找对了拖错地方"（起点对但终点错的仅 12 条）；
- **handwriting 域**：终点误差 mean 528 px、起点误差 mean 154 px——不仅终点无从
  谈起（写出整个单词的终点高度依赖书写路径），连落笔位置都常常不对；
- **premiere 域**：终点 mean 259 px、起点 mean 212 px—— Premiere 界面元素密集、
  视觉相似度高（多条轨道、素材缩略图），静态截图上的定位本身就难；
- 1 条 refusal 出现在 premiere（占比很低，未出现论文中 Gemini-CUA 那种大规模
  验证码安全拒绝——可能与模型/平台的安全策略差异有关）。

### 6.5 效率

| | 纯 VLM | ShowUI-π |
|---|---|---|
| 单任务时延 | mean 16.9 s / median 10.7 s（API） | ~48 s/任务（21 步 CPU 推理） |
| 100 任务总耗时 | ~27 min（99 次调用，另有重试） | ~80 min（CPU） |
| Token 消耗 | 输入 122k / 输出 204k（推理模型，输出以思考为主） | —（本地 450M 模型） |

---

## 7. 结论与注意事项

**结论**：

1. 在静态目标明确的一次性拖拽任务（desktop / powerpoint，目标元素与落点在截图上
   直观可见）上，**纯 VLM 的一次性规划显著优于 ShowUI-π 的闭环轨迹**
   （80–85% vs 50–55%）；
2. 在需要**连续轨迹与中途观察**的任务（handwriting 书写、premiere 时间线）上，
   **纯 VLM 完全失效**（0% / 15.8%），ShowUI-π 保持 35% / 50%——one-shot 动作
   schema 无法表达路径依赖的任务；
3. 两类方法**高度互补**（并集 67% vs 各自 45%/43%），且失败模式不同：VLM 输在
   视觉定位（67.7% 起点错误）与灾难性长尾（err mean 204.6px），ShowUI-π 输在
   逐步误差累积（best 43% → final 10%）；
4. 对系统设计的启示：**VLM 做任务级规划 + 流式模型做连续执行** 的混合架构
   在本基准上有明确的上限空间。

**口径与局限（引用本结果时必须注明）**：

- 协议不对称：ShowUI-π 有 21 次预测机会（best-step），VLM 只有 1 次；若按
  final-step（10%）对比，结论会反转。两者都源自论文对两类方法的原始定义；
- 我们的 ShowUI-π 数字（43%）基于**自反馈状态**复现口径，低于论文 oracle 状态的
  78.55%——两者不可直接混用；
- n=100（每域 20），±5pp 以内的差距不具备统计显著性（总体 45.5% 的 95% 置信区间
  约 ±9.8pp）；
- 纯 VLM 侧只测了 1 个模型 × 1 个提示模板（basic）× 英文指令，结论对更强模型/
  CoT/中文指令的推广需进一步实验；
- "成功率"是终点 20px 判定，不等价于真实环境中任务完成（本基准的设计如此）。

---

## 8. 复现信息

```bash
# 纯 VLM 基线（100 任务，~27 min）
cd /opt/paper/vlm-drag-eval
/opt/paper/showui-pi/.venv/bin/python scripts/run_eval.py \
    --model deepseek-v4.1-flash --prompt basic

# ShowUI-π 同集评测（100 任务，~80 min CPU）
cd /opt/paper/showui-pi
PYTHONPATH=lerobot/src .venv/bin/python scripts/eval_dex_subset.py \
    --ckpt /opt/paper/ckpts/ShowUI-pi \
    --subset_root /opt/paper/data/dex_stride100 \
    --output_dir outputs/eval_dex_stride100 --device cpu

# 对比表
cd /opt/paper/vlm-drag-eval
/opt/paper/showui-pi/.venv/bin/python scripts/summarize.py \
    --showui_glob '/opt/paper/showui-pi/outputs/eval_dex_stride100/per_episode.json'
```

| 产物 | 路径 |
|---|---|
| VLM 每任务记录（含模型原始回复） | `vlm-drag-eval/results/deepseek-v4.1-flash/basic-oneshot/raw/` |
| VLM 叠加可视化（GT 蓝轨迹 + 预测红） | `vlm-drag-eval/results/deepseek-v4.1-flash/basic-oneshot/overlays/` |
| VLM 汇总 | `vlm-drag-eval/results/deepseek-v4.1-flash/basic-oneshot/summary.{json,md}` |
| ShowUI-π 每任务记录（含逐步预测点） | `showui-pi/outputs/eval_dex_stride100/raw/` |
| ShowUI-π 叠加可视化 | `showui-pi/outputs/eval_dex_stride100/overlays/` |
| ShowUI-π 汇总 | `showui-pi/outputs/eval_dex_stride100/summary.json` |
| 跨模型对比表 | `vlm-drag-eval/results/compare.{md,csv}` |
| 样本清单（两实验共用） | `vlm-drag-eval/episode_subset.json` |
| 运行日志（两实验） | 各结果目录下 `run.log` |
