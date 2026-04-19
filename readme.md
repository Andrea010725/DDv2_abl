# DiffusionDriveV2 GRPO 消融实验指南

## 第一部分：环境准备与运行

### 1.1 环境变量

```bash
export OPENSCENE_DATA_ROOT=/root/autodl-tmp/navsim_workspace/dataset
export NAVSIM_EXP_ROOT=/root/exp
export NAVSIM_DEVKIT_ROOT=/root/DDV2
export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps
export HF_ENDPOINT=https://hf-mirror.com
```

### 1.2 下载 Checkpoints

```bash
cd $NAVSIM_DEVKIT_ROOT

# V1 IL baseline
python -m huggingface_hub.commands.huggingface_cli download hustvl/DiffusionDrive diffusiondrive_navsim_88p1_PDMS --local-dir ckpts/

# V2 RL (IL + GRPO)
python -m huggingface_hub.commands.huggingface_cli download hustvl/DiffusionDriveV2 diffusiondrivev2_rl.ckpt --local-dir ckpts/

# V2 RL + Selector
python -m huggingface_hub.commands.huggingface_cli download hustvl/DiffusionDriveV2 diffusiondrivev2_sel.ckpt --local-dir ckpts/

# ResNet-34 backbone
python -m huggingface_hub.commands.huggingface_cli download timm/resnet34.a1_in1k --local-dir ckpts/resnet34.a1_in1k
```

下载完成后 `ckpts/` 目录结构：

```
ckpts/
├── diffusiondrive_navsim_88p1_PDMS    # V1 IL baseline (88.1 PDMS)
├── diffusiondrivev2_rl.ckpt           # V2 RL (IL + GRPO)
├── diffusiondrivev2_sel.ckpt          # V2 RL + mode selector
└── resnet34.a1_in1k/
    └── pytorch_model.bin              # ResNet-34 backbone
```

### 1.3 下载数据集与地图

需要完整的 NAVSIM test split 数据（mini 数据集 sensor_blobs 不完整，无法正常评估）：

```
$OPENSCENE_DATA_ROOT/
├── navsim_logs/
│   └── test/           # 测试集标注
├── sensor_blobs/
│   └── test/           # 测试集传感器数据（图像 + LiDAR）
└── maps/
    ├── nuplan-maps-v1.0.json
    ├── us-nv-las-vegas-strip/
    ├── us-ma-boston/
    ├── us-pa-pittsburgh-hazelwood/
    └── sg-one-north/
```

### 1.4 安装依赖

```bash
pip install diffusers==0.27.2 huggingface_hub==0.23.5 cloudpickle
```

### 1.5 缓存 Metric Cache（运行一次即可）

```bash
python navsim/planning/script/run_metric_caching.py train_test_split=navtest cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache
```

此步骤预计算每个场景的 GT 轨迹、障碍物信息、可行驶区域等评估所需数据，存储在 `$NAVSIM_EXP_ROOT/metric_cache/` 下。

### 1.6 运行三个评估实验

```bash
# 实验 1：V1 IL baseline
python navsim/planning/script/run_pdm_score.py train_test_split=navtest agent=diffusiondrive_agent worker=single_machine_thread_pool agent.checkpoint_path=ckpts/diffusiondrive_navsim_88p1_PDMS experiment_name=eval_v1_il metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache

# 实验 2：V2 RL (IL + GRPO)
python navsim/planning/script/run_pdm_score.py train_test_split=navtest agent=diffusiondrivev2_rl_agent worker=single_machine_thread_pool agent.checkpoint_path=ckpts/diffusiondrivev2_rl.ckpt experiment_name=eval_v2_rl metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache

# 实验 3：V2 RL + Selector（完整 pipeline）
python navsim/planning/script/run_pdm_score.py train_test_split=navtest agent=diffusiondrivev2_sel_agent worker=single_machine_thread_pool agent.checkpoint_path=ckpts/diffusiondrivev2_sel.ckpt experiment_name=eval_v2_sel metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache
```

结果输出到 `$NAVSIM_EXP_ROOT/<experiment_name>/<timestamp>.csv`。

---

## 第二部分：实验设计详解

### 2.1 实验目标

验证 DiffusionDriveV2 中 GRPO（Group Relative Policy Optimization）强化学习模块对自动驾驶轨迹规划性能的影响，特别是对场景成功率和安全性指标的提升。

### 2.2 三个实验的对比关系

```
V1 IL baseline ──(+GRPO)──> V2 RL ──(+mode selector)──> V2 RL + Selector
```

| 编号 | 实验名称 | Agent 类 | Checkpoint | 训练方式 | 对比目的 |
|------|----------|----------|------------|----------|----------|
| 1 | V1 IL baseline | `diffusiondrive_agent` | `diffusiondrive_navsim_88p1_PDMS` | 纯模仿学习（Imitation Learning） | 基准线 |
| 2 | V2 RL | `diffusiondrivev2_rl_agent` | `diffusiondrivev2_rl.ckpt` | IL + GRPO 强化学习微调 trajectory head | 隔离 GRPO 的增益 |
| 3 | V2 RL + Selector | `diffusiondrivev2_sel_agent` | `diffusiondrivev2_sel.ckpt` | IL + GRPO + mode selector 训练 | 完整 V2 pipeline 的增益 |

- 实验 1 vs 实验 2 → GRPO 对轨迹生成质量的影响
- 实验 2 vs 实验 3 → mode selector 对轨迹选择的影响
- 实验 1 vs 实验 3 → 完整 V2 pipeline 相对 V1 的总提升

### 2.3 代码修改说明

为了让 V2 RL agent 兼容标准评估流程 `run_pdm_score.py`，我们修改了一个文件：

**文件**：`navsim/agents/diffusiondrivev2/diffusiondrivev2_model_rl.py`

#### 修改 1：分支逻辑（L782-786）

| | 修改前 | 修改后 |
|---|---|---|
| 代码 | `return self.forward_test_rl(...)` | 根据 `metric_cache` 和 `targets` 是否存在分支 |
| 行为 | eval 模式下无条件调用 `forward_test_rl` | 有 `metric_cache` + `targets` → `forward_test_rl`；否则 → `forward_inference` |

**为什么需要修改**：

标准评估脚本 `run_pdm_score.py` 的调用链是：

```
agent.compute_trajectory(agent_input)
  → self.forward(features)              # targets=None, metric_cache=None
    → TrajectoryHead.forward(...)        # self.training=False
```

原始代码在 eval 模式下直接调用 `forward_test_rl`，但该方法内部依赖：
- `metric_cache`：用于 PDM 打分选轨迹（L1013）
- `targets['trajectory']`：用于计算 L1 loss（L1017）

两者在标准评估流程中都不会传入（为 `None`），导致运行时报错。

修改后的分支逻辑：

```python
# L782-786
if metric_cache is not None and targets is not None:
    return self.forward_test_rl(...)    # 快速评估路径（run_pdm_score_fast.py）
else:
    return self.forward_inference(...)  # 标准评估路径（run_pdm_score.py）
```

#### 修改 2：新增 `forward_inference()` 方法（L1031-1101）

从 `forward_test_rl`（L945-1029）精简而来，两者的详细对比：

| 对比项 | `forward_test_rl` | `forward_inference` |
|--------|-------------------|---------------------|
| 输入参数 | 需要 `targets`, `metric_cache` | 只需要模型特征（ego_query 等） |
| diffusion 去噪 | 2 步去噪，4 组 × 20 条候选轨迹 | 相同 |
| 轨迹选择方式 | 用 `metric_cache` 算 PDM 分数，选最高分 | 用分类头 `poses_cls` 的 logit，选 argmax |
| 记录 log_probs | 是（给 RL loss 用） | 否 |
| 计算 trajectory_loss | 是（L1 loss vs GT） | 否 |
| 返回值 | `{"loss", "reward", "sub_rewards", "all_diffusion_output", "log_probs"}` | `{"trajectory": best_trajectory}` |

`forward_inference` 的核心流程：

```
plan_anchor (20条预设轨迹 × 4组)
  → 加截断噪声
  → 2步 diffusion 去噪
  → diff_decoder 输出 poses_reg（回归轨迹）和 poses_cls（分类置信度）
  → bezier_xyyaw 转换为 (x, y, yaw) 格式
  → poses_cls.argmax() 选最优轨迹
  → 返回 {"trajectory": best_trajectory}
```

#### 修改 3：硬编码路径修复

| 文件 | 修改内容 |
|------|----------|
| `navsim/agents/diffusiondrive/transfuser_config.py` | `bkb_path` 改为 `ckpts/resnet34.a1_in1k/pytorch_model.bin`，`plan_anchor_path` 改为 `kmeans_navsim_traj_20.npy` |
| `navsim/agents/diffusiondrivev2/transfuser_config.py` | 同上 |

原始代码中这两个路径硬编码为作者本地路径 `/home/users/bencheng.liao/...`，需要改为相对路径。

### 2.4 评估指标详解

`run_pdm_score.py` 对每个场景输出以下指标：

| 指标名称 | CSV 列名 | 类型 | 取值范围 | 含义 |
|----------|----------|------|----------|------|
| 无过错碰撞 | `no_at_fault_collisions` | 二值 | 0 或 1 | 1 = 整个轨迹无碰撞 |
| 可行驶区域合规 | `drivable_area_compliance` | 二值 | 0 或 1 | 1 = 轨迹始终在可行驶区域内 |
| 行驶进度 | `ego_progress` | 连续 | [0, 1] | 沿路线的行驶进度，越高越好 |
| 碰撞时间 | `time_to_collision_within_bound` | 连续 | [0, 1] | TTC 指标，越高越安全 |
| 舒适度 | `comfort` | 连续 | [0, 1] | 加速度/jerk 是否平滑 |
| 行驶方向合规 | `driving_direction_compliance` | 连续 | [0, 1] | 是否沿正确方向行驶 |
| PDMS 总分 | `score` | 连续 | [0, 100] | 以上指标的加权综合分 |

### 2.5 输出文件格式

每次评估生成一个 CSV 文件，路径为 `$NAVSIM_EXP_ROOT/<experiment_name>/<timestamp>.csv`。

示例内容：

```
token,valid,no_at_fault_collisions,drivable_area_compliance,ego_progress,time_to_collision_within_bound,comfort,driving_direction_compliance,score
6774548111cb5ba4,True,1.0,1.0,0.856,0.912,0.887,0.934,88.5
09b2b571bb63520c,True,0.0,1.0,0.723,0.845,0.901,0.956,62.3
...
average,True,0.895,0.921,0.856,0.912,0.887,0.934,88.1
```

- 每行一个场景，`token` 是场景唯一标识
- `valid` 为 `True` 表示该场景评估成功
- 最后一行 `token=average` 是所有有效场景的平均值

### 2.6 如何计算场景成功率

CSV 中没有直接给出场景成功率，需要手动计算。定义：

```
场景成功 = no_at_fault_collisions == 1.0 AND drivable_area_compliance == 1.0
```

即：无碰撞且始终在可行驶区域内。

Python 计算脚本：

```python
import pandas as pd

# 读取三个实验的结果
df_v1 = pd.read_csv("$NAVSIM_EXP_ROOT/eval_v1_il/<timestamp>.csv")
df_v2_rl = pd.read_csv("$NAVSIM_EXP_ROOT/eval_v2_rl/<timestamp>.csv")
df_v2_sel = pd.read_csv("$NAVSIM_EXP_ROOT/eval_v2_sel/<timestamp>.csv")

def compute_metrics(df, name):
    df = df[df["token"] != "average"]  # 去掉平均行
    total = len(df)
    success = (df["no_at_fault_collisions"] == 1.0) & (df["drivable_area_compliance"] == 1.0)
    
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  场景总数:       {total}")
    print(f"  场景成功率:     {success.mean():.4f} ({success.sum()}/{total})")
    print(f"  无碰撞率:       {df['no_at_fault_collisions'].mean():.4f}")
    print(f"  可行驶区域率:   {df['drivable_area_compliance'].mean():.4f}")
    print(f"  行驶进度:       {df['ego_progress'].mean():.4f}")
    print(f"  TTC:            {df['time_to_collision_within_bound'].mean():.4f}")
    print(f"  舒适度:         {df['comfort'].mean():.4f}")
    print(f"  行驶方向:       {df['driving_direction_compliance'].mean():.4f}")
    print(f"  PDMS 总分:      {df['score'].mean():.4f}")

compute_metrics(df_v1, "V1 IL Baseline")
compute_metrics(df_v2_rl, "V2 RL (IL + GRPO)")
compute_metrics(df_v2_sel, "V2 RL + Selector")
```

### 2.7 预期结果与分析方向

预期趋势（基于论文）：

| 指标 | V1 IL | V2 RL (IL+GRPO) | V2 RL+Selector | 分析 |
|------|-------|-----------------|----------------|------|
| PDMS 总分 | ~88.1 | 提升 | 进一步提升 | GRPO 和 selector 各自贡献多少 |
| 无碰撞率 | 基准 | 显著提升 | 进一步提升 | GRPO 的核心优化目标 |
| 可行驶区域率 | 基准 | 提升 | 进一步提升 | GRPO 的核心优化目标 |
| 场景成功率 | 基准 | 提升 | 进一步提升 | 无碰撞 + 可行驶区域的综合指标 |
| 行驶进度 | 基准 | 可能略降 | 恢复 | GRPO 可能为安全牺牲一些进度 |
| 舒适度 | 基准 | 可能略降 | 恢复 | GRPO 可能引入更激进的避障动作 |

重点关注：
- **实验 1 vs 实验 2**：GRPO 是否显著提升了 `no_at_fault_collisions` 和 `drivable_area_compliance`，这是 GRPO 的核心价值
- **实验 2 vs 实验 3**：mode selector 是否在不牺牲安全性的前提下提升了 `ego_progress` 和 `comfort`

### 2.8 公平性说明

实验 2（V2 RL）使用的 `forward_inference` 方法通过分类头 `poses_cls` 选择轨迹，而非 PDM 分数。这与 V1 的轨迹选择方式一致，确保了消融实验的公平性——对比的是 GRPO 对候选轨迹生成质量的影响，选择策略保持不变。

注意：这与论文中 V2 RL 的完整评估方式不同（论文使用 `forward_test_rl` + PDM 分数选轨迹），因此实验 2 的绝对数值可能与论文报告值有差异，但消融对比的结论是有效的。

### 2.9 调用链路总结

| 实验 | 评估脚本 | 调用链 |
|------|----------|--------|
| 实验 1 (V1) | `run_pdm_score.py` | `compute_trajectory()` → `forward(features)` → V1 的 diffusion 去噪 + `poses_cls` 选轨迹 |
| 实验 2 (V2 RL) | `run_pdm_score.py` | `compute_trajectory()` → `forward(features)` → **`forward_inference()`** → diffusion 去噪 + `poses_cls` 选轨迹 |
| 实验 3 (V2 Sel) | `run_pdm_score.py` | `compute_trajectory()` → `forward(features)` → sel agent 的推理路径（含 mode selector） |

三个实验都走 `run_pdm_score.py` → `compute_trajectory()` → 外部 PDM scorer 打分，评估框架完全一致。
