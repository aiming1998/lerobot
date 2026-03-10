# SARM-UDRM 数据处理流程详解

## 概述

SARM-UDRM (Unified Differential Reward Model) 是一个**因果时序 Transformer**模型，用于预测机器人任务的进度变化和完成状态。它使用一个**5帧的因果窗口**（历史4帧 + 当前帧）来预测：
1. **4个区间分类**：相邻帧之间的进度变化方向（-1, 0, +1）
2. **1个成功分类**：当前帧是否完成任务（0/1）

---

## 一、数据加载阶段（LeRobotDataset）

### 1.1 时序窗口构建

根据配置 `n_history_steps=4, frame_gap=30`，模型需要构建一个5帧的因果窗口：

```python
# 窗口布局（从旧到新）
帧索引:  [t-4s,  t-3s,  t-2s,  t-1s,  t_now]
时间差:  [-120,  -90,   -60,   -30,   0]  # 帧数（30fps下，30帧=1秒）
位置:    [0,     1,     2,     3,     4]
```

**关键代码** (`configuration_sarm.py:257-264`):
```python
@property
def observation_delta_indices(self) -> list[int]:
    """返回时间差索引列表"""
    return [-self.frame_gap * i for i in range(self.n_history_steps, -1, -1)]
    # 结果: [-120, -90, -60, -30, 0]
```

### 1.2 边界处理

如果窗口超出 episode 边界，会进行**clamping**（夹紧）：
- 如果 `t-4s < episode_start`，则所有历史帧都使用 `episode_start`
- 如果 `t_now > episode_end`，则使用 `episode_end`

**示例**：
```python
# Episode 从帧 100 开始，当前帧是 120
# 计算窗口：[-120, -90, -60, -30, 0] + 120 = [0, 30, 60, 90, 120]
# 但 episode_start=100，所以前3帧被 clamp 到 100
# 最终窗口：[100, 100, 100, 110, 120]
```

---

## 二、数据预处理阶段（SARMEncodingProcessorStep）

### 2.1 图像编码（CLIP）

**输入**：5 张 RGB 图像，形状 `(5, 480, 640, 3)`

**处理流程**：
1. 使用 CLIP Vision Encoder 对每张图像编码
2. 输出形状：`(5, 512)` - 每帧一个 512 维特征向量

**代码位置** (`processor_sarm.py:374-377`):
```python
video_features = self._encode_images_batch(image)  # (B, T, 512)
observation["video_features"] = video_features
```

### 2.2 状态特征处理

**输入**：机器人状态（关节角度、位置等），形状 `(5, state_dim)`

**处理**：
1. Padding 到 `max_state_dim=32`
2. 如果状态维度不足，用 0 填充
3. 输出形状：`(5, 32)`

**代码位置** (`processor_sarm.py:398`):
```python
observation["state_features"] = pad_state_to_max_dim(state_tensor, self.config.max_state_dim)
```

### 2.3 文本编码（CLIP）

**输入**：任务描述字符串，例如 `"pick up the red block"`

**处理**：
1. 使用 CLIP Text Encoder 编码
2. 输出形状：`(512,)` - 全局任务描述特征
3. 在训练时，有 20% 概率进行**语言扰动**（替换为随机文本），用于训练模型对无关文本输出低值

**代码位置** (`processor_sarm.py:410-411`):
```python
observation["text_features"] = self._encode_text_clip(task, batch_size)
```

### 2.4 进度标签计算（UDRM 特有）

#### 2.4.1 绝对进度（progress）

从数据集的 `progress` 列读取当前帧的绝对进度值（0-1 范围）。

**代码位置** (`processor_sarm.py:446-454`):
```python
progress_data = comp_data.get("progress")
if progress_data is not None:
    progress_tensor = torch.tensor(progress_data, dtype=torch.float32)
    observation["progress"] = progress_tensor  # (B,)
```

#### 2.4.2 区间目标（interval_targets）

计算 4 个相邻帧对之间的进度变化：

**计算逻辑** (`processor_sarm.py:169-230`):
```python
# 对于每个相邻对 (frame_i, frame_{i+1})
ΔP = P(frame_{i+1}) - P(frame_i)

# 分类规则（eps=1e-3）
if ΔP > eps:
    label = +1   # 进度增加
elif ΔP < -eps:
    label = -1   # 进度减少
else:
    label = 0    # 无明显变化
```

**输出形状**：`(B, 4)` - 每个样本 4 个区间标签

**示例**：
```python
# 窗口进度值：[0.1, 0.2, 0.25, 0.3, 0.35]
# 区间变化：  [+0.1, +0.05, +0.05, +0.05]
# 区间标签：  [+1,   +1,    +1,    +1]
```

---

## 三、模型前向传播（TemporalAdvantageTransformer）

### 3.1 输入投影

**输入特征**：
- `video_features`: `(B, 5, 512)` - 5 帧图像特征
- `state_features`: `(B, 5, 32)` - 5 帧状态特征
- `text_features`: `(B, 512)` - 任务描述特征

**投影层** (`modeling_sarm.py:885-887`):
```python
self.video_proj = nn.Linear(512, d_model)  # 512 -> 768
self.state_proj = nn.Linear(32, d_model)    # 32 -> 768
self.text_proj = nn.Linear(512, d_model)   # 512 -> 768
```

**投影后**：
- `v = video_proj(video_features)` → `(B, 5, 768)`
- `s = state_proj(state_features)` → `(B, 5, 768)`
- `t = text_proj(text_features).expand(B, 5, -1)` → `(B, 5, 768)`

### 3.2 特征融合

**融合方式**：逐元素相加（element-wise addition）

**代码** (`modeling_sarm.py:919`):
```python
x = v + s + t  # (B, 5, 768)
```

**含义**：将视觉、状态、文本三种模态的特征融合到统一的表示空间。

### 3.3 Transformer 编码

**架构**：
- 8 层 Transformer Encoder
- 12 个注意力头
- 隐藏维度 768
- 前馈网络维度：4 × 768 = 3072

**关键特性**：
- **因果掩码**：确保模型只能看到历史帧和当前帧，不能看到未来帧
- **Padding 掩码**：处理不同长度的序列（如果窗口被 clamp）

**代码** (`modeling_sarm.py:925`):
```python
h = self.transformer(x, src_key_padding_mask=pad_mask)  # (B, 5, 768)
```

**输出**：`h` 形状为 `(B, 5, 768)`，包含每帧的上下文编码特征。

### 3.4 区间分类头（Interval Head）

**输入**：相邻帧对的拼接特征

**处理流程**：
1. 拼接相邻帧特征：`concat([h[:, :-1], h[:, 1:]])` → `(B, 4, 1536)`
2. 通过线性层：`interval_head(1536) → 3` → `(B, 4, 3)`
3. 输出 3 类 logits：`[-1, 0, +1]`

**代码** (`modeling_sarm.py:930-931`):
```python
pair_feats = torch.cat([h[:, :-1, :], h[:, 1:, :]], dim=-1)  # (B, 4, 1536)
interval_logits = self.interval_head(pair_feats)  # (B, 4, 3)
```

**含义**：预测 4 个区间中每个区间的进度变化方向。

### 3.5 成功分类头（Success Head）

**输入**：当前帧（窗口最后一帧）的特征

**处理流程**：
1. 提取中心帧特征：`h[:, center_idx, :]` → `(B, 768)`
2. 通过线性层：`cls_head(768) → 1` → `(B,)`
3. 输出成功 logits（后续通过 sigmoid 得到概率）

**代码** (`modeling_sarm.py:934-936`):
```python
center_idx = min(self.center_idx, T - 1)  # 通常是 4（最后一帧）
h_center = h[:, center_idx, :]  # (B, 768)
cls_logits = self.cls_head(h_center).squeeze(-1)  # (B,)
```

**含义**：预测当前帧是否完成任务（progress ≈ 1）。

---

## 四、损失计算

### 4.1 区间分类损失

**目标**：`interval_targets` - `(B, 4)`，值为 `{-1, 0, +1}`

**处理**：
1. 将目标映射到 `{0, 1, 2}`：`interval_targets + 1`
2. 展平：`(B, 4) → (B*4,)`
3. 计算交叉熵损失

**代码** (`modeling_sarm.py:1098-1101`):
```python
interval_targets_mapped = interval_targets + 1  # {-1,0,1} -> {0,1,2}
interval_targets_flat = interval_targets_mapped.view(-1)  # (B*4,)
interval_logits_flat = interval_logits.view(-1, 3)  # (B*4, 3)
interval_loss = F.cross_entropy(interval_logits_flat, interval_targets_flat)
```

### 4.2 成功分类损失

**目标**：从绝对进度构建
- 如果 `progress >= 0.95`，则 `cls_target = 1`（任务完成）
- 否则 `cls_target = 0`

**损失函数**：Focal Loss（用于处理类别不平衡）

**代码** (`modeling_sarm.py:1079, 1104`):
```python
cls_target = build_udrm_targets(progress)  # (B,) - {0, 1}
cls_loss = self.focal_loss(cls_logits, cls_target)
```

### 4.3 总损失

**加权求和**：
```python
total_loss = λ_interval × interval_loss + λ_cls × cls_loss
# 默认：λ_interval = 1.0, λ_cls = 1.0
```

---

## 五、推理阶段

### 5.1 输出处理

**区间预测**：
```python
interval_probs = F.softmax(interval_logits, dim=-1)  # (B, 4, 3)
interval_preds = interval_logits.argmax(dim=-1) - 1  # (B, 4) - {-1,0,+1}
```

**成功预测**：
```python
cls_probs = torch.sigmoid(cls_logits)  # (B,)
cls_preds = (cls_probs > 0.5).long()  # (B,) - {0,1}
```

### 5.2 进度重建

**方法**：累积区间预测

**流程**：
1. 从初始进度 0 开始
2. 对每个区间，根据预测的 `{-1, 0, +1}` 累加进度
3. 归一化到 `[0, 1]` 范围
4. 如果预测成功（`cls_pred=1`），将进度固定为 1.0

**示例**：
```python
# 区间预测：[+1, +1, 0, +1]
# 累积进度：[0.0, 0.25, 0.5, 0.5, 0.75]
# 归一化后：[0.0, 0.33, 0.67, 0.67, 1.0]
```

---

## 六、关键设计特点

### 6.1 因果性（Causality）

- **只使用历史帧和当前帧**，不使用未来帧
- 适用于在线推理场景

### 6.2 多模态融合

- **视觉**：CLIP 图像特征
- **状态**：机器人关节状态
- **文本**：任务描述
- **融合方式**：简单相加（假设各模态已对齐到同一空间）

### 6.3 双任务学习

- **区间分类**：细粒度的进度变化方向
- **成功分类**：粗粒度的任务完成状态
- 两个任务相互促进，提高模型鲁棒性

### 6.4 时序建模

- 使用 Transformer Encoder 捕获帧间依赖关系
- 通过注意力机制学习长期依赖

---

## 七、数据流总结

```
原始数据
  ↓
[LeRobotDataset] 构建 5 帧因果窗口
  ↓
[SARMEncodingProcessorStep]
  ├─ CLIP 图像编码 → (B, 5, 512)
  ├─ 状态处理 → (B, 5, 32)
  ├─ CLIP 文本编码 → (B, 512)
  └─ 计算 interval_targets → (B, 4)
  ↓
[TemporalAdvantageTransformer]
  ├─ 投影层：统一到 d_model=768
  ├─ 特征融合：v + s + t
  ├─ Transformer 编码：捕获时序依赖
  ├─ 区间头：预测 4 个区间变化 → (B, 4, 3)
  └─ 成功头：预测完成状态 → (B,)
  ↓
损失计算
  ├─ interval_loss (交叉熵)
  └─ cls_loss (Focal Loss)
  ↓
反向传播更新参数
```

---

## 八、关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `n_history_steps` | 4 | 历史帧数 |
| `frame_gap` | 30 | 帧间隔（30fps 下 = 1秒） |
| `num_frames` | 5 | 总帧数（4+1） |
| `d_model` | 768 | Transformer 隐藏维度 |
| `num_heads` | 12 | 注意力头数 |
| `num_layers` | 8 | Transformer 层数 |
| `image_dim` | 512 | CLIP 图像特征维度 |
| `text_dim` | 512 | CLIP 文本特征维度 |
| `max_state_dim` | 32 | 状态特征最大维度 |

---

## 九、常见问题

### Q1: 为什么使用 5 帧窗口？
**A**: 平衡计算效率和时序信息。4 帧历史（4秒）足以捕获任务的阶段性变化，同时保持推理速度。

### Q2: 为什么区间分类是 3 类而不是回归？
**A**: 离散化可以：
- 减少噪声影响（小的进度波动被忽略）
- 提高模型鲁棒性
- 更容易解释（前进/后退/停滞）

### Q3: 为什么需要成功分类头？
**A**: 
- 提供全局任务完成信号
- 与区间预测相互约束（完成时进度应为 1）
- 使用 Focal Loss 处理类别不平衡（完成帧通常较少）

### Q4: 如何处理 episode 边界？
**A**: 使用 clamping，超出边界的帧使用边界值。这确保了窗口始终有效，但可能引入一些噪声。

---

## 十、代码位置索引

| 功能 | 文件 | 行号 |
|------|------|------|
| 配置定义 | `configuration_sarm.py` | 196-273 |
| 模型定义 | `modeling_sarm.py` | 848-937, 940-1115 |
| 数据预处理 | `processor_sarm.py` | 58-463 |
| 区间目标计算 | `processor_sarm.py` | 169-230 |
| 推理脚本 | `inference_sarm_udrm_visualize.py` | 485-600 |
