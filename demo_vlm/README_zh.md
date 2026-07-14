# Enlightenment Demo

## 简介

Enlightenment 是一个**无需训练**的 VLM（视觉语言模型）推理优化方法。它通过一个简单的标量门控机制替换 Transformer 解码器中所有的残差连接 $x + F(x)$ 为 $x + \gamma \cdot F(x)$，其中 $\gamma = 0.5$ 在所有层和子层（注意力与 FFN）之间共享。

### 核心思想

预训练的子层输出存在**过度激活**现象——注意力和 FFN 变换贡献了超出必要的信息，引入了噪声从而降低了预测质量。通过将所有子层输出设置scale factor（$\gamma = 0.5$），Enlightenment 在保留残差路径（携带原始嵌入信息）的同时，实现了推理时的正则化。

### 效果

在 Qwen2-VL-7B 上，$\gamma = 0.5$ 带来 **+6.00pp 的 MMBench 精度提升**（79.33% → 85.33%），同时在 AI2D（+1.49pp）和 MME（+0.92pp）上也有稳定提升。

## 文件结构

```
demo/
├── enlightenment.py   # 核心实现：EnlightenmentProjector + apply_enlightenment()
├── run.py             # 演示脚本：加载模型 → 应用方法 → 测试 5 个样本
├── requirements.txt   # 依赖包列表
└── README.md          # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

确保 `MMBench_DEV_EN_V11.tsv` 文件位于 `LMUData` 目录下：

```bash
export LMUData=/path/to/your/data
```

默认路径为 `/home/jinliao/LMUData`。

### 3. 运行演示

```bash
python demo/run.py
```

演示脚本会：
1. 加载 Qwen2-VL-7B-Instruct 模型（bfloat16 精度，约需 15GB 显存）
2. 应用 Enlightenment（$\gamma = 0.5$）到全部 28 层解码器
3. 在 MMBench 前 5 个样本上运行推理
4. 输出每个样本的预测结果和总体准确率

### 4. 修改 GPU

默认使用 `cuda:5`（可通过修改 `run.py` 中的 `device_map` 参数切换 GPU）。

## 核心代码说明

### EnlightenmentProjector（约 15 行）

```python
class EnlightenmentProjector(nn.Module):
    def forward(self, x, layer_output):
        return x + gamma * layer_output
```

实现一个标量门控：当 $\gamma = 0.5$ 时，子层输出被减半；当 $\gamma = 1.0$ 时，退化为标准残差连接。

### apply_enlightenment()（约 45 行）

自动检测 Qwen2-VL 架构，遍历所有解码器层，为每层的注意力和 FFN 子层注入 `EnlightenmentProjector`。通过猴子补丁替换 `layer.forward` 方法，实现无侵入式修改。

## 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `gamma` | 0.5 | 残差衰减系数。1.0 = 原始模型，0.5 = 最优值 |
| `NUM_SAMPLES` | 5 | 演示用的 MMBench 样本数 |


