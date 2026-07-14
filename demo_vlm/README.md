# Enlightenment for VLM

## Introduction

Enlightenment is a **training-free** inference optimization method for VLMs (Vision-Language Models). It replaces all residual connections $x + F(x)$ in the Transformer decoder with $x + \gamma \cdot F(x)$ via a simple scalar gating mechanism, where $\gamma = 0.5$ is shared across all layers and sub-layers (Attention and FFN).

### Core Idea

Pre-trained sub-layer outputs exhibit an **over-activation** phenomenon—attention and FFN transformations contribute more information than necessary, introducing noise that degrades prediction quality. By setting a scale factor ($\gamma = 0.5$) for all sub-layer outputs, Enlightenment achieves regularization during inference while preserving the residual path (which carries the original embedding information).

### Performance

On Qwen2-VL-7B, $\gamma = 0.5$ delivers a **+6.00pp accuracy boost on MMBench** (79.33% → 85.33%), along with steady improvements on AI2D (+1.49pp) and MME (+0.92pp).

---

## File Structure

```
demo/
├── enlightenment.py   # Core implementation: EnlightenmentProjector + apply_enlightenment()
├── run.py             # Demo script: Load model → Apply method → Test 5 samples
├── requirements.txt   # List of dependencies
└── README.md          # This file

```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt

```

### 2. Prepare Data

Ensure the `MMBench_DEV_EN_V11.tsv` file is located in the `LMUData` directory:

```bash
export LMUData=/path/to/your/data

```

The default path is `/home/jinliao/LMUData`.

### 3. Run the Demo

```bash
python demo/run.py

```

The demo script will:

1. Load the Qwen2-VL-7B-Instruct model (bfloat16 precision, requires ~15GB VRAM)
2. Apply Enlightenment ($\gamma = 0.5$) to all 28 decoder layers
3. Run inference on the first 5 samples of MMBench
4. Output the prediction results for each sample along with the overall accuracy

### 4. Change GPU

The script defaults to `cuda:5` (you can switch GPUs by modifying the `device_map` parameter in `run.py`).

---

## Core Code Description

### EnlightenmentProjector (~15 lines)

```python
class EnlightenmentProjector(nn.Module):
    def forward(self, x, layer_output):
        return x + gamma * layer_output

```

Implements a scalar gating mechanism: when $\gamma = 0.5$, the sub-layer output is halved; when $\gamma = 1.0$, it degrades back to a standard residual connection.

### apply_enlightenment() (~45 lines)

Automatically detects the Qwen2-VL architecture, iterates through all decoder layers, and injects the `EnlightenmentProjector` into the attention and FFN sub-layers of each layer. It achieves non-intrusive modification by monkey-patching the `layer.forward` method.

---

## Configuration

| Parameter | Default Value | Description |
| --- | --- | --- |
| `gamma` | 0.5 | Residual decay coefficient. 1.0 = Original model, 0.5 = Optimal value |
| `NUM_SAMPLES` | 5 | Number of MMBench samples used for the demo |