# When the Past Matters: FlashBack Memory for Precipitation Nowcasting

[![arXiv](https://img.shields.io/badge/arXiv-2606.16342-b31b1b.svg)](https://arxiv.org/abs/2606.16342)
[![OpenSTL](https://img.shields.io/badge/Built%20on-OpenSTL-2b6cb0.svg)](https://github.com/chengtan9907/OpenSTL)
[![GitHub stars](https://img.shields.io/github/stars/duyhlzu/Flash-Back-Memory)](https://github.com/duyhlzu/Flash-Back-Memory/stargazers)

Official repository for **When the Past Matters: FlashBack Memory for Precipitation Nowcasting**.

**Yuhao Du, Boxiao Huang, Chengrong Wu, and Jiankai Zhang**

[Paper](https://arxiv.org/abs/2606.16342) · [Code](https://github.com/duyhlzu/Flash-Back-Memory) · [OpenSTL](https://github.com/chengtan9907/OpenSTL)

## Overview

Meteorologists often recall historical weather patterns that resemble the current situation when predicting how precipitation will evolve. Inspired by this process, we propose **FlashBack Memory (FB)**, a memory enhancement module for recurrent precipitation nowcasting models. FB maintains historical hidden states, retrieves relevant memories according to the current hidden state, and combines the recalled information with the current representation through a learnable fusion gate.

We evaluate FB with **PredRNN, PredRNN++, MIM, MotionRNN, and PredRNN-V2** on **Shanghai2020, CIKM2017, and SEVIR**. The experiments examine prediction accuracy, structural similarity, heavy rainfall detection, and performance over longer forecast sequences.

<p align="center">
  <img src="results/architecture.png" alt="Structural comparison between a conventional ConvRNN and a ConvRNN enhanced with FlashBack Memory" width="540">
</p>

### Main components

- **Dynamic memory retrieval.** A bounded memory buffer stores detached historical hidden states. Cosine similarity and softmax weights select information relevant to the current state.
- **Dynamic routing aggregation (paper method).** The paper refines memory weights through iterative agreement updates before fusion.
- **Adaptive fusion gate.** A convolutional sigmoid gate balances retrieved memory and the current hidden state to produce an enhanced representation.
- **Integration with multiple backbones.** FB is incorporated into the recurrent cells of five prediction architectures while retaining their backbone training workflows.

<p align="center">
  <img src="results/flashback_module.png" alt="FlashBack Memory pipeline from the paper, including memory retrieval, dynamic routing, and gated fusion" width="960">
</p>

### Paper method and current implementation

The five backbone module files in this release implement **single-pass cosine-similarity retrieval and gated fusion**. The figures above describe the paper method. The following differences should be accounted for when reproducing the paper:

| Item | Paper | Current module files |
| :--- | :--- | :--- |
| Memory aggregation | Dynamic routing with 3 iterations | One cosine-similarity softmax and weighted sum |
| Fusion convolution | 1 × 1, described in Eq. (18) | 3 × 3 with padding 1 |
| Maximum memory length | 10 for Shanghai2020/CIKM2017; 15 for SEVIR in Table I | Constructor default `max_memory_size=30` |

The quantitative tables below are **results reported in the paper**, rather than new benchmarks of the supplied files. Setting the memory length alone does not resolve the routing and fusion differences.

### Recovered historical dynamic-routing implementation

An earlier saved `predrnnv2_modules.py` contains a complete, commented-out `FlashBackMemory` implementation with `use_dynamic_routing=True` and `routing_iters=3`. The recovered files are provided separately:

- [Historical source file](recovered/predrnnv2_modules_historical.py): preserves the original commented code and the surrounding model unchanged.
- [Extracted FlashBackMemory class](recovered/flashback_memory_dynamic_routing.py): removes the outer comment prefix and adds the three required PyTorch imports. The original routing algorithm and defaults are preserved.

The recovered class initializes routing logits with cosine similarities, repeatedly aggregates memory and adds dot-product agreement to the logits, and then performs a final softmax aggregation and gated fusion. It can replace the `FlashBackMemory` class in each of the five supplied modules because it preserves the `add_memory` and `compute_similarity` interface. Its default fusion convolution is still 3 × 3 and its default memory capacity is 30.

The historical source comments out both the class and its calls. Its presence establishes that this implementation was saved, but does not establish whether it was enabled in the runs that produced the reported results. The five backbone files have been retained unchanged; replacing their class is an explicit integration step.

## Visualization Results

The following panels are extracted from Figure 3 of the paper. Rows labeled `Pred.` show forecasts; rows described as errors in the paper show absolute differences from the ground truth. The highlighted regions illustrate false alarms, missed precipitation, and differences in spatial localization.

| Shanghai2020: case (a) | Shanghai2020: case (b) |
| :---: | :---: |
| <img src="results/shanghai2020_case_a.png" alt="Shanghai2020 case a: observations, truth, predictions, and absolute errors" width="450"> | <img src="results/shanghai2020_case_b.png" alt="Shanghai2020 case b: comparison of prediction errors before and after adding FB" width="450"> |

| CIKM2017: case (c) | SEVIR: case (d) |
| :---: | :---: |
| <img src="results/cikm2017_case.png" alt="CIKM2017 precipitation prediction and error comparison" width="450"> | <img src="results/sevir_case.png" alt="SEVIR long-sequence precipitation prediction and error comparison" width="450"> |

## Get Started

Our implementation is based on [OpenSTL](https://github.com/chengtan9907/OpenSTL). The core FB files belong under **`openstl/modules/`**. Use the corresponding OpenSTL backbone configurations, training methods, dataset interfaces, and training/testing entry points.

This package contains the five FB module files and the README assets. It is intended to be merged into a complete OpenSTL working tree. A complete reproduction also requires the radar dataloaders, processed data splits, experiment configurations, and any MotionRNN wrapper used in the experiments.

### 1. Prepare OpenSTL

Follow the official [installation instructions](https://openstl.readthedocs.io/en/latest/install.html) for your environment. Use the same OpenSTL version for the baseline and its FB counterpart. The import examples below follow the `OpenSTL-Lightning` layout.

### 2. Add the FB modules

Copy the following files into `openstl/modules/`:

| Backbone | Module file | Recurrent classes |
| :--- | :--- | :--- |
| PredRNN | [predrnn_flashback.py](openstl/modules/predrnn_flashback.py) | `SpatioTemporalLSTMCell` |
| PredRNN++ | [predrnnpp_flashback.py](openstl/modules/predrnnpp_flashback.py) | `CausalLSTMCell`, `GHU` |
| MIM | [mim_flashback.py](openstl/modules/mim_flashback.py) | `MIMBlock`, `MIMN`; FB is attached to `MIMN` |
| MotionRNN | [motionrnn_flashback.py](openstl/modules/motionrnn_flashback.py) | `MSpatioTemporalLSTMCell` |
| PredRNN-V2 | [predrnnv2_flashback.py](openstl/modules/predrnnv2_flashback.py) | `SpatioTemporalLSTMCellv2` |

Each file defines its own `FlashBackMemory` class. In the recurrent cells that use FB, the newly computed hidden state is refined using memory retrieval and then stored as a detached memory entry.

### 3. Select the FB cells in the backbone models

Copying the files into `openstl/modules/` does not automatically activate them. Replace the corresponding cell imports in the backbone model files with the imports below. These direct imports select the FB cells without changing unrelated module exports.

```python
# openstl/models/predrnn_model.py
from openstl.modules.predrnn_flashback import SpatioTemporalLSTMCell

# openstl/models/predrnnpp_model.py
from openstl.modules.predrnnpp_flashback import CausalLSTMCell, GHU

# openstl/models/mim_model.py
# Retain the original first-layer ST-LSTM and select the supplied MIM blocks.
from openstl.modules.predrnn_modules import SpatioTemporalLSTMCell
from openstl.modules.mim_flashback import MIMBlock, MIMN

# openstl/models/predrnnv2_model.py
from openstl.modules.predrnnv2_flashback import SpatioTemporalLSTMCellv2
```

For MotionRNN, retain the working model/method wrapper from your experiment project and select the supplied cell in that wrapper:

```python
from openstl.modules.motionrnn_flashback import MSpatioTemporalLSTMCell
```

The MotionRNN cell file is not a complete model or training method. The original architecture is available from the [official MotionRNN repository](https://github.com/thuml/MotionRNN).

Keep the corresponding backbone method identifiers, such as `PredRNN`, `PredRNNpp`, `MIM`, and `PredRNNv2`. A new `FlashBack` method name is not needed when using these existing model wrappers. Keep the OpenSTL training/API configuration; add dataset or method registration only if your radar dataset or MotionRNN wrapper has not already been registered in your checkout.

### 4. Set the memory length and sequence boundaries

The supplied cells instantiate FB with the default length of 30. To use a dataset-specific length, pass `max_memory_size` explicitly at the existing construction site in each FB-enabled cell:

```python
# Shanghai2020 and CIKM2017: Table I uses 10; SEVIR uses 15.
self.flashback_memory = FlashBackMemory(
    num_hidden, height, width, max_memory_size=10
)
```

Each FB instance stores its history in a Python list and does not clear it automatically between model calls. For independent radar sequences, place the following at the start of the backbone model's `forward`, before the time-step loop, so memory cannot mix unrelated samples or training/validation/test batches:

```python
for module in self.modules():
    fb = getattr(module, "flashback_memory", None)
    if fb is not None:
        fb.memory.clear()
        fb.batch_size = None
```

Preserve memory during the time-step loop of a sequence. Batch-size padding or truncation in the module aligns tensor shapes; it does not establish correspondence between different samples.

## Train and Test

Use the existing OpenSTL backbone configuration and your registered radar dataset. Adjust the input/output lengths, preprocessing, and training settings to the dataset described below.

The commands are templates: replace `DATASET_NAME` and `CONFIG_FILE` with the actual registered dataset key and configuration path in your OpenSTL project.

```bash
DATASET_NAME="your_registered_radar_dataset"
CONFIG_FILE="path/to/your_existing_backbone_config.py"
EXPERIMENT_NAME="radar_PredRNN_FB"
EPOCHS=100  # Use 200 for Shanghai2020.

# Train with the selected FB cells.
python tools/train.py \
  -d "$DATASET_NAME" \
  -c "$CONFIG_FILE" \
  --epoch "$EPOCHS" \
  --batch_size 16 \
  --lr 3e-4 \
  --overwrite \
  --ex_name "$EXPERIMENT_NAME"

# Test the saved experiment using the same dataset and configuration.
python tools/test.py \
  -d "$DATASET_NAME" \
  -c "$CONFIG_FILE" \
  --ex_name "$EXPERIMENT_NAME"
```

Use distinct experiment names and separate baseline/FB model imports for comparisons. For additional options, checkpoint selection, and distributed execution, see [OpenSTL Getting Started](https://openstl.readthedocs.io/en/latest/get_started.html).

### Dataset and training settings reported in the paper

All three datasets are downsampled to **64 × 64** with bilinear interpolation. The splits and time sampling below describe the processed subsets used in this study.

| Dataset | Input → Prediction | Processed training / evaluation samples | Temporal sampling | Epochs | Patch size | Batch size | Learning rate | Maximum memory length |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Shanghai2020 | 10 → 10 | 15,000 / 5,133 (test) | 6 min for inputs; 12 min for targets | 200 | 4 | 16 | 0.0003 | 10 |
| CIKM2017 | 5 → 10 | 9,000 / 1,000 (validation) | 6 min; 0.5 km radar level | 100 | 4 | 16 | 0.0003 | 10 |
| SEVIR | 10 → 15 | 12,000 / 3,000 (test) | 10 min in the processed sequences | 100 | 4 | 16 | 0.0003 | 15 |

Match the paper's filtering, splits, intensity preprocessing, and metric scaling when comparing results. The standard OpenSTL dataset defaults alone do not specify these study-specific subsets.

## Quantitative Results

The following values are transcribed from **Tables II–IV of the supplied arXiv v1 paper**. Lower MSE/MAE and higher SSIM/CSI indicate better performance. Bold metric values mark the best result in each displayed table; bold model names identify FB variants. `PredRNNpp` denotes PredRNN++. Improvements vary by backbone and metric.

### Shanghai2020

| Model | Params | FLOPs | MSE ↓ | MAE ↓ | SSIM ↑ | CSI30 ↑ | CSI40 ↑ | CSI50 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvLSTM | 15.1M | 56.79G | 4.4513 | 47.655 | 0.9319 | 0.7574 | 0.7495 | 0.7135 |
| PredRNN | 23.83M | 0.116T | 3.3879 | 40.841 | 0.9471 | 0.7896 | 0.7836 | 0.7458 |
| PredRNNpp | 38.6M | 0.172T | 2.8878 | 37.828 | 0.9553 | 0.8097 | 0.8033 | 0.7656 |
| MIM | 38.04M | 0.179T | 3.1073 | 37.860 | 0.9527 | 0.8031 | 0.7966 | 0.7576 |
| PyDNet | 3.1M | 15.32G | 11.279 | 79.775 | 0.8415 | 0.6141 | 0.5911 | 0.5447 |
| MotionRNN | 26.9M | 0.129T | 3.3499 | 43.076 | 0.9463 | 0.7899 | 0.7826 | 0.7441 |
| MAU | 4.48M | 17.79G | 9.6037 | 74.541 | 0.8591 | 0.6384 | 0.6196 | 0.5753 |
| PredRNN-V2 | 23.9M | 0.117T | 3.5079 | 42.352 | 0.9444 | 0.7845 | 0.7768 | 0.7384 |
| SwinLSTM | 20.19M | 69.87G | 4.3614 | 46.550 | 0.9333 | 0.7568 | 0.7505 | 0.7173 |
| SimVP-gSTA | 46.77M | 16.53G | 7.5089 | 58.147 | 0.9037 | 0.6978 | 0.6897 | 0.6635 |
| SimVP-ViT | 11.48M | 16.99G | 10.6166 | 75.952 | 0.8540 | 0.6271 | 0.6069 | 0.5667 |
| TAU | 44.65M | 15.95G | 8.8433 | 62.247 | 0.8914 | 0.6744 | 0.6662 | 0.6428 |
| MMVP | 14.82M | 93.55G | 9.3767 | 71.070 | 0.8688 | 0.6498 | 0.6347 | 0.5973 |
| WaST | 28.18M | 21.90G | 6.0393 | 54.299 | 0.9156 | 0.7205 | 0.7062 | 0.6712 |
| Predformer-TSST | 25.30M | 16.47G | 4.1106 | 44.899 | 0.9391 | 0.7755 | 0.7697 | 0.7358 |
| Predformer-STTS | 25.30M | 16.47G | 7.3239 | 61.378 | 0.8987 | 0.6969 | 0.6834 | 0.6476 |
| **PredRNN + FB** | 25.01M | 0.121T | 3.2626 | 39.194 | 0.9496 | 0.7969 | 0.7922 | 0.7553 |
| **PredRNNpp + FB** | 39.76M | 0.177T | **2.7818** | **36.974** | **0.9562** | **0.8137** | **0.8080** | **0.7705** |
| **MIM + FB** | 38.92M | 0.186T | 2.9972 | 37.009 | 0.9542 | 0.8076 | 0.8008 | 0.7606 |
| **MotionRNN + FB** | 28.09M | 0.134T | 3.2128 | 40.654 | 0.9504 | 0.7996 | 0.7940 | 0.7549 |
| **PredRNN-V2 + FB** | 25.03M | 0.122T | 3.1184 | 38.480 | 0.9509 | 0.8016 | 0.7974 | 0.7594 |

### CIKM2017

| Model | Params | FLOPs | MSE ↓ | MAE ↓ | SSIM ↑ | CSI30 ↑ | CSI40 ↑ | CSI50 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvLSTM | 15.1M | 41.84G | 28.8162 | 161.242 | 0.7359 | 0.7757 | 0.6590 | 0.5367 |
| PredRNN | 23.8M | 85.43G | 28.8126 | 159.404 | 0.7303 | 0.7803 | 0.6690 | 0.5471 |
| PredRNNpp | 38.6M | 0.127T | 28.0987 | 159.258 | 0.7362 | 0.7775 | 0.6684 | 0.5533 |
| MIM | 38.04M | 0.131T | 27.2072 | 154.269 | 0.7388 | 0.7828 | 0.6725 | 0.5587 |
| PyDNet | 3.1M | 11.29G | 28.9757 | 161.143 | 0.7393 | 0.7809 | 0.6654 | 0.5489 |
| MotionRNN | 26.9M | 94.80G | 27.2091 | 155.827 | 0.7406 | 0.7867 | 0.6762 | 0.5510 |
| MAU | 4.48M | 13.11G | 30.9094 | 167.361 | 0.7234 | 0.7731 | 0.6584 | 0.5459 |
| PredRNN-V2 | 23.9M | 85.91G | 28.0085 | 161.508 | 0.7374 | 0.7857 | 0.6640 | 0.5362 |
| SwinLSTM | 20.19M | 51.49G | 27.9612 | 158.899 | 0.7405 | 0.7826 | 0.6652 | 0.5532 |
| SimVP-gSTA | 4.82M | 1.238G | 31.3121 | 166.261 | 0.7195 | 0.7731 | 0.6594 | 0.5416 |
| SimVP-ViT | 39.6M | 12.87G | 27.8803 | 157.478 | 0.7358 | 0.7835 | 0.6669 | 0.5483 |
| TAU | 38.4M | 12.01G | 30.5827 | 161.948 | 0.7277 | 0.7779 | 0.6601 | 0.5370 |
| MMVP | 12.98M | 69.45G | 30.1724 | 165.321 | 0.7285 | 0.7826 | 0.6730 | **0.5602** |
| WaST | 28.18M | 14.56G | 30.3074 | 165.804 | 0.7309 | 0.7773 | 0.6534 | 0.5174 |
| Predformer-TSST | 25.30M | 8.23G | 26.7383 | 163.146 | 0.7316 | 0.7872 | 0.6738 | 0.5522 |
| Predformer-STTS | 25.30M | 8.23G | 27.3831 | 168.386 | 0.7143 | 0.7807 | 0.6638 | 0.5473 |
| **PredRNN + FB** | 25.02M | 89.36G | 27.1508 | 155.792 | 0.7403 | 0.7857 | **0.6767** | 0.5566 |
| **PredRNNpp + FB** | 39.76M | 0.130T | 27.8036 | 157.915 | 0.7393 | 0.7825 | 0.6724 | 0.5553 |
| **MIM + FB** | 39.22M | 0.135T | **26.6192** | **153.506** | 0.7407 | 0.7815 | 0.6720 | 0.5534 |
| **MotionRNN + FB** | 28.09M | 98.73G | 26.6759 | 154.056 | **0.7438** | 0.7838 | 0.6745 | 0.5570 |
| **PredRNN-V2 + FB** | 25.03M | 89.83G | 27.2468 | 158.862 | 0.7413 | **0.7873** | 0.6707 | 0.5467 |

### SEVIR

| Model | Params | FLOPs | MSE ↓ | MAE ↓ | SSIM ↑ | CSI30 ↑ | CSI40 ↑ | CSI50 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvLSTM | 15.08M | 71.735G | 52.3914 | 203.373 | 0.6938 | 0.4469 | 0.3842 | 0.3182 |
| PredRNN | 23.84M | 0.146T | 53.4924 | 208.914 | 0.6826 | 0.4188 | 0.3656 | 0.3116 |
| PredRNNpp | 38.58M | 0.217T | 57.6933 | 208.626 | 0.6930 | 0.4372 | 0.3823 | 0.3265 |
| MIM | 38.34M | 0.229T | 61.5472 | 219.087 | 0.6753 | 0.4094 | 0.3559 | 0.3003 |
| PyDNet | 3.09M | 19.361G | 57.1866 | 225.926 | 0.6365 | 0.4139 | 0.3491 | 0.2806 |
| MotionRNN | 26.91M | 0.163T | 60.6225 | 214.475 | 0.6824 | 0.4293 | 0.3764 | 0.3212 |
| MAU | 4.48M | 22.47G | 64.6087 | 222.400 | 0.6801 | 0.4152 | 0.3629 | 0.3089 |
| PredRNN-V2 | 23.85M | 0.147T | 56.1049 | 232.900 | 0.6255 | 0.3940 | 0.3290 | 0.2592 |
| SwinLSTM\* | 0.7M | 16.119G | 55.5566 | 224.417 | 0.6481 | 0.4062 | 0.3369 | 0.2773 |
| SimVP-gSTA | 46.77M | 16.53G | 60.6290 | 206.135 | 0.6938 | 0.4299 | 0.3742 | 0.3163 |
| SimVP-ViT | 11.48M | 16.99G | 59.9962 | 225.128 | 0.6475 | 0.4112 | 0.3445 | 0.2756 |
| TAU | 44.65M | 15.96G | 61.2723 | 208.601 | 0.6924 | 0.4315 | 0.3748 | 0.3168 |
| MMVP | 16.49M | 0.12T | 62.9421 | 256.710 | 0.5860 | 0.3483 | 0.2815 | 0.2084 |
| WaST | 28.18M | 21.90G | 54.3905 | **196.556** | **0.7134** | 0.4534 | 0.3884 | 0.3233 |
| Predformer-TSST | 25.30M | 16.478G | 55.8347 | 217.876 | 0.6615 | 0.4071 | 0.3451 | 0.2839 |
| Predformer-STTS | 25.30M | 16.478G | 57.9686 | 224.831 | 0.6280 | 0.3681 | 0.2969 | 0.2279 |
| **PredRNN + FB** | 25.02M | 0.153T | **49.6812** | 198.773 | 0.6999 | **0.4538** | 0.3895 | 0.3251 |
| **PredRNNpp + FB** | 39.76M | 0.224T | 52.4572 | 201.005 | 0.6993 | 0.4499 | 0.3863 | 0.3230 |
| **MIM + FB** | 38.93M | 0.232T | 58.1526 | 215.574 | 0.6758 | 0.4185 | 0.3616 | 0.3040 |
| **MotionRNN + FB** | 28.092M | 0.169T | 52.5389 | 199.990 | 0.6996 | 0.4521 | **0.3902** | **0.3271** |
| **PredRNN-V2 + FB** | 25.03M | 0.154T | 56.1824 | 230.289 | 0.6300 | 0.3983 | 0.3318 | 0.2611 |

For SEVIR, the paper reports the SwinLSTM-B variant because of computational resource limitations; this is the `SwinLSTM*` row above.

### CSI over the forecast sequence

<p align="center">
  <img src="results/csi_comparison.png" alt="CSI metrics over forecast lead times for five backbones, with and without FB, on three datasets" width="1080">
</p>

Figure 4 from the paper. Rows (a), (b), and (c) correspond to Shanghai2020, SEVIR, and CIKM2017, respectively. Blue denotes the baseline and red denotes the FB variant.

## Datasets

- [Shanghai2020](https://zenodo.org/records/7251972): radar echo sequences released by the Shanghai Central Meteorological Observatory.
- [CIKM2017](https://tianchi.aliyun.com/competition/entrance/231596/introduction): radar prediction competition data from the Shenzhen Meteorological Bureau.
- [SEVIR](https://github.com/MIT-AI-Accelerator/SEVIR): Storm EVent ImageRy dataset.

## Acknowledgments

Our implementation is based on [OpenSTL](https://github.com/chengtan9907/OpenSTL). We thank its authors for providing the spatiotemporal prediction framework, as well as the authors of [MotionRNN](https://github.com/thuml/MotionRNN) and the other backbone models for their contributions.

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{du2026past,
  title={When the Past Matters: {FlashBack} Memory for Precipitation Nowcasting},
  author={Du, Yuhao and Huang, Boxiao and Wu, Chengrong and Zhang, Jiankai},
  journal={arXiv preprint arXiv:2606.16342},
  year={2026},
  eprint={2606.16342},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2606.16342}
}
```

## Contact Us

For questions about this work, please contact [duyh2024@lzu.edu.cn](mailto:duyh2024@lzu.edu.cn).
