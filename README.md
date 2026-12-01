<h1 align="center">When the Past Matters: FlashBack Memory for Precipitation Nowcasting</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2606.16342">
    <img src="https://img.shields.io/badge/arXiv-2606.16342-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://github.com/chengtan9907/OpenSTL">
    <img src="https://img.shields.io/badge/Built%20on-OpenSTL-2b6cb0.svg" alt="OpenSTL">
  </a>
  <a href="https://github.com/duyhlzu/Flash-Back-Memory">
    <img src="https://img.shields.io/github/stars/duyhlzu/Flash-Back-Memory" alt="GitHub stars">
  </a>
</p>

<p align="center">
  Official repository for <b>When the Past Matters: FlashBack Memory for Precipitation Nowcasting</b>.
</p>

<p align="center">
  Yuhao Du<sup>1</sup>, 
  Boxiao Huang<sup>2</sup>, 
  Chengrong Wu<sup>3</sup>, 
  Jiankai Zhang<sup>1</sup>
</p>

<table align="center" border="0">
  <tr>
    <td align="center" width="33%">
      <sup>1</sup><br>
      <img src="./assets/lzu.png" height="75" alt="Lanzhou University"><br>
      <b>Lanzhou University</b>
    </td>
    <td align="center" width="33%">
      <sup>2</sup><br>
      <img src="./assets/dku.png" height="65" alt="Duke University"><br>
      <b>Duke University</b>
    </td>
    <td align="center" width="33%">
      <sup>3</sup><br>
      <img src="./assets/mcu.png" height="65" alt="The University of Manchester"><br>
      <b>The University of Manchester</b>
    </td>
  </tr>
</table>

## Overview

Meteorologists often recall historical weather patterns that resemble the current situation when predicting how precipitation will evolve. Inspired by this process, we propose **FlashBack Memory (FB)**, a memory enhancement module for recurrent precipitation nowcasting models. FB maintains historical hidden states, retrieves relevant memories according to the current hidden state, and combines the recalled information with the current representation through a learnable fusion gate.

We evaluate FB with **PredRNN, PredRNN++, MIM, MotionRNN, and PredRNN-V2** on **Shanghai2020, CIKM2017, and SEVIR**. The experiments examine prediction accuracy, structural similarity, heavy rainfall detection, and performance over longer forecast sequences.

<p align="center">
  <img src="results/Fig1.png" alt="Structural comparison between a conventional ConvRNN and a ConvRNN enhanced with FlashBack Memory" width="540">
</p>

### Main components

- **Dynamic memory retrieval.** A bounded memory buffer stores detached historical hidden states. Cosine similarity and softmax weights select information relevant to the current state.
- **Dynamic routing aggregation (paper method).** The paper refines memory weights through iterative agreement updates before fusion.
- **Adaptive fusion gate.** A convolutional sigmoid gate balances retrieved memory and the current hidden state to produce an enhanced representation.
- **Integration with multiple backbones.** FB is incorporated into the recurrent cells of five prediction architectures while retaining their backbone training workflows.

<p align="center">
  <img src="results/Fig2.png" alt="FlashBack Memory pipeline from the paper, including memory retrieval, dynamic routing, and gated fusion" width="960">
</p>

## Visualization Results

The following panels are extracted from Figure 3 of the paper. Rows labeled `Pred.` show forecasts; rows described as errors in the paper show absolute differences from the ground truth. The highlighted regions illustrate false alarms, missed precipitation, and differences in spatial localization.

| Shanghai2020: case (a) | Shanghai2020: case (b) |
| :---: | :---: |
| <img src="results/case_1.png" alt="Shanghai2020 case a: observations, truth, predictions, and absolute errors" width="450"> | <img src="results/case_2.png" alt="Shanghai2020 case b: comparison of prediction errors before and after adding FB" width="450"> |

| CIKM2017: case (c) | SEVIR: case (d) |
| :---: | :---: |
| <img src="results/case_3.png" alt="CIKM2017 precipitation prediction and error comparison" width="450"> | <img src="results/case_4.png" alt="SEVIR long-sequence precipitation prediction and error comparison" width="450"> |


## Get Started

Our implementation is based on [OpenSTL](https://github.com/chengtan9907/OpenSTL). FlashBack Memory (FB) is designed as a plug-and-play memory enhancement module for recurrent spatiotemporal prediction models. Instead of introducing an entirely new training framework, we integrate FB by replacing the corresponding backbone module implementations in OpenSTL while retaining the original training pipeline.

### 1. Environment Setup

First, clone the OpenSTL repository and install its dependencies following the official instructions.

```bash
git clone https://github.com/chengtan9907/OpenSTL.git
cd OpenSTL
```

### 2. Integrate FlashBack Memory

Copy the corresponding FB implementation files from this repository into the `openstl/modules/` directory of OpenSTL, replacing the original backbone module files.

The mapping between FB implementations and the original OpenSTL modules is as follows:

| FB implementation | Original OpenSTL module |
| :--- | :--- |
| `predrnn_flashback.py` | `predrnn_modules.py` |
| `predrnnpp_flashback.py` | `predrnnpp_modules.py` |
| `mim_flashback.py` | `mim_modules.py` |
| `predrnnv2_flashback.py` | `predrnnv2_modules.py` |
| `motionrnn_flashback.py` | `motionrnn_modules.py` |

For example, to integrate PredRNN with FB:

```bash
cp /path/to/Flash-Back-Memory/openstl/modules/predrnn_flashback.py \
   openstl/modules/predrnn_modules.py
```

Repeat the same procedure for the other supported backbones.

**Note:** The original OpenSTL training methods, model wrappers, dataset interfaces, and training scripts can be retained for the four standard backbones (PredRNN, PredRNN++, MIM, and PredRNN-V2). No additional FB-specific training method or API implementation is required.

### 3. Additional Integration for MotionRNN

Since MotionRNN is not included in the standard OpenSTL implementation, we provide its corresponding implementation and integration files.

To enable MotionRNN with FB, the following additional files need to be integrated:

- `openstl/modules/motionrnn_flashback.py`: FB-enhanced MotionRNN recurrent module. Rename it to `motionrnn_modules.py` in OpenSTL.
- `openstl/modules/layers/MotionGRU.py`: MotionGRU and its associated motion modeling operations.
- `openstl/methods/motionrnn.py`: MotionRNN training method.
- `openstl/models/motionrnn_model.py`: MotionRNN model architecture.

The corresponding imports should also be registered in the relevant `__init__.py` files under `openstl/modules/`, `openstl/modules/layers/`, `openstl/methods/`, and `openstl/models/`.

### 4. Configuration

Use the original OpenSTL configuration files for the corresponding backbone and dataset. The FB module does not require a separate training framework or a new experiment API.

You can adjust the standard training hyperparameters, such as the number of epochs, batch size, learning rate, and scheduled sampling settings, according to your experimental setup.

### 5. Train

After integrating the FB modules, you can train the corresponding models using the standard OpenSTL training entry point.

For example:

```bash
# Moving MNIST
python tools/train.py -d mmnist --epoch 600 \
    -c configs/mmnist/PredRNN.py --ex_name mmnist_PredRNN_FB

# TaxiBJ
python tools/train.py -d taxibj --epoch 200 \
    -c configs/taxibj/PredRNN.py --ex_name taxibj_PredRNN_FB

# WeatherBench
python tools/train.py --gpus 0 1 2 3 -d weather --epoch 100 \
    -c configs/weather/PredRNN.py --ex_name weather_PredRNN_FB
```

Replace the configuration file with the corresponding backbone configuration when running PredRNN++, MIM, PredRNN-V2, or MotionRNN.

**Important:** The configuration paths above are illustrative and should match the actual configuration filenames in your OpenSTL installation.

### 6. Evaluation

Evaluation follows the original OpenSTL testing pipeline. Use the trained checkpoints and the corresponding dataset configurations to evaluate the prediction performance.

The evaluation metrics include MSE, MAE, SSIM, and CSI at different precipitation thresholds, following the experimental protocols described in our paper.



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
