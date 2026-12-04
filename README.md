# cifar10-git-practice

本练习使用 PyTorch Tutorials 的 Training a Classifier 笔记本。

- 班级：电气241（科创）
- 姓名：陈仕涛
- 学号：32405200023

## 推荐打开：ResNet-9 改进版

打开 `cifar10_resnet.ipynb`，选择 **CIFAR-10 (Python 3.8, ready)** 内核。默认读取已经完成训练的模型和真实结果，运行全部单元格不会重新训练。将 `RUN_TRAINING` 改为 `True` 可以重训。

| 方案 | 训练样本 | 训练轮数 | 测试正确数 | 测试准确率 |
|---|---:|---:|---:|---:|
| 原教程基线 | 50,000 | 2 | 5,553 / 10,000 | 55.53% |
| ResNet-9 | 45,000 | 24 | 9,139 / 10,000 | **91.39%** |

提高 **35.86 个百分点**。新模型额外保留 5,000 张验证图片，按验证集选择最佳轮次（第 24 轮，验证准确率 92.00%）；最终在官方测试集评估。未使用预训练权重，未使用测试集调参。这是网络、训练轮数、数据增强与优化策略共同改变后的效果。

## 文件说明

- `cifar10_resnet.ipynb`：新模型实验、训练曲线、混淆矩阵、错例；已保存输出。
- `train_resnet.py`：完整网络结构、训练和评估代码；默认支持 CUDA、DirectML 或 CPU。
- `resnet_results/best_resnet9.pt`：选择出的模型权重，可在 CPU 上加载。
- `resnet_results/history.json`、`results.json`：每轮训练指标和最终结果。
- `resnet_results/split_indices.npz`：固定随机种子下的训练/验证索引。
- `cifar10_baseline.ipynb`：之前已提交的原教程基线（55.53%）。
- `cifar10_tutorial.ipynb`：原教程文件，已修复 `torch.accelerator` 版本兼容问题。

## 运行环境与复现

基础依赖见 `requirements-resnet.txt`。数据集存放在 `data/`，不上传到 GitHub。
本次使用 Python 3.8.20、PyTorch 2.4.1、torchvision 0.19.1，以及 RTX 4050 上的 DirectML 后端，训练和评估约 366 秒。随机种子为 42；不同硬件上结果可能略有不同。

Windows 上 DirectML 是可选加速后端：安装 `torch-directml==0.2.5.dev240914`。该包在 Python 3.8 中有静态方法默认参数兼容问题，可运行 `setup_directml_compat.py` 修复当前环境中这一处初始化问题；本机已完成修复。使用 CPU 或 CUDA 不需要 DirectML。

重新训练命令（在已安装依赖的环境中）：

```text
python train_resnet.py --epochs 24 --batch-size 256 --width 32
```

原教程来源：PyTorch Tutorials 的 Training a Classifier。保留原 LICENSE。
