# cifar10-git-practice

本练习使用 PyTorch Tutorials 的 Training a Classifier 笔记本。

- 班级：电气241（科创）
- 姓名：陈仕涛
- 学号：32405200023

## 课程作业提交与验收

- 作业1与作业2共用本公开仓库，身份信息见上方。
- 作业指定入口：`cifar10_tutorial.ipynb`，包含实际执行的两轮训练、测试和课堂记录输出。
- `课堂记录单.md`：课件 B 要求的一页课堂记录，包含输入/标签/输出形状、首批梯度与权重变化、两处损失、测试结果、正确样本和错例。
- `cifar_net.pt`：与本次课堂记录相对应的原教程模型权重。
- `course_run.json`：本次 Notebook 实际生成的课堂测量数据。
- `cifar10_resnet.ipynb`：额外的 ResNet-9 改进实验（91.39%），保留作为扩展成果。

作业2压缩包只包含项目代码、带输出的 Notebook、记录和模型权重；不包含 CIFAR-10 数据集压缩包、解压目录、Git 历史或 Python 环境。首次运行时，教程会将数据集下载到 `data/`。

## 扩展实验：ResNet-9 改进版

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
- `cifar10_tutorial.ipynb`：课程指定提交文件，已修复版本兼容问题并补齐执行输出。

## 运行环境与复现

基础依赖见 `requirements-resnet.txt`。数据集存放在 `data/`，不上传到 GitHub。
本次使用 Python 3.8.20、PyTorch 2.4.1、torchvision 0.19.1，以及 RTX 4050 上的 DirectML 后端，训练和评估约 366 秒。随机种子为 42；不同硬件上结果可能略有不同。

Windows 上 DirectML 是可选加速后端：安装 `torch-directml==0.2.5.dev240914`。该包在 Python 3.8 中有静态方法默认参数兼容问题，可运行 `setup_directml_compat.py` 修复当前环境中这一处初始化问题；本机已完成修复。使用 CPU 或 CUDA 不需要 DirectML。

重新训练命令（在已安装依赖的环境中）：

```text
python train_resnet.py --epochs 24 --batch-size 256 --width 32
```

原教程来源：PyTorch Tutorials 的 Training a Classifier。保留原 LICENSE。
