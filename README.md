# Reconfigurable Digital RRAM Logic Enables In-situ Pruning and Learning for Edge AI

The human brain simultaneously optimizes synaptic weights and network topology by growing, pruning, and strengthening synapses while performing all computation entirely in memory. In contrast, modern artificial intelligence systems separate weight optimization from topology optimization and depend on energy-intensive von Neumann architectures.

Here, we present a **software–hardware co-design** that bridges this gap.

## Overview

### Algorithmic side

We introduce a **real-time dynamic weight-pruning strategy** that monitors weight similarity during training and removes redundancies.

- On **MNIST**, pruning reduced the convolutional operation count during training by **26.80%**. Hardware classification accuracy was **91.35%**.
- On **ModelNet10**, pruning reduced the operation count of the three convolutional layers in the first set abstraction module (SA1) during training by **59.94%**. The two hardware measurements gave classification accuracies of **77.75%** and **76.10%**.
- Across the evaluated CIFAR-10, CIFAR-100, and ImageNet models, **VGG-16 on CIFAR-100** had the largest pruning rate. Pruning removed **68.79% of convolutional weights**, and accuracy was **4.82 percentage points** below the published dense-model reference.

### Hardware side

We fabricate a **reconfigurable, digital compute-in-memory (CIM) chip** based on **180 nm one-transistor-one-resistor (1T1R) RRAM arrays**.

- The chip integrates **reconfigurable Boolean logic** directly in memory, supporting **NAND, AND, XOR, and OR**.
- The same in-memory hardware supports both **forward computation** and **weight-similarity evaluation**.
- The computation datapath avoids **conventional input DACs and MAC-output ADCs**. Once the stored resistance states are correctly resolved, arithmetic results are reconstructed digitally without analog MAC accumulation.

## Key Results

Under **22 nm normalization**, the estimated metrics for the digital RRAM CIM design are listed below.

- **CIM weight density:** **4.0831 Mb/mm²**
- **Energy efficiency:** **71.78 TOPS/W (8b/8b)** and **1189.50 TOPS/W (1b/1b)**
- **SWaP:** **293.1 TOPS/W·Mb/mm²**

Here, **SWaP** denotes the product of **signed INT8 (8b/8b) energy efficiency** and **CIM weight density**, capturing the joint benefit of compute efficiency and on-chip storage density under a fixed area budget.

Under **22 nm normalization**, the estimated energy reduction relative to the **NVIDIA RTX 4090** baseline was **99.28%** for the MNIST convolutional and fully connected layers and **99.18%** for the three SA1 convolutional layers on ModelNet10.

The chip also supports multi-bit storage, with measured write bit error rates of:

- **6.1×10⁻⁶** for **binary storage**
- **2.4×10⁻⁴** for **2-bit storage**

Together, this work establishes a **brain-inspired paradigm for adaptive, energy-efficient edge intelligence**.

---

# Deployment

For hardware deployment, you can adjust the number of channels in each convolutional layer to fit the available RRAM array capacity.

## Run this local revision

These commands use the files in this directory. Install a matching PyTorch and torchvision pair for your device, then run the following commands from the project root.

```bash
python -m pip install -r requirements.txt
python CNN/cimcam_mnist_cnn.py
python PointNet++/pointnet_train.py --epochs 2
python PointNet++/pointnet_test.py
```

The MNIST script downloads the data into `./mnist_data`. PointNet++ uses the KaggleHub ModelNet10 dataset or its local cache. The test script loads the latest pruned checkpoint under `PointNet++/data`. Pass `--checkpoint /path/to/weights_epoch_2_after_pruning.pth` to select a specific state dictionary. Run training first if no checkpoint exists.

The MNIST training path uses a straight-through estimator for binary weights and activations. It preserves pruned zeros and skips a deletion that would remove every live filter in a layer. PointNet++ masks entire pruned SA1 filters after quantization and excludes BatchNorm from its convolution counts. The short runs below check execution. Reproducing the reported research results requires a separate evaluation.

## Image classifier examples

Keep the model folders together with `pruning_core.py`. Checkpoints are saved in the current working directory. Use separate working directories for separate experiments because model variants can have the same output filenames.

```bash
P="Pruning strategy for different models and datasets"
python "$P/ResNet-56/ResNet56_pre.py" --epochs 1 --max_train_samples 256 --batch_size 64
python "$P/ResNet-56/ResNet56.py" --ckpt_path resnet56_cifar10_epoch1.pth \
    --prune_epochs 2 --finetune_epochs 1 --max_train_samples 64 --max_test_samples 100 --batch_size 32 --workers 0
python "$P/vgg16/vgg16.py" --pretrain_epochs 1 --prune_start 1 --prune_end 3 \
    --finetune_epochs 1 --max_train_samples 64 --max_test_samples 100 --batch_size 32 --workers 0
```

VGG16 starts pretraining at `--pretrain_lr 0.01`. The previous value of 0.05 produced a non-finite loss during a CIFAR-10 run. The pruning and fine-tuning rates remain 0.005 and 0.001. Both VGG16 entry points check the evaluation loss before saving a checkpoint. Use a fresh working directory when rerunning a failed experiment.

CIFAR data is cached under `./data`. The `vgg16_pre.py` entry point accepts `--ckpt_path vgg16_cifar10_pretrained_best.pth` after the VGG example. Use `--dataset cifar100` in both stages for CIFAR-100. For ResNet50, supply `--data` pointing to an ImageNet directory compatible with torchvision. MobileNetV1 and EfficientNet use `--dataset imagenet --data /path/to/imagenet` for that branch. The ResNet50 and EfficientNet ImageNet branches use torchvision's ImageNet-1K V1 weights by default.

The image classifiers and PointNet++ skip a layer for the current pruning step if all its remaining filters would be removed. This safeguard does not set a target sparsity. Check validation accuracy and per-layer filter counts during training.

Each phase saves its own best state, including the first evaluation if accuracy is zero. Loading the selected state reconstructs the filter masks for subsequent updates. Omit sample limits to use the full dataset.

## Script Overview: `cimcam_mnist_cnn.py`

This script implements a **VGG16-like CNN** with:

**Binary convolution layers** (weights binarized to +1/-1)  
**Filter pruning based on Hamming distance similarity**  
**Training and testing on MNIST dataset**

### **Configurable Training Parameters**

| Parameter | Description | Default |
| --- | --- | --- |
| `learning` | Learning rate for Adam optimizer | `0.001` |
| `epoch` | Number of training epochs | `2` |
| `batch_size` | Training batch size (in `DataLoader`) | `64` |
| `threshold_c` | Pruning frequency threshold in `binary_prune_model` | `0.15` |
| `threshold_b` | Variance scaling factor for pruning criterion | `0.146` |
| `device` | GPU or CPU (auto-detected) | `"cuda"` if available, otherwise `"cpu"` |

## Script Overview: `pointnet_train.py`

This script implements **PointNet++ with quantization-based pruning** for 3D point cloud classification using PyTorch.

### **Configurable Training Parameters**

| Parameter     | Description                                   | Default   |
|---------------|-----------------------------------------------|-----------|
| `--epochs`    | Number of training epochs                    | `100`    |
| `learning`    | Learning rate for Adam optimizer             | `0.001`   |
| `threshold_c` | Pruning frequency threshold (filter pruning) | `0.45`    |
| `threshold_b` | Pruning variance scaling threshold           | `0.01`    |
| `batch_size`  | Training batch size                          | `32`      |
| `device`      | CUDA device selection                        | `"cuda"` if available, otherwise `"cpu"` |
