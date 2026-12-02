# Cat and Dog Image Generation with DCGAN

**EEB532 Pattern Recognition · Final Project · Topic 3**

[Overview](#01-overview) · [Research questions](#02-research-questions) · [Dataset](#03-dataset) · [Methodology](#04-methodology) · [Results & figures](#05-results--figures) · [Discussion](#06-discussion) · [What we learned](#07-what-we-learned) · [Conclusion](#08-conclusion) · [Reproduce](#09-reproduce) · [References](#10-references)

## Final Project Report
https://isackf.github.io/oseeb310-final-report-page/

## 01 Overview

This project trains a Deep Convolutional Generative Adversarial Network (DCGAN) on cat and dog images from CIFAR-10. The generator converts random noise into a 64 × 64 RGB image. It learns from both species together and receives only noise as input.

The experiment examines whether changing the discriminator learning rate affects training and the appearance of generated images. It uses the same training images, random seed, and settings for the other parameters.

## 02 Research questions

1. How do generated colors, textures, and object outlines change from epoch 1 to epoch 25?
2. How does lowering the discriminator learning rate affect the two training losses and the visible quality of the samples?

## 03 Dataset

The pilot uses **512 images**, with **256 cats and 256 dogs**, sampled without replacement from the first official CIFAR-10 training batch. The original images are 32 × 32 RGB. The script resizes them to 64 × 64 and normalizes the pixel values to the range [−1, 1]. Class labels are used to select the subset. The experiment uses the training subset for fitting and fixed random noise for qualitative evaluation.

![Eight real CIFAR-10 training images, with four cats on the top row and four dogs on the bottom row](assets/dataset_examples.png)

*Figure 1. Examples from the training subset.*

## 04 Methodology

- **Generator (G).** Transposed convolutions turn a 100-dimensional Gaussian noise vector into an image. Intermediate blocks use batch normalization and ReLU. The final Tanh matches the normalized pixel range.
- **Discriminator (D).** Strided convolutions, LeakyReLU, and a sigmoid produce a real-image score. D learns from real and generated images. G learns to increase D's score for generated images. Both updates use binary cross-entropy.
- **Project contribution.** The project adapts the PyTorch DCGAN architecture to a balanced cat and dog subset and varies the learning rate of D. It generates a 4 × 4 grid from the same 16 noise vectors for every run and evaluation epoch. All grids use the same display range.

| Training setting | Value |
| --- | --- |
| Epochs and batch size | 25 epochs, 32 images per batch |
| Optimizer | Adam, betas (0.5, 0.999) |
| Generator learning rate | 0.0002 |
| Evaluation epochs | 1, 10, 25 |
| Random seed | 42 |

## 05 Results & figures

![DCGAN sample grids for epochs 1, 10, and 25 across the recorded runs](assets/training_progress.png)

*Figure 2. Actual model outputs. Each tile position uses the same latent vector across epochs and runs.*

![Mean generator and discriminator training losses over 25 epochs](assets/training_losses.png)

*Figure 3. Mean training losses by epoch. D loss is the sum of real-image and generated-image binary cross-entropy. G loss is binary cross-entropy with the real target on generated images.*

| D learning rate | D loss at epoch 25 | G loss at epoch 25 | Visual observation at epoch 25 |
| ---: | ---: | ---: | --- |
| 0.0002 | 0.0851 | 6.1237 | Repeated grid-like texture across samples |
| 0.0001 | 0.3269 | 3.2541 | Broader light and dark regions with blurred outlines |
| 0.00005 | 1.5302 | 1.0453 | Mostly fine-grained noise |

Raw logs for each run are available here. [baseline](assets/baseline_losses.csv) · [D rate 0.0001](assets/mid_d_lr_losses.csv) · [D rate 0.00005](assets/lower_d_lr_losses.csv).

## 06 Discussion

The baseline shifted from nearly uniform gray at epoch 1 to repeated textures at epoch 25. Its D loss fell as its G loss rose, consistent with a discriminator that was better at separating real and generated images during this run. The 0.0001 run developed broader light and dark regions by epoch 25. The 0.00005 run had the lowest final G loss while its images remained mostly noise. The generated grids show that a lower G loss can coexist with weak visual quality.

A single seed, a small training subset, and 16 visual samples per stage limit what this experiment can establish about stability and diversity.

## 07 What we learned

Fixed noise makes the evolution of a single generated sample visible across epochs. It also makes it easier to compare different runs because each grid position starts from the same input. Loss curves describe how the two networks interact during training, while image grids show whether usable visual structure emerges.

## 08 Conclusion

Changing the discriminator learning rate affected both the adversarial losses and the appearance of the samples. Across these 25-epoch pilot runs, the generated images lacked clear cat or dog features.

## 09 Reproduce

The example runs used Python 3.12, PyTorch 2.5.1+cpu, and torchvision 0.20.1+cpu. From the repository root, run the following in PowerShell. The download mirror provides the official CIFAR-10 first training batch. The script checks it against the digest published by torchvision before loading it.

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
curl.exe -fL "https://raw.githubusercontent.com/DmZhukov/lsh_for_graph_based_ssl/master/cifar-10-batches-py/data_batch_1" -o data_batch_1

python train.py data_batch_1 --output runs/baseline
python train.py data_batch_1 --discriminator-lr 0.0001 --output runs/d_lr_0_0001
python train.py data_batch_1 --discriminator-lr 0.00005 --output runs/d_lr_0_00005
```

Each run writes `real_samples.png`, `epoch_01.png`, `epoch_10.png`, `epoch_25.png`, and `training_log.csv` to its output folder. Refer to [train.py](train.py) for the model and training loop.

## 10 References

1. Radford, A., Metz, L., and Chintala, S. [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434).
2. PyTorch contributors. [DCGAN source implementation](https://github.com/pytorch/examples/tree/main/dcgan). The adapted code retains the [BSD 3-Clause License](LICENSE).
3. Krizhevsky, A., Nair, V., and Hinton, G. [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html).
4. Torchvision contributors. [CIFAR-10 batch definitions and checksums](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/datasets/cifar.py).
