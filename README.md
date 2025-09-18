# Kidney Glomeruli Segmentation (U-Net)
<img src="assets/Figure_7569.png" alt="Segmentation Example" width="500">

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange)](https://www.tensorflow.org/)

Lightweight implementation using **Tensorflow** of the **U-Net Model** specifically for the segmentation of the glomeruli in kidney histology cross-sections.
- ~7,000,000 trainable parameters
- 512x512 input shape
- Pre-training patch generation with augmentations and centroid-based sampling to limit class imbalance and over-fitting
- Achieved validation precision and recall of 94%+


# Table of Contents
- [Implementation Details](#implementation-details)
- [Installation](#installation-macos)
- [Data and patch generation](#data-and-patch-generation)
- [Training](#training)
- [Uses](#uses)

# Implementation Details
## U-Net Architecture
**Encoder**\
Captures more context about the sample every layer. In terms of the kidney, it picks up features like texture and shape and as you go deeper down, looks at more complex features like the overall circular nature of the glomeruli.

Encoding reduces the spatial resolution meaning rather than looking at the image per pixel, just key features and context are present.

**Bottleneck**\
At this layer, the network has the most abstract information about what it sees.

**Decoder**\
This is where spatial resolution is 'given back' and now in addition to knowing what the network sees, it can precisely pick out where it sees it.

## Loss Function
This implementation uses a combination of binary cross entropy and dice loss.

**Binary Cross-Entropy (BCE)**\
**Pixel-wise** - Each pixel has a loss calculated based on whether it was correctly predicted and the confidence of that guess. Confident but incorrect predictions are heavily penalised.

**Dice Loss (DL)**\
**Region based** - This is the overlap between the predicted mask and the ground truth mask (the actual segmentation mask)

**Why combine the two?**\
Put simply, the two are combined to get the best of both worlds. BCE is great with easy samples such as predicting background pixels but including dice loss too prevents a class imbalance occurring. This is where the network becomes overwhelmed by large background space and resorts to predicting everything as background because it thinks it can get the most accuracy by sacrificing the foreground being wrong for the rest of the image being correct.

# Installation (macOS)
1. Create a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
2. Install requirements:\
*Note: Due to a dependency conflict with numpy, albumentations should be installed without its dependencies*
```bash
pip install -r requirements.txt
pip install albumentations --no-deps
```

# Data and patch generation
This project uses data from:

Howard, A., Lindskog, C., Lundberg, E., Börner, K., Godwin, L., Shriya, Dane, S., Le, T., & Jain, Y. (2022). *HuBMAP + HPA - Hacking the Human Body* [Dataset]. Kaggle. https://www.kaggle.com/competitions/hubmap-organ-segmentation

*There aren't many public open access repositories for the kidney so I opted to take a subset from the Kaggle organ segmentation dataset*.

__Format__:
- Raw images: `data/images/` (TIFF)
- Polygon masks: `data/masks/` (JSON) - Contains polygons for the boundary of each glomeruli
- CSV containing file names `data/KidneyFiles.csv` - Each file name on a new line

Due to size constraints, this has not been provided in the repository but can easily be downloaded at the above link.

# Training
## Step 1: Generate patches
```bash
python3 data/patch_extract.py
```
This script splits images/masks into training, validation, and testing directories.

The script allows you to change numerous parameters of patch extracting including:
- The amount of patches generated per polygon
- The maximum amount of jitter
- Ratio of high, medium, and low foreground to background patches

I opted to pre-generate patches to increase performance of training as storage was not a limiting factor.

Albumentations applies augmentations to the generated patches including brightness and contrast adjustment in addition to geometric movement such as flips/rotation.

## Step 2: Start training
```bash
python3 main.py
```
The main script will automatically instantiate data generators for both validation and training and setup the model.

Upon completion of training, the model will save in the root directory of the project as `kidney_unet_model.keras`

## Step 3: Test model
```bash
python3 test.py
```
The test script will load the model and its weights and then for every patch in the testing folder, calculate dice loss, bce loss, and a combination of the two. It will also show the image, predicted mask, actual mask, and an overlay of the prediction over the image.
 
 # Uses
 - Pathologists often use the number, size, and health of glomeruli to diagnose and stage kidney diseases
 - Automated counts of glomeruli can be used to assess the viability of a donor's kidney

The next steps for this project are to detect glomerulosclerosis (scarring of the glomeruli) where having a percentage of scarring can allow us to detect the stages or status of kidney diseases.