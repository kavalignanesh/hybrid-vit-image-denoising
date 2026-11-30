
# Hybrid Vision Transformer for Image Denoising

A deep learning-based image denoising application that combines Vision Transformer (ViT) architecture with CNN refinement to remove noise from images while preserving important image details.

## Project Overview

This project implements and compares traditional image denoising techniques with Vision Transformer-based approaches.

The proposed Hybrid ViT V2 model combines:
- Vision Transformer for global feature extraction.
- CNN refinement for local feature enhancement.
- Residual learning for image reconstruction.

## Denoising Methods

1. Gaussian Filter
2. Median Filter
3. Bilateral Filter
4. Original Vision Transformer
5. Hybrid Vision Transformer V2 (Proposed)

## Proposed Model Architecture

Hybrid ViT V2 consists of:

- Patch Embedding: 8 × 8 patches
- Embedding Dimension: 96
- Transformer Layers: 4
- Attention Heads: 4
- CNN Refinement: 6 → 64 → 64 → 32 → 3 channels
- Total Parameters: 550,435

The model combines transformer-generated corrections with CNN refinement and residual reconstruction.

## Dataset

- 68 clean images
- 68 corresponding noisy images
- Gaussian noise with sigma = 25
- Training and validation split: 80:20
- Training images are augmented using random crops and noise generation.

## Model Training

Hybrid ViT V2 was trained using Google Colab with a Tesla T4 GPU.

- Epochs: 100
- Optimizer: Adam
- Learning Rate: 0.0001
- Batch Size: 32
- Loss-based validation and checkpoint selection

The trained checkpoint is stored at:

`vit_model/weights/best_vit_v2.pth`

## Evaluation Results

Final evaluation on the same 14 full-image validation pairs:

| Method | PSNR (dB) | SSIM | MSE |
|---|---:|---:|---:|
| Hybrid ViT V2 | 27.8775 | 0.7657 | 111.2503 |
| Bilateral Filter | 27.4053 | 0.7395 | 124.2713 |
| Gaussian Filter | 25.4472 | 0.6791 | 219.0001 |
| Non-Local Means | 24.3898 | 0.6667 | 256.2620 |
| Median Filter | 24.0017 | 0.5800 | 317.6628 |
| Improved ViT V1 | 22.9058 | 0.5394 | 333.6679 |
| Original ViT | 20.5013 | 0.4461 | 579.9998 |
| Noisy Input | 20.4370 | 0.4444 | 588.5533 |

Hybrid ViT V2 achieved the highest mean PSNR and SSIM among the evaluated methods.

## Technologies Used

- Python
- PyTorch
- Vision Transformer
- OpenCV
- NumPy
- Flask
- Scikit-image
- HTML and CSS
- Google Colab
- VS Code

## Project Structure

```text
Image-Denoising/
├── app.py
├── requirements.txt
├── dataset/
├── filters/
├── outputs/
├── static/
├── templates/
├── utils/
└── vit_model/
    ├── weights/
    │   ├── best_vit.pth
    │   ├── best_vit_improved.pth
    │   └── best_vit_v2.pth
    ├── model.py
    ├── model_v2.py
    ├── inference.py
    └── inference_v2.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Image-Denoising
```

### 2. Create a Conda environment

```bash
conda create -n imageclass python=3.11
conda activate imageclass
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

### 5. Open the application

Visit:

`http://127.0.0.1:5000`

Upload an image, select a denoising method, and compare the output.

## Hardware

Training was performed using a Google Colab Tesla T4 GPU.

Local inference supports CPU execution. GPU execution requires a compatible PyTorch and CUDA environment.

## Future Improvements

- Larger and more diverse training datasets.
- Improved inference speed.
- GPU-enabled local deployment.
- Additional image quality evaluation.
- Model deployment through cloud platforms.

## Author

Gnanesh Kavali

GitHub: https://github.com/kavalignanesh


## Application Screenshots

### Application Homepage
![Image denoising application homepage](screenshots/homepage.png)

### Denoising Output
![Noisy input and denoised output comparison](screenshots/denoising-output.png)

### Results and Metrics
![Denoising results and image quality metrics](screenshots/results.png)


## Hybrid ViT V2 Architecture

The proposed model predicts an image correction with a Vision Transformer, refines that correction with a CNN, and adds both corrections to the noisy input.

```mermaid
flowchart TD
    A["Noisy input image"] --> B["Patch embedding<br/>8 × 8 patches"]
    B --> C["Transformer encoder<br/>4 layers · 4 attention heads"]
    C --> D["Transformer reconstruction head"]
    D --> E["Transformer correction"]

    A --> F["Concatenate noisy input<br/>and transformer correction"]
    E --> F
    F --> G["CNN refinement<br/>6 → 64 → 64 → 32 → 3"]
    G --> H["CNN correction"]

    A --> I["Residual reconstruction"]
    E --> I
    H --> I
    I --> J["Denoised output"]
```

**Reconstruction:** the denoised output is formed by adding the transformer correction and CNN correction to the noisy input.

