# Multimodal Underwater Image Enhancement Using Transformer-Based Cross-Modal Fusion

## Research Abstract

Underwater images suffer from color cast, low contrast, and haze due to wavelength-dependent absorption and scattering. We propose a multimodal enhancement framework that fuses RGB underwater images with co-registered sonar-derived structural maps. A pretrained Vision Transformer (ViT) extracts global appearance features from the RGB input, while a lightweight CNN encoder extracts structural information from the sonar image. A cross-attention module uses RGB features as queries and sonar features as keys and values to produce a fused representation, which is decoded into an enhanced RGB image. The system is trained with a combination of L1, SSIM, and VGG-based perceptual losses and evaluated with PSNR, SSIM, UIQM, and UCIQE. Ablation studies compare RGB-only, concatenation-based fusion, and cross-attention fusion.

## Architecture

- **RGB Encoder**: Pretrained `vit_base_patch16_224` (timm). Classification head removed; `forward_features()` yields patch tokens. The CLS token is discarded; patch tokens are reshaped to a spatial feature map `(B, 768, 14, 14)`.
- **Sonar Encoder**: CNN with staged ConvBlocks (Conv2d, BatchNorm2d, ReLU) and strided downsampling. Output resolution matches ViT (`14x14`); channel dimension is projected to 768.
- **Cross-Attention Fusion**: RGB (query) and sonar (key, value) are flattened to sequences. LayerNorm, multi-head attention, residual connection, feed-forward MLP, and dropout. Output is reshaped back to `(B, 768, 14, 14)`.
- **Decoder**: Bilinear upsampling and conv blocks (BatchNorm, ReLU) in stages until spatial size 224. Final 3-channel convolution with sigmoid; output in `[0, 1]`.

Loss: weighted sum of L1, SSIM, and VGG16 perceptual loss at `relu1_2`, `relu2_2`, `relu3_3`.

## Setup

Requires Python 3.10+, PyTorch (latest stable), CUDA optional.

```bash
cd underwater_multimodal_enhancement
pip install -r requirements.txt
```

## Data Layout

Place paired images so that the same base filename appears in all three folders:

- `data/rgb/`   – input underwater RGB images (e.g. `frame_001.png`)
- `data/sonar/` – corresponding 1-channel sonar images (e.g. `frame_001.png`)
- `data/gt/`    – ground-truth enhanced RGB images (e.g. `frame_001.png`)

Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`. The dataset validates matching filenames and raises descriptive errors on mismatch.

## Training

Hyperparameters (paths, batch size, loss weights, learning rate, etc.) are in `configs/config.py`.

```bash
python train.py
```

- Optimizer: AdamW; scheduler: CosineAnnealingLR.
- Mixed precision (AMP) and gradient clipping are used when available.
- Checkpoints: `checkpoints/best_model.pth`, `checkpoints/last_model.pth`.
- Logging: epoch train loss; validation loss, PSNR, SSIM at each validation step.

## Testing

Load the best (or last) checkpoint, run inference on the test split, save enhanced images, and report metrics:

```bash
python test.py
```

Enhanced images are written to `enhanced_output/`. The script prints a summary of PSNR, SSIM, UIQM, and UCIQE.

## Ablation Study

Three fusion modes are implemented:

1. **RGB only** – no sonar; only the ViT RGB encoder and decoder.
2. **RGB + Sonar (concat)** – RGB and sonar feature maps concatenated and projected to 768 channels, then decoded.
3. **RGB + Sonar (cross-attention)** – cross-attention fusion as in the main model.

Run:

```bash
python ablation.py
```

This evaluates all three modes on the test set (using the same checkpoint where applicable) and prints a comparison table of PSNR, SSIM, UIQM, and UCIQE. For a full comparison with trained weights per mode, train separate models with the desired `fusion_mode` and load the corresponding checkpoints in `ablation.py`.

## Citation

If you use this code or idea in your research, please cite:

```text
Multimodal Underwater Image Enhancement Using Transformer-Based Cross-Modal Fusion.
RGB encoder: ViT (vit_base_patch16_224); sonar encoder: CNN; fusion: cross-attention; decoder: CNN with bilinear upsampling.
Metrics: PSNR, SSIM, UIQM, UCIQE.
```

## License

See repository license file.
