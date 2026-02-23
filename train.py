"""
Training pipeline for Multimodal Underwater Image Enhancement.
Uses config, mixed precision, AdamW, CosineAnnealingLR, gradient clipping.
Saves best_model.pth and last_model.pth; logs epoch/val loss, PSNR, SSIM.
"""

import logging
import sys
from pathlib import Path

# Ensure project root is on path when running scripts
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

try:
    from colorama import Fore, Style, init as colorama_init
except ImportError:
    Fore = Style = type("Dummy", (), {"__getattr__": lambda *a: ""})()
    def colorama_init(*args, **kwargs): pass

from configs.config import get_default_config
from data.dataset import UnderwaterMultimodalDataset
from models.multimodal_model import MultimodalEnhancementModel
from losses.losses import CombinedLoss
from metrics.metrics import compute_batch_metrics
from utils import set_seed, get_device, count_parameters

colorama_init()
logger = logging.getLogger(__name__)

HEADER = Fore.CYAN
CONTENT = Fore.WHITE


def main() -> None:
    cfg = get_default_config()
    set_seed(cfg.train.seed)
    device = get_device()
    if cfg.device is not None:
        device = torch.device(cfg.device)

    Path(cfg.train.save_dir).mkdir(parents=True, exist_ok=True)
    for d in (cfg.data.rgb_dir, cfg.data.sonar_dir, cfg.data.gt_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

    train_ds = UnderwaterMultimodalDataset(
        rgb_dir=cfg.data.rgb_dir,
        sonar_dir=cfg.data.sonar_dir,
        gt_dir=cfg.data.gt_dir,
        image_size=cfg.data.image_size,
        mode="train",
        train_ratio=cfg.data.train_ratio,
    )
    val_ds = UnderwaterMultimodalDataset(
        rgb_dir=cfg.data.rgb_dir,
        sonar_dir=cfg.data.sonar_dir,
        gt_dir=cfg.data.gt_dir,
        image_size=cfg.data.image_size,
        mode="test",
        train_ratio=cfg.data.train_ratio,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=False,
    )

    model = MultimodalEnhancementModel(
        vit_model=cfg.model.vit_model,
        vit_embed_dim=cfg.model.vit_embed_dim,
        patch_size=cfg.model.patch_size,
        sonar_channels=tuple(cfg.model.sonar_channels),
        fusion_heads=cfg.model.fusion_heads,
        fusion_mlp_ratio=cfg.model.fusion_mlp_ratio,
        fusion_dropout=cfg.model.fusion_dropout,
        decoder_channels=tuple(cfg.model.decoder_channels),
        fusion_mode="cross_attention",
    ).to(device)
    criterion = CombinedLoss(
        l1_weight=cfg.loss.l1_weight,
        ssim_weight=cfg.loss.ssim_weight,
        perceptual_weight=cfg.loss.perceptual_weight,
        perceptual_layers=cfg.loss.perceptual_layers,
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    scaler = torch.amp.GradScaler("cuda") if cfg.train.use_amp and device.type == "cuda" else None

    n_params = count_parameters(model)
    print(HEADER + "=== Multimodal Underwater Image Enhancement - Training ===" + Style.RESET_ALL)
    print(CONTENT + f"Device: {device} | Train samples: {len(train_ds)} | Val samples: {len(val_ds)}" + Style.RESET_ALL)
    print(CONTENT + f"Parameters: {n_params:,}" + Style.RESET_ALL)
    print(HEADER + "=============================================================" + Style.RESET_ALL)

    best_val_loss = float("inf")
    best_psnr = -1.0

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.train.epochs}", leave=False)
        for step, (rgb, sonar, gt) in enumerate(pbar):
            rgb, sonar, gt = rgb.to(device), sonar.to(device), gt.to(device)
            optimizer.zero_grad(set_to_none=True)
            if cfg.train.use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = model(rgb, sonar)
                    loss = criterion(out, gt)
                scaler.scale(loss).backward()
                if cfg.train.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(rgb, sonar)
                loss = criterion(out, gt)
                loss.backward()
                if cfg.train.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()
        train_loss = running_loss / len(train_loader)
        logger.info("Epoch %d train loss: %.4f", epoch, train_loss)

        if epoch % cfg.train.val_interval == 0:
            model.eval()
            val_loss_sum = 0.0
            val_psnr_sum = 0.0
            val_ssim_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for rgb, sonar, gt in val_loader:
                    rgb, sonar, gt = rgb.to(device), sonar.to(device), gt.to(device)
                    out = model(rgb, sonar)
                    loss = criterion(out, gt)
                    val_loss_sum += loss.item() * rgb.size(0)
                    m = compute_batch_metrics(out, gt)
                    val_psnr_sum += m["psnr"] * rgb.size(0)
                    val_ssim_sum += m["ssim"] * rgb.size(0)
                    val_n += rgb.size(0)
            val_loss = val_loss_sum / max(val_n, 1)
            val_psnr = val_psnr_sum / max(val_n, 1)
            val_ssim = val_ssim_sum / max(val_n, 1)
            logger.info("Epoch %d val loss: %.4f PSNR: %.2f SSIM: %.4f", epoch, val_loss, val_psnr, val_ssim)

            print(HEADER + f"--- Epoch {epoch} ---" + Style.RESET_ALL)
            print(CONTENT + f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f}" + Style.RESET_ALL)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "val_loss": val_loss, "val_psnr": val_psnr},
                    Path(cfg.train.save_dir) / "best_model.pth",
                )
            if val_psnr > best_psnr:
                best_psnr = val_psnr
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "val_loss": val_loss, "val_psnr": val_psnr},
                Path(cfg.train.save_dir) / "last_model.pth",
            )

    print(HEADER + "=== Training complete ===" + Style.RESET_ALL)
    print(CONTENT + f"Best val loss: {best_val_loss:.4f} | Best PSNR: {best_psnr:.2f} dB" + Style.RESET_ALL)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
