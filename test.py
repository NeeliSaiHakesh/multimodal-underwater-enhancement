"""
Testing pipeline: load trained model, run inference, save enhanced images, compute metrics.
"""

import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from colorama import Fore, Style, init as colorama_init
except ImportError:
    Fore = Style = type("Dummy", (), {"__getattr__": lambda *a: ""})()
    def colorama_init(*args, **kwargs): pass

from configs.config import get_default_config
from data.dataset import UnderwaterMultimodalDataset
from models.multimodal_model import MultimodalEnhancementModel
from metrics.metrics import compute_batch_metrics
from utils import set_seed, get_device

colorama_init()
logger = logging.getLogger(__name__)

HEADER = Fore.CYAN
CONTENT = Fore.WHITE


def main() -> None:
    cfg = get_default_config()
    set_seed(cfg.train.seed)
    device = get_device()

    ckpt_path = Path(cfg.train.save_dir) / "best_model.pth"
    if not ckpt_path.exists():
        ckpt_path = Path(cfg.train.save_dir) / "last_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found in {cfg.train.save_dir}. Run train.py first."
        )

    test_ds = UnderwaterMultimodalDataset(
        rgb_dir=cfg.data.rgb_dir,
        sonar_dir=cfg.data.sonar_dir,
        gt_dir=cfg.data.gt_dir,
        image_size=cfg.data.image_size,
        mode="test",
        train_ratio=cfg.data.train_ratio,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=0,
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
    )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    out_dir = Path("enhanced_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    total_psnr = 0.0
    total_ssim = 0.0
    total_uiqm = 0.0
    total_uciqe = 0.0
    total_n = 0
    idx = 0

    print(HEADER + "=== Multimodal Underwater Image Enhancement - Testing ===" + Style.RESET_ALL)
    print(CONTENT + f"Checkpoint: {ckpt_path} | Device: {device}" + Style.RESET_ALL)
    print(HEADER + "==========================================================" + Style.RESET_ALL)

    with torch.no_grad():
        for rgb, sonar, gt in tqdm(test_loader, desc="Inference"):
            rgb, sonar = rgb.to(device), sonar.to(device)
            out = model(rgb, sonar)
            m = compute_batch_metrics(out, gt)
            n = rgb.size(0)
            total_psnr += m["psnr"] * n
            total_ssim += m["ssim"] * n
            total_uiqm += m["uiqm"] * n
            total_uciqe += m["uciqe"] * n
            total_n += n
            out_c = out.clamp(0.0, 1.0)
            for i in range(out_c.size(0)):
                img = out_c[i].cpu().permute(1, 2, 0).numpy()
                img = (img * 255).clip(0, 255).astype("uint8")
                from PIL import Image
                Image.fromarray(img).save(out_dir / f"enhanced_{idx:04d}.png")
                idx += 1

    psnr_mean = total_psnr / max(total_n, 1)
    ssim_mean = total_ssim / max(total_n, 1)
    uiqm_mean = total_uiqm / max(total_n, 1)
    uciqe_mean = total_uciqe / max(total_n, 1)

    print(HEADER + "=== Evaluation Report ===" + Style.RESET_ALL)
    print(CONTENT + f"PSNR (dB):  {psnr_mean:.4f}" + Style.RESET_ALL)
    print(CONTENT + f"SSIM:       {ssim_mean:.4f}" + Style.RESET_ALL)
    print(CONTENT + f"UIQM:       {uiqm_mean:.4f}" + Style.RESET_ALL)
    print(CONTENT + f"UCIQE:      {uciqe_mean:.4f}" + Style.RESET_ALL)
    print(CONTENT + f"Enhanced images saved to: {out_dir.absolute()}" + Style.RESET_ALL)
    print(HEADER + "=========================" + Style.RESET_ALL)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
