"""
Ablation study: RGB only, RGB+Sonar (concat), RGB+Sonar (cross-attention).
Prints comparison table of PSNR, SSIM, UIQM, UCIQE.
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

FusionMode = str


def evaluate_mode(
    model: MultimodalEnhancementModel,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Run model on loader and return mean PSNR, SSIM, UIQM, UCIQE."""
    model.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    total_uiqm = 0.0
    total_uciqe = 0.0
    n = 0
    with torch.no_grad():
        for rgb, sonar, gt in loader:
            rgb, sonar = rgb.to(device), sonar.to(device)
            out = model(rgb, sonar)
            m = compute_batch_metrics(out, gt)
            b = rgb.size(0)
            total_psnr += m["psnr"] * b
            total_ssim += m["ssim"] * b
            total_uiqm += m["uiqm"] * b
            total_uciqe += m["uciqe"] * b
            n += b
    return {
        "psnr": total_psnr / max(n, 1),
        "ssim": total_ssim / max(n, 1),
        "uiqm": total_uiqm / max(n, 1),
        "uciqe": total_uciqe / max(n, 1),
    }


def main() -> None:
    cfg = get_default_config()
    set_seed(cfg.train.seed)
    device = get_device()

    test_ds = UnderwaterMultimodalDataset(
        rgb_dir=cfg.data.rgb_dir,
        sonar_dir=cfg.data.sonar_dir,
        gt_dir=cfg.data.gt_dir,
        image_size=cfg.data.image_size,
        mode="test",
        train_ratio=cfg.data.train_ratio,
    )
    loader = DataLoader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=0,
    )

    modes: list[tuple[FusionMode, str]] = [
        ("rgb_only", "RGB only"),
        ("concat", "RGB + Sonar (concat)"),
        ("cross_attention", "RGB + Sonar (cross-attention)"),
    ]
    results: list[dict] = []
    ckpt_dir = Path(cfg.train.save_dir)
    best_ckpt = ckpt_dir / "best_model.pth"
    last_ckpt = ckpt_dir / "last_model.pth"
    ckpt = best_ckpt if best_ckpt.exists() else last_ckpt

    print(HEADER + "=== Ablation Study: Fusion Modes ===" + Style.RESET_ALL)
    print(CONTENT + f"Test samples: {len(test_ds)}" + Style.RESET_ALL)
    print(HEADER + "=====================================" + Style.RESET_ALL)

    for fusion_mode, label in modes:
        model = MultimodalEnhancementModel(
            vit_model=cfg.model.vit_model,
            vit_embed_dim=cfg.model.vit_embed_dim,
            patch_size=cfg.model.patch_size,
            sonar_channels=tuple(cfg.model.sonar_channels),
            fusion_heads=cfg.model.fusion_heads,
            fusion_mlp_ratio=cfg.model.fusion_mlp_ratio,
            fusion_dropout=cfg.model.fusion_dropout,
            decoder_channels=tuple(cfg.model.decoder_channels),
            fusion_mode=fusion_mode,
        )
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu")
            model.load_state_dict(state["model_state_dict"], strict=False)
        model = model.to(device)
        m = evaluate_mode(model, loader, device)
        results.append({"mode": label, **m})
        print(CONTENT + f"  {label}: PSNR={m['psnr']:.2f} SSIM={m['ssim']:.4f} UIQM={m['uiqm']:.4f} UCIQE={m['uciqe']:.4f}" + Style.RESET_ALL)

    print(HEADER + "--- Comparison Table ---" + Style.RESET_ALL)
    print(CONTENT + f"{'Mode':<35} {'PSNR':>8} {'SSIM':>8} {'UIQM':>8} {'UCIQE':>8}" + Style.RESET_ALL)
    print(CONTENT + "-" * 70 + Style.RESET_ALL)
    for r in results:
        print(CONTENT + f"{r['mode']:<35} {r['psnr']:>8.2f} {r['ssim']:>8.4f} {r['uiqm']:>8.4f} {r['uciqe']:>8.4f}" + Style.RESET_ALL)
    print(HEADER + "=========================" + Style.RESET_ALL)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
