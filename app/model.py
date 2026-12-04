import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app import config


class ColorizerModel:
    def __init__(self) -> None:
        self.model = None
        self.device = None
        self.input_size = config.INPUT_SIZE

    def load(self) -> None:
        repo = Path(config.DDCOLOR_REPO_PATH).resolve()
        if not repo.exists():
            raise FileNotFoundError(f"DDColor repo not found at {repo}. Clone it first.")
        sys.path.insert(0, str(repo))
        from basicsr.archs.ddcolor_arch import DDColor  # noqa: E402

        weights = Path(config.MODEL_PATH)
        if not weights.exists():
            raise FileNotFoundError(f"Weights not found at {weights}. See README.")

        if config.DEVICE == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.DEVICE)

        encoder = "convnext-t" if config.MODEL_SIZE == "tiny" else "convnext-l"
        
        net = DDColor(
            encoder_name=encoder,
            decoder_name="MultiScaleColorDecoder",
            input_size=[self.input_size, self.input_size],
            num_output_channels=2,
            last_norm="Spectral",
            do_normalize=False,
            num_queries=100,
            num_scales=3,
            dec_layers=9,
        ).to(self.device)

        state = torch.load(str(weights), map_location="cpu")
        net.load_state_dict(state["params"] if "params" in state else state, strict=False)
        net.eval()  # inference mode: disables dropout / uses running norm stats
        self.model = net

    @staticmethod
    def preprocess_lab(bgr_uint8: np.ndarray):
        img = bgr_uint8.astype(np.float32) / 255.0  # OpenCV float LAB needs 0..1 input
        orig_l = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, :1]  # full-resolution L, kept untouched

        small = cv2.resize(img, (config.INPUT_SIZE, config.INPUT_SIZE))  # model input size
        small_l = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)[:, :, :1]
        zeros = np.zeros_like(small_l)
        gray_lab = np.concatenate((small_l, zeros, zeros), axis=-1)  # a=b=0 -> neutral gray
        gray_rgb = cv2.cvtColor(gray_lab, cv2.COLOR_LAB2RGB)
        return orig_l, gray_rgb

    @torch.no_grad()
    def colorize(self, bgr_uint8: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        h, w = bgr_uint8.shape[:2]
        orig_l, gray_rgb = self.preprocess_lab(bgr_uint8)

        tensor = torch.from_numpy(gray_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
        pred_ab = self.model(tensor).cpu()  # shape (1, 2, 224, 224)

        # Upsample only the ab channels back to the original resolution.
        ab = F.interpolate(pred_ab, size=(h, w), mode="bilinear", align_corners=False)
        ab = ab[0].float().numpy().transpose(1, 2, 0)

        lab = np.concatenate((orig_l, ab), axis=-1)  # original L + predicted ab
        out_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return (np.clip(out_bgr, 0, 1) * 255.0).round().astype(np.uint8)
