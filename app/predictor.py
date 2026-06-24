import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat
from torchvision import transforms
from torchvision.models import efficientnet_b0


class LungCancerClassifier(nn.Module):
    """EfficientNet-B0 classifier for IQ-OTH/NCCD CT-scan lung classes."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.4):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features(x)
        pooled = self.backbone.avgpool(features)
        return torch.flatten(pooled, 1)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _, __, output):
        self.activations = output.detach()

    def _save_grad(self, _, __, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1).squeeze())
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


class LungCancerPredictor:
    _instance = None

    @classmethod
    def get_instance(cls, model_path: str) -> "LungCancerPredictor":
        if cls._instance is None:
            cls._instance = cls(model_path)
        return cls._instance

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. Train it with: python train_model.py"
            )

        self.device = torch.device("cpu")
        ckpt = torch.load(model_path, map_location=self.device)

        self.class_names = ckpt.get("class_names", ["Benign", "Malignant", "Normal"])
        self.num_classes = int(ckpt.get("num_classes", len(self.class_names)))
        self.img_size = int(ckpt.get("img_size", 224))
        self.mean = ckpt.get("imagenet_mean", [0.485, 0.456, 0.406])
        self.std = ckpt.get("imagenet_std", [0.229, 0.224, 0.225])
        self.ood_distance_threshold = ckpt.get("ood_distance_threshold")
        self.feature_centroids = ckpt.get("feature_centroids")
        if isinstance(self.feature_centroids, dict):
            self.feature_centroids = {
                k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
                for k, v in self.feature_centroids.items()
            }

        self.model = LungCancerClassifier(num_classes=self.num_classes)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()
        self.gradcam = GradCAM(self.model, self.model.backbone.features[-1])

        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

    @staticmethod
    def _jet(x: np.ndarray) -> np.ndarray:
        pts = [0.0, 0.125, 0.375, 0.625, 0.875, 1.0]
        r = np.interp(x, pts, [0.0, 0.0, 0.0, 1.0, 1.0, 0.5])
        g = np.interp(x, pts, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        b = np.interp(x, pts, [0.5, 1.0, 1.0, 0.0, 0.0, 0.0])
        return np.stack([r, g, b], axis=-1)

    @staticmethod
    def _save_rgb(arr: np.ndarray, path: str) -> None:
        arr = np.clip(arr, 0, 1)
        Image.fromarray((arr * 255).astype(np.uint8)).save(path)

    def _basic_ct_validation(self, image: Image.Image) -> tuple[bool, str, dict[str, float]]:
        """Reject obvious non-CT / unknown photos before classification.

        The IQ-OTH/NCCD images are CT-like grayscale medical scans. This gate is intentionally
        conservative: it catches normal camera photos, screenshots, drawings, and very noisy or
        very small files. The trained centroid gate below adds dataset-specific rejection.
        """
        w, h = image.size
        rgb = image.convert("RGB").resize((224, 224))
        arr = np.asarray(rgb).astype(np.float32)
        gray = np.asarray(rgb.convert("L")).astype(np.float32)

        channel_diff = np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])) / 2.0
        std = float(np.std(gray))
        dark_ratio = float(np.mean(gray < 12))
        bright_ratio = float(np.mean(gray > 245))
        edge_energy = float(np.mean(np.asarray(rgb.convert("L").filter(ImageFilter.FIND_EDGES))))
        metrics = {
            "channel_diff": round(float(channel_diff), 3),
            "intensity_std": round(std, 3),
            "dark_ratio": round(dark_ratio, 3),
            "bright_ratio": round(bright_ratio, 3),
            "edge_energy": round(edge_energy, 3),
        }

        if min(w, h) < 64:
            return False, "Image is too small for CT-scan analysis.", metrics
        if std < 8:
            return False, "Image has too little medical texture/detail.", metrics
        if channel_diff > 18:
            return False, "Uploaded file does not look like a grayscale lung CT image.", metrics
        if bright_ratio > 0.55:
            return False, "Uploaded file looks like a document/screenshot, not a lung CT image.", metrics
        if edge_energy > 42 and dark_ratio < 0.08:
            return False, "Uploaded photo pattern is outside the trained CT dataset.", metrics
        return True, "Accepted by CT pre-check.", metrics

    def _embedding_distance(self, tensor: torch.Tensor, pred_class: str) -> float | None:
        if not self.feature_centroids:
            return None
        with torch.no_grad():
            emb = F.normalize(self.model.embedding(tensor), dim=1)[0]
        distances = []
        for centroid in self.feature_centroids.values():
            centroid = F.normalize(centroid.flatten(), dim=0)
            distances.append(float(torch.norm(emb - centroid).cpu()))
        return min(distances) if distances else None

    @staticmethod
    def _entropy(probs: np.ndarray) -> float:
        return float(-(probs * np.log(probs + 1e-9)).sum() / math.log(len(probs)))

    def _make_explainability_images(self, image: Image.Image, cam: np.ndarray, save_dir: str, base_name: str) -> dict[str, str]:
        rgb = image.convert("RGB").resize((self.img_size, self.img_size))
        gray = rgb.convert("L")
        orig_np = np.asarray(rgb).astype(np.float32) / 255.0

        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((self.img_size, self.img_size))
        cam_np = np.asarray(cam_img).astype(np.float32) / 255.0
        heatmap = self._jet(cam_np)
        overlay = np.clip(0.52 * orig_np + 0.48 * heatmap, 0, 1)

        # Doctor-friendly derived views (not new modalities, just transformations of uploaded CT)
        lung_window = ImageOps.autocontrast(gray, cutoff=1)
        lung_window = ImageEnhance.Contrast(lung_window).enhance(1.75)
        lung_window = ImageEnhance.Sharpness(lung_window).enhance(1.4).convert("RGB")

        pseudo = np.asarray(lung_window.convert("L")).astype(np.float32) / 255.0
        pseudo_histo = np.stack([
            np.clip(1.15 * pseudo + 0.18 * cam_np, 0, 1),
            np.clip(0.72 * pseudo + 0.15 * (1 - cam_np), 0, 1),
            np.clip(0.95 * (1 - pseudo) + 0.20 * cam_np, 0, 1),
        ], axis=-1)

        edges = np.asarray(lung_window.convert("L").filter(ImageFilter.FIND_EDGES)).astype(np.float32) / 255.0
        contour = orig_np.copy()
        contour[:, :, 0] = np.clip(contour[:, :, 0] + edges * 0.9 + (cam_np > 0.62) * 0.35, 0, 1)
        contour[:, :, 1] = np.clip(contour[:, :, 1] + edges * 0.25, 0, 1)
        contour[:, :, 2] = np.clip(contour[:, :, 2] * (1 - (cam_np > 0.62) * 0.25), 0, 1)

        names = {
            "heatmap_name": f"{base_name}_heatmap.png",
            "overlay_name": f"{base_name}_overlay.png",
            "lung_window_name": f"{base_name}_lung_window.png",
            "pseudo_histo_name": f"{base_name}_pseudo_histo.png",
            "edge_map_name": f"{base_name}_edge_map.png",
        }
        self._save_rgb(heatmap, os.path.join(save_dir, names["heatmap_name"]))
        self._save_rgb(overlay, os.path.join(save_dir, names["overlay_name"]))
        lung_window.save(os.path.join(save_dir, names["lung_window_name"]))
        self._save_rgb(pseudo_histo, os.path.join(save_dir, names["pseudo_histo_name"]))
        self._save_rgb(contour, os.path.join(save_dir, names["edge_map_name"]))
        return names

    def predict(self, image: Image.Image, save_dir: str, base_name: str) -> dict[str, Any]:
        if image.mode != "RGB":
            image = image.convert("RGB")

        ok, reason, metrics = self._basic_ct_validation(image)
        if not ok:
            return {
                "accepted": False,
                "unknown": True,
                "message": "Unknown image not accepted. Please upload a lung CT scan from the supported dataset type.",
                "rejection_reason": reason,
                "validation_metrics": metrics,
            }

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        entropy = self._entropy(probs)
        emb_distance = self._embedding_distance(tensor, pred_class)

        # Unknown-image rejection: confidence/entropy plus optional training-feature distance.
        unknown_reasons = []
        if confidence < 0.50:
            unknown_reasons.append("model confidence is below 50%")
        if entropy > 0.86:
            unknown_reasons.append("class probabilities are too uncertain")
        if emb_distance is not None and self.ood_distance_threshold is not None:
            if emb_distance > float(self.ood_distance_threshold):
                unknown_reasons.append("image features are far from the training CT dataset")

        if unknown_reasons:
            return {
                "accepted": False,
                "unknown": True,
                "message": "Unknown image not accepted. Please upload a valid lung CT scan similar to the IQ-OTH/NCCD dataset.",
                "rejection_reason": "; ".join(unknown_reasons),
                "validation_metrics": metrics,
                "confidence": round(confidence, 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(self.class_names, probs)},
            }

        cam = self.gradcam.generate(tensor, pred_idx)
        image_names = self._make_explainability_images(image, cam, save_dir, base_name)

        class_explanations = {
            "Benign": "The model found CT patterns more consistent with a benign/non-aggressive lung lesion in the training dataset.",
            "Malignant": "The model found CT patterns more consistent with malignant lung cancer cases in the training dataset. Urgent clinical review is recommended.",
            "Normal": "The model found CT patterns most similar to normal lung CT cases in the training dataset.",
        }
        return {
            "accepted": True,
            "unknown": False,
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.class_names, probs)},
            "is_cancer": pred_class == "Malignant",
            "is_abnormal": pred_class in {"Benign", "Malignant"},
            "explanation": class_explanations.get(pred_class, "Prediction generated from CT image features."),
            "xai_summary": "Grad-CAM red/yellow areas show the image regions that contributed most to the predicted class. Lung-window, pseudo-histology, and edge/contour panels are derived views of the same uploaded CT image for easier review; they are not replacement clinical modalities.",
            "validation_metrics": metrics,
            "embedding_distance": None if emb_distance is None else round(float(emb_distance), 4),
            **image_names,
        }
