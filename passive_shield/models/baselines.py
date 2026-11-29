from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class RFFeatureSVM:
    name = "RFFeatureSVM"
    input_type = "features"

    def __init__(self, C: float = 6.0, random_state: int = 42) -> None:
        base_svc = SVC(
            C=C,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=random_state,
        )
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", CalibratedClassifierCV(base_svc, cv=3, ensemble=False)),
            ]
        )

    def support_vector_count(self) -> int:
        cal = self.pipeline.named_steps["svm"]
        if hasattr(cal, "calibrated_classifiers_") and cal.calibrated_classifiers_:
            return int(cal.calibrated_classifiers_[0].estimator.support_vectors_.size)
        return 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RFFeatureSVM":
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X).astype(np.int64)

    def ood_score(self, X: np.ndarray) -> np.ndarray:
        return (1.0 - np.max(self.predict_proba(X), axis=1)).astype(np.float32)


class ConvAutoencoderDetector(nn.Module):
    name = "ConvAutoencoder"
    input_type = "iq"

    def __init__(self, num_classes: int = 6, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Conv1d(24, 48, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, latent_dim, kernel_size=3, stride=4, padding=1),
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=4, stride=4),
            nn.GELU(),
            nn.ConvTranspose1d(64, 48, kernel_size=4, stride=4),
            nn.GELU(),
            nn.ConvTranspose1d(48, 24, kernel_size=4, stride=4),
            nn.GELU(),
            nn.ConvTranspose1d(24, 2, kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward_with_recon(self, iq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(iq)
        recon = self.decoder(z)
        feat = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=-1)
        return self.classifier(feat), recon

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_recon(iq)
        return logits


class CNN_GRU_Baseline(nn.Module):
    name = "CNN_GRU_Baseline"
    input_type = "iq"

    def __init__(self, num_classes: int = 6, hidden_size: int = 96, embed_dim: int = 96) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 96, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=96,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.embed_proj = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(embed_dim, num_classes),
        )

    def extract_embedding(self, iq: torch.Tensor, spec: torch.Tensor | None = None) -> torch.Tensor:
        x = self.stem(iq).transpose(1, 2)
        if x.is_cuda:
            with torch.backends.cudnn.flags(enabled=False):
                out, _ = self.gru(x)
        else:
            out, _ = self.gru(x)
        return self.embed_proj(out.mean(dim=1))

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embedding(iq))
