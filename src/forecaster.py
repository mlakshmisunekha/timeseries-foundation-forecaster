"""
forecaster.py
Wraps Chronos pipeline with confidence interval sampling
and multi-series support.
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from chronos import ChronosPipeline

logger = logging.getLogger(__name__)

N_SAMPLES = 100   # Monte Carlo samples for confidence intervals


@dataclass
class ForecastResult:
    predicted: list[float]
    lower_80: list[float]
    upper_80: list[float]
    lower_95: list[float]
    upper_95: list[float]
    horizon: int

    def to_dict(self, dates: list[str] = None) -> list[dict]:
        rows = []
        for i in range(self.horizon):
            row = {
                "predicted": round(self.predicted[i], 4),
                "lower_80": round(self.lower_80[i], 4),
                "upper_80": round(self.upper_80[i], 4),
                "lower_95": round(self.lower_95[i], 4),
                "upper_95": round(self.upper_95[i], 4),
            }
            if dates:
                row["date"] = dates[i]
            rows.append(row)
        return rows


class Forecaster:
    def __init__(self, model_path: str, device: str = "cpu"):
        logger.info("Loading Chronos from %s", model_path)
        self._pipeline = ChronosPipeline.from_pretrained(
            model_path,
            device_map=device,
            torch_dtype=torch.float32,
        )
        logger.info("Chronos loaded.")

    def forecast(self, context: list[float], horizon: int = 14) -> ForecastResult:
        """
        Generate probabilistic forecast from a context window.
        Returns median + 80/95% prediction intervals.
        """
        ctx_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            samples = self._pipeline.predict(
                context=ctx_tensor,
                prediction_length=horizon,
                num_samples=N_SAMPLES,
            )  # shape: (1, N_SAMPLES, horizon)

        samples_np = samples[0].numpy()  # (N_SAMPLES, horizon)

        predicted  = np.median(samples_np, axis=0).tolist()
        lower_80   = np.percentile(samples_np, 10, axis=0).tolist()
        upper_80   = np.percentile(samples_np, 90, axis=0).tolist()
        lower_95   = np.percentile(samples_np,  2.5, axis=0).tolist()
        upper_95   = np.percentile(samples_np, 97.5, axis=0).tolist()

        return ForecastResult(
            predicted=predicted,
            lower_80=lower_80,
            upper_80=upper_80,
            lower_95=lower_95,
            upper_95=upper_95,
            horizon=horizon,
        )
