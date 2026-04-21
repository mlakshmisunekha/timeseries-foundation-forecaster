"""
anomaly.py
Flags historical data points that fall outside the model's predicted
confidence band — using z-score against the forecast distribution.
"""

from dataclasses import dataclass
import numpy as np
from forecaster import Forecaster

Z_THRESHOLD = 2.5    # flag if |z| > 2.5


@dataclass
class Anomaly:
    index: int
    date: str | None
    actual: float
    predicted: float
    lower_95: float
    upper_95: float
    z_score: float


def detect_anomalies(
    series: list[float],
    forecaster: Forecaster,
    context_len: int = 64,
    dates: list[str] = None,
) -> list[dict]:
    """
    Slide a context window through the series and flag points where
    the actual value is a statistical outlier vs the model's prediction.
    """
    anomalies = []

    for i in range(context_len, len(series)):
        context = series[max(0, i - context_len): i]
        result = forecaster.forecast(context, horizon=1)

        actual = series[i]
        predicted = result.predicted[0]
        lower = result.lower_95[0]
        upper = result.upper_95[0]

        # Estimate std from 95% interval (assuming ~normal)
        std_est = (upper - lower) / (2 * 1.96) + 1e-8
        z = (actual - predicted) / std_est

        if abs(z) > Z_THRESHOLD:
            anomalies.append(Anomaly(
                index=i,
                date=dates[i] if dates else None,
                actual=round(actual, 4),
                predicted=round(predicted, 4),
                lower_95=round(lower, 4),
                upper_95=round(upper, 4),
                z_score=round(z, 3),
            ).__dict__)

    return anomalies
