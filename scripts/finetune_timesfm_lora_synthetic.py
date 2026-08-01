#!/usr/bin/env python3
"""LoRA fine-tuning TimesFM 2.5 on synthetic parametric families.

This follows the public google-research/timesfm fine-tuning pattern:
Hugging Face Transformers checkpoint + PEFT LoRA adapters.

It creates four synthetic time series for each family. Members 0, 1, and 2 are
used as informer/fine-tuning series. Member 3 is held out for evaluation.
Evaluation compares base TimesFM zero-shot forecasts against the LoRA-adapted
model at multiple cutoffs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)

FAMILIES = ["exponential_decay", "log_decay", "weibull_peak_decay"]


@dataclass(frozen=True)
class ExperimentConfig:
    length: int = 2000
    series_per_family: int = 4
    test_member: int = 3
    seed: int = 101


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_dtype(device: str) -> torch.dtype:
    return torch.bfloat16 if device == "cuda" else torch.float32


def generate_family_member_series(
    family: str,
    member: int,
    config: ExperimentConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed + 97 * member + 1003 * FAMILIES.index(family))
    t = np.arange(config.length, dtype=float)
    x = t / (config.length - 1)

    amplitude = rng.normal(1.0, 0.08)
    floor = rng.uniform(0.035, 0.075)
    phase = rng.uniform(-0.15, 0.15)

    if family == "exponential_decay":
        rate = rng.normal(5.0, 0.45)
        signal = -3.0 * amplitude * np.exp(-rate * x) - floor
    elif family == "log_decay":
        rate = rng.normal(35.0, 3.0)
        signal = -3.0 * amplitude / np.log1p(1.0 + rate * x) - floor
    elif family == "weibull_peak_decay":
        shape = rng.normal(1.8, 0.12)
        scale = rng.normal(0.23, 0.018)
        signal = (
            -(8.5 * amplitude / shape)
            * ((x + 1e-4) / scale) ** (shape - 1.0)
            * np.exp(-((x + 1e-4) / scale) ** shape)
            - floor
        )
    else:
        raise ValueError(f"Unknown family: {family}")

    noise_scale = max(0.015, 0.035 * np.std(signal))
    noise = rng.normal(0.0, noise_scale, size=config.length)
    local_wiggle = (
        0.025 * np.sin(2 * np.pi * (t + 17 * phase) / 67.0)
        + 0.012 * np.sin(2 * np.pi * (t + 31 * phase) / 211.0)
    )
    y = np.minimum(signal + noise + local_wiggle, -1e-3).astype(np.float32)

    return pd.DataFrame(
        {
            "family": family,
            "member": member,
            "role": "test" if member == config.test_member else "informer",
            "t": t.astype(int),
            "y": y,
            "signal": signal.astype(np.float32),
        }
    )


def generate_dataset(config: ExperimentConfig) -> pd.DataFrame:
    return pd.concat(
        [
            generate_family_member_series(family, member, config)
            for family in FAMILIES
            for member in range(config.series_per_family)
        ],
        ignore_index=True,
    )


class RandomWindowDataset(Dataset):
    def __init__(
        self,
        series: list[np.ndarray],
        context_len: int,
        horizon_len: int,
        num_samples: int,
        seed: int,
    ) -> None:
        self.series = series
        self.context_len = context_len
        self.horizon_len = horizon_len
        self.samples: list[tuple[int, int]] = []

        rng = np.random.default_rng(seed)
        min_len = context_len + horizon_len
        valid = [i for i, values in enumerate(series) if len(values) >= min_len]
        if not valid:
            raise ValueError(f"No series has at least {min_len} points")

        for _ in range(num_samples):
            series_idx = int(rng.choice(valid))
            values = series[series_idx]
            start = int(rng.integers(0, len(values) - min_len + 1))
            self.samples.append((series_idx, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        series_idx, start = self.samples[index]
        values = self.series[series_idx]
        context_end = start + self.context_len
        target_end = context_end + self.horizon_len
        context = torch.tensor(values[start:context_end], dtype=torch.float32)
        target = torch.tensor(values[context_end:target_end], dtype=torch.float32)
        return context, target


def prepare_informer_series(df: pd.DataFrame) -> list[np.ndarray]:
    informer = df[df["role"] == "informer"]
    return [
        group.sort_values("t")["y"].to_numpy(dtype=np.float32)
        for _, group in informer.groupby(["family", "member"], sort=False)
    ]


def train_lora(args: argparse.Namespace, train_df: pd.DataFrame) -> Path:
    from peft import LoraConfig, get_peft_model
    from transformers import TimesFm2_5ModelForPrediction

    device = choose_device()
    dtype = model_dtype(device)
    LOGGER.info("Using device=%s dtype=%s", device, dtype)
    LOGGER.info("Loading %s", args.model_id)

    model = TimesFm2_5ModelForPrediction.from_pretrained(args.model_id, torch_dtype=dtype)
    model.to(device)

    context_len = min(args.context_len, int(model.config.context_length))
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules="all-linear",
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    series = prepare_informer_series(train_df)
    train_ds = RandomWindowDataset(
        series=series,
        context_len=context_len,
        horizon_len=args.horizon_len,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader))

    best_loss = float("inf")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for context, target in loader:
            context = context.to(device)
            target = target.to(device)
            outputs = model(
                past_values=context,
                future_values=target,
                forecast_context_len=context_len,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            losses.append(float(loss.item()))

        epoch_loss = float(np.mean(losses))
        LOGGER.info("epoch %d/%d train_loss=%.6f", epoch, args.epochs, epoch_loss)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            model.save_pretrained(output_dir)
            LOGGER.info("saved adapter to %s", output_dir)

    return output_dir


def recursive_forecast(model, history: np.ndarray, horizon: int, chunk_size: int, device: str) -> np.ndarray:
    generated: list[np.ndarray] = []
    context = np.asarray(history, dtype=np.float32)
    remaining = horizon

    while remaining > 0:
        step = min(chunk_size, remaining)
        input_tensor = torch.tensor(context, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            output = model(past_values=input_tensor)
        forecast = output.mean_predictions[0, :step].float().cpu().numpy()
        generated.append(forecast)
        context = np.concatenate([context, forecast.astype(np.float32)])
        remaining -= step

    return np.concatenate(generated)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def shape_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": rmse(actual, predicted),
        "corr": float(np.corrcoef(actual, predicted)[0, 1]),
        "direction_accuracy": float(np.mean(np.sign(np.diff(actual)) == np.sign(np.diff(predicted)))),
        "peak_index_error": float(abs(int(np.argmin(actual)) - int(np.argmin(predicted)))),
    }


def evaluate(args: argparse.Namespace, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from peft import PeftModel
    from transformers import TimesFm2_5ModelForPrediction

    device = choose_device()
    dtype = model_dtype(device)
    LOGGER.info("Evaluating on device=%s dtype=%s", device, dtype)

    LOGGER.info("Loading base model")
    base_model = TimesFm2_5ModelForPrediction.from_pretrained(args.model_id, torch_dtype=dtype)
    base_model.to(device)
    base_model.eval()

    LOGGER.info("Loading LoRA adapter from %s", args.output_dir)
    lora_base = TimesFm2_5ModelForPrediction.from_pretrained(args.model_id, torch_dtype=dtype)
    lora_base.to(device)
    ft_model = PeftModel.from_pretrained(lora_base, args.output_dir)
    ft_model.to(device)
    ft_model.eval()

    metrics: list[dict[str, float | int | str]] = []
    forecast_rows: list[pd.DataFrame] = []

    for family in FAMILIES:
        test = data[(data["family"] == family) & (data["role"] == "test")].sort_values("t")
        values = test["y"].to_numpy(dtype=np.float32)
        for cutoff in args.cutoffs:
            if cutoff >= len(values):
                continue
            actual = values[cutoff:]
            zero_shot = recursive_forecast(base_model, values[:cutoff], len(actual), args.horizon_len, device)
            lora = recursive_forecast(ft_model, values[:cutoff], len(actual), args.horizon_len, device)

            for method, prediction in [("zero_shot", zero_shot), ("lora", lora)]:
                row: dict[str, float | int | str] = {
                    "family": family,
                    "cutoff": int(cutoff),
                    "method": method,
                    "horizon": int(len(actual)),
                }
                row.update(shape_metrics(actual, prediction))
                metrics.append(row)

            forecast_rows.append(
                pd.DataFrame(
                    {
                        "family": family,
                        "cutoff": cutoff,
                        "t": np.arange(cutoff, len(values)),
                        "actual": actual,
                        "zero_shot": zero_shot,
                        "lora": lora,
                    }
                )
            )

    metrics_df = pd.DataFrame(metrics)
    forecasts_df = pd.concat(forecast_rows, ignore_index=True)
    return metrics_df, forecasts_df


def parse_cutoffs(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune TimesFM 2.5 with LoRA on synthetic parametric families")
    parser.add_argument("--model_id", default="google/timesfm-2.5-200m-transformers")
    parser.add_argument("--output_dir", default="outputs/timesfm2_5-synthetic-lora")
    parser.add_argument("--results_dir", default="outputs/lora_synthetic_results")
    parser.add_argument("--context_len", type=int, default=512)
    parser.add_argument("--horizon_len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--num_samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--length", type=int, default=2000)
    parser.add_argument("--cutoffs", type=parse_cutoffs, default=parse_cutoffs("20,50,100,200,500,1000,1500"))
    parser.add_argument("--eval_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(length=args.length, seed=args.seed)
    data = generate_dataset(config)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(results_dir / "synthetic_lora_series.csv", index=False)
    (results_dir / "config.json").write_text(json.dumps({**vars(args), "experiment": asdict(config)}, indent=2))

    if not args.eval_only:
        train_lora(args, data)

    if Path(args.output_dir).is_dir():
        metrics, forecasts = evaluate(args, data)
        metrics.to_csv(results_dir / "metrics.csv", index=False)
        forecasts.to_csv(results_dir / "forecasts.csv", index=False)

        comparison = metrics.pivot_table(
            index=["family", "cutoff"], columns="method", values="RMSE"
        ).reset_index()
        comparison["rmse_improvement_pct"] = (comparison["zero_shot"] - comparison["lora"]) / comparison["zero_shot"] * 100
        comparison.to_csv(results_dir / "rmse_comparison.csv", index=False)
        LOGGER.info("Wrote results to %s", results_dir)
        LOGGER.info("\n%s", comparison.to_string(index=False))
    else:
        LOGGER.warning("Adapter directory %s was not found; skipping evaluation", args.output_dir)


if __name__ == "__main__":
    main()
