# TimesFM Notebook

This repo now includes a first learning notebook for univariate forecasting with Google's TimesFM:

- [notebooks/timesfm_univariate_forecasting.ipynb](/Users/juanparrado/Documents/New%20project/notebooks/timesfm_univariate_forecasting.ipynb)

The notebook:

- downloads a public monthly airline passengers dataset into `data/airline-passengers.csv`
- downloads the TimesFM checkpoint from Hugging Face on first model load
- compares TimesFM 2.5 zero-shot forecasts against exponential smoothing
- repeats TimesFM with a shorter and longer context window to make context length effects easy to inspect

## Setup

Create a Python 3.11+ environment and install the notebook dependencies:

```bash
python -m pip install -r requirements-timesfm.txt
```

Then start Jupyter from the repository root:

```bash
jupyter lab
```

Open the notebook above and run the cells in order. The first TimesFM model load can take time because Hugging Face needs to download `google/timesfm-2.5-200m-pytorch`.

If your notebook kernel shows an IPython `ContextVar` traceback during download, rerun from the top after keeping `HF_HUB_DISABLE_PROGRESS_BARS=1` set in the setup cell. This disables the widget progress display; it does not disable the model download.

## Notes

The TimesFM project identifies TimesFM 2.5 as the latest model line as of July 2026. Older 2.0 checkpoints such as `google/timesfm-2.0-500m-pytorch` use a different API and are archived by the upstream project.

## LoRA Fine-Tuning

The repo includes a script for LoRA fine-tuning on the synthetic parametric families:

```bash
python scripts/finetune_timesfm_lora_synthetic.py \
  --epochs 3 \
  --num_samples 512 \
  --batch_size 8 \
  --context_len 512 \
  --horizon_len 128
```

The script uses the Hugging Face Transformers checkpoint `google/timesfm-2.5-200m-transformers` plus PEFT LoRA adapters. It trains on the three informer series per family and evaluates the held-out fourth series against the base zero-shot model. Outputs are written to `outputs/lora_synthetic_results/` and can be loaded by the final notebook section.

Start with the small defaults above. CUDA is preferred; CPU and Apple Silicon can be slow for this model.
