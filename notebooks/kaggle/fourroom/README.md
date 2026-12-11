# FourRoom Mini Kaggle Benchmark

Notebook: [`fourroom_mini_benchmark.ipynb`](fourroom_mini_benchmark.ipynb)

## Dataset
- **Train & Val:** Official [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa) HDF5 splits (`fourroom_tp35_d1.h5`, 4.06 GB + `fourroom_tp35_d1_val.h5`, 0.16 GB), deterministically subsampled to `TOTAL_TRANSITIONS = 100_000` (and `10_000` val) via H-JEPA's built-in `build_hdf5_dataset`.
- **Eval Tasks:** `eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt` downloaded from Hugging Face, plus fast on-the-fly generation of `_d3.pt` (~10s, no dataset needed) for 3-distractor OOD evaluation.

## Kaggle Setup
1. Push your branch to `https://github.com/hanriman/H-JEPA.git` (or attach the repo as a Kaggle Dataset and set `LOCAL_REPO_OVERRIDE`).
2. Import `fourroom_mini_benchmark.ipynb` into Kaggle.
3. Under **Settings**:
   - **Accelerator:** GPU T4 x2 (or P100)
   - **Internet:** On
4. Adjust the top configuration cell as needed:
   - **Smoke test:** `VARIANTS = ["baseline", "ln_sadl"]`, `MAX_EPOCHS = 2`, `EVAL_EPISODES = 10`
   - **Full 2×2 mini run:** `VARIANTS = ["baseline", "ln", "sadl", "ln_sadl"]`, `TOTAL_TRANSITIONS = 100_000`, `MAX_EPOCHS = 15`, `EVAL_EPISODES = 50`
   - **Scale up to full FourRoom:** Set `TOTAL_TRANSITIONS = 1_000_000`, `MAX_EPOCHS = 7`.

## Evaluated OOD Shifts
- `ood_dark_bg`: Darkened white floor (`target_rgb=[0.5, 0.5, 0.5]`, live observations only; goal stays in-domain)
- `ood_tint_bg`: Cool-tinted floor (`target_rgb=[0.6, 0.68, 0.78]`, live observations only)
- `ood_brightness`: Global 0.70× luminance scaling
- `ood_d3`: 3 active distractors at test time (models trained on 1 distractor)

## Notes (`uv` & Speed)
- Kaggle dependencies install via `uv pip install --system`.
- `L4`/Ampere+ GPUs automatically use `bf16-mixed`, `torch.compile(mode="default")`, fused CUDA `AdamW`, and the fused Triton `SIGReg` kernel.
- Run local unit tests with: `uv run --python 3.11 pytest h_jepa/tests/test_benchmark_components.py -v`
