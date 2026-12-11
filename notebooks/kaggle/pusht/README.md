# Push-T 10k Kaggle Benchmark

Notebook: [`pusht_10k_benchmark.ipynb`](pusht_10k_benchmark.ipynb)

## Dataset
- **Train & Val:** [`Hanifanrn/pusht-10k`](https://huggingface.co/datasets/Hanifanrn/pusht-10k) (`pusht_expert_train.h5.zst` 7.23 GiB compressed / 18.29 GiB raw, 10,000 episodes with `block_ori`; `pusht_expert_val.h5` 15.5 MiB)
- **Eval Tasks:** `eval_trajs/pusht/goal_offset_75_val.pt` from [`jepa-world-models/h-jepa`](https://huggingface.co/datasets/jepa-world-models/h-jepa)

## Kaggle Setup
1. Push your branch to `https://github.com/hanriman/H-JEPA.git` (or attach the repo as a Kaggle Dataset and set `LOCAL_REPO_OVERRIDE`).
2. Import `pusht_10k_benchmark.ipynb` into Kaggle.
3. Under **Settings**:
   - **Accelerator:** GPU T4 x2 (or P100)
   - **Internet:** On
4. Adjust the top configuration cell as needed:
   - **Smoke test:** `VARIANTS = ["baseline", "ln_sadl"]`, `MAX_EPOCHS = 1`, `EVAL_EPISODES = 10`
   - **Parallel sessions (12h limit):** Run one variant per Kaggle notebook copy (e.g. `VARIANTS = ["baseline"]`, `["ln"]`, `["sadl"]`, `["ln_sadl"]`) with `MAX_EPOCHS = 5`, then collect the saved `/kaggle/working/ckpts/pusht_10k/` outputs to aggregate with `summarize_fourroom_benchmark.py --env pusht_10k`.

## Disk, Speed & Precision Notes
- Kaggle dependencies install via `uv pip install --system` for fast startup.
- Datasets stream directly into `/tmp/hjepa_data` (avoiding `/kaggle/working`'s 20 GiB quota); `/tmp/hjepa_data/ckpts` is symlinked to `/kaggle/working/ckpts`.
- Precision auto-selects `16-mixed` on T4/P100 and `bf16-mixed` on Ampere+/Hopper GPUs (`L4`+ also auto-enables `torch.compile(mode="default")` and fused Triton `SIGReg`).
- `SDL_VIDEODRIVER=dummy` is set automatically for headless pygame rendering.

## Local Testing (`uv`)
```bash
uv run --python 3.11 pytest h_jepa/tests/test_benchmark_components.py -v
```
