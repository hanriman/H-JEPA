#!/usr/bin/env bash
# End-to-end FourRoom Mini 2x2 benchmark:
#   (BatchNorm1d vs Hidden-Layer LayerNorm) x (SIGReg vs SIGReg + SADL)
# Evaluates in-domain planning, OOD visual shifts (dark_bg, tint_bg, brightness),
# OOD distractor count (d3), representation effective rank, and stability.
#
# Run from h_jepa/:
#   export HJEPA_HOME=/path/to/data
#   COLLECT_DATA=1 SEEDS="42 43 44" scripts/run_fourroom_benchmark.sh
#
# Quick 1-seed smoke test:
#   COLLECT_DATA=1 SEEDS=42 EXTRA_TRAIN_ARGS="trainer.max_epochs=2" \
#     EXTRA_EVAL_ARGS="eval.num_eval=10" scripts/run_fourroom_benchmark.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HJEPA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${HJEPA_DIR}/.." && pwd)"

: "${HJEPA_HOME:?Set HJEPA_HOME to your data/checkpoint root (e.g., export HJEPA_HOME=~/hjepa_data)}"

SEEDS="${SEEDS:-42 43 44}"
VARIANTS="${VARIANTS:-baseline ln sadl ln_sadl}"
OOD_SUITES="${OOD_SUITES:-ood_dark_bg ood_tint_bg ood_brightness ood_d3}"
COLLECT_DATA="${COLLECT_DATA:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
EXTRA_EVAL_ARGS="${EXTRA_EVAL_ARGS:-}"

cd "${HJEPA_DIR}"

if [[ "${COLLECT_DATA}" == "1" ]]; then
    echo "=== Step 1: Preparing FourRoom dataset (HF fourroom_tp35_d1) & eval tasks ==="
    if [[ ! -f "${HJEPA_HOME}/fourroom_tp35_d1.h5" || ! -f "${HJEPA_HOME}/fourroom_tp35_d1_val.h5" ]]; then
        hf download jepa-world-models/h-jepa --repo-type dataset --local-dir "${HJEPA_HOME}" \
            --include "fourroom_tp35_d1.h5" --include "fourroom_tp35_d1_val.h5"
    else
        echo "Found existing ${HJEPA_HOME}/fourroom_tp35_d1{,_val}.h5, skipping."
    fi

    if [[ ! -f "${HJEPA_DIR}/assets/eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt" ]]; then
        python scripts/generate_fourroom_eval_tasks.py \
            --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml \
            --output-dir assets/eval_trajs/fourroom \
            --output-stem fourroom_tp35 \
            --cross-n-rooms 2 \
            --max-steps 75 \
            --num-episodes 50
    else
        echo "Found existing FourRoom eval tasks under assets/eval_trajs/fourroom/, skipping."
    fi
fi

if [[ "${SKIP_TRAIN}" != "1" ]]; then
    echo "=== Step 2: Training 2x2 ablation matrix (${VARIANTS}) x seeds (${SEEDS}) ==="
    for variant in ${VARIANTS}; do
        cfg_name="fourroom_mini_hjepa_l2_${variant}"
        for seed in ${SEEDS}; do
            echo "--- Training ${cfg_name} (seed=${seed}) ---"
            # shellcheck disable=SC2086
            python main_hjepa.py --config-name "${cfg_name}" seed="${seed}" ${EXTRA_TRAIN_ARGS}
        done
    done
fi

if [[ "${SKIP_EVAL}" != "1" ]]; then
    echo "=== Step 3: Evaluating in-domain + OOD suites (${OOD_SUITES}) ==="
    for variant in ${VARIANTS}; do
        model_name="fourroom_mini_hjepa_l2_${variant}"
        for seed in ${SEEDS}; do
            ckpt="${HJEPA_HOME}/ckpts/fourroom_mini/${model_name}/seed${seed}/${model_name}_object.ckpt"
            if [[ ! -f "${ckpt}" ]]; then
                echo "WARNING: checkpoint missing, skipping eval: ${ckpt}"
                continue
            fi

            echo "--- Eval ID: ${model_name} (seed=${seed}) ---"
            # shellcheck disable=SC2086
            python eval.py --config-name fourroom_mini_l2 \
                seed="${seed}" \
                output.dir=eval_id \
                policy="${ckpt}" \
                ${EXTRA_EVAL_ARGS}

            for suite in ${OOD_SUITES}; do
                echo "--- Eval ${suite}: ${model_name} (seed=${seed}) ---"
                # shellcheck disable=SC2086
                python eval.py --config-name "fourroom_mini_l2_${suite}" \
                    seed="${seed}" \
                    output.dir="eval_${suite}" \
                    policy="${ckpt}" \
                    ${EXTRA_EVAL_ARGS}
            done
        done
    done
fi

echo "=== Step 4: Summarizing benchmark results ==="
# shellcheck disable=SC2086
python scripts/summarize_fourroom_benchmark.py \
    --ckpts-root "${HJEPA_HOME}/ckpts" \
    --env fourroom_mini \
    --seeds ${SEEDS} \
    --ood-suites ${OOD_SUITES}
