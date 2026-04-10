# Experiment: SP8192 + Qwen-Style Gated Attention on #1493 Base

**status = unscored experiment** | **base val_bpb = 1.0810** (#1493, 3-seed mean) | **~15.99 MB base artifact** | 8xH100 SXM target

This branch starts from accepted PR #1493 and adds a minimal Qwen-style post-attention gate. The copied training logs are inherited from the #1493 base record; they are not gated-attention results.

## Base Stack

1. **SP8192 + GPTQ SDClip** -- int6 matrices (k=12.85), int8 embeddings (k=20.0), zero selective pruning (PR #1394 @clarkkev)
2. **3-Layer Depth Recurrence** -- layers 3,4,5, activate at frac=0.35 (PR #1331 @dexhunter, PR #1437 @dexhunter)
3. **Parallel Residuals** -- layers 7+, attention and MLP read from the same input (PR #1412 @Robby955, PR #1204 @msisovic)
4. **QK-Gain 5.25** -- learnable per-head query scaling
5. **Legal Score-First TTT** -- SGD (lr=0.005, momentum=0.9), 3 epochs per 32K-token chunk, score-before-update ordering (PR #549 @abaybektursun, PR #1413 @dexhunter)
6. **Tuned Hyperparameters** -- WD=0.095, MLR=0.022, EMA=0.9965, warmdown=0.72 (PR #1445 @X-Abhishek-X)
7. **LZMA code wrapper** -- compressed source wrapper retained

## Gated Attention Delta

The attention output remains shaped `[B, T, H, D]` after FlashAttention and optional XSA. This experiment multiplies that tensor by an identity-initialized, token-dependent, per-head gate before reshape and output projection:

```python
gate = 2 * torch.sigmoid(q.mean(dim=-1) * gate_w + gate_b)
y = y * gate[..., None]
```

Default wiring:

- `GATED_ATTN_ENABLED=1`
- `GATED_ATTN_START=7`
- `gate_w = 0`, `gate_b = 0`, so the initial multiplier is exactly `1.0`
- Gate parameters are treated as scalar/control parameters for AdamW and fp32 restore

The first variant keeps the full #1493 stack. Later ablations should only remove existing techniques if the gated run shows a negative interaction, with the likely first knobs being `GATED_ATTN_START=8`, `GATED_ATTN_START=9`, or `TTT_ENABLED=0`.

## Architecture

11L x 512d x 8H / 4KV, MLP 4x, LeakyReLU(0.5)^2, Partial RoPE (16/64 dims), layerwise LN scale, tied embeddings, logit softcap=30.0. Depth recurrence: encoder [0,1,2,3,4,5,3,4] decoder [5,3,4,5,6,7,8,9,10] (loops layers 3-5, activated at step ~2016). Parallel residuals from layer 7. Skip gates use sigmoid-gated U-Net connections. Gated attention is also enabled from layer 7 by default.

## Reproduction

```bash
pip install brotli sentencepiece
pip install flash_attn_3 --no-deps --find-links https://windreamer.github.io/flash-attention3-wheels/cu128_torch291/
MATCHED_FINEWEB_REPO_ID=kevclark/parameter-golf python3 data/cached_challenge_fineweb.py --variant sp8192

SEED=42 QK_GAIN_INIT=5.25 GATED_ATTN_ENABLED=1 GATED_ATTN_START=7 \
  TTT_ENABLED=1 TTT_LR=0.005 TTT_EPOCHS=3 \
  torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Local Checks

```bash
conda run -n wunder2 python -m py_compile train_gpt.py
```

The MacBook check is syntax-only; full train/eval still requires the CUDA/H100 target environment.

## Included Files

- `README.md`
- `submission.json`
- `train_gpt.py`
- `train_seed42.log` (base #1493 log)
- `train_seed314.log` (base #1493 log)
- `train_seed999.log` (base #1493 log)
