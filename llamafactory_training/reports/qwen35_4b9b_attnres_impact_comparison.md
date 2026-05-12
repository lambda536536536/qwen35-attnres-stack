# Qwen3.5 4B/9B AttnRes Impact Comparison

This compares the learned AttnRes `pseudo_query` effect after training. The zero-pseudo ablation sets all `attn_res.pseudo_query` tensors to zero while keeping the same base model and LoRA adapter. In this implementation, zero query makes AttnRes reduce to the normal residual sum, so `zero_loss - normal_loss` estimates the learned AttnRes reweighting benefit.

| model | global L2 | global RMS | mean nonzero layer RMS | normal loss | zero-pseudo loss | zero-normal delta | relative delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4b | 0.207797 | 0.00072601 | 0.00078819 | 1.415559 | 1.427202 | 0.01164277 | 0.82249% |
| 9b | 0.262783 | 0.00072584 | 0.00078704 | 1.349527 | 1.354451 | 0.00492438 | 0.36490% |

## Interpretation

- Raw global L2 is larger on 9B: `0.262783` vs `0.207797`, about `1.265x`.
- After normalizing by hidden size and layer count, global RMS is nearly the same: 9B `0.00072584` vs 4B `0.00072601`.
- Zero-pseudo eval delta is 9B `0.00492438` and 4B `0.01164277`. Positive means learned AttnRes lowers loss; negative means the learned query hurts that direct loss metric.
