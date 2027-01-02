# Learning progress (socratic-tutor saved state)

Topic: LLMs and VLMs from scratch. Target level: 4/5 per subskill.
Status: diagnostic complete. Current focus: 3 (pretraining, notebook 03). Notebook 02 code complete and verified. Mode: review-first (user's choice): tutor writes routine code, user predicts behaviour, finds planted bugs and writes key lines. User pushes to main, tutor pulls and tests.

| Subskill | Level | Basis |
|---|---|---|
| 1. Tokenization (BPE) | 2 | Knows bytes then merges; correct encode result, could not state the merge-selection rule |
| 2a. What an LLM predicts (tokens to logits) | 3 | Gave the logits shape and the shifted per-position targets unaided, after missing both in the diagnostic |
| 2b. Attention and causal masking | 3 | Explained future leakage, the -inf mask and the diagonal choice with guidance; `causal_attention` verified against the PyTorch reference |
| 2c. RMSNorm | 3 | Correct implementation (verified by running it); explained the sqrt(d) gap to L2 norm after first blaming `gain`. Needs unprompted recall for 4 |
| 2d. RoPE | 3 | Derived the (m - n) dependence with guidance; implementation verified by running it; explained rotate_half pairing after an example |
| 2e. GQA | 3 | Found the head mismatch, wrote the repeat_interleave line; implementation matches a reference for 4, 2 and 1 KV heads. Explained why RoPE skips `v` after a follow-up |
| 2f. SwiGLU | 2 | Implementation from a skeleton, verified against the formula; role of the gate not yet explained |
| 2g. Transformer block and full model | 2 | Block correct after fixing norms that were created but unused; full model written from a skeleton and verified, including overfitting one batch; residual question unanswered |
| 3. Pretraining | 2 | Found the TokenDataset off-by-one and wrote a correct fix; gave the ln(V) starting loss; found the missing zero_grad after a hint. Next: learning rate schedule, then the full loop |
| 4. KV cache and sampling | 0 | Not tested, provisional |
| 5. SFT and LoRA | 0 | Not tested, provisional |
| 6-10. VLM branch | 0 | Not tested, provisional |

## Open items
- User's question: should BPE encode choose the merge order giving the shortest list? Revisit in tokenization.
- Notebook 02 Task 1 and Task 2 test cells still check shapes only; user has been given value asserts to add.
- RoPE uses the half-split pair layout (i, i + d/2), which is valid. Do not ask for a change to interleaved pairs.
- Unanswered: which RoPE pair rotates fastest and slowest, and why have both. Use as spaced review.
- `causal_attention` builds its mask on the CPU, so it fails for CUDA inputs; user to add `device=q.device`.
- Unanswered: why the block returns x when W_o and w_down are zero, and what it returns without residuals.
