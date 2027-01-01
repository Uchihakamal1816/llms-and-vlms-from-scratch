# Learning progress (socratic-tutor saved state)

Topic: LLMs and VLMs from scratch. Target level: 4/5 per subskill.
Status: diagnostic complete. Current focus: 2d (RoPE). Mode: code-driven, notebook 02 task by task; user pushes to main, tutor pulls and tests.

| Subskill | Level | Basis |
|---|---|---|
| 1. Tokenization (BPE) | 2 | Knows bytes then merges; correct encode result, could not state the merge-selection rule |
| 2a. What an LLM predicts (tokens to logits) | 0 | Did not know the logits shape or meaning |
| 2b. Attention and causal masking | 0 | Did not know the term "attend" |
| 2c. RMSNorm | 3 | Correct implementation (verified by running it); explained the sqrt(d) gap to L2 norm after first blaming `gain`. Needs unprompted recall for 4 |
| 2d. RoPE, GQA, SwiGLU, full stack | 0 | Not tested, provisional |
| 3. Pretraining | 0 | Not tested, provisional |
| 4. KV cache and sampling | 0 | Not tested, provisional |
| 5. SFT and LoRA | 0 | Not tested, provisional |
| 6-10. VLM branch | 0 | Not tested, provisional |

## Open items
- User's question: should BPE encode choose the merge order giving the shortest list? Revisit in tokenization.
- Notebook 02 Task 1 test cell computes `expected` but never asserts on it; user to add the asserts with the RoPE push.
- Re-ask diagnostic questions 1 (logits) and 5 (what "cat" may attend to) once 2a and 2b are taught.
