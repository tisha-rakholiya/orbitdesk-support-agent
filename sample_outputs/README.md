# About these files

The `Q-001.json` ... `Q-005.json` files currently in this folder were
generated with the **offline test-double backends** (`--fast` flag) purely
to verify the pipeline shape end-to-end while building.

**Before submitting, regenerate these for real** by running:

```bash
python run_cli.py demo
```

(without `--fast`) — this uses the real local Hugging Face models
(`sentence-transformers/all-MiniLM-L6-v2` + `Qwen/Qwen2.5-0.5B-Instruct`) and
overwrites these files with real model output. That's the version that
should be in your final GitHub submission.
