# Training on Kaggle without opening a browser

`train_gpu_small.py` trains the 70M `gpu_small` model as a Kaggle script on a
free T4 GPU. It downloads the prepared dataset from Hugging Face, continues
from a previous checkpoint if one is attached as an input, stops cleanly after
`MAX_HOURS`, and leaves `runs/gpu_small/{last.pt,gpu_small.pt,log.jsonl}` and
`sample.wav` in the output.

```bash
pip install kaggle
export KAGGLE_API_TOKEN=...        # Kaggle > Settings > API > Generate new token
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
kaggle kernels status sauravvx/voice-model-gpu-small
kaggle kernels output sauravvx/voice-model-gpu-small -p out/
```

To continue in the next session, attach the previous checkpoint: upload
`last.pt` and `log.jsonl` as a private Kaggle dataset and list it under
`dataset_sources` in `kernel-metadata.json` before pushing again.

The free quota is about 30 GPU hours a week and one session runs at most 12
hours, so `MAX_HOURS` is 10.5. The interactive notebook in `notebooks/` does
the same in a browser and saves the checkpoint to Hugging Face instead.
