# Training on Kaggle without opening a browser

`train_gpu_small.py` trains the 70M `gpu_small` model as a Kaggle script on a
free T4 GPU. It downloads the prepared dataset from Hugging Face, continues
from a previous checkpoint if one is attached as an input, stops cleanly after
`MAX_HOURS`, and leaves `runs/gpu_small/{last.pt,gpu_small.pt,log.jsonl}` and
`sample.wav` in the output.

```bash
pip install kaggle
export KAGGLE_API_TOKEN=...        # Kaggle > Settings > API > Generate new token
kaggle kernels push -p kaggle      # default GPU is T4 x2
kaggle kernels status sauravvx/voice-model-train
kaggle kernels output sauravvx/voice-model-train -p out/
```

To continue in the next session, attach the previous checkpoint: upload
`last.pt` and `log.jsonl` as a private Kaggle dataset and list it under
`dataset_sources` in `kernel-metadata.json` before pushing again.

Do not pass `--accelerator` or set `machine_shape`: runs pushed that way sat in the queue for hours,
while the same run without them started at once. The free quota is 6 GPU hours a week on this account and one session runs at most 12
hours, so `MAX_HOURS` is 10.5. The interactive notebook in `notebooks/` does
the same in a browser and saves the checkpoint to Hugging Face instead.
