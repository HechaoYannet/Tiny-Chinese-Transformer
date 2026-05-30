# Checkpoints

Each subdirectory is one experiment. Structure:

```
checkpoints/
├── {exp_name}/
│   ├── config.json        # experiment configuration & results
│   ├── best.pth           # model with lowest validation loss
│   ├── epoch_NNN.pth      # full checkpoint (model+optimizer+scheduler)
│   └── final.pth          # model weights from the last epoch
└── .gitkeep
```

## Inference

```bash
# Auto-detect latest experiment
python generate.py --prompt "今天"

# Specify experiment directory
python generate.py --prompt "今天" --checkpoint checkpoints/bpe_8layer_clean

# Specify exact checkpoint
python generate.py --prompt "今天" --checkpoint checkpoints/bpe_8layer_clean/epoch_010.pth
```
