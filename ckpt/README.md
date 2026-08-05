# Checkpoints

`MolDiff.pt` is the only weight MacroGuide needs, conditional and unconditional
alike. Model weights are not in git; download it once and put it here.

MolSnapper is not separately trained: it reuses MolDiff's weights and adds
pocket conditioning at sampling time.

## Download

From the upstream MolDiff release:
<https://drive.google.com/drive/folders/1zTrjVehEGTP7sN3DB5jaaUuMJ6Ah0-ps>

That folder also holds `MolDiff_simple.pt`, `bondpred.pt` and `qm9/`. No config
here reads any of them; take `MolDiff.pt` only.

## Expected layout

```
ckpt/
└── MolDiff.pt
```

## Already have it locally?

If you already have `MolDiff.pt` somewhere, symlink rather than copy:

```bash
ln -s /path/to/MolDiff.pt ckpt/MolDiff.pt
```

## Pointing somewhere else

The checkpoint path is an ordinary config key, so it can be overridden per run:

```bash
python scripts/sample_moldiff.py --config configs/sample/moldiff_macroguide.yml \
    --set model.checkpoint=/abs/path/to/MolDiff.pt
```
