# Data

`example_1h00/` is the only dataset in git. Everything else has to be downloaded.

That pocket covers every command in the root README except the
CrossDocked sweep and the novelty/diversity metrics.

## Already included: the 1h00 pocket

```
data/example_1h00/
├── processed_pocket_1h00.pkl   # pocket atoms, in the form the sampler reads
├── pharmacophore.sdf           # 5 reference points the conditioning anchors on
├── 1h00_protein.pdb            # whole protein, for viz and protein-aware PoseBusters
└── ligand.sdf                  # the reference ligand those points came from
```

## Optional: GEOM-Drug

Needed by novelty and diversity metrics, and cached on the first run.

```
data/geom_drug/
├── mol_summary.csv
├── split_by_molid.pt
├── processed.lmdb
└── processed_molid2idx.pt
```

Download `geom_drug.tar.gz` (~2 GB) from the upstream MolDiff data release
(<https://drive.google.com/drive/folders/1WkYIv471SjVwQe6_FfDxFOPC7dSnPY9c>) and
unpack it here:

```bash
tar -zxvf geom_drug.tar.gz -C data/
```

## Optional: CrossDocked pocket set

Needed by `configs/sample/molsnapper_crossdocked_*`, which sweep the whole
pocket test set.

```
data/crossdocked/
├── test_table.csv          # uuid / molecule_name index
├── test_mol.sdf            # reference ligands, one per pocket
├── test_pockets.pkl        # pocket atom coordinates
├── filetered_uuid.json     # the 73 of 100 pockets the benchmark sweeps
└── test_full.pt            # cache, written on first use
```

Download `test_set.zip` and `test_index.pkl` from the DecompDiff data folder
(<https://drive.google.com/drive/folders/1z74dKcDKQbwpo8Uf8EJpGi12T4GCD8_Z>)
into the repo root, then run all of this from the repo root:

```bash
mkdir -p data/crossdocked data/crossdocked_raw
unzip test_set.zip -d data/crossdocked_raw
mv test_index.pkl data/crossdocked_raw/

git clone git@github.com:oxpig/MolSnapper.git /tmp/MolSnapper

python /tmp/MolSnapper/scripts/prepare_data_cd.py \
    --pairs-paths      data/crossdocked_raw/test_index.pkl \
    --root-dir         data/crossdocked_raw/test_set \
    --out-mol-sdf      data/crossdocked/test_mol.sdf \
    --out-pockets-pkl  data/crossdocked/test_pockets.pkl \
    --out-table        data/crossdocked/test_table.csv

cp /tmp/MolSnapper/data/crossdocked/filetered_uuid.json data/crossdocked/
```

## Pointing somewhere else

Neither optional set has to be under `data/`. Evaluation takes a flag:

```bash
python scripts/evaluate.py outputs/my_run --metrics all \
    --reference-root /abs/path/to/geom_drug
```

and the pocket directory is a config key:

```bash
python scripts/sample_molsnapper.py --config configs/sample/molsnapper_crossdocked_macroguide.yml \
    --set sample.pocket.pocket_dir=/abs/path/to/crossdocked
```
