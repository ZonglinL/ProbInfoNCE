# ProbInfoNCE

**Rethinking Cross-View Geo-Localization: A Probabilistic Motivation**

Zonglin Lyu, Xiaohan Zhang, Yancheng Zhang, Guangyu Sun, Safwan Wshah, Chen Chen

Training and evaluation code for ProbInfoNCE cross-view geo-localization on CAV-Geo, VIGOR, CVACT, and CVUSA.

[Paper](https://arxiv.org/abs/2612.02623) · [Project page](https://zonglinl.github.io/ProbInfoNCE/)

## Request dataset access

1. Complete the **[CAV-Geo and VIGOR dataset access form](https://docs.google.com/forms/d/e/1FAIpQLSfOPR-MMp-gfvn1Sff6QFc4BFOShDRVi5dsJ5yNww1DRjW62g/viewform)**. Enter your full name, full university or research institution name, and institutional email. Review the non-commercial academic research and no-redistribution terms and select **Agree** to request access.
2. The authors review requests manually. When approved, you will receive a read-only Hugging Face token and dataset download instructions by email.
3. Run `hf auth login` in the environment used for dataset downloads and paste the token at the interactive prompt. Decline adding the token as a Git credential when prompted.

## Setup

Run the commands from this repository's root in Bash. The training commands use a CUDA GPU with BF16 support.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0
python -m pip install -r requirements.txt
```

Choose the PyTorch wheel for your CUDA setup if a different index is required.

## Download

### CAV-Geo and VIGOR

Download and extract the benchmark you need. The commands fetch the Original and FLUX panoramas, satellite images, official splits, and geographic neighbour metadata. Allow disk space for both the downloaded archives and the extracted datasets.

```bash
hf download ucfzl/Robust_compressed --repo-type dataset \
  --revision 037e503a5e3b6954cb9baaa7a982e702e994165d \
  --include '*.tar.gz' '*.pkl' --local-dir downloads/cavgeo
bash scripts/extract_dataset.sh downloads/cavgeo data/cavgeo

hf download ucfzl/VIGOR_compressed --repo-type dataset \
  --revision d4683d76579adec0a5b92a9864c39e0ba9fade98 \
  --include '*.tar.gz' '*.pkl' --local-dir downloads/vigor
bash scripts/extract_dataset.sh downloads/vigor data/vigor
```

Each extracted root has `splits/`, `gps_dict_same.pkl`, `gps_dict_cross.pkl`, and a directory for each city with `panorama/`, `augmented/`, and `satellite/` subdirectories. Use the geographic neighbour files from the release.

### CVACT and CVUSA

- Follow the original release instructions for CVACT. Place `ACT_data.mat` and `ANU_data_small/` under `data/cvact/`. Add `ANU_data_test/` for the separate CVACT test benchmark. Both image directories use `streetview/` and `satview_polish/`. [Official CVACT release](https://github.com/WLHASH/CVACT)
- Obtain the Zhai et al. subset of CVUSA and place it under `data/cvusa/` with its original layout. Use the image paths in `splits/train-19zl.csv` and `splits/val-19zl.csv`. For training, include the release's location metadata at `split_locations/all.csv` or `splits/all.csv`. [Official CVUSA release](https://mvrl.cse.wustl.edu/datasets/cvusa/)

CVACT and CVUSA use the same horizontal panorama band in training and evaluation. The loader center-crops panoramas to the (224/1232) height-to-width ratio before resizing to 768×140 pixels. A standard 1232×224 CVUSA panorama already has the target crop.

### Released checkpoints

Download the weights you need and place the `.pth` files in `checkpoints/`. [ProbInfoNCE checkpoints on Hugging Face](https://huggingface.co/ucfzl/geo_ckpts)

## Train

All runs use a DINOv3-initialized ConvNeXt-B, AdamW, a peak learning rate of `1e-4`, and 80 epochs with one warmup epoch and cosine decay. CAV-Geo uses batch size 256. VIGOR, CVACT, and CVUSA use batch size 128. Hard negatives are refreshed every four epochs.

CAV-Geo and VIGOR use Dual Matrix with the query-to-query term. CVACT and CVUSA follow the original-only protocol and use one query–satellite matrix.

```bash
bash scripts/train_cavgeo_same.sh  --data-root data/cavgeo --output runs/cavgeo_same
bash scripts/train_cavgeo_cross.sh --data-root data/cavgeo --output runs/cavgeo_cross
bash scripts/train_vigor_same.sh   --data-root data/vigor  --output runs/vigor_same
bash scripts/train_vigor_cross.sh  --data-root data/vigor  --output runs/vigor_cross
bash scripts/train_cvact.sh        --data-root data/cvact  --output runs/cvact
bash scripts/train_cvusa.sh        --data-root data/cvusa  --output runs/cvusa
```

The scripts download the [DINOv3 ConvNeXt-B initialization](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m) through `timm` on the first run. To prepare a local copy, download it and pass `--init checkpoints/dinov3/model.safetensors` to a training script.

```bash
hf download timm/convnext_base.dinov3_lvd1689m model.safetensors --local-dir checkpoints/dinov3
```

Use `--resume` with the same data root, output directory, and seed to restart after the latest saved epoch. The final weights are saved as `final.pt`. For CAV-Geo, `best.pt` follows the paper's checkpoint selection protocol using the sum of Original and FLUX test R@1, evaluated every four epochs. CVACT has one training split and its checkpoint can be evaluated on either validation or test.

## Evaluate

```bash
python -m probinfonce.evaluate --dataset cavgeo --split same  --data-root data/cavgeo --checkpoint checkpoints/CAV_same.pth
python -m probinfonce.evaluate --dataset cavgeo --split cross --data-root data/cavgeo --checkpoint checkpoints/CAV_cross.pth
python -m probinfonce.evaluate --dataset vigor  --split same  --data-root data/vigor  --checkpoint checkpoints/VIGOR_same.pth
python -m probinfonce.evaluate --dataset vigor  --split cross --data-root data/vigor  --checkpoint checkpoints/VIGOR_cross.pth
python -m probinfonce.evaluate --dataset cvact  --split val   --data-root data/cvact  --checkpoint checkpoints/ACT.pth
python -m probinfonce.evaluate --dataset cvact  --split test  --data-root data/cvact  --checkpoint checkpoints/ACT.pth
python -m probinfonce.evaluate --dataset cvusa  --split val   --data-root data/cvusa  --checkpoint checkpoints/USA.pth
```

CAV-Geo and VIGOR report Original and FLUX metrics by default. Add `--view original` or `--view flux` to run one view. Metrics are percentages and include R@1, R@5, R@10, and R@1%. CAV-Geo and VIGOR also report the benchmark Hit Rate.

Geographic hard-negative sampling follows [Sample4Geo](https://github.com/Skyy93/Sample4Geo).

## BibTeX

```bibtex
@misc{lyu2026rethinkingcrossviewgeolocalization,
  title         = {Rethinking Cross-View Geo-Localization: A Probabilistic Motivation},
  author        = {Lyu, Zonglin and Zhang, Xiaohan and Zhang, Yancheng and Sun, Guangyu and Wshah, Safwan and Chen, Chen},
  year          = {2026},
  eprint        = {2612.02623},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.02623}
}
```
