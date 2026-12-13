# EMIPI-Net Demo

EMIPI-Net is a five-level U-Net for colorectal polyp segmentation. Its dynamic kernel deforms a nine-point sampling lattice and uses the resulting coordinates to weight individual samples and interactions between distinct neighbors.

## Installation

Use Python 3.10–3.13. For GPU training, install a CUDA-enabled PyTorch build for your system.

```bash
python -m pip install -r requirements.txt
```

## Data

Place the RGB images and binary masks in paired folders:

```text
data/
  images/
    001.png
  masks/
    001.png
```

## Training and evaluation

```bash
python main.py --data-root ./data
```

```bash
python main.py --data-root ./data --config ./experiment.json --manifest ./split_manifest.csv
```

```bash
python main.py --resume ./runs/my_run/last.pt
python main.py --mode evaluate --checkpoint ./runs/my_run/best.pt --data-root ./external_data
python main.py --mode predict --checkpoint ./runs/my_run/best.pt --input ./new_images
```

For more detailed introduction and pipeline are coming soon 
