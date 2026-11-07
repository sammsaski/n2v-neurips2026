"""Exp 5 — shared assets: pixel-space ResNet-50 wrapper + image manifest.

Rebuttal experiment (NeurIPS 2026 discussion phase): local robustness
of torchvision ResNet-50 (IMAGENET1K_V1) around real images, with
genuine full-dimensional l-inf balls. No sound verifier can decide
these instances; see exp5_resnet50/README.md for the honesty protocol.

Assets:
  * Weights: torchvision cache (``resnet50-0676ba61.pth``). If the
    torchvision downloader fails on this box (conda-python SSL trust
    store), fetch with system curl::

        curl -sL -o ~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth \
            https://download.pytorch.org/models/resnet50-0676ba61.pth

  * Nominal images: the public ``EliSchwartz/imagenet-sample-images``
    repo (1,000 val-style JPEGs, one per class) cloned at
    :data:`SAMPLE_IMAGES_DIR`. Class index = position of the file's
    wnid prefix in the sorted list of all 1,000 wnids (the canonical
    ImageNet-1k index order); the manifest's top-1 accuracy under this
    labeling (~74% = the model's published accuracy) validates the
    mapping.

Instance-selection rule (stated in the rebuttal, no cherry-picking):
take the seed-47 NumPy permutation of the 1,000 class-representative
images, keep those the model classifies correctly, and use the first
``n_images`` in permuted order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SAMPLE_IMAGES_DIR = Path(
    '~/v/data/rebuttal_assets/imagenet-sample-images').expanduser()
_EXP5_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = _EXP5_DIR / 'outputs' / 'exp5_manifest.json'

# Model variants. 'robust_linf4' is the adversarially-trained ResNet-50
# of Salman et al. 2020 (l-inf, eps=4/255), robustbench id
# Salman2020Do_R50 (gdrive 1TmT5oGa1UvVjM3d-XeSj_XmKqBNRUg8r) — a plain
# torchvision resnet50 state dict behind the same Res256Crop224 +
# ImageNet-normalization preprocessing as the vanilla variant.
ROBUST_CKPT = Path('~/v/data/rebuttal_assets/robust_models/'
                   'salman2020do_r50_linf4.pt').expanduser()
VARIANTS = ('vanilla', 'robust_linf4')


def manifest_path(variant: str = 'vanilla') -> Path:
    if variant == 'vanilla':
        return MANIFEST_PATH
    return _EXP5_DIR / 'outputs' / f'exp5_manifest_{variant}.json'

_SELECTION_SEED = 47

# IMAGENET1K_V1 eval preprocessing geometry (resize 256 -> center-crop
# 224, bilinear+antialias), WITHOUT the normalize step: normalization
# lives inside the network wrapper so perturbations are in raw [0, 1]
# pixel space.
_RESIZE, _CROP = 256, 224
INPUT_DIM = 3 * _CROP * _CROP  # 150528

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNet50PixelSpace(nn.Module):
    """torchvision ResNet-50 taking flat [0,1]-pixel-space inputs.

    forward: ``(batch, 150528)`` -> reshape ``(batch, 3, 224, 224)``
    -> ImageNet normalization -> resnet50 -> ``(batch, 1000)`` logits.
    Keeping normalization inside the module means the verification
    input box (and the falsifier) operate directly in pixel space.
    """

    def __init__(self, variant: str = 'vanilla'):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        if variant == 'vanilla':
            self.net = resnet50(
                weights=ResNet50_Weights.IMAGENET1K_V1).eval()
        elif variant == 'robust_linf4':
            self.net = resnet50()
            sd = torch.load(ROBUST_CKPT, map_location='cpu',
                            weights_only=True)
            if isinstance(sd, dict) and 'state_dict' in sd:
                sd = sd['state_dict']
            self.net.load_state_dict(sd)
            self.net.eval()
        else:
            raise ValueError(f'unknown variant {variant!r}')
        self.variant = variant
        self.register_buffer(
            'mean', torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer(
            'std', torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.reshape(x.shape[0], 3, _CROP, _CROP)
        x = (x - self.mean) / self.std
        return self.net(x)


def load_network(variant: str = 'vanilla') -> ResNet50PixelSpace:
    net = ResNet50PixelSpace(variant=variant)
    net.eval()
    return net


def preprocess_image(path: Path) -> np.ndarray:
    """JPEG -> flat float32 [0,1] pixel vector (IMAGENET1K_V1 geometry)."""
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    tf = transforms.Compose([
        transforms.Resize(_RESIZE, interpolation=InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.CenterCrop(_CROP),
        transforms.ToTensor(),
    ])
    img = Image.open(path).convert('RGB')
    return tf(img).numpy().astype(np.float32).reshape(-1)


def _wnid_of(path: Path) -> str:
    return path.name.split('_', 1)[0]


def build_manifest(batch_size: int = 64,
                   device: 'str | None' = None,
                   variant: str = 'vanilla') -> dict:
    """Evaluate the model on all 1,000 sample images and write the
    manifest (per image: wnid, class idx/name, top-1 prediction,
    correctness, clean logit margin). Deterministic; ~1 min on GPU.
    """
    from torchvision.models import ResNet50_Weights

    files = sorted(SAMPLE_IMAGES_DIR.glob('*.JPEG'))
    if len(files) != 1000:
        raise FileNotFoundError(
            f'expected 1000 JPEGs in {SAMPLE_IMAGES_DIR}, '
            f'found {len(files)} — run fetch_assets.py first')
    wnids = sorted({_wnid_of(f) for f in files})
    if len(wnids) != 1000:
        raise RuntimeError(f'expected 1000 distinct wnids, got {len(wnids)}')
    wnid_to_idx = {w: i for i, w in enumerate(wnids)}
    categories = ResNet50_Weights.IMAGENET1K_V1.meta['categories']

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_network(variant).to(device)

    records = []
    with torch.no_grad():
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            x = torch.as_tensor(
                np.stack([preprocess_image(f) for f in chunk]),
                dtype=torch.float32).to(device)
            logits = net(x).cpu().numpy()
            for f, lg in zip(chunk, logits):
                label = wnid_to_idx[_wnid_of(f)]
                pred = int(np.argmax(lg))
                others = np.delete(lg, label)
                records.append({
                    'file': f.name,
                    'wnid': _wnid_of(f),
                    'class_idx': label,
                    'class_name': categories[label],
                    'pred_idx': pred,
                    'correct': bool(pred == label),
                    'clean_margin': float(lg[label] - others.max()),
                })

    n_correct = sum(r['correct'] for r in records)
    rng = np.random.default_rng(_SELECTION_SEED)
    perm = rng.permutation(len(records)).tolist()
    manifest = {
        'variant': variant,
        'selection_seed': _SELECTION_SEED,
        'selection_rule': (
            'seed-47 permutation of the 1000 class-representative '
            'images; keep correctly-classified; take first n in '
            'permuted order'),
        'top1_correct': n_correct,
        'permutation': perm,
        'images': records,
    }
    out = manifest_path(variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    print(f'[exp5] manifest written: {out} '
          f'(top-1 {n_correct}/1000 = {n_correct / 10:.1f}%)')
    return manifest


def load_manifest(variant: str = 'vanilla') -> dict:
    mp = manifest_path(variant)
    if not mp.exists():
        raise FileNotFoundError(
            f'{mp} missing — run fetch_assets.py first')
    return json.loads(mp.read_text())


def selected_images(n_images: int, variant: str = 'vanilla') -> list:
    """First ``n_images`` correctly-classified records in seed-47
    permuted order (the stated selection rule)."""
    man = load_manifest(variant)
    recs = man['images']
    out = []
    for i in man['permutation']:
        if recs[i]['correct']:
            out.append(recs[i])
            if len(out) == n_images:
                return out
    raise RuntimeError(
        f'only {len(out)} correctly-classified images available, '
        f'requested {n_images}')
