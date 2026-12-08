"""GazaOS manifest adapter for the shared training pipeline."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset import (_affine_warp, _build_fixed_vis_indices,
                     _build_val_random_numbers, _resize_tensor, affine, imread_gray)
from masked_dataset import _pack_sar, _warp_sar_and_validity


def _split(opt, validation):
    fraction = float(opt.gazat1_val_fraction)
    if not 0 < fraction < 1:
        raise ValueError('gazat1_val_fraction must be between 0 and 1')
    with Path(opt.gazat1_train_manifest).open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        raise ValueError('Gaza training manifest must contain at least two pairs')
    ids = [(row['group'], row['pair_id']) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate pair ID in Gaza training manifest')
    permutation = np.random.default_rng(opt.gazat1_split_seed).permutation(len(rows))
    count = max(1, min(len(rows) - 1, round(len(rows) * fraction)))
    selected = set(permutation[:count].tolist())
    pairs = [(f"{row['group']}_{row['pair_id']}", row['ref_link'], row['sen_link'])
             for idx, row in enumerate(rows) if (idx in selected) == validation]
    for _, ref, sen in pairs:
        if not Path(ref).is_file() or not Path(sen).is_file():
            raise FileNotFoundError(f'Missing Gaza image pair: {ref} / {sen}')
    return pairs


class _Gazat1Base(Dataset):
    def _init(self, opt, validation):
        self.opt = opt
        self.is_validation = validation
        self.train_size = int(opt.train_size)
        self.input_padding_mode = getattr(opt, 'affine_padding_mode', 'sample')
        self.vis_padding_mode = getattr(opt, 'vis_padding_mode', 'zeros')
        self.affine = affine
        pairs = _split(opt, validation)
        self.ids = [pair[0] for pair in pairs]
        self.files_rgb = [pair[1] for pair in pairs]
        self.files_sar = [pair[2] for pair in pairs]
        count = int(getattr(opt, 'val_fixed_vis_num', 0)) if validation else 0
        self.fixed_vis_indices = _build_fixed_vis_indices(len(pairs), count) if count else []
        self.fixed_vis_index_set = set(self.fixed_vis_indices)
        self.fixed_vis_random_numbers = {i: _build_val_random_numbers(i, opt)
                                         for i in self.fixed_vis_indices}
        print(f'[Gazat1 {"val" if validation else "train"}] {len(pairs)} pairs from training manifest; seed={opt.gazat1_split_seed}')

    def __len__(self):
        return len(self.ids)

    def get_original_path(self, index):
        return self.files_rgb[index % len(self.ids)]

    def get_original_sar_path(self, index):
        return self.files_sar[index % len(self.ids)]

    def __getitem__(self, index):
        idx = index % len(self.ids)
        rgb = _resize_tensor(imread_gray(self.files_rgb[idx]), self.train_size)
        sar = _resize_tensor(imread_gray(self.files_sar[idx]), self.train_size)
        # Match the Gaza evaluation protocol: source zeros are valid intensities.
        valid = torch.ones_like(sar)
        numbers = (self.fixed_vis_random_numbers[idx] if idx in self.fixed_vis_index_set
                   else torch.rand(8).numpy() * 2.0 - 1.0)
        rgb_warp, _, _ = _affine_warp(numbers, rgb, self.input_padding_mode, self.opt, affine)
        sar_warp, source_valid, gt_tp, flow = _warp_sar_and_validity(numbers, sar, valid, self.opt, affine)
        base = (rgb.squeeze(0), _pack_sar(sar, valid), rgb_warp,
                _pack_sar(sar_warp, source_valid), gt_tp, flow)
        if not self.is_validation:
            return base
        rgb_vis, _, _ = _affine_warp(numbers, rgb, self.vis_padding_mode, self.opt, affine)
        sar_vis, _, _ = _affine_warp(numbers, sar, self.vis_padding_mode, self.opt, affine)
        return (*base, rgb_vis, sar_vis)


class Gazat1TrainData(_Gazat1Base):
    def __init__(self, opt):
        self._init(opt, False)


class Gazat1ValidationData(_Gazat1Base):
    def __init__(self, opt, is_validation=False):
        if not is_validation:
            raise ValueError('Use the separate Gaza test evaluator for the held-out test split')
        self._init(opt, True)
