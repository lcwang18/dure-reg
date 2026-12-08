import os
import sys

# Suppress OpenCV/libtiff C-level stderr warnings from some Bright GeoTIFFs.
_stderr_fileno = sys.stderr.fileno()
_stderr_backup = os.dup(_stderr_fileno)
_devnull = os.open(os.devnull, os.O_WRONLY)

import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
from kornia.image import image_to_tensor
import kornia.utils as KU
from utils.utils import affine


def _quiet_cv2_imread(path, flags):
    os.dup2(_devnull, _stderr_fileno)
    try:
        return cv2.imread(path, flags)
    finally:
        os.dup2(_stderr_backup, _stderr_fileno)


def _read_split_ids(split_path):
    ids = []
    with open(split_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(line)
    return ids


def _build_pair_paths(bright_data_dir, sample_id):
    pre_path = os.path.join(bright_data_dir, 'pre-event',
                            f'{sample_id}_pre_disaster.tif')
    post_path = os.path.join(bright_data_dir, 'post-event',
                             f'{sample_id}_post_disaster.tif')
    return pre_path, post_path


def _resize_tensor(tensor, target_size):
    import torch.nn.functional as F
    if tensor.shape[2] != target_size or tensor.shape[3] != target_size:
        return F.interpolate(tensor, size=(target_size, target_size),
                             mode='bilinear', align_corners=False)
    return tensor


def _histogram_sample_fill(reference, out_shape):
    flat = reference.reshape(-1)
    idx = torch.randint(flat.numel(), out_shape, device=reference.device)
    return flat[idx]


def _affine_warp(random_numbers, img, padding_mode, opt, affine_fn):
    if padding_mode in ('zeros', 'border', 'reflection'):
        return affine_fn(
            random_numbers=random_numbers, imgs=[img],
            padding_modes=[padding_mode], opt=opt)

    warped, gt_tp, flow = affine_fn(
        random_numbers=random_numbers, imgs=[img],
        padding_modes=['zeros'], opt=opt)
    mask, _, _ = affine_fn(
        random_numbers=random_numbers, imgs=[torch.ones_like(img)],
        padding_modes=['zeros'], opt=opt)
    valid = (mask > 0.5).to(dtype=warped.dtype)

    if padding_mode == 'mean':
        fill = torch.full_like(warped, float(img.mean().item()))
    elif padding_mode == 'random':
        fill = torch.rand_like(warped)
    elif padding_mode == 'sample':
        fill = _histogram_sample_fill(img, warped.shape).to(dtype=warped.dtype)
    else:
        raise ValueError(f'Unsupported affine padding mode: {padding_mode}')

    warped = warped * valid + fill * (1.0 - valid)
    return warped, gt_tp, flow


def _enforce_min_abs(random_numbers, opt):
    min_abs = float(getattr(opt, 'val_warp_min_abs', 0.0))
    if min_abs <= 0:
        return random_numbers

    random_numbers = np.asarray(random_numbers, dtype=np.float32).copy()
    if int(getattr(opt, 'dim', 2)) == 2:
        active_dims = [2, 3]
        if float(getattr(opt, 'scaling', 0.0)) != 0.0:
            if bool(int(getattr(opt, 'affine_uniform_scaling', 0))):
                active_dims = [0, 2, 3]
            else:
                active_dims = [0, 1, 2, 3]
    else:
        active_dims = list(range(min(8, random_numbers.shape[0])))

    for idx in active_dims:
        if abs(float(random_numbers[idx])) < min_abs:
            random_numbers[idx] = min_abs if random_numbers[idx] >= 0 else -min_abs
    return random_numbers


def _build_val_random_numbers(index, opt):
    seed = int(getattr(opt, 'val_warp_seed', 2026))
    rng = np.random.default_rng(seed + int(index) * 10007)
    random_numbers = rng.uniform(-1.0, 1.0, size=(8,)).astype(np.float32)
    return _enforce_min_abs(random_numbers, opt)


def _build_fixed_vis_indices(num_samples, k=10):
    if num_samples <= 0:
        return []
    if k <= 1:
        return [0]
    if num_samples <= k:
        return list(range(num_samples))

    def linspace_indices(count):
        raw = [
            int(round(i * (num_samples - 1) / (count - 1)))
            for i in range(count)
        ]
        result = []
        for idx in raw:
            if idx not in result:
                result.append(idx)
        return result

    if k <= 5:
        indices = linspace_indices(k)
    else:
        indices = linspace_indices(5)
        for idx in linspace_indices(k):
            if idx not in indices:
                indices.append(idx)
    if len(indices) < k:
        for idx in range(num_samples):
            if idx not in indices:
                indices.append(idx)
            if len(indices) == k:
                break
    return indices[:k]


def _split_path(opt, split_name):
    suffix = getattr(opt, 'split_suffix', '')
    return os.path.join(opt.bright_data_dir, f'{split_name}_set{suffix}.txt')


def _load_bright_ids(opt, split_name):
    split_path = _split_path(opt, split_name)
    if not os.path.exists(split_path):
        raise FileNotFoundError(f'{split_name.title()} split file not found: {split_path}')

    ids = _read_split_ids(split_path)

    corrupt_post = os.path.join(
        opt.bright_data_dir, 'post-event',
        'ukraine-conflict_00000094_post_disaster.tif')
    if os.path.exists(corrupt_post) and os.path.getsize(corrupt_post) == 0:
        corrupt_id = 'ukraine-conflict_00000094'
        ids = [sid for sid in ids if sid != corrupt_id]

    if len(ids) == 0:
        raise RuntimeError(f'No usable Bright samples found in {split_path}')
    return ids, split_path


def imread_gray(path):
    img = _quiet_cv2_imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        try:
            from PIL import Image
            pil_img = Image.open(path)
            img = np.array(pil_img.convert('L'))
        except Exception:
            raise FileNotFoundError(f'Cannot read image: {path}')
    im_ts = (image_to_tensor(img) / 255.).float()
    return im_ts.unsqueeze(0)


def imread_rgb(path):
    img = _quiet_cv2_imread(path, cv2.IMREAD_COLOR)
    if img is None:
        try:
            from PIL import Image
            pil_img = Image.open(path)
            img = np.array(pil_img.convert('RGB'))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        except Exception:
            raise FileNotFoundError(f'Cannot read image: {path}')
    return img


def imread(path):
    return imread_gray(path)


class TrainData(Dataset):
    def __init__(self, opt):
        super(TrainData, self).__init__()
        self.opt = opt
        self.bright_dir = opt.bright_data_dir
        self.train_size = opt.train_size
        self.ids, split_path = _load_bright_ids(opt, 'train')
        self.files_rgb = []
        self.files_sar = []
        for sample_id in self.ids:
            pre_path, post_path = _build_pair_paths(self.bright_dir, sample_id)
            self.files_rgb.append(pre_path)
            self.files_sar.append(post_path)
        self.affine = affine
        self.input_padding_mode = getattr(self.opt, 'affine_padding_mode', 'border')
        print(f'[TrainData] {len(self.ids)} Bright pairs from {split_path} '
              f'(train_size={self.train_size}, affine_padding={self.input_padding_mode})')

    def __getitem__(self, index):
        wrapped_idx = index % len(self.ids)
        item_rgb = imread_gray(self.files_rgb[wrapped_idx])
        item_sar = imread_gray(self.files_sar[wrapped_idx])

        item_rgb = _resize_tensor(item_rgb, self.train_size)
        item_sar = _resize_tensor(item_sar, self.train_size)

        random_numbers = torch.rand(8).numpy() * 2 - 1
        item_rgb_warp, gt_tp, flow = _affine_warp(
            random_numbers, item_rgb, self.input_padding_mode, self.opt, self.affine)
        item_sar_warp, gt_tp, flow = _affine_warp(
            random_numbers, item_sar, self.input_padding_mode, self.opt, self.affine)

        item_sar = item_sar.squeeze(0)
        item_rgb = item_rgb.squeeze(0)
        return item_rgb, item_sar, item_rgb_warp, item_sar_warp, gt_tp, flow

    def __len__(self):
        return len(self.ids)

    def get_original_path(self, index):
        sample_id = self.ids[index % len(self.ids)]
        pre_path, _ = _build_pair_paths(self.bright_dir, sample_id)
        return pre_path

    def get_original_sar_path(self, index):
        sample_id = self.ids[index % len(self.ids)]
        _, post_path = _build_pair_paths(self.bright_dir, sample_id)
        return post_path


class TestData(Dataset):
    def __init__(self, opt, is_validation=False):
        super(TestData, self).__init__()
        self.opt = opt
        self.is_validation = is_validation
        self.bright_dir = opt.bright_data_dir
        self.train_size = opt.train_size
        split_name = 'val' if is_validation else 'test'
        self.ids, split_path = _load_bright_ids(opt, split_name)
        self.files_rgb = []
        self.files_sar = []
        for sample_id in self.ids:
            pre_path, post_path = _build_pair_paths(self.bright_dir, sample_id)
            self.files_rgb.append(pre_path)
            self.files_sar.append(post_path)

        self.affine = affine
        self.input_padding_mode = getattr(self.opt, 'affine_padding_mode', 'border')
        self.vis_padding_mode = getattr(self.opt, 'vis_padding_mode', 'zeros')
        self.fixed_vis_indices = []
        self.fixed_vis_index_set = set()
        self.fixed_vis_random_numbers = {}
        if self.is_validation:
            fixed_vis_num = int(getattr(self.opt, 'val_fixed_vis_num', 10))
            self.fixed_vis_indices = _build_fixed_vis_indices(
                len(self.files_rgb), k=fixed_vis_num)
            self.fixed_vis_index_set = set(self.fixed_vis_indices)
            self.fixed_vis_random_numbers = {
                idx: _build_val_random_numbers(idx, self.opt)
                for idx in self.fixed_vis_indices
            }
            print(f'[ValData] Fixed visualization indices: {self.fixed_vis_indices}')

        print(f'[{"ValData" if is_validation else "TestData"}] '
              f'{len(self.ids)} Bright pairs from {split_path} '
              f'(train_size={self.train_size}, affine_padding={self.input_padding_mode}, '
              f'vis_padding={self.vis_padding_mode})')

    def __getitem__(self, index):
        wrapped_idx = index % len(self.ids)
        item_rgb = imread_gray(self.files_rgb[wrapped_idx])
        item_sar = imread_gray(self.files_sar[wrapped_idx])

        item_rgb = _resize_tensor(item_rgb, self.train_size)
        item_sar = _resize_tensor(item_sar, self.train_size)

        if self.is_validation:
            if wrapped_idx in self.fixed_vis_index_set:
                random_numbers = self.fixed_vis_random_numbers[wrapped_idx]
            else:
                random_numbers = torch.rand(8).numpy() * 2 - 1
            item_rgb_warp, gt_tp, flow = _affine_warp(
                random_numbers, item_rgb, self.input_padding_mode, self.opt, self.affine)
            item_sar_warp, gt_tp, flow = _affine_warp(
                random_numbers, item_sar, self.input_padding_mode, self.opt, self.affine)
            if self.vis_padding_mode == self.input_padding_mode:
                item_rgb_warp_vis = item_rgb_warp
                item_sar_warp_vis = item_sar_warp
            else:
                item_rgb_warp_vis, _, _ = _affine_warp(
                    random_numbers, item_rgb, self.vis_padding_mode, self.opt, self.affine)
                item_sar_warp_vis, _, _ = _affine_warp(
                    random_numbers, item_sar, self.vis_padding_mode, self.opt, self.affine)
        else:
            item_rgb_warp = item_rgb.clone()
            item_sar_warp = item_sar.clone()
            gt_tp = torch.zeros(2, 3)
            flow = torch.zeros(1, self.train_size, self.train_size, 2)

        item_sar = item_sar.squeeze(0)
        item_rgb = item_rgb.squeeze(0)
        if not self.is_validation:
            item_rgb_warp = item_rgb_warp.squeeze(0)
            item_sar_warp = item_sar_warp.squeeze(0)
        else:
            return (
                item_rgb, item_sar, item_rgb_warp, item_sar_warp, gt_tp, flow,
                item_rgb_warp_vis, item_sar_warp_vis,
            )
        return item_rgb, item_sar, item_rgb_warp, item_sar_warp, gt_tp, flow

    def __len__(self):
        return len(self.ids)

    def get_original_path(self, index):
        sample_id = self.ids[index % len(self.ids)]
        pre_path, _ = _build_pair_paths(self.bright_dir, sample_id)
        return pre_path

    def get_original_sar_path(self, index):
        sample_id = self.ids[index % len(self.ids)]
        _, post_path = _build_pair_paths(self.bright_dir, sample_id)
        return post_path


def img_save(img, filename):
    img = img.squeeze().cpu()
    img = KU.tensor_to_image(img * 255)
    cv2.imwrite(filename, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
