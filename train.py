#!/usr/bin/python3
import os
import gc
import re
import math
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP重复初始化问题
from torch.utils.data import DataLoader
from dataset import TrainData, TestData, imread_gray, imread_rgb
from options import TrainOptions
from model import ADRNet
from advanced_model_wrapper import AdvancedADRNetWrapper
from hybrid_wrapper import HybridWrapper
from utils.saver import Saver
from time import time
from tqdm import tqdm
from modules.losses import *
from build_table import *
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F


def tensor_stats(tensor, zero_eps=1e-8):
    detached = tensor.detach()
    nan_ratio = torch.isnan(detached).float().mean().item()
    finite_tensor = torch.nan_to_num(detached, nan=0.0, posinf=0.0, neginf=0.0)
    zero_ratio = (finite_tensor.abs() <= zero_eps).float().mean().item()
    min_value = finite_tensor.min().item()
    max_value = finite_tensor.max().item()
    return {
        'nan_ratio': nan_ratio,
        'zero_ratio': zero_ratio,
        'min': min_value,
        'max': max_value,
    }


def _to_float(x):
    if hasattr(x, 'detach'):
        x = x.detach()
        if x.numel() != 1:
            x = x.float().mean()
        return float(x.cpu().item())
    return float(x)


def _add_loss_sums(loss_sums, components):
    if components is None:
        return loss_sums
    if loss_sums is None:
        loss_sums = {}
    for key, value in components.items():
        loss_sums[key] = loss_sums.get(key, 0.0) + _to_float(value)
    return loss_sums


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


def _should_run_validation(ep, n_ep, dense_start=250):
    last_ep = max(int(n_ep) - 1, 0)
    return (ep < 5) or (ep % 10 == 0) or (ep > int(dense_start)) or (ep == last_ep)


def _should_save_val_visualization(ep, n_ep):
    last_ep = max(int(n_ep) - 1, 0)
    if ep == last_ep:
        return True
    if ep < 5:
        return True
    if ep < 300:
        return (ep % 10 == 0)
    return (ep % 50 == 0)


def _upsample_dvf(dvf, full_hw):
    if dvf.shape[-2:] == full_hw:
        return dvf
    return F.interpolate(
        dvf, size=full_hw, mode='bilinear', align_corners=False)


def _invert_affine_2x3(theta):
    theta = theta.reshape(-1, 2, 3)
    bottom = theta.new_tensor([0.0, 0.0, 1.0]).view(1, 1, 3).repeat(theta.shape[0], 1, 1)
    mat = torch.cat([theta, bottom], dim=1)
    return torch.linalg.inv(mat)[:, :2, :]


class Train_and_test():
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.best_checkpoints = []
        self.start_ep = 0

        variant = getattr(self.config, 'model_variant', 'advanced')
        if variant == 'advanced':
            _model = AdvancedADRNetWrapper(self.config)
            print('[Model] Using Advanced_ADRNet (LoFTR + Evidential U-Net).')
        elif variant == 'hybrid':
            _model = HybridWrapper(self.config)
            print('[Model] Using Hybrid (Confidence LoFTR + Original UNet).')
        else:
            _model = ADRNet(self.config)
            print('[Model] Using baseline ADRNet.')

        # ---- Multi-GPU support ----
        gpu_ids_str = getattr(self.config, 'gpu_ids', '0')
        self.gpu_ids = [int(x.strip()) for x in gpu_ids_str.split(',') if x.strip()]
        if len(self.gpu_ids) > 1 and torch.cuda.device_count() >= len(self.gpu_ids):
            torch.cuda.set_device(self.gpu_ids[0])
            _model = _model.cuda(self.gpu_ids[0])
            if getattr(_model, 'supports_loss_dict', False):
                # Keep DataParallel kwargs empty. On a final one-sample batch,
                # tensor inputs use only GPU 0 while non-tensor kwargs would be
                # copied to GPU 1 and invoke forward() there without inputs.
                _model.parallel_return_loss_dict = True
            self.model = nn.DataParallel(_model, device_ids=self.gpu_ids)
            print(f'[GPU] DataParallel on devices: {self.gpu_ids}')
        else:
            self.model = _model.cuda()

        # set_scheduler must be called before DataParallel wrapping
        _model.set_scheduler(self.config, now_ep=self.start_ep - 1)
        self._maybe_resume()

        self.saver = Saver(self.config)
        traindataset = TrainData(config)
        self.train_loader = DataLoader(traindataset, batch_size=config.batch_size, shuffle=True, num_workers=config.nThreads)
        testdataset = TestData(config, is_validation=True)
        self.test_loader = DataLoader(testdataset, batch_size=1, shuffle=False, num_workers=config.nThreads)
        self.val_vis_indices = getattr(testdataset, 'fixed_vis_indices', _build_fixed_vis_indices(len(testdataset), k=10))
        self.val_vis_index_set = set(self.val_vis_indices)
        print(f'[Val] Fixed visualization indices: {self.val_vis_indices}')

    @property
    def _m(self):
        """Unwrap DataParallel — PyTorch DataParallel does not forward custom methods/attrs."""
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    @staticmethod
    def _parse_start_epoch_from_path(path):
        basename = os.path.basename(path)
        match = re.search(r'ep(\d+)', basename)
        if match is None:
            return 0
        return int(match.group(1)) + 1

    def _maybe_resume(self):
        resume_path = str(getattr(self.config, 'resume_path', '')).strip()
        if not resume_path:
            return
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f'Resume checkpoint not found: {resume_path}')

        strict = bool(int(getattr(self.config, 'resume_strict', 1)))
        load_optimizer = bool(int(getattr(self.config, 'resume_load_optimizer', 1)))
        checkpoint = self._m.load(
            resume_path,
            map_location='cpu',
            strict=strict,
            load_optimizer=load_optimizer,
        )

        if isinstance(checkpoint, dict) and checkpoint.get('epoch', None) is not None:
            self.start_ep = int(checkpoint['epoch']) + 1
        else:
            self.start_ep = self._parse_start_epoch_from_path(resume_path)
        print(f'[Resume] Loaded: {resume_path}')
        print(f'[Resume] strict={strict} | load_optimizer={load_optimizer} | start_ep={self.start_ep}')

    def train_and_test(self):
        best_metric = str(getattr(self.config, 'best_metric', 're_masked'))
        lowest_score = float('inf')
        result = {
            're': 'N/A', 're_masked': 'N/A', 'valid_ratio': 'N/A',
            'cor_rmse': 'N/A', 'avg_disp': 'N/A', 'avg_disp_valid': 'N/A',
            'avg_disp_vec_px512': 'N/A', 'avg_disp_vec_px1024': 'N/A',
            'cmr_1px': 'N/A', 'cmr_3px': 'N/A', 'cmr_5px': 'N/A',
            'cmr1024_1px': 'N/A', 'cmr1024_3px': 'N/A', 'cmr1024_5px': 'N/A',
            'best_metric': best_metric, 'best_score': 'N/A',
        }
        if self.start_ep >= self.config.n_ep:
            print(f'[Resume] start_ep={self.start_ep} >= n_ep={self.config.n_ep}, no training steps to run.')
            return
  
        for ep in range(self.start_ep, self.config.n_ep):
            self._m.train()
            total_tp_loss = 0.0
            total_disp_loss = 0.0
            advanced_loss_sums = None
            start = time()
            p_train_bar = tqdm(enumerate(self.train_loader), total=len(self.train_loader))
            for it, batch in p_train_bar:
                rgb, sar, rgb_warp, sar_warp, gt_tp, gt_disp = batch[:6]

                image_sar = sar.cuda()      # [8,1,256,256] 
                image_rgb = rgb.cuda()
                image_sar_warp = sar_warp.cuda()
                image_rgb_warp = rgb_warp.cuda()
                gt_tp = gt_tp.squeeze(1).cuda()         #
                gt_disp = gt_disp.squeeze(1).cuda()

                # DataParallel needs forward() (not update_RF) to scatter across GPUs
                if isinstance(self.model, nn.DataParallel) and getattr(self._m, 'supports_loss_dict', False):
                    self._m.ADV_opt.zero_grad(set_to_none=True)
                    loss_dict = self.model(
                        image_rgb, image_sar, image_rgb_warp, image_sar_warp,
                        gt_tp, gt_disp)
                    total_loss = loss_dict['L_total'].mean()
                    skipped_step = False
                    skip_reason = ''
                    grad_norm = total_loss.detach().new_tensor(0.0)

                    if bool(int(getattr(self.config, 'skip_nonfinite_steps', 1))) and not torch.isfinite(total_loss):
                        skipped_step = True
                        skip_reason = 'nonfinite_loss'
                    else:
                        total_loss.backward()
                        grad_clip = float(getattr(self.config, 'grad_clip', 5.0))
                        if grad_clip > 0:
                            grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), grad_clip, error_if_nonfinite=False)
                        if bool(int(getattr(self.config, 'skip_nonfinite_steps', 1))) and not torch.isfinite(grad_norm):
                            skipped_step = True
                            skip_reason = 'nonfinite_grad'

                    if skipped_step:
                        self._m.ADV_opt.zero_grad(set_to_none=True)
                    else:
                        self._m.ADV_opt.step()
                    if hasattr(self._m, '_set_step_status'):
                        self._m._set_step_status(skipped_step, grad_norm=grad_norm, reason=skip_reason)

                    loss_components = {
                        key: value.mean() if hasattr(value, 'dim') and value.dim() > 0 else value
                        for key, value in loss_dict.items()
                    }
                    loss_components['grad_norm'] = grad_norm.detach()
                    loss_components['skipped_steps'] = float(skipped_step)
                    total_tp_loss += _to_float(loss_components.get('L_tp', 0.0))
                    total_disp_loss += _to_float(loss_components.get('L_disp', 0.0))
                    advanced_loss_sums = _add_loss_sums(advanced_loss_sums, loss_components)
                elif isinstance(self.model, nn.DataParallel):
                    self._m.ADV_opt.zero_grad(set_to_none=True)
                    total_loss = self.model(
                        image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, gt_disp)
                    total_loss = total_loss.mean()
                    if (not bool(int(getattr(self.config, 'skip_nonfinite_steps', 1)))) or torch.isfinite(total_loss):
                        total_loss.backward()
                        grad_clip = float(getattr(self.config, 'grad_clip', 5.0))
                        if grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), grad_clip, error_if_nonfinite=False)
                        self._m.ADV_opt.step()
                else:
                    self._m.update_RF(image_rgb, image_sar, image_rgb_warp, image_sar_warp, gt_tp, gt_disp)
                    total_tp_loss += _to_float(self._m.loss_tp)
                    total_disp_loss += _to_float(self._m.loss_disp)
                    if hasattr(self._m, 'last_loss_components') and self._m.last_loss_components:
                        advanced_loss_sums = _add_loss_sums(
                            advanced_loss_sums, self._m.last_loss_components)
                end = time()
                p_train_bar.set_description(f'training ep: %d | time : {str(round(end - start, 0))}' % ep)
                
                # 每 100 个批次清理一次内存
                if it % 100 == 0:
                    # 释放不需要的变量
                    del image_sar, image_rgb, image_sar_warp, image_rgb_warp, gt_tp, gt_disp
                    # 清理 GPU 缓存
                    torch.cuda.empty_cache()
                    # 强制垃圾回收
                    gc.collect()

            avg_tp = total_tp_loss / len(self.train_loader)
            avg_disp = total_disp_loss / len(self.train_loader)
            avg_advanced_losses = None
            if advanced_loss_sums is not None:
                avg_advanced_losses = {
                    key: (value if key == 'skipped_steps' else value / max(len(self.train_loader), 1))
                    for key, value in advanced_loss_sums.items()
                }

            train_loss_record(
                self.config,
                ep=ep,
                tp_loss=avg_tp,
                disp_loss=avg_disp,
                lr=self._m.RES_opt.param_groups[0]['lr'],
                advanced_losses=avg_advanced_losses,
            )
            
            # epoch 结束后清理内存
            # 释放训练相关变量
            del total_tp_loss, total_disp_loss, avg_tp, avg_disp
            # 清理 GPU 缓存
            torch.cuda.empty_cache()
            # 强制垃圾回收
            gc.collect()
            
        
            disable_val_visualization = bool(
                int(getattr(self.config, 'disable_val_visualization', 0))
            )

            # DataParallel replicas don't sync attrs back -> skip train viz
            if (
                not disable_val_visualization
                and not isinstance(self.model, nn.DataParallel)
            ):
                self.saver.write_img(ep=ep, model=self._m)

            run_val = _should_run_validation(
                ep,
                self.config.n_ep,
                getattr(self.config, 'validation_dense_start', 250),
            )
            save_val_visualization = (
                not disable_val_visualization
                and _should_save_val_visualization(ep, self.config.n_ep)
            )
            if run_val:
                self._m.eval()
                if len(self.test_loader) > 0:
                    total_re_loss = 0
                    total_re_masked_loss = 0
                    total_valid_ratio = 0
                    total_cor_rmse_loss = 0
                    total_disp_rmse_loss = 0
                    total_disp_valid_loss = 0
                    total_disp_valid_count = 0
                    total_disp_vec_rmse_px512_loss = 0
                    total_disp_vec_rmse_px1024_loss = 0
                    total_disp_extra_count = 0
                    total_cmr_1 = 0
                    total_cmr_3 = 0
                    total_cmr_5 = 0
                    total_cmr_1_1024 = 0
                    total_cmr_3_1024 = 0
                    total_cmr_5_1024 = 0
                    total_present_ncc = 0
                    total_present_mi = 0
                    total_present_count = 0
 
                    start = time()
                    p_test_bar = tqdm(enumerate(self.test_loader), total=len(self.test_loader))
                    first_val_stats = None
                    for it, batch_val in p_test_bar:
                        rgb_, sar_, rgb_warp_, sar_warp_, gt_tp_, gt_disp_ = batch_val[:6]
                        rgb_warp_vis_ = batch_val[6] if len(batch_val) > 6 else None
                        sar_warp_vis_ = batch_val[7] if len(batch_val) > 7 else None
                        image_sar_ = sar_.cuda()    # [1,1,256,256]
                        image_rgb_ = rgb_.cuda()
                        image_sar_warp_ = sar_warp_.cuda()
                        image_rgb_warp_ = rgb_warp_.cuda() 
                        image_rgb_warp_vis_ = rgb_warp_vis_.cuda() if rgb_warp_vis_ is not None else None
                        image_sar_warp_vis_ = sar_warp_vis_.cuda() if sar_warp_vis_ is not None else None
                        gt_tp_ = gt_tp_.squeeze(1).cuda()      # [1,2,3]
                        gt_disp_ = gt_disp_.squeeze(1).cuda()  # [1,256,256,2]
                        with torch.no_grad():
                            if getattr(self._m, 'supports_loss_dict', False):
                                out = self._m.test_forward(
                                    image_rgb_, image_sar_, image_rgb_warp_, image_sar_warp_,
                                    gt_tp_, gt_disp_,
                                    image_rgb_warp_vis=image_rgb_warp_vis_,
                                    image_sar_warp_vis=image_sar_warp_vis_,
                                )
                            else:
                                out = self._m.test_forward(
                                    image_rgb_, image_sar_, image_rgb_warp_, image_sar_warp_,
                                    gt_tp_, gt_disp_)
                            if len(out) >= 15:
                                (image_sar_reg, cor_rmse, disp_rmse, sar_re, sar_re_masked,
                                 valid_ratio, cmr_1, cmr_3, cmr_5, valid_mask,
                                 cmr_1_1024, cmr_3_1024, cmr_5_1024,
                                 present_ncc, present_mi) = out
                            elif len(out) >= 12:
                                image_sar_reg, cor_rmse, disp_rmse, sar_re, sar_re_masked, valid_ratio, cmr_1, cmr_3, cmr_5, valid_mask, present_ncc, present_mi = out
                                cmr_1_1024, cmr_3_1024, cmr_5_1024 = cmr_1, cmr_3, cmr_5
                            elif len(out) >= 11:
                                image_sar_reg, cor_rmse, disp_rmse, sar_re, sar_re_masked, valid_ratio, cmr_1, cmr_3, cmr_5, valid_mask, present_ncc = out
                                present_mi = None
                                cmr_1_1024, cmr_3_1024, cmr_5_1024 = cmr_1, cmr_3, cmr_5
                            else:
                                image_sar_reg, cor_rmse, disp_rmse, sar_re, sar_re_masked, valid_ratio, cmr_1, cmr_3, cmr_5, valid_mask = out
                                present_ncc = None
                                present_mi = None
                                cmr_1_1024, cmr_3_1024, cmr_5_1024 = cmr_1, cmr_3, cmr_5

                        total_re_loss = total_re_loss + sar_re
                        total_re_masked_loss = total_re_masked_loss + sar_re_masked
                        total_valid_ratio = total_valid_ratio + valid_ratio
                        total_cor_rmse_loss = total_cor_rmse_loss + cor_rmse
                        total_disp_rmse_loss = total_disp_rmse_loss + disp_rmse
                        disp_valid = getattr(self._m, 'last_disp_valid', None)
                        if disp_valid is not None:
                            total_disp_valid_loss = total_disp_valid_loss + disp_valid
                            total_disp_valid_count += 1
                        disp_vec_rmse_px512 = getattr(self._m, 'last_disp_vec_rmse_px512', None)
                        disp_vec_rmse_px1024 = getattr(self._m, 'last_disp_vec_rmse_px1024', None)
                        if disp_vec_rmse_px512 is not None and disp_vec_rmse_px1024 is not None:
                            total_disp_vec_rmse_px512_loss = total_disp_vec_rmse_px512_loss + disp_vec_rmse_px512
                            total_disp_vec_rmse_px1024_loss = total_disp_vec_rmse_px1024_loss + disp_vec_rmse_px1024
                            total_disp_extra_count += 1
                        total_cmr_1 = total_cmr_1 + cmr_1
                        total_cmr_3 = total_cmr_3 + cmr_3
                        total_cmr_5 = total_cmr_5 + cmr_5
                        total_cmr_1_1024 = total_cmr_1_1024 + cmr_1_1024
                        total_cmr_3_1024 = total_cmr_3_1024 + cmr_3_1024
                        total_cmr_5_1024 = total_cmr_5_1024 + cmr_5_1024
                        if present_ncc is not None:
                            total_present_ncc = total_present_ncc + present_ncc
                            total_present_count += 1
                        if present_mi is not None:
                            total_present_mi = total_present_mi + present_mi

                        if it in self.val_vis_index_set:
                            if first_val_stats is None:
                                first_val_stats = tensor_stats(self._m.image_sar_reg)
                                first_val_stats['valid_ratio'] = float(valid_ratio.detach().cpu().item() if hasattr(valid_ratio, 'detach') else valid_ratio)
                                first_val_stats['valid_zero_ratio'] = float((valid_mask <= 0).float().mean().item())
                            if save_val_visualization:
                                sar_reg_for_viz = self._m.image_sar_reg.detach()[0]
                                sar_warp_for_viz = (
                                    image_sar_warp_vis_.detach()[0]
                                    if image_sar_warp_vis_ is not None
                                    else image_sar_warp_.detach()[0]
                                )
                                sar_reg_aff_for_viz = getattr(self._m, 'sar_reg_aff', None)
                                if sar_reg_aff_for_viz is not None:
                                    sar_reg_aff_for_viz = sar_reg_aff_for_viz.detach()[0]
                                try:
                                    if hasattr(self.test_loader.dataset, 'get_original_path'):
                                        opt_path = self.test_loader.dataset.get_original_path(it)
                                    else:
                                        opt_path = self.test_loader.dataset.files_rgb[it]
                                    if hasattr(self.test_loader.dataset, 'get_original_sar_path'):
                                        sar_path = self.test_loader.dataset.get_original_sar_path(it)
                                    else:
                                        sar_path = self.test_loader.dataset.files_sar[it]
                                    opt_img_color = imread_rgb(opt_path)
                                    sar_full = imread_gray(sar_path).to(
                                        device=self._m.theta.device,
                                        dtype=self._m.theta.dtype,
                                    )
                                    with torch.inference_mode():
                                        theta_warp_full = _invert_affine_2x3(
                                            gt_tp_.to(device=sar_full.device, dtype=sar_full.dtype))
                                        sar_warp_full = self._m._stn_affine(
                                            sar_full, theta_warp_full,
                                            padding_mode="zeros", mode="bilinear")
                                        sar_reg_aff_full = self._m._stn_affine(
                                            sar_warp_full, self._m.theta.detach().to(dtype=sar_full.dtype),
                                            padding_mode="zeros", mode="bilinear")
                                        dvf_full = _upsample_dvf(
                                            self._m.dvf_modulated.detach().to(dtype=sar_full.dtype),
                                            sar_full.shape[-2:])
                                        sar_reg_full = self._m._warp_dvf(
                                            sar_reg_aff_full, dvf_full,
                                            padding_mode="zeros", mode="bilinear")
                                    sar_reg_for_viz = sar_reg_full.detach()[0]
                                    sar_warp_for_viz = sar_warp_full.detach()[0]
                                    sar_reg_aff_for_viz = sar_reg_aff_full.detach()[0]
                                except (FileNotFoundError, RuntimeError, AttributeError) as exc:
                                    print(f'[ValViz] Falling back to 512 SAR visualization for idx={it}: {exc}')
                                    opt_img_color = self._m.image_rgb.detach()[0]
                                opt_shape = getattr(opt_img_color, 'shape', None)
                                if opt_shape is not None and len(opt_shape) >= 3 and int(opt_shape[0]) in (1, 3):
                                    target_hw = tuple(int(x) for x in opt_shape[-2:])
                                elif opt_shape is not None and len(opt_shape) >= 2:
                                    target_hw = tuple(int(x) for x in opt_shape[:2])
                                else:
                                    target_hw = (self.config.full_size, self.config.full_size)
                                try:
                                    self.saver.write_val_img(ep=ep, idx=it, model=self._m)
                                    self.saver.write_val_sar_warp(
                                        ep=ep,
                                        idx=it,
                                        sar_warp_img=sar_warp_for_viz,
                                        target_hw=(self.config.full_size, self.config.full_size),
                                    )
                                    self.saver.write_val_checkerboard(
                                        ep=ep,
                                        idx=it,
                                        opt_img=opt_img_color,
                                        sar_reg_img=sar_reg_for_viz,
                                        num_checkers=6,
                                    )
                                    if sar_reg_aff_for_viz is not None:
                                        self.saver.write_val_checkerboard_coarse(
                                            ep=ep,
                                            idx=it,
                                            opt_img=opt_img_color,
                                            sar_reg_img=sar_reg_aff_for_viz,
                                            num_checkers=6,
                                        )
                                    self.saver.write_val_fine_sar_raw(
                                        ep=ep,
                                        idx=it,
                                        sar_reg_img=sar_reg_for_viz,
                                        target_hw=target_hw,
                                    )
                                    self.saver.write_val_fine_sar_interp(
                                        ep=ep,
                                        idx=it,
                                        sar_reg_img=sar_reg_for_viz,
                                        target_hw=target_hw,
                                    )
                                except Exception as exc:
                                    print(f'[ValViz] Skipping visualization ep={ep} idx={it}: {exc}')
                                    torch.cuda.empty_cache()
                        
                        # 测试过程中清理内存
                        del image_sar_, image_rgb_, image_sar_warp_, image_rgb_warp_, gt_tp_, gt_disp_
                        del image_sar_reg, cor_rmse, disp_rmse, sar_re, sar_re_masked, valid_ratio
                        if 'disp_valid' in locals():
                            del disp_valid
                        if 'disp_vec_rmse_px512' in locals():
                            del disp_vec_rmse_px512
                        if 'disp_vec_rmse_px1024' in locals():
                            del disp_vec_rmse_px1024
                        del cmr_1, cmr_3, cmr_5, cmr_1_1024, cmr_3_1024, cmr_5_1024, valid_mask
                        torch.cuda.empty_cache()
                        gc.collect()

                    end = time()
                    p_test_bar.set_description(f'testing  ep: %d | time : {str(round(end - start, 2))}' % ep)
              

                    avg_disp = (total_disp_rmse_loss / len(self.test_loader))
                    avg_disp_valid = (
                        total_disp_valid_loss / total_disp_valid_count
                        if total_disp_valid_count > 0 else None
                    )
                    avg_disp_vec_px512 = (
                        total_disp_vec_rmse_px512_loss / total_disp_extra_count
                        if total_disp_extra_count > 0 else None
                    )
                    avg_disp_vec_px1024 = (
                        total_disp_vec_rmse_px1024_loss / total_disp_extra_count
                        if total_disp_extra_count > 0 else None
                    )
                    avg_cor = (total_cor_rmse_loss / len(self.test_loader))
                    avg_re = total_re_loss / len(self.test_loader)
                    avg_re_masked = total_re_masked_loss / len(self.test_loader)
                    avg_valid_ratio = total_valid_ratio / len(self.test_loader)
                    avg_cmr_1 = total_cmr_1 / len(self.test_loader)
                    avg_cmr_3 = total_cmr_3 / len(self.test_loader)
                    avg_cmr_5 = total_cmr_5 / len(self.test_loader)
                    avg_cmr_1_1024 = total_cmr_1_1024 / len(self.test_loader)
                    avg_cmr_3_1024 = total_cmr_3_1024 / len(self.test_loader)
                    avg_cmr_5_1024 = total_cmr_5_1024 / len(self.test_loader)
                    avg_disp_scalar = float(avg_disp.detach().cpu().item() if hasattr(avg_disp, 'detach') else avg_disp)
                    avg_cor_scalar = float(avg_cor.detach().cpu().item() if hasattr(avg_cor, 'detach') else avg_cor)
                    avg_re_scalar = float(avg_re.detach().cpu().item() if hasattr(avg_re, 'detach') else avg_re)
                    avg_re_masked_scalar = float(avg_re_masked.detach().cpu().item() if hasattr(avg_re_masked, 'detach') else avg_re_masked)
                    avg_valid_ratio_scalar = float(avg_valid_ratio.detach().cpu().item() if hasattr(avg_valid_ratio, 'detach') else avg_valid_ratio)
                    avg_cmr_1_scalar = float(avg_cmr_1.detach().cpu().item() if hasattr(avg_cmr_1, 'detach') else avg_cmr_1)
                    avg_cmr_3_scalar = float(avg_cmr_3.detach().cpu().item() if hasattr(avg_cmr_3, 'detach') else avg_cmr_3)
                    avg_cmr_5_scalar = float(avg_cmr_5.detach().cpu().item() if hasattr(avg_cmr_5, 'detach') else avg_cmr_5)
                    avg_cmr_1_1024_scalar = float(avg_cmr_1_1024.detach().cpu().item() if hasattr(avg_cmr_1_1024, 'detach') else avg_cmr_1_1024)
                    avg_cmr_3_1024_scalar = float(avg_cmr_3_1024.detach().cpu().item() if hasattr(avg_cmr_3_1024, 'detach') else avg_cmr_3_1024)
                    avg_cmr_5_1024_scalar = float(avg_cmr_5_1024.detach().cpu().item() if hasattr(avg_cmr_5_1024, 'detach') else avg_cmr_5_1024)
                    avg_disp_valid_scalar = (
                        float(avg_disp_valid.detach().cpu().item() if hasattr(avg_disp_valid, 'detach') else avg_disp_valid)
                        if avg_disp_valid is not None else None
                    )
                    avg_disp_vec_px512_scalar = (
                        float(avg_disp_vec_px512.detach().cpu().item() if hasattr(avg_disp_vec_px512, 'detach') else avg_disp_vec_px512)
                        if avg_disp_vec_px512 is not None else None
                    )
                    avg_disp_vec_px1024_scalar = (
                        float(avg_disp_vec_px1024.detach().cpu().item() if hasattr(avg_disp_vec_px1024, 'detach') else avg_disp_vec_px1024)
                        if avg_disp_vec_px1024 is not None else None
                    )
                    avg_ncc_scalar = None
                    avg_mi_scalar = None
                    if total_present_count > 0:
                        avg_ncc = total_present_ncc / total_present_count
                        avg_ncc_scalar = float(avg_ncc.detach().cpu().item() if hasattr(avg_ncc, 'detach') else avg_ncc)
                        avg_mi = total_present_mi / total_present_count
                        avg_mi_scalar = float(avg_mi.detach().cpu().item() if hasattr(avg_mi, 'detach') else avg_mi)
                  
                    test_loss_record(
                        self.config, ep=ep, re=avg_re_scalar,
                        re_masked=avg_re_masked_scalar,
                        valid_ratio=avg_valid_ratio_scalar,
                        cor_rmse=avg_cor_scalar,
                        disp_rmse=avg_disp_scalar,
                        disp_valid=avg_disp_valid_scalar,
                        disp_vec_rmse_px512=avg_disp_vec_px512_scalar,
                        disp_vec_rmse_px1024=avg_disp_vec_px1024_scalar,
                        cmr_1=avg_cmr_1_scalar,
                        cmr_3=avg_cmr_3_scalar,
                        cmr_5=avg_cmr_5_scalar,
                        cmr_1_1024=avg_cmr_1_1024_scalar,
                        cmr_3_1024=avg_cmr_3_1024_scalar,
                        cmr_5_1024=avg_cmr_5_1024_scalar,
                    )
                    if avg_ncc_scalar is not None:
                        presentation_loss_record(self.config, ep=ep, ncc=avg_ncc_scalar, mi=avg_mi_scalar)
                    print('Epoch %d validation | re: %.4f | re_masked: %.4f | valid_ratio: %.4f | cor: %.4f | disp: %.6f | disp_valid: %.6f | disp_vec_px512: %.4f | disp_vec_px1024: %.4f | cmr@1px: %.4f | cmr@3px: %.4f | cmr@5px: %.4f | cmr1024@1/3/5: %.4f/%.4f/%.4f'
                          % (
                              ep, avg_re_scalar, avg_re_masked_scalar,
                              avg_valid_ratio_scalar, avg_cor_scalar,
                              avg_disp_scalar,
                              avg_disp_valid_scalar if avg_disp_valid_scalar is not None else float('nan'),
                              avg_disp_vec_px512_scalar if avg_disp_vec_px512_scalar is not None else float('nan'),
                              avg_disp_vec_px1024_scalar if avg_disp_vec_px1024_scalar is not None else float('nan'),
                              avg_cmr_1_scalar, avg_cmr_3_scalar, avg_cmr_5_scalar,
                              avg_cmr_1_1024_scalar, avg_cmr_3_1024_scalar, avg_cmr_5_1024_scalar))
                    if avg_ncc_scalar is not None:
                        print('Epoch %d presentation | NCC: %.4f | MI: %.4f' % (ep, avg_ncc_scalar, avg_mi_scalar))
                    if first_val_stats is not None:
                        print('Epoch %d validation sample | image_sar_reg nan_ratio: %.6f | zero_ratio: %.6f | min: %.6f | max: %.6f | valid_ratio: %.6f | valid_zero_ratio: %.6f'
                              % (ep, first_val_stats['nan_ratio'], first_val_stats['zero_ratio'], first_val_stats['min'], first_val_stats['max'], first_val_stats['valid_ratio'], first_val_stats['valid_zero_ratio']))
                        append_validation_sample_stats(self.config, ep=ep, stats=first_val_stats)

                    metric_values = {
                        're': avg_re_scalar,
                        're_masked': avg_re_masked_scalar,
                        'disp': avg_disp_scalar,
                        'disp_valid': avg_disp_valid_scalar if avg_disp_valid_scalar is not None else float('inf'),
                    }
                    score_value = metric_values.get(best_metric, avg_re_masked_scalar)
                    score_is_valid = math.isfinite(score_value)

                    if score_is_valid and lowest_score > score_value:
                        result = {
                            're': str(avg_re_scalar),
                            're_masked': str(avg_re_masked_scalar),
                            'valid_ratio': str(avg_valid_ratio_scalar),
                            'cor_rmse': str(avg_cor_scalar),
                            'avg_disp': str(avg_disp_scalar),
                            'avg_disp_valid': str(avg_disp_valid_scalar),
                            'avg_disp_vec_px512': str(avg_disp_vec_px512_scalar),
                            'avg_disp_vec_px1024': str(avg_disp_vec_px1024_scalar),
                            'cmr_1px': str(avg_cmr_1_scalar),
                            'cmr_3px': str(avg_cmr_3_scalar),
                            'cmr_5px': str(avg_cmr_5_scalar),
                            'cmr1024_1px': str(avg_cmr_1_1024_scalar),
                            'cmr1024_3px': str(avg_cmr_3_1024_scalar),
                            'cmr1024_5px': str(avg_cmr_5_1024_scalar),
                            'best_metric': best_metric,
                            'best_score': str(score_value),
                        }
                        if avg_ncc_scalar is not None:
                            result['ncc'] = str(avg_ncc_scalar)
                            result['mi'] = str(avg_mi_scalar)
                        lowest_score = score_value

                    if self.config.save_top_k > 0 and score_is_valid:
                        checkpoint_name = (
                            f'{self.config.data_name}_top_ep{ep:04d}_'
                            f'{best_metric}{score_value:.6f}.pth')
                        checkpoint_path = self.saver.save_named_model(checkpoint_name, self._m, epoch=ep)
                        self.best_checkpoints.append({
                            'score': score_value,
                            'epoch': ep,
                            'filename': checkpoint_name,
                            'path': checkpoint_path,
                        })
                        self.best_checkpoints.sort(key=lambda item: item['score'])

                        if len(self.best_checkpoints) > self.config.save_top_k:
                            removed_checkpoint = self.best_checkpoints.pop()
                            self.saver.remove_model(removed_checkpoint['filename'])
                    
                    # 测试结束后清理内存
                    del total_re_loss, total_re_masked_loss, total_valid_ratio
                    del total_cor_rmse_loss, total_disp_rmse_loss
                    del total_disp_valid_loss, total_disp_valid_count
                    del total_disp_vec_rmse_px512_loss, total_disp_vec_rmse_px1024_loss, total_disp_extra_count
                    del total_cmr_1, total_cmr_3, total_cmr_5
                    del total_cmr_1_1024, total_cmr_3_1024, total_cmr_5_1024
                    del avg_re, avg_re_masked, avg_valid_ratio, avg_cor, avg_disp
                    del avg_disp_valid
                    del avg_disp_vec_px512, avg_disp_vec_px1024
                    del avg_cmr_1, avg_cmr_3, avg_cmr_5
                    del avg_cmr_1_1024, avg_cmr_3_1024, avg_cmr_5_1024
                    torch.cuda.empty_cache()
                    gc.collect()
                else:
                    print('No test data available, skipping test phase')

            if self.config.n_ep_decay > -1:     # 从那个epoch开始减少学习率
                self._m.update_lr()
        if hasattr(self.config, 'result_save_path'):
            address_dict['result_save_path'] = self.config.result_save_path
        method_dict={'method':'opt_sar','id':0,'batch_size':self.config.batch_size,'epoch':self.config.n_ep}
        set_result(result=result,method_dict=method_dict)


    



def train_loss_record(config, ep, tp_loss, disp_loss, lr, advanced_losses=None):
    os.makedirs(config.train_logs_dir, exist_ok=True)
    log_path = os.path.join(config.train_logs_dir, 'train_log.txt')
    tp_loss_v = _to_float(tp_loss)
    disp_loss_v = _to_float(disp_loss)
    lr_v = _to_float(lr)

    base_msg = 'No.%d Epoch: tp_loss:%.6f | disp_loss:%.6f | lr:%.6f' % (ep, tp_loss_v, disp_loss_v, lr_v)
    if advanced_losses:
        advanced_msg = (
            ' | L_total:%.6f | L_sim:%.6f | L_evidential:%.6f | L_DDS:%.6f | L_tp:%.6f | L_disp:%.6f'
            % (
                _to_float(advanced_losses.get('L_total', 0.0)),
                _to_float(advanced_losses.get('L_sim', 0.0)),
                _to_float(advanced_losses.get('L_evidential', 0.0)),
                _to_float(advanced_losses.get('L_DDS', advanced_losses.get('L_GCL', 0.0))),
                _to_float(advanced_losses.get('L_tp', 0.0)),
                _to_float(advanced_losses.get('L_disp', 0.0)),
            )
        )
        base_msg = base_msg + advanced_msg
        # SAR fidelity losses
        if 'L_sar_fid' in advanced_losses:
            base_msg += ' | L_sar_fid:%.6f' % _to_float(advanced_losses.get('L_sar_fid', 0.0))
        if 'L_disp_valid' in advanced_losses:
            base_msg += ' | L_disp_valid:%.6f' % _to_float(advanced_losses.get('L_disp_valid', 0.0))
        if 'L_disp_vec_rmse_px' in advanced_losses:
            base_msg += ' | L_disp_vec_rmse_px:%.4f' % _to_float(advanced_losses.get('L_disp_vec_rmse_px', 0.0))
        if 'L_sar_border' in advanced_losses:
            base_msg += ' | L_sar_border:%.6f' % _to_float(advanced_losses.get('L_sar_border', 0.0))
        if 'L_sar_mi' in advanced_losses:
            base_msg += ' | L_sar_mi:%.6f' % _to_float(advanced_losses.get('L_sar_mi', 0.0))
        for compact_key in ('L_compact_coarse', 'L_compact_fine',
                            'L_compact_base'):
            if compact_key in advanced_losses:
                base_msg += ' | %s:%.6f' % (
                    compact_key, _to_float(advanced_losses[compact_key]))
        # Confidence & evidence regularisation (NEW)
        if 'L_conf_reg' in advanced_losses:
            base_msg += ' | L_conf_reg:%.6f' % _to_float(advanced_losses.get('L_conf_reg', 0.0))
        if 'L_evid_reg' in advanced_losses:
            base_msg += ' | L_evid_reg:%.6f' % _to_float(advanced_losses.get('L_evid_reg', 0.0))
        if 'L_unc_floor' in advanced_losses:
            base_msg += ' | L_unc_floor:%.6f' % _to_float(advanced_losses.get('L_unc_floor', 0.0))
        if 'L_unc_target' in advanced_losses:
            base_msg += ' | L_unc_target:%.6f' % _to_float(advanced_losses.get('L_unc_target', 0.0))
        # Evidence statistics (NEW)
        if 'R_mean' in advanced_losses:
            base_msg += ' | R_mean:%.4f' % _to_float(advanced_losses.get('R_mean', 0.0))
        if 'u_a_mean' in advanced_losses:
            base_msg += ' | u_a:%.4f' % _to_float(advanced_losses.get('u_a_mean', 0.0))
        if 'u_e_mean' in advanced_losses:
            base_msg += ' | u_e:%.4f' % _to_float(advanced_losses.get('u_e_mean', 0.0))
        if 'u_a_raw_mean' in advanced_losses:
            base_msg += ' | u_a_raw:%.4f' % _to_float(advanced_losses.get('u_a_raw_mean', 0.0))
        if 'u_e_raw_mean' in advanced_losses:
            base_msg += ' | u_e_raw:%.4f' % _to_float(advanced_losses.get('u_e_raw_mean', 0.0))
        if 'u_e_clip_ratio' in advanced_losses:
            base_msg += ' | u_e_clip:%.4f' % _to_float(advanced_losses.get('u_e_clip_ratio', 0.0))
        if 'eta_mean' in advanced_losses:
            base_msg += ' | eta:%.6f' % _to_float(advanced_losses.get('eta_mean', 0.0))
        if 'kappa_m1_mean' in advanced_losses:
            base_msg += ' | kappa_m1:%.4f' % _to_float(advanced_losses.get('kappa_m1_mean', 0.0))
        if 'rho_mean' in advanced_losses:
            base_msg += ' | rho:%.4f' % _to_float(advanced_losses.get('rho_mean', 0.0))
        if 'valid_ratio' in advanced_losses:
            base_msg += ' | valid_ratio:%.4f' % _to_float(advanced_losses.get('valid_ratio', 0.0))
        if 'theta_abs_max' in advanced_losses:
            base_msg += ' | theta_abs_max:%.4f' % _to_float(advanced_losses.get('theta_abs_max', 0.0))
        if 'gamma_abs_max' in advanced_losses:
            base_msg += ' | gamma_abs_max:%.4f' % _to_float(advanced_losses.get('gamma_abs_max', 0.0))
        if 'dvf_abs_max' in advanced_losses:
            base_msg += ' | dvf_abs_max:%.4f' % _to_float(advanced_losses.get('dvf_abs_max', 0.0))
        if 'grad_norm' in advanced_losses:
            base_msg += ' | grad_norm:%.4f' % _to_float(advanced_losses.get('grad_norm', 0.0))
        if 'skipped_steps' in advanced_losses:
            base_msg += ' | skipped_steps:%.2f' % _to_float(advanced_losses.get('skipped_steps', 0.0))

    with open(log_path, 'a') as f:
        f.write(base_msg + ' \n')


def test_loss_record(config, ep, re, re_masked, valid_ratio, cor_rmse, disp_rmse,
                     cmr_1, cmr_3, cmr_5,
                     disp_valid=None,
                     disp_vec_rmse_px512=None, disp_vec_rmse_px1024=None,
                     cmr_1_1024=0.0, cmr_3_1024=0.0, cmr_5_1024=0.0):
    os.makedirs(config.test_logs_dir, exist_ok=True)
    log_path = os.path.join(config.test_logs_dir, 'test_log.txt')
    if disp_valid is None:
        disp_valid = float('nan')
    if disp_vec_rmse_px512 is None:
        disp_vec_rmse_px512 = float('nan')
    if disp_vec_rmse_px1024 is None:
        disp_vec_rmse_px1024 = float('nan')
    with open(log_path, 'a') as f:
        f.write('No.%d Epoch: re:%.4f | re_masked:%.4f | valid_ratio:%.4f | cor:%.4f | disp:%.6f | disp_valid:%.6f | disp_vec_rmse_px512:%.4f | disp_vec_rmse_px1024:%.4f | cmr@1px:%.4f | cmr@3px:%.4f | cmr@5px:%.4f | cmr1024@1/3/5:%.4f/%.4f/%.4f \n'
                % (ep, re, re_masked, valid_ratio, cor_rmse,
                   disp_rmse, disp_valid, disp_vec_rmse_px512, disp_vec_rmse_px1024,
                   cmr_1, cmr_3, cmr_5, cmr_1_1024, cmr_3_1024, cmr_5_1024))


def presentation_loss_record(config, ep, ncc, mi=None):
    os.makedirs(config.present_logs_dir, exist_ok=True)
    log_path = os.path.join(config.present_logs_dir, 'presentation_log.txt')
    with open(log_path, 'a') as f:
        if mi is None:
            f.write('No.%d Epoch: ncc:%.6f \n' % (ep, ncc))
        else:
            f.write('No.%d Epoch: ncc:%.6f | mi:%.6f \n' % (ep, ncc, mi))


def append_validation_sample_stats(config, ep, stats):
    os.makedirs(config.test_logs_dir, exist_ok=True)
    log_path = os.path.join(config.test_logs_dir, 'test_log.txt')
    with open(log_path, 'a') as f:
        f.write('No.%d ValidationSample: image_sar_reg nan_ratio:%.6f | zero_ratio:%.6f | min:%.6f | max:%.6f | valid_ratio:%.6f | valid_zero_ratio:%.6f \n'
                % (ep, stats['nan_ratio'], stats['zero_ratio'], stats['min'], stats['max'], stats['valid_ratio'], stats['valid_zero_ratio']))


if __name__ == '__main__':
    config = TrainOptions().parse()
    Train_and_test(config).train_and_test()
