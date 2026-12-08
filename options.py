import argparse


class TrainOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # ---- data related ----
        self.parser.add_argument('--bright_data_dir', type=str,
                                 default='data/BRIGHT',
                                 help='Bright dataset root (contains pre-event/, post-event/, *_set.txt)')
        self.parser.add_argument('--split_suffix', type=str, default='',
                                 help='suffix for Bright split files, e.g. _tiny')
        self.parser.add_argument('--train_size', type=int, default=512,
                                 help='training input size (resize Bright images to this)')
        self.parser.add_argument('--full_size', type=int, default=1024,
                                 help='full resolution for visualization reference images')
        self.parser.add_argument('--batch_size', type=int, default=8, help='batch_size')
        self.parser.add_argument('--nThreads', type=int, default=4, help='cpu threads')
        self.parser.add_argument('--train', action='store_true', default=True,
                                 help='Train mode or test mode')
        self.parser.add_argument('--data_name', type=str, default='Bright_512',
                                 help='name of the dataset (used for saving paths)')

        # ---- generate data ----
        self.parser.add_argument('--rotation', type=int, default=20)
        self.parser.add_argument('--translation', type=float, default=20)
        self.parser.add_argument('--scaling', type=float, default=0.2)
        self.parser.add_argument('--affine_uniform_scaling', type=int, default=1,
                                 choices=[0, 1],
                                 help='use one shared 2D scale factor for x/y affine scaling')
        self.parser.add_argument('--dim', type=int, default=2)
        self.parser.add_argument('--affine_padding_mode', type=str, default='sample',
                                 choices=['zeros', 'border', 'reflection', 'sample', 'random', 'mean'],
                                 help='padding/fill mode for model inputs during synthetic affine warp')
        self.parser.add_argument('--vis_padding_mode', type=str, default='zeros',
                                 choices=['zeros', 'border', 'reflection'],
                                 help='padding mode for validation visualisations')

        # ---- output related ----
        self.parser.add_argument('--train_img_dir', type=str, default='./Bright_results2',
                                 help='save path for training process visualization')
        self.parser.add_argument('--model_dir', type=str, default='./Bright_model_save2',
                                 help='save path for model weights')
        self.parser.add_argument('--result_save_path', type=str,
                                 default='./Bright_results/Bright_result2.xlsx',
                                 help='save path for experiment result table')

        # ---- training related ----
        self.parser.add_argument('--lr_policy', type=str, default='lambda', help='')
        self.parser.add_argument('--n_ep', type=int, default=300, help='epoch')
        self.parser.add_argument('--validation_dense_start', type=int, default=250,
                                 help='validate every epoch after this epoch; earlier validation keeps the legacy schedule')
        self.parser.add_argument('--n_ep_decay', type=int, default=150,
                                 help='which epoch starts to reduce the learning rate, -1: no decay')
        self.parser.add_argument('--save_top_k', type=int, default=5,
                                 help='number of best checkpoints to keep')
        self.parser.add_argument('--disable_val_visualization', type=int, default=0,
                                 choices=[0, 1],
                                 help='skip train/validation visualization image writing when set to 1')
        self.parser.add_argument('--lr', type=float, default=1e-4, help='base learning rate')
        self.parser.add_argument('--grad_clip', type=float, default=5.0,
                                 help='gradient clipping max norm; <=0 disables clipping')
        self.parser.add_argument('--skip_nonfinite_steps', type=int, default=1,
                                 choices=[0, 1],
                                 help='skip optimizer step when loss or grad norm is NaN/Inf')
        self.parser.add_argument('--best_metric', type=str, default='re_masked',
                                 choices=['re_masked', 'disp', 'disp_valid', 're'],
                                 help='metric used to rank top-k checkpoints; lower is better')
        self.parser.add_argument('--gpu_ids', type=str, default='0',
                                 help='GPU ids for multi-GPU training, e.g. "0,1"')
        self.parser.add_argument('--model_variant', type=str, default='advanced',
                                 choices=['advanced', 'baseline', 'hybrid'],
                                 help='training model variant')
        self.parser.add_argument('--resume_path', type=str, default='',
                                 help='checkpoint path for resume training')
        self.parser.add_argument('--resume_strict', type=int, default=1, choices=[0, 1],
                                 help='strict load state dict')
        self.parser.add_argument('--resume_load_optimizer', type=int, default=1,
                                 choices=[0, 1],
                                 help='load optimizer state when resuming')
        self.parser.add_argument('--resume_reset_eta_head', type=int, default=0,
                                 choices=[0, 1],
                                 help='reset only Evidential U-Net eta output channels after loading a saturated checkpoint')
        self.parser.add_argument('--resume_reset_evidence_head', type=int, default=0,
                                 choices=[0, 1],
                                 help='reset Evidential U-Net eta/kappa/rho channels after loading a collapsed checkpoint')

        # ---- coarse registration (LoFTR + confidence) ----
        self.parser.add_argument('--adv_loftr_feat_dim', type=int, default=128,
                                 help='LoFTR feature dimension')
        self.parser.add_argument('--adv_loftr_blocks', type=int, default=2,
                                 help='number of LoFTR transformer blocks')
        self.parser.add_argument('--adv_loftr_heads', type=int, default=8,
                                 help='number of attention heads')
        self.parser.add_argument('--adv_conf_temperature', type=float, default=0.1,
                                 help='temperature for correlation softmax in matching confidence')
        self.parser.add_argument('--adv_use_confidence_weighting', type=int, default=1,
                                 choices=[0, 1],
                                 help='use matching-confidence weighted pooling in the affine head')
        self.parser.add_argument('--adv_use_coarse_conf_input', type=int, default=0,
                                 choices=[0, 1],
                                 help='feed coarse confidence map into fine U-Net (1=yes)')

        # ---- fine registration (Evidential U-Net + reliability) ----
        self.parser.add_argument('--adv_unet_base_channels', type=int, default=32,
                                 help='base channel count for Evidential U-Net')
        self.parser.add_argument('--adv_reliability_floor', type=float, default=0.1,
                                 help='R_min: minimum reliability weight (0=ignore, 0.1=conservative)')
        self.parser.add_argument('--adv_max_dvf', type=float, default=0.2,
                                 help='max absolute normalized residual DVF after tanh bounding')
        self.parser.add_argument('--adv_bound_deterministic_dvf', type=int, default=0,
                                 choices=[0, 1],
                                 help='bound Hybrid deterministic DVF with the same tanh range as EvidentialUNet')
        self.parser.add_argument('--adv_max_evidence', type=float, default=50.0,
                                 help='upper clamp for evidential eta/kappa/rho to avoid NaN')
        self.parser.add_argument('--adv_min_evidence', type=float, default=0.0,
                                 help='optional lower floor for eta evidence; keep 0.0 unless explicitly ablated')
        self.parser.add_argument('--adv_min_rho', type=float, default=0.0,
                                 help='optional lower floor for NIG rho/v; keep 0.0 unless explicitly ablated')
        self.parser.add_argument('--adv_eta_init', type=float, default=0.2,
                                 help='eta value used when resume_reset_eta_head=1')
        self.parser.add_argument('--adv_kappa_m1_init', type=float, default=1.0,
                                 help='kappa-1 value used when resume_reset_evidence_head=1')
        self.parser.add_argument('--adv_rho_init', type=float, default=0.5,
                                 help='rho value used when resume_reset_evidence_head=1')
        self.parser.add_argument('--adv_max_uncertainty', type=float, default=50.0,
                                 help='upper clamp for aleatoric/epistemic uncertainty')
        self.parser.add_argument('--adv_evidential_target', type=str, default='zero',
                                 choices=['zero', 'residual'],
                                 help='DVF target for NIG: zero matches original behavior; residual is an explicit supervised ablation')

        # ---- loss weights ----
        self.parser.add_argument('--adv_w_tp', type=float, default=1.0,
                                 help='weight of coarse four-point RMSE loss')
        self.parser.add_argument('--adv_w_disp', type=float, default=1.0,
                                 help='weight of dense displacement RMSE loss')
        self.parser.add_argument('--adv_w_sim', type=float, default=0.0,
                                 help='weight of cross-modal local-NCC loss (0 for SAR-fidelity setting)')
        self.parser.add_argument('--adv_w_evidential', type=float, default=0.1,
                                 help='weight of evidential NIG loss')
        self.parser.add_argument('--adv_w_gcl', type=float, default=0.05,
                                 help='weight of legacy DVF total-variation loss')
        self.parser.add_argument('--adv_w_dvf_l2', type=float, default=0.02,
                                 help='weight of Hybrid deterministic DVF L2 regularisation')
        self.parser.add_argument('--adv_w_sar_fid', type=float, default=10.0,
                                 help='weight of valid-domain SAR radiometric-structural distortion loss (pixel+gradient)')
        self.parser.add_argument('--adv_sar_fidelity_mode', type=str, default='legacy',
                                 choices=['legacy', 'simplified'],
                                 help='SAR fidelity formula: legacy L1/L2/gradient or simplified intensity/gradient')
        self.parser.add_argument('--adv_w_sar_border', type=float, default=1.0,
                                 help='weight of SAR invalid-border suppression loss')
        self.parser.add_argument('--adv_w_sar_mi', type=float, default=0.0,
                                 help='weight of existing masked SAR-SAR normalized-MI loss (optional)')
        # ---- NEW: confidence & evidence regularisation ----
        self.parser.add_argument('--adv_w_conf_reg', type=float, default=0.01,
                                 help='weight of confidence entropy regularisation')
        self.parser.add_argument('--adv_w_evid_reg', type=float, default=0.01,
                                 help='weight of evidence uncertainty regularisation')
        self.parser.add_argument('--adv_w_unc_floor', type=float, default=0.0,
                                 help='weight of optional uncertainty floor anti-collapse regularisation')
        self.parser.add_argument('--adv_unc_floor', type=float, default=0.5,
                                 help='minimum total uncertainty target used when adv_w_unc_floor > 0')
        self.parser.add_argument('--adv_w_unc_target', type=float, default=0.0,
                                 help='weight of optional mean uncertainty calibration regularisation')
        self.parser.add_argument('--adv_unc_target', type=float, default=3.0,
                                 help='mean total uncertainty target used when adv_w_unc_target > 0')
        self.parser.add_argument('--adv_ncc_window', type=int, default=9,
                                 help='window size for local NCC')

        # ---- test related ----
        self.parser.add_argument('--train_logs_dir', type=str, default='./Bright_logs/train2',
                                 help='Save path for training information')
        self.parser.add_argument('--test_logs_dir', type=str, default='./Bright_logs/test2',
                                 help='Save path for testing information')
        self.parser.add_argument('--present_logs_dir', type=str, default='./Bright_logs/presentation2',
                                 help='Save path for presentation-quality metrics')
        self.parser.add_argument('--present_metric', type=str, default='both',
                                 choices=['ncc', 'mi', 'both'],
                                 help='presentation metric type')
        self.parser.add_argument('--present_mi_bins', type=int, default=64,
                                 help='histogram bins for MI evaluation')
        self.parser.add_argument('--re_scale', type=float, default=255.0,
                                 help='scale factor for RE L1 metric')
        self.parser.add_argument('--val_warp_seed', type=int, default=2026,
                                 help='fixed random seed base for validation warp reproducibility')
        self.parser.add_argument('--val_warp_min_abs', type=float, default=0.35,
                                 help='minimum absolute random factor for visible val warp (0 disables)')
        self.parser.add_argument('--val_fixed_vis_num', type=int, default=10,
                                 help='number of fixed val visualization samples with deterministic warp')

    def parse(self):
        self.opt = self.parser.parse_args()
        args = vars(self.opt)
        print('\n--- train and test settings ---')
        for name, value in sorted(args.items()):
            print('%s: %s' % (str(name), str(value)))
        return self.opt
