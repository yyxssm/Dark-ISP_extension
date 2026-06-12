_base_ = [
    '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_160k.py',
]

import os
def scale_iter_config(
    base_max_iters,
    base_val_interval,
    base_global_batch,
    cur_batch_size_per_gpu,
    accumulative_counts=1,
):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    cur_global_batch = cur_batch_size_per_gpu * world_size * accumulative_counts
    ratio = base_global_batch / cur_global_batch
    max_iters = max(1, int(round(base_max_iters * ratio)))
    val_interval = max(1, int(round(base_val_interval * ratio)))
    return max_iters, val_interval, cur_global_batch


# ============================================================
# ISP + Swin-B + UPerHead（去掉 SODHead Retinex 分解）
# bypass_disentangle=True: ISP 增强后的 RGB 直接喂给 Swin-B
# decode_head 用 UPerHead 单路 loss，不用 IAParser 三路 loss
# ============================================================
training_stage = 'joint_all'
stage_pretrained_ckpt = None
accumulative_counts = 1

if training_stage == 'seg_only':
    segmentation_mode = True
    freeze_isp_epochs = 999
    isp_update_interval = 1
    isp_lr_mult = 0.0
    base_max_iters = 80000 * 4
    batch_size = 4
    learning_rate = 0.00006
    base_val_interval = 500

if training_stage == 'joint_all':
    segmentation_mode = True
    freeze_isp_epochs = 0
    isp_update_interval = 1
    isp_lr_mult = 1.0
    base_max_iters = 80000 * 4
    batch_size = 4
    learning_rate = 0.00006
    base_val_interval = 500

_swin_init_cfg = dict(
    type='Pretrained',
    checkpoint='trained_ckpt/swin_base_patch4_window7_224_22k_20220317-4f79f7c0.pth',
    ignore_mismatched=True)
_isp_pretrained = "trained_ckpt/NightCIty_seg_v9_isp_linear_softclamp_iter_4000.pth"
loss_weight_schedule = dict(
    warmup_iters=0,
    seg_loss_start_iter=0,
    cosine_anneal_end_iter=0,
    enh_loss_weight=[0.2, 0.2],
    seg_loss_weight=[1.0, 1.0],
    freeze_seg_during_warmup=False,
)

if stage_pretrained_ckpt is not None:
    load_from = stage_pretrained_ckpt
    _swin_init_cfg = None
    _isp_pretrained = None

train_img_path = 'train/raw_npz_1024x512'
train_ann_path = 'train/lbl_1024x512'
val_img_path = 'val/raw_npz_1024x512'
val_ann_path = 'val/lbl_1024x512'
crop_size = (512, 512)

max_iters, _, real_global_batch = scale_iter_config(
    base_max_iters=base_max_iters,
    base_val_interval=base_val_interval,
    base_global_batch=8,
    cur_batch_size_per_gpu=batch_size,
    accumulative_counts=accumulative_counts,
)
val_interval = 500

norm_cfg = dict(type='SyncBN', requires_grad=True)
backbone_norm_cfg = dict(type='LN', requires_grad=True)

data_preprocessor = dict(
    type='SegRAWDataPreProcessor',
    pad_size_divisor=32,
    pad_val=0,
    seg_pad_val=255)

model = dict(
    type='RAWEncoderDecoder',
    segmentation_mode=segmentation_mode,
    freeze_isp_epochs=freeze_isp_epochs,
    isp_update_interval=isp_update_interval,
    loss_weight_schedule=loss_weight_schedule,
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='DarkISP_RAW_DTP_SwinTransformer',
        normal_image_root='data/nightcity-fine/val/defaultISP_rgb_1024x512',
        dark_image_root='data/nightcity-fine/val/dark_rgb_from_npz_1024x512',
        init_cfg=None,
        isp_pretrained=_isp_pretrained,
        bypass_disentangle=True,
        swin_backbone=dict(
            type='SwinTransformer',
            pretrain_img_size=224,
            in_channels=3,
            embed_dims=128,
            patch_size=4,
            window_size=7,
            mlp_ratio=4,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            strides=(4, 2, 2, 2),
            out_indices=(0, 1, 2, 3),
            qkv_bias=True,
            qk_scale=None,
            patch_norm=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.3,
            use_abs_pos_embed=False,
            act_cfg=dict(type='GELU'),
            norm_cfg=backbone_norm_cfg,
            init_cfg=_swin_init_cfg),
        disentangle_head=dict(
            type='SODHead',
            channels=32,
            in_channels=4,
            ill_embeds_op='-',
            clip=False,
            norm_cfg=dict(type='IN2d', requires_grad=True),
            init_cfg=dict(
                type='Kaiming',
                override=dict(
                    type='Constant',
                    layer='Conv2d',
                    name='reflectance_output',
                    val=0.0,
                    bias=0.5)),
            loss_smooth=dict(type='SmoothLoss', loss_weight=0.01),
            loss_retinex=dict(
                type='PixelLoss', loss_weight=1.0, loss_type='L2')),
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 6, 40, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        w_lut=True,
        light_mode='low',
        lut_dim=32,
        k_size=3,
        fea_c_s=[64, 128, 320],
        ada_c_s=[16, 32, 64],
        mid_c_s=[64, 96, 128],
        merge_ratio=1.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        ISP_version='v3_n2s_ccm_global_map_v2',
        pred_nonlinear_map_channels=3,
        continuous_gamma=True,
        enable_local_linear=True,
        enable_global_linear=False,
        enable_nonlinear=True,
        fixed_nonlinear_gamma=None,  # 2.2, None
        nonlinear_use_res_flag=False,
        loss_mat_start_epoch=100,
        group_norm_num=8,
        normalized_linear_camera_params=None,
        local_contrast_loss_row=False,
        chromaticity_loss_linear_local_ccm_weight=1.0,
        chromaticity_loss_linear_local_ccm_type='L1_n2s',
        chromaticity_loss_linear_glo_ccm_weight=0.0,
        chromaticity_loss_linear_glo_ccm_type='L1',
        chromaticity_loss_nonlinear_weight=5.0,
        chromaticity_loss_nonlinear_type='L1',
        chromaticity_dark_pixels_threshold=0.1,
        chroma_lc_spa_loss_nonlinear_weight=0.0,
        chromaticity_ignore_dark_pixels=False,
        exposure_loss_weight=[0, 5, 5],
        expousre_loss_type=['L1', 'L1'],
        exposure_loss_target=0.5,
        adaptive_lift_ratio=1.0,
        exposure_loss_patch_size=4,
        exposure_loss_no_suppress_light_pixels=True,
        exposure_ignore_dark_pixels=False,
        exposure_ignore_dark_pixels_threshold=0.007,
        ranking_bound=[1.2, 2.0],
        ranking_max_patchs=1000,
        exposure_patch_ranking_loss_nonlinear_weight=[5.0, 0.0],
        exposure_patch_ranking_loss_min_diff=0.03,
        L_spa_4D_cosine_loss_linear_local_ccm_weight=0.0,
        L_spa_4D_cosine_loss_linear_global_ccm_weight=0.0,
        L_spa_4D_cosine_loss_nonlinear_weight=0.0,
        relaxed_L_color_nonlinear_weight=0.0,
        relaxed_L_color_nonlinear_type='L2',
        relaxed_L_color_nonlinear_margin=0.1,
        linear_global_y_tv_loss_use_edge_weight=True,
        linear_global_y_tv_loss_reverse_dark_weight=0.0,
        linear_global_cbcr_tv_loss_use_edge_weight=True,
        linear_global_cbcr_tv_loss_reverse_dark_weight=0.0,
        nonlinear_y_tv_loss_use_edge_weight=True,
        nonlinear_y_tv_loss_reverse_dark_weight=0.0,
        nonlinear_cbcr_tv_loss_use_edge_weight=True,
        nonlinear_cbcr_tv_loss_reverse_dark_weight=0.0,
        linear_global_ccm_param_tv_loss_use_edge_weight=True,
        linear_global_ccm_param_tv_loss_reverse_dark_weight=0.0,
        linear_global_ccm_param_tv_loss_relative=False,
        nonlinear_param_tv_loss_use_edge_weight=True,
        nonlinear_param_tv_loss_reverse_dark_weight=0.0,
        nonlinear_param_tv_loss_relative=False,
        nonlinear_cb_spa_loss_weight=0.0,
        nonlinear_cr_spa_loss_weight=0.0,
        n2s_loss_linear_weight=-1.0,
        n2s_loss_linear_glo_ccm_weight=-1.0,
        n2s_loss_nonlinear_weight=-1.0,
        img_type_for_loss='nonlinear',
        edge_weight_dilate_radius=2,
        canny_low_threshold=0.02,
        canny_high_threshold=0.05,
    ),
    decode_head=dict(
        type='UPerHead',
        in_channels=[128, 256, 512, 1024],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=512,
        dropout_ratio=0.1,
        num_classes=19,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            avg_non_ignore=True)),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=512,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=19,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4,
            avg_non_ignore=True)),
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(480, 480)))


# ============================================================
# Dataset settings
# ============================================================
dataset_type = 'CityscapesDataset'
data_root = 'data/nightcity-fine'

backend_args = None

train_pipeline = [
    dict(type='LoadRAWImageFromFile', backend_args=backend_args, postfix='npz'),
    dict(
        type='RAWDomainAugment',
        prob=0.5,
        exposure_prob=0.8,
        exposure_range=(0.75, 1.35),
        wb_prob=0.5,
        wb_gain_range=(0.9, 1.1),
        noise_prob=0.5,
        shot_noise_range=(0.0, 0.0015),
        read_noise_range=(0.0, 0.0007),
        black_level_prob=0.2,
        black_level_range=(-16.0, 16.0),
        update_wb_meta=False),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(
        type='RandomResize',
        scale=(1024, 512),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='PackSegInputs',
        meta_keys=('img_path', 'seg_map_path', 'ori_shape',
                    'img_shape', 'pad_shape', 'scale_factor', 'flip',
                    'flip_direction', 'reduce_zero_label',
                    'iso', 'wb', 'white_level', 'black_level', 'ccm',
                    'raw_pattern', 'exp_time', 'ratio'))
]

test_pipeline = [
    dict(type='LoadRAWImageFromFile', backend_args=backend_args, postfix='npz'),
    dict(type='Resize', scale=(1024, 512), keep_ratio=True),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(
        type='PackSegInputs',
        meta_keys=('img_path', 'seg_map_path', 'ori_shape',
                    'img_shape', 'pad_shape', 'scale_factor', 'flip',
                    'flip_direction', 'reduce_zero_label',
                    'iso', 'wb', 'white_level', 'black_level', 'ccm',
                    'raw_pattern', 'exp_time', 'ratio'))
]

raw_meta_keys = ('img_path', 'seg_map_path', 'ori_shape',
                 'img_shape', 'pad_shape', 'scale_factor', 'flip',
                 'flip_direction', 'reduce_zero_label',
                 'iso', 'wb', 'white_level', 'black_level', 'ccm',
                 'raw_pattern', 'exp_time', 'ratio')
img_ratios = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
# img_ratios = [1.0]
tta_pipeline = [
    dict(type='LoadRAWImageFromFile', backend_args=backend_args, postfix='npz'),
    dict(
        type='TestTimeAug',
        transforms=[
            [
                dict(type='Resize', scale_factor=r, keep_ratio=True)
                for r in img_ratios
            ],
            [
                dict(type='RandomFlip', prob=0., direction='horizontal'),
                dict(type='RandomFlip', prob=1., direction='horizontal')
            ],
            [dict(type='LoadAnnotations', reduce_zero_label=False)],
            [dict(type='PackSegInputs', meta_keys=raw_meta_keys)]
        ])
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        img_suffix='.npz',
        seg_map_suffix='_trainIds.png',
        reduce_zero_label=False,
        data_prefix=dict(
            img_path=train_img_path,
            seg_map_path=train_ann_path),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        img_suffix='.npz',
        seg_map_suffix='_trainIds.png',
        reduce_zero_label=False,
        data_prefix=dict(
            img_path=val_img_path,
            seg_map_path=val_ann_path),
        pipeline=test_pipeline))

test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
if os.environ.get('DEVICE_TYPE', '').strip().lower() == 'npu':
    val_evaluator['collect_device'] = 'npu'
test_evaluator = val_evaluator


# ============================================================
# Optimizer & Scheduler
# ============================================================
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=learning_rate, betas=(0.9, 0.999), weight_decay=0.01),
    clip_grad=dict(max_norm=1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=1.0),
            'backbone.params_predictor': dict(lr_mult=isp_lr_mult),
            'backbone.nonlinear': dict(lr_mult=isp_lr_mult),
        }))

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-6,
        power=0.9,
        begin=0,
        end=max_iters,
        by_epoch=False)]

train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters, val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

auto_scale_lr = dict(enable=False, base_batch_size=8)
find_unused_parameters = False

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=val_interval*3,
        save_best=['mIoU'],
        rule='greater'
    ),
    
    # 可视化拼接图
    visualization=dict(
        type='SegRAWVisualizationHook',
        draw=True,
        interval=1,
        vis_detail=False,
    ),
    
    # # 只可视化增强后的 RGB 图和预测分割图，并计算增强图的质量指标（PSNR/SSIM）
    # visualization=dict(
    #     type='SegRAWVisualizationHook',
    #     draw=True,
    #     interval=1,
    #     single_image_source='enhanced_img_metric_size',
    #     single_image_bbox_type='pred',
    #     calculate_image_quality=True,
    #     quality_normal_image_root='data/nightcity-fine/val/defaultISP_rgb_1024x512',
    #     quality_dark_image_root='data/nightcity-fine/val/dark_rgb_from_npz_1024x512',
    #     metrics_print_interval=5,
    # ),
    
)
