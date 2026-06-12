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
    # 分布式训练时 torchrun / dist launcher 通常会注入 WORLD_SIZE
    world_size = int(os.environ.get('WORLD_SIZE', '1'))

    cur_global_batch = cur_batch_size_per_gpu * world_size * accumulative_counts
    ratio = base_global_batch / cur_global_batch

    max_iters = max(1, int(round(base_max_iters * ratio)))
    val_interval = max(1, int(round(base_val_interval * ratio)))

    return max_iters, val_interval, cur_global_batch


# ============================================================
# 训练模式配置（核心开关）- 同步自 det 框架
# ============================================================
# 支持4种训练模式：
#   'isp_only'      - 阶段1: 只训练ISP，不训练分割头
#   'seg_only'      - 阶段2: 冻结ISP，只训练分割头
#   'joint_finetune'- 阶段3: ISP和分割头联合微调
#   'joint_all'     - 一次训练完（先冻结ISP训练分割头N个epoch，再联合训练）

debug = True
debug = False

training_stage = 'isp_only'
stage_pretrained_ckpt = None
# 这个是梯度累积倍数；不用梯度累积就设 1
accumulative_counts = 1

if training_stage == 'isp_only':
    segmentation_mode = False
    freeze_isp_epochs = 0
    isp_update_interval = 1
    isp_lr_mult = 1.0
    base_max_iters = 8000
    batch_size = 4
    learning_rate = 0.000025
    _backbone_init_cfg = dict(
        type='Pretrained', checkpoint='trained_ckpt/mit_b5_20220624-658746d9.pth')
    _isp_pretrained = None
    loss_weight_schedule = None

elif training_stage == 'seg_only':
    segmentation_mode = True
    freeze_isp_epochs = 999
    isp_update_interval = 1
    isp_lr_mult = 0.0
    base_max_iters = 16000
    batch_size = 4
    learning_rate = 0.00006
    _backbone_init_cfg = dict(
        type='Pretrained', checkpoint='trained_ckpt/mit_b5_20220624-658746d9.pth')
    _isp_pretrained = "trained_ckpt/ADE20K_v15_iter_16000.pth"
    loss_weight_schedule = None

elif training_stage == 'joint_finetune':
    segmentation_mode = True
    freeze_isp_epochs = 0
    isp_update_interval = 5
    isp_lr_mult = 1.0
    base_max_iters = 16000
    batch_size = 2
    learning_rate = 0.000025
    _backbone_init_cfg = dict(
        type='Pretrained', checkpoint='trained_ckpt/mit_b5_20220624-658746d9.pth')
    _isp_pretrained = None
    loss_weight_schedule = dict(
        warmup_iters=0,
        seg_loss_start_iter=0,
        cosine_anneal_end_iter=0,
        enh_loss_weight=[1.0, 0.01],
        seg_loss_weight=[0.1, 3.0],
        freeze_seg_during_warmup=False,
    )

elif training_stage == 'joint_all':
    segmentation_mode = True
    freeze_isp_epochs = 100
    isp_update_interval = 5
    isp_lr_mult = 0.01
    base_max_iters = 16000
    batch_size = 4
    learning_rate = 0.000075
    _backbone_init_cfg = dict(
        type='Pretrained', checkpoint='trained_ckpt/mit_b5_20220624-658746d9.pth')
    _isp_pretrained = None
    loss_weight_schedule = dict(
        warmup_iters=0,
        seg_loss_start_iter=0,
        cosine_anneal_end_iter=100,
        enh_loss_weight=[1.0, 0.1],
        seg_loss_weight=[0.1, 3.0],
        freeze_seg_during_warmup=True,
    )

if training_stage in ('seg_only', 'joint_finetune') and stage_pretrained_ckpt is not None:
    load_from = stage_pretrained_ckpt

if debug:
    train_img_path = 'images/debug_npz'
    train_ann_path = 'annotations/debug'
    val_img_path = 'images/debug_npz'
    val_ann_path = 'annotations/debug'
    val_interval = 1000
else:
    train_img_path = 'images/training_npz'
    train_ann_path = 'annotations/training'
    val_img_path = 'images/validation_npz'
    val_ann_path = 'annotations/validation'
    val_interval = 16000

# ===== 按当前 batch 自动缩放 iter =====
max_iters, _, real_global_batch = scale_iter_config(
    base_max_iters=base_max_iters,
    base_val_interval=val_interval,
    base_global_batch=8,
    cur_batch_size_per_gpu=batch_size,
    accumulative_counts=accumulative_counts,
)

norm_cfg = dict(type='SyncBN', requires_grad=True)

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
        type='DarkISP_RAW_MixVisionTransformer',
        normal_image_root='data/ADE20K/ADEChallengeData2016/images/validation_defaultISP_RGB',
        dark_image_root='data/ADE20K/ADEChallengeData2016/images/validation_dark_RGB',
        init_cfg=_backbone_init_cfg,
        isp_pretrained=_isp_pretrained,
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
        
        # ISP_version='v3_n2s',
        ISP_version='v3_n2s_ccm_global_map_v2',
        pred_nonlinear_map_channels=3,  # 3表示对rgb通道分别做非线性变换，1表示rgb通道用同一个非线性变换函数
        continuous_gamma=True,  # 非线性层上是否预测一个连续的gamma系数map，而非预测的是离散gamma族的权重
        # glo_ccm_initial_biases=[8.0, 0.5, 1.0, 0.75, 3.0, 0.75, 0.5, 0.0, 6.0],  # global ccm param的初始偏置
        
        # ISP_version='v3_ycbcr_n2s',
        # pred_nonlinear_map_channels=3,  # 3表示对rgb通道分别做非线性变换，1表示rgb通道用同一个非线性变换函数

        nonlinear_use_res_flag=False,
        loss_mat_start_epoch=100,  # 暂时不开启self boost loss
        # 让local camera params 作为spatial attention map来调制增强后的亮度，而不是靠简单concate
        # img_postprocess="sigmoid_linear_camera_params_multi",
        group_norm_num=8,  # 线型层中是否用GroupNorm, None就是用InstanceNorm2d, group=1接近LayerNorm
        normalized_linear_camera_params=None,
        local_contrast_loss_row=False,  # 是否使用行响应对比 Loss，更关注输出通道的整体调整强度
        # chromaticity loss
        chromaticity_loss_linear_local_ccm_weight=1.0,  # 色度一致性 Loss 权重（约束RGB向量方向）
        chromaticity_loss_linear_local_ccm_type='L1_n2s',  # 'cosine', 'L1', 'L2', 'L1_n2s', 'L2_n2s', 'softplus', 'log_chroma_l1', 'log_chroma_l2'
        chromaticity_loss_linear_glo_ccm_weight=10.0,
        chromaticity_loss_linear_glo_ccm_type='L1',  # 'cosine', 'L1', 'L2', 'L1_n2s', 'L2_n2s', 'softplus', 'log_chroma_l1', 'log_chroma_l2', 'log_chroma_centered_cosine'
        chromaticity_loss_nonlinear_weight=10.0,  # 色度一致性 Loss 权重（约束RGB向量方向）
        chromaticity_loss_nonlinear_type='L1',  # 'cosine', 'L1', 'L2', 'softplus', 'log_chroma_l1', 'log_chroma_l2', 'log_chroma_centered_cosine'
        chromaticity_dark_pixels_threshold=0.1,  # 判定明暗区域的阈值
        chroma_lc_spa_loss_nonlinear_weight=0.0,  # 在用log_chroma_centered_cosine计算时，用L_spa约束lc_centered的光亮分布也一致，防止饱和度不够
        chromaticity_ignore_dark_pixels=False,  # 是否在loss计算时忽略暗像素
        # exposure loss
        exposure_loss_weight=[5, 5, 5],  # 曝光 Loss 权重。[global, local]
        expousre_loss_type=['L1', 'L1'],  # ['L2', 'L1']  global的L2只约束欠曝，过曝约束放在local里做
        exposure_loss_target=0.5,  # 曝光 Loss 目标值
        adaptive_lift_ratio=1.0,
        exposure_loss_patch_size=4,  # 曝光 Loss 中每个patch的大小是多少, 负数表示全局池化
        exposure_loss_no_suppress_light_pixels=True,  # 是否在loss计算时不抑制区域中本来曝光度就大于target的区域
        exposure_ignore_dark_pixels=False,  # 是否在loss计算时忽略暗像素
        exposure_ignore_dark_pixels_threshold=0.007,  # 暗像素的阈值
        ranking_bound=[1.0, 1.2],  # 曝光 Loss 中每个patch对增强后图片的曝光度差异的上下界约束
        ranking_max_patchs=5000,  # 曝光 Loss 中每个图片的最大patch数，pair数等于patchs的平方
        exposure_patch_ranking_loss_nonlinear_weight=[3.0, 1.0],  # 曝光 Loss 中每个patch的ranking loss权重
        exposure_patch_ranking_loss_min_diff=0.03,  # 曝光 Loss 中每个patch的ranking loss的最小差异，小于这个差异不计算ranking loss
        # L_spa_4D_cosine loss
        L_spa_4D_cosine_loss_linear_local_ccm_weight=10.0,
        L_spa_4D_cosine_loss_linear_global_ccm_weight=10.0,  # linear，或者叫linear global ccm
        L_spa_4D_cosine_loss_nonlinear_weight=10.0,  # nonlinear，或者叫nonlinear local ccm
        # L_color loss
        # relaxed L_color loss  允许灰度世界假说存在一定偏差
        relaxed_L_color_nonlinear_weight=3.0,
        relaxed_L_color_nonlinear_type='L2',  # 'L1', 'L2'
        relaxed_L_color_nonlinear_margin=0.1,  # 容差阈值。例如 0.05 表示只要通道均值差在 数值0.05 以内，就不产生 Loss。
        # tv loss  约束不要产生噪音的突变
        linear_global_y_tv_loss_weight=0.5,  # 约束线性global ccm增强后Y图片的tv loss
        linear_global_y_tv_loss_use_edge_weight=True,  # 是否使用edge weight来约束hessian平滑性
        linear_global_y_tv_loss_reverse_dark_weight=20.0,  # 暗部weight增大的权重，0.0表示不使用
        linear_global_cbcr_tv_loss_weight=0.5,  # 约束线性global ccm增强后Cb/Cr图片的tv loss
        linear_global_cbcr_tv_loss_use_edge_weight=True,  # 是否使用edge weight来约束hessian平滑性
        linear_global_cbcr_tv_loss_reverse_dark_weight=20.0,  # 暗部weight增大的权重，0.0表示不使用
        nonlinear_y_tv_loss_weight=3.0,  # 约束非线性增强后Y图片的tv loss
        nonlinear_y_tv_loss_use_edge_weight=True,  # 是否使用edge weight来约束hessian平滑性
        nonlinear_y_tv_loss_reverse_dark_weight=10.0,  # 暗部weight增大的权重，0.0表示不使用
        nonlinear_cbcr_tv_loss_weight=3.0,  # 约束非线性增强后Cb/Cr图片的tv loss
        nonlinear_cbcr_tv_loss_use_edge_weight=True,  # 是否使用edge weight来约束hessian平滑性
        nonlinear_cbcr_tv_loss_reverse_dark_weight=10.0,  # 暗部weight增大的权重，0.0表示不使用
        # hessian smoothness loss
        # param tv loss
        linear_global_ccm_param_tv_loss_weight=0.1,  # 约束linear增强的global ccm权重不要出现突变
        linear_global_ccm_param_tv_loss_use_edge_weight=True,  # 是否使用edge weight来约束hessian平滑性
        linear_global_ccm_param_tv_loss_reverse_dark_weight=5.0,  # 暗部weight增大的权重
        linear_global_ccm_param_tv_loss_relative=False,  # 自适应TV: 大值scale-invariant，小值标准TV
        nonlinear_param_tv_loss_weight=3.0,  # 约束nonlinear增强的函数权重不要出现突变
        nonlinear_param_tv_loss_use_edge_weight=True,  # 是否使用edge weight来约束hessian平滑性
        nonlinear_param_tv_loss_reverse_dark_weight=5.0,  # 暗部weight增大的权重
        nonlinear_param_tv_loss_relative=False,  # 自适应TV
        # chrom tv loss
        # saturation loss
        # contrast preserve loss
        # ycbcr L_spa loss
        nonlinear_cb_spa_loss_weight=10.0,
        nonlinear_cr_spa_loss_weight=10.0,
        # n2s loss 自监督去噪loss
        n2s_loss_linear_weight=-1.0,
        n2s_loss_linear_glo_ccm_weight=-1.0,
        n2s_loss_nonlinear_weight=-1.0,
        # range_loss 约束网络输出的图片范围在0～1之间
        
        img_type_for_loss='nonlinear',  # 'linear', 'nonlinear'  在算图片增强loss时，是否用线性增强还是非线性增强后的图片
        
        # edge weight calculator
        edge_weight_dilate_radius=2,
        canny_low_threshold=0.10,
        canny_high_threshold=0.15,

    ),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=150,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=(512, 512), stride=(480, 480)))


# ============================================================
# Dataset settings - RAW npz data
# ============================================================
dataset_type = 'ADE20KDataset'
data_root = 'data/ADE20K/ADEChallengeData2016'

backend_args = None

train_pipeline = [
    dict(type='LoadRAWImageFromFile', backend_args=backend_args, postfix='npz'),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(
        type='RandomResize',
        scale=(2048, 512),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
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
    dict(type='Resize', scale=(2048, 512), keep_ratio=True),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(
        type='PackSegInputs',
        meta_keys=('img_id', 'img_path', 'seg_map_path', 'ori_shape',
                    'img_shape', 'pad_shape', 'scale_factor', 'flip',
                    'flip_direction', 'reduce_zero_label',
                    'iso', 'wb', 'white_level', 'black_level', 'ccm',
                    'raw_pattern', 'exp_time', 'ratio'))
]


img_ratios = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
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
            [dict(type='LoadAnnotations', reduce_zero_label=True)],
            [dict(type='PackSegInputs',
                  meta_keys=('img_path', 'seg_map_path', 'ori_shape',
                 'img_shape', 'pad_shape', 'scale_factor', 'flip',
                 'flip_direction', 'reduce_zero_label',
                 'iso', 'wb', 'white_level', 'black_level', 'ccm',
                 'raw_pattern', 'exp_time', 'ratio'))]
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
        data_prefix=dict(
            img_path=val_img_path,
            seg_map_path=val_ann_path),
        pipeline=test_pipeline))

test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator


# ============================================================
# Optimizer & Scheduler - 同步自 det 框架
# ============================================================
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=learning_rate, weight_decay=0.0001),
    clip_grad=dict(max_norm=1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.),
            'backbone.params_predictor': dict(lr_mult=isp_lr_mult),
            'backbone.nonlinear': dict(lr_mult=isp_lr_mult),
        }))

_warmup_end = min(500, max(1, max_iters // 10))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, 
         end=_warmup_end),
    dict(
        type='CosineAnnealingLR',
        eta_min_ratio=0.01,
        T_max=max_iters - _warmup_end,
        begin=_warmup_end,
        end=max_iters,
        by_epoch=False)]

train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters, val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

auto_scale_lr = dict(enable=True, base_batch_size=8)
find_unused_parameters = True

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=val_interval*3,
        save_best=['mIoU'],
        rule='greater'
    ),
    visualization=dict(
        type='SegRAWVisualizationHook',
        draw=False,
        interval=1,
        single_image_source='enhanced_img_metric_size',
        single_image_bbox_type='pred',
        calculate_image_quality=True,
        quality_normal_image_root='data/nightcity-fine/val/defaultISP_rgb_1024x512',
        quality_dark_image_root='data/nightcity-fine/val/dark_rgb_from_npz_1024x512',
        quality_use_input_as_enhanced=True,
        metrics_print_interval=5,
    ),
)
