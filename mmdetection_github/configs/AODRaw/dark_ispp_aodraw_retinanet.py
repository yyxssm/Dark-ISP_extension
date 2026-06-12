_base_ = [
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py',
]

aodraw_classes = (
    'person', 'traffic_sign', 'surveillance_camera', 'bicyle', 'car',
    'tricycle', 'truck', 'traffic_light', 'motorcycle', 'handbag/satchel',
    'bottle/cup', 'backpack', 'bus_stop_sign', 'helmet', 'garbage_can',
    'bus', 'dog', 'hat', 'chair', 'table', 'phone', 'refrigerator',
    'traffic_cone', 'fire_hydrant', 'crane', 'tent', 'fire_extinguisher',
    'bowl', 'cat', 'sink', 'lamp', 'monitor', 'bench', 'spoon', 'earphone',
    'potted_plant', 'vase', 'suitcase', 'vending_machine', 'watch', 'train',
    'boat', 'umbrella', 'sofa', 'plate', 'pot', 'pillow', 'scissors',
    'mouse', 'desk_lamp', 'keyboard', 'toilet_paper', 'pen', 'computer_box',
    'laptop', 'mirror', 'cans', 'bed', 'toilet', 'wine_glass', 'clock',
    'airplane', 'ignore')
aodraw_num_classes = len(aodraw_classes)
# 初始化对应类别的颜色
aodraw_palette = [((37 * i + 57) % 256, (67 * i + 12) % 256,
                   (97 * i + 140) % 256)
                  for i in range(aodraw_num_classes)]
aodraw_metainfo = dict(classes=aodraw_classes, palette=aodraw_palette)


debug = False
aug = True

# ============================================================
# 训练模式配置（核心开关）
# ============================================================
# 支持4种训练模式：
#   'isp_only'      - 阶段1: 只训练ISP，不训练检测器
#   'det_only'      - 阶段2: 冻结ISP，只训练检测器（backbone+neck+bbox_head）
#   'joint_finetune'- 阶段3: ISP和检测器联合微调
#   'joint_all'     - 一次训练完3个阶段（先冻结ISP训练检测器N个epoch，再联合训练）
#
# 默认分阶段训练：先跑isp_only得到ISP权重，再跑det_only得到检测器权重，
# 最后跑joint_finetune联合微调。每个阶段通过 load_from 加载上一阶段的checkpoint。
# ------------------------------------------------------------
training_stage = 'joint_all'  # 'isp_only', 'det_only', 'joint_finetune', 'joint_all'

# 阶段2/3: 上一阶段checkpoint路径（通过mmdetection的load_from机制加载完整模型权重）
# 使用方法：训练时通过命令行覆盖，如 --cfg-options load_from='path/to/ckpt.pth'
# 也可以直接在这里修改：
stage_pretrained_ckpt = None  # e.g. 'trained_ckpt/NOD/v7_n2s/xxx/best.pth'

# ---- 各阶段特有配置 ----
if training_stage == 'isp_only':
    detection_mode = False
    freeze_isp_epochs = 0
    isp_update_interval = 1
    isp_lr_mult = 1.0
    max_epochs = 100
    batch_size = 4
    _backbone_init_cfg = dict(type='Pretrained', checkpoint='trained_ckpt/resnet50-0676ba61.pth')
    _isp_pretrained = None
    loss_weight_schedule = None
    learning_rate = 0.000075

elif training_stage == 'det_only':
    detection_mode = True
    freeze_isp_epochs = 999
    isp_update_interval = 1
    isp_lr_mult = 0.0
    max_epochs = 100
    batch_size = 12
    _backbone_init_cfg = dict(type='Pretrained', checkpoint='trained_ckpt/resnet50-0676ba61.pth')
    _isp_pretrained = None
    loss_weight_schedule = None  # 分阶段训练不需要权重调度
    learning_rate = 0.000025

elif training_stage == 'joint_finetune':
    detection_mode = True
    freeze_isp_epochs = 0
    isp_update_interval = 5
    isp_lr_mult = 1
    max_epochs = 15
    batch_size = 4
    _backbone_init_cfg = None
    _isp_pretrained = None
    loss_weight_schedule = None  # 分阶段训练不需要权重调度
    loss_weight_schedule = dict(
        warmup_iters=0,
        det_loss_start_iter=0,
        cosine_anneal_end_iter=0,
        enh_loss_weight=[1.0, 0.01],
        det_loss_weight=[0.1, 3.0],
        freeze_det_during_warmup=False,
    )
    learning_rate = 0.000025

elif training_stage == 'joint_all':
    detection_mode = True
    freeze_isp_epochs = 0
    isp_update_interval = 1
    isp_lr_mult = 1
    max_epochs = 15
    batch_size = 8
    _backbone_init_cfg = dict(type='Pretrained', checkpoint='trained_ckpt/resnet50-0676ba61.pth')
    # _isp_pretrained = "work_dirs/yyx_LOD_ablation_no_global_linear/LOD_ablation_v45/epoch_15.pth"
    _isp_pretrained = None
    loss_weight_schedule = dict(
        warmup_iters=0,
        det_loss_start_iter=0,
        cosine_anneal_end_iter=0,
        enh_loss_weight=[0.2, 0.2],
        det_loss_weight=[1.0, 1.0],
        freeze_det_during_warmup=False,
    )
    learning_rate = 0.000025

# 分阶段训练时通过load_from加载上一阶段checkpoint
if training_stage in ('det_only', 'joint_finetune') and stage_pretrained_ckpt is not None:
    load_from = stage_pretrained_ckpt

if debug:
    train_ann_file = 'annotations/debug_low_light_npz_600x400_train50.json'
    train_img_prefix = 'low_light_npz_600x400_train/'
    val_ann_file = 'annotations/debug_low_light_npz_600x400_train50.json'
    val_img_prefix = 'low_light_npz_600x400_train/'
    repeat_times = 160
else:
    train_ann_file = 'annotations/low_light_npz_600x400_train.json'
    train_img_prefix = 'low_light_npz_600x400_train/'
    val_ann_file = 'annotations/low_light_npz_600x400_test.json'
    val_img_prefix = 'low_light_npz_600x400_test/'
    repeat_times = 8

if aug:
    aug_mode =  dict(
        type='RandomChoice',
        # origin img (w, h) = (1200, 800)
        transforms=[
            [
            dict(
                type='RandomChoiceResize',
                scales=[(480, 320), (667, 400), (576, 384), (768, 512)],  # (w, h)
                keep_ratio=True)
        ],
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(896, 1344), (1024, 1536), (1152, 1728)],  # (h, w)
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute',
                    crop_size=(768, 512),  # (w, h)
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(320, 480), (384, 576), (400, 667), (512, 768)],  # (h, w)
                    keep_ratio=True)
            ]
        ]
        )
else:
    aug_mode = None



# model settings
model = dict(
    type='RAWRetinaNet',
    detection_mode=detection_mode,  # 是否进行检测，False时，不进行检测，只进行增强
    # 因为加载了预训练参数，所以不要有只训练图片增强的warmup阶段
    loss_weight_schedule=loss_weight_schedule,
    # loss_weight_schedule=None,
    freeze_isp_epochs=freeze_isp_epochs,
    isp_update_interval=isp_update_interval,
    data_preprocessor=dict(
        type='DetRAWDataPreprocessor',
        mean=None,
        std=None,
        bgr_to_rgb=False,
        pad_size_divisor=32
        ),
    backbone=dict(
        type='LED_ResNet',
        # AODRaw has no dedicated metric path branch in LED_ResNet yet, so
        # disable GT-image quality metrics here to keep validation/test safe.
        normal_image_root="data/AODRaw/low_light_defaultISP_RGB_600x400_test",
        dark_image_root="data/AODRaw/low_light_dark_RGB_400x600_test",
        # resnet_input=["rgb", "linear_camera_params"],  # 3 + 12
        weight_func=["power"],
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=-1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        model="our",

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
        chromaticity_loss_linear_local_ccm_weight=100.0,  # 色度一致性 Loss 权重（约束RGB向量方向）
        chromaticity_loss_linear_local_ccm_type='L1_n2s',  # 'cosine', 'L1', 'L2', 'L1_n2s', 'L2_n2s', 'softplus', 'log_chroma_l1', 'log_chroma_l2'
        chromaticity_loss_linear_glo_ccm_weight=10.0,
        chromaticity_loss_linear_glo_ccm_type='L1',  # 'cosine', 'L1', 'L2', 'L1_n2s', 'L2_n2s', 'softplus', 'log_chroma_l1', 'log_chroma_l2', 'log_chroma_centered_cosine'
        chromaticity_loss_nonlinear_weight=10.0,  # 色度一致性 Loss 权重（约束RGB向量方向）
        chromaticity_loss_nonlinear_type='L1',  # 'cosine', 'L1', 'L2', 'softplus', 'log_chroma_l1', 'log_chroma_l2', 'log_chroma_centered_cosine'
        chromaticity_loss_nonlinear_light_weight_enhance=10.0,  # 在亮的地方是否要增大chromaticity loss的权重
        chromaticity_dark_pixels_threshold=0.1,  # 判定明暗区域的阈值
        chroma_lc_spa_loss_nonlinear_weight=0.1,  # 在用log_chroma_centered_cosine计算时，用L_spa约束lc_centered的光亮分布也一致，防止饱和度不够
        chromaticity_ignore_dark_pixels=False,  # 是否在loss计算时忽略暗像素
        # exposure loss
        exposure_loss_weight=[0, 5, 5],  # 曝光 Loss 权重。[global, local]
        expousre_loss_type=['L1', 'L1'],  # ['L2', 'L1']  global的L2只约束欠曝，过曝约束放在local里做
        adaptive_lift_ratio=3.0,  # adaptive patch exposure loss的对亮度的提升权重
        exposure_loss_target=0.3,  # 曝光 Loss 目标值
        # exposure_loss_patch_size=4,  # 曝光 Loss 中每个patch的大小是多少, 负数表示全局池化
        exposure_loss_patch_size=16,  # 曝光 Loss 中每个patch的大小是多少, 负数表示全局池化
        exposure_loss_no_suppress_light_pixels=True,  # 是否在loss计算时不抑制区域中本来曝光度就大于target的区域
        exposure_ignore_dark_pixels=False,  # 是否在loss计算时忽略暗像素
        exposure_ignore_dark_pixels_threshold=0.007,  # 暗像素的阈值
        ranking_bound=[1.0, 1.2],  # 曝光 Loss 中每个patch对增强后图片的曝光度差异的上下界约束
        ranking_max_patchs=5000,  # 曝光 Loss 中每个图片的最大patch数，pair数等于patchs的平方
        exposure_patch_ranking_loss_nonlinear_weight=[1.0, 3.0],  # 曝光 Loss 中每个patch的ranking loss权重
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

        # edge weight calculator
        edge_weight_dilate_radius=2,
        canny_low_threshold=0.05,
        canny_high_threshold=0.15,


        init_cfg=_backbone_init_cfg,
        isp_pretrained=_isp_pretrained,
        img_type_for_loss='nonlinear',  # 'linear', 'nonlinear'  在算图片增强loss时，是否用线性增强还是非线性增强后的图片
        ),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_input',
        num_outs=5),
    bbox_head=dict(
        type='RetinaHead',
        num_classes=aodraw_num_classes,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            octave_base_scale=4,
            scales_per_octave=3,
            ratios=[0.5, 1.0, 2.0],
            strides=[8, 16, 32, 64, 128]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[.0, .0, .0, .0],
            target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
    # model training and testing settings
    train_cfg=dict(
        assigner=dict(
            type='MaxIoUAssigner',
            pos_iou_thr=0.5,
            neg_iou_thr=0.4,
            min_pos_iou=0,
            ignore_iof_thr=-1),
        sampler=dict(
            type='PseudoSampler'),  # Focal loss should use PseudoSampler
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.5),
        max_per_img=100),
    cri_pix=dict(type='L1Loss', loss_weight=1.0)
    )


# dataset settings
dataset_type = 'CocoDataset'
data_root = 'data/AODRaw/'

backend_args = None

train_pipeline = [
    dict(type='LoadRAWImageFromFile', backend_args=backend_args, postfix='npz'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(667, 400), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    aug_mode if aug_mode is not None else dict(type='RandomFlip', prob=0.0),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'flip', 'flip_direction', 'gt',
                    'iso', 'wb', 'white_level', 'black_level', 'ccm',
                    'raw_pattern', 'exp_time', 'ratio'))
]
test_pipeline = [
    dict(type='LoadRAWImageFromFile', backend_args=backend_args, postfix='npz'),
    dict(type='Resize', scale=(667, 400), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'iso', 'wb', 'white_level', 'ratio',
                    'black_level', 'ccm', 'raw_pattern', 'exp_time'))
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='RepeatDataset',
        times=repeat_times,
        dataset=dict(
            type='ConcatDataset',
            # VOCDataset will add different `dataset_type` in dataset.metainfo,
            # which will get error if using ConcatDataset. Adding
            # `ignore_keys` can avoid this error.
            ignore_keys=['dataset_type'],
            datasets=[
                dict(
                    type=dataset_type,
                    metainfo=aodraw_metainfo,
                    data_root=data_root,
                    ann_file=train_ann_file,
                    data_prefix=dict(img=train_img_prefix),
                    filter_cfg=dict(filter_empty_gt=True, min_size=32),
                    pipeline=train_pipeline,
                    backend_args=backend_args)
            ])))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=aodraw_metainfo,
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img=val_img_prefix),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + val_ann_file,
    metric='bbox',
    classwise=True,
    format_only=False,
    backend_args=backend_args)
test_evaluator = val_evaluator

# inference on test dataset and
# format the output results for submission.
test_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=aodraw_metainfo,
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img=val_img_prefix),
        test_mode=True,
        pipeline=test_pipeline))
test_evaluator = dict(
    type='CocoMetric',
    metric='bbox',
    classwise=True,
    format_only=False,
    ann_file=data_root + val_ann_file,
    outfile_prefix='./work_dirs/coco_detection/test')


# optimizer
# ISP模块（params_predictor, nonlinear等）使用 isp_lr_mult * lr 的学习率
# 其余模块（ResNet backbone, neck, bbox_head）使用 base lr
optim_wrapper = dict(
    optimizer=dict(
        _delete_=True, type='AdamW', lr=learning_rate, weight_decay=0.0001),
    clip_grad=dict(max_norm=1, norm_type=2),
    paramwise_cfg=dict(
        bypass_duplicate=True,
        custom_keys={
            'backbone.params_predictor': dict(lr_mult=isp_lr_mult),
            'backbone.nonlinear': dict(lr_mult=isp_lr_mult),
            'backbone.masker': dict(lr_mult=isp_lr_mult),
            'backbone.raw_filter': dict(lr_mult=isp_lr_mult),
            'backbone.L_spa': dict(lr_mult=isp_lr_mult),
            'backbone.L_spa_4D_cosine': dict(lr_mult=isp_lr_mult),
            'backbone.hessian_smoothness_loss': dict(lr_mult=isp_lr_mult),
            'backbone.fidelity_ranking_loss': dict(lr_mult=isp_lr_mult),
        }))

# learning policy
# Based on the default settings of modern detectors, we added warmup settings.
param_scheduler = [
    # warmup
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
        end=500),

    # cosine annealing
    dict(type='CosineAnnealingLR',
         eta_min_ratio=0.01,
         T_max=max_epochs,
         begin=0,
         end=max_epochs,
         by_epoch=True)
]
# param_scheduler = [
#     dict(
#         type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
#         end=500),
# ]
train_cfg = dict(max_epochs=max_epochs)  # the real epoch is 5*2 = 10

# NOTE: `auto_scale_lr` is for automatically scaling LR,
# USER SHOULD NOT CHANGE ITS VALUES.
# base_batch_size = (8 GPUs) x (16 samples per GPU)
auto_scale_lr = dict(enable=True, base_batch_size=8)
find_unused_parameters = True

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=3,  # 每3个epoch保存一次常规检查点
        save_best=['coco/bbox_mAP', 'coco/bbox_mAP_50', 'coco/bbox_mAP_75'],  # 保存最佳mAP模型
        rule='greater'  # mAP越大越好
    )
)
