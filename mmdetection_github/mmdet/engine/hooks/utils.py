# Copyright (c) OpenMMLab. All rights reserved.


def _get_test_score_thr(model_cfg):
    """Find the score threshold used by model test_cfg."""
    if model_cfg is None:
        return None

    if isinstance(model_cfg, dict):
        test_cfg = model_cfg.get('test_cfg', None)
        if isinstance(test_cfg, dict) and 'score_thr' in test_cfg:
            return test_cfg['score_thr']

        for key in ('bbox_head', 'roi_head', 'rpn_head', 'module'):
            value = model_cfg.get(key, None)
            if isinstance(value, (dict, list, tuple)):
                score_thr = _get_test_score_thr(value)
                if score_thr is not None:
                    return score_thr

    if isinstance(model_cfg, (list, tuple)):
        for item in model_cfg:
            score_thr = _get_test_score_thr(item)
            if score_thr is not None:
                return score_thr

    return None


def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if 'visualization' in default_hooks:
        visualization_hook = default_hooks['visualization']
        # Turn on visualization
        visualization_hook['draw'] = True
        score_thr = _get_test_score_thr(cfg.get('model', None))
        if score_thr is not None:
            visualization_hook['score_thr'] = score_thr
        if args.show:
            visualization_hook['show'] = True
            visualization_hook['wait_time'] = args.wait_time
        if args.show_dir:
            visualization_hook['test_out_dir'] = args.show_dir
        if getattr(args, 'save_only_matched', False):
            visualization_hook['save_only_matched'] = True
            visualization_hook['match_iou_thr'] = args.match_iou_thr
            visualization_hook['match_class_aware'] = (
                not args.match_class_agnostic)
            visualization_hook['match_allow_extra_preds'] = (
                not args.match_require_no_extra_preds)
            visualization_hook['match_allow_empty_gt'] = args.match_allow_empty_gt
        if getattr(args, 'compare_dark_enhanced', False):
            visualization_hook['compare_dark_enhanced'] = True

        model_cfg = cfg.get('model', None)
        backbone_cfg = None
        if isinstance(model_cfg, dict):
            backbone_cfg = model_cfg.get('backbone', None)
        if isinstance(backbone_cfg, dict):
            if (backbone_cfg.get('dark_image_root', None) is not None
                    and visualization_hook.get('dark_image_root', None) is None):
                visualization_hook['dark_image_root'] = backbone_cfg[
                    'dark_image_root']
            if (backbone_cfg.get('normal_image_root', None) is not None
                    and visualization_hook.get('normal_image_root', None)
                    is None):
                visualization_hook['normal_image_root'] = backbone_cfg[
                    'normal_image_root']
    else:
        raise RuntimeError(
            'VisualizationHook must be included in default_hooks.'
            'refer to usage '
            '"visualization=dict(type=\'VisualizationHook\')"')

    return cfg
