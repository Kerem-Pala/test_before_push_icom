"""Dataset loading, COCO RGB-D I/O, exact mAP evaluation, synthetic generation & SAM 2 labeling."""

from bin_picking.data.coco_rgbd import (
    MixedReplayDataset,
    RGBDCocoDataset,
    coco_segmentation_to_mask,
    collate_rfdetr_batch,
    evaluate_instance_segmentation,
    find_coco_json,
    mask_to_coco_polygons,
    save_coco_dataset,
)
from bin_picking.data.synthetic_cartons import (
    SyntheticCartonConfig,
    generate_synthetic_dataset,
    render_synthetic_carton_scene,
)

__all__ = [
    "MixedReplayDataset",
    "RGBDCocoDataset",
    "SyntheticCartonConfig",
    "coco_segmentation_to_mask",
    "collate_rfdetr_batch",
    "evaluate_instance_segmentation",
    "find_coco_json",
    "generate_synthetic_dataset",
    "mask_to_coco_polygons",
    "render_synthetic_carton_scene",
    "save_coco_dataset",
]
