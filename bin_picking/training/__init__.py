"""Shared training engine for Apache 2.0 RF-DETR-RGBD and 5-minute site commissioning."""

from bin_picking.training.trainer import RFDETRTrainConfig, train_rfdetr_rgbd

__all__ = ["RFDETRTrainConfig", "train_rfdetr_rgbd"]
