"""CLI to generate a commercially safe factory-grade 3D RGB-D stacked cardboard box dataset.

Includes true 3D wooden/plastic pallets & roller conveyors (labeled background=0),
3D hard-negative distractors (totes, rack posts, planks), empty-pallet negative scenes,
3D ray-traced cast shadows, and harsh factory lighting randomization.

Usage:
    # Quick local test set (matches D435 BKM 848x480 resolution)
    python generate_synthetic_boxes.py --num-train 200 --num-val 40 --out data/synth_boxes

    # Full factory training dataset for RTX A4000 (with optional real warehouse backgrounds)
    python generate_synthetic_boxes.py --num-train 6000 --num-val 500 --out data/synth_boxes
"""

from __future__ import annotations

import argparse
import logging

from bin_picking.data.synthetic_cartons import SyntheticCartonConfig, generate_synthetic_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a factory-grade 3D RGB-D stacked cardboard box dataset in COCO format."
    )
    parser.add_argument("--out", default="data/synth_boxes", help="Output dataset directory.")
    parser.add_argument("--num-train", type=int, default=4000, help="Number of train RGB-D scenes.")
    parser.add_argument("--num-val", type=int, default=400, help="Number of val RGB-D scenes.")
    parser.add_argument("--width", type=int, default=848, help="Image width (D435 BKM default: 848).")
    parser.add_argument("--height", type=int, default=480, help="Image height (D435 BKM default: 480).")
    parser.add_argument("--fx", type=float, default=605.0, help="Focal length fx (D435 480p ~605).")
    parser.add_argument("--fy", type=float, default=605.0, help="Focal length fy (D435 480p ~605).")
    parser.add_argument("--min-height-m", type=float, default=0.38, help="Min camera height above stack (m).")
    parser.add_argument("--max-height-m", type=float, default=1.45, help="Max camera height above stack (m).")
    parser.add_argument("--max-tilt-deg", type=float, default=18.0, help="Max camera tilt angle (deg).")
    parser.add_argument("--min-layers", type=int, default=1, help="Min carton stack layers.")
    parser.add_argument("--max-layers", type=int, default=4, help="Max carton stack layers.")
    parser.add_argument(
        "--empty-prob",
        type=float,
        default=0.08,
        help="Fraction of hard-negative empty-pallet/clutter scenes (0 boxes). Default: 0.08.",
    )
    parser.add_argument(
        "--bg-dir",
        default=None,
        help="Optional directory of real warehouse/factory background photos to composite.",
    )
    parser.add_argument("--no-shadows", action="store_true", help="Disable 3D ray-traced cast shadows.")
    parser.add_argument("--no-sensor-noise", action="store_true", help="Disable simulated RealSense noise.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers for rendering (default: 4).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    cfg = SyntheticCartonConfig(
        width=args.width,
        height=args.height,
        fx=args.fx,
        fy=args.fy,
        min_cam_height_m=args.min_height_m,
        max_cam_height_m=args.max_height_m,
        max_cam_tilt_deg=args.max_tilt_deg,
        min_layers=args.min_layers,
        max_layers=args.max_layers,
        empty_scene_prob=args.empty_prob,
        cast_shadows=not args.no_shadows,
        simulate_realsense_noise=not args.no_sensor_noise,
        bg_image_dir=args.bg_dir,
        seed=args.seed,
    )
    out = generate_synthetic_dataset(
        output_dir=args.out,
        num_train=args.num_train,
        num_val=args.num_val,
        config=cfg,
        workers=max(1, args.workers),
    )
    print(f"Synthetic RGB-D dataset saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
