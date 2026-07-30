"""
coco_to_stardist.py

Converts LabelStudio JSON polygon annotations (single class: "planta")
into StarDist-compatible integer label images.

Label image convention (StarDist requirement):
    - single-channel integer raster, same H x W as the source image
    - 0 = background
    - each plant instance = one unique positive integer (1, 2, 3, ...)

Overlap resolution:
    Two policies are implemented for pixels covered by more than one polygon:
      - "z_order":        paint largest-area polygons first, smallest last,
                           so smaller instances are never swallowed.
      - "closest_center": each contested pixel is assigned to whichever
                           instance's centroid is nearer (default, recommended).
"""

from pathlib import Path
from collections import defaultdict

import numpy as np
from skimage.draw import polygon2mask
from scipy.ndimage import binary_fill_holes, label as cc_label
import tifffile

from stardist import fill_label_holes

from . import parse

def polygon_mask_from_plant(plant, height, width):
    """
    plant.abs_vertices is a list of (x_px, y_px) polygon vertices in pixel
    space. Returns a single boolean mask for this instance.
    """
    pts = np.array(plant.abs_vertices, dtype=np.float64)  # (x, y)
    rc = pts[:, ::-1]  # polygon2mask wants (row, col) = (y, x)
    return polygon2mask((height, width), rc)


def rasterize_instances(instance_masks, height, width, strategy="closest_center"):
    """
    instance_masks: list of boolean (H, W) masks, one per plant instance,
                     in arbitrary input order.
    Returns: uint16 label image, plus a list of instance ids that ended up
             fragmented (split into >1 connected component) after overlap
             resolution, so the caller can inspect/exclude them.
    """
    n = len(instance_masks)
    label_img = np.zeros((height, width), dtype=np.uint16)

    if strategy == "z_order":
        #*Paint largest first, smallest last -> smallest wins contested pixels
        order = sorted(range(n), key=lambda i: instance_masks[i].sum(), reverse=True)
        for rank, idx in enumerate(order):
            inst_id = idx + 1
            label_img[instance_masks[idx]] = inst_id

    elif strategy == "closest_center":
        #*Paint 
        dist_buffer = np.full((height, width), np.inf, dtype=np.float64)
        yy, xx = np.mgrid[0:height, 0:width]
        for idx, mask in enumerate(instance_masks):
            #*For each instance, draw its bbox and analyze all the pixels on
            #*it, calculate the distance of all pixels to the center of the
            #*bbox and, if a distance is less than the one stored in
            #*dist_buffer (which stores the smallest distance from some
            #*instance's center to the pixel), sets that pixel to this
            #*instance's ID
            inst_id = idx + 1
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                continue
            cy, cx = ys.mean(), xs.mean()
            # restrict distance computation to this instance's bbox for speed
            y0, y1 = ys.min(), ys.max() + 1
            x0, x1 = xs.min(), xs.max() + 1
            sub_mask = mask[y0:y1, x0:x1]
            sub_yy = yy[y0:y1, x0:x1]
            sub_xx = xx[y0:y1, x0:x1]
            d = np.hypot(sub_yy - cy, sub_xx - cx)
            better = sub_mask & (d < dist_buffer[y0:y1, x0:x1]) #*excludes bckground pixels by adding the sub_mask term
            label_img[y0:y1, x0:x1][better] = inst_id
            dist_buffer[y0:y1, x0:x1][better] = d[better]
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    label_img = fill_label_holes(label_img)

    fragmented = []
    for inst_id in range(1, n + 1):
        comp, n_comp = cc_label(label_img == inst_id)
        if n_comp > 1:
            fragmented.append(inst_id)

    return label_img, fragmented


def convert_image(plants, file_name, height, width, images_dir,
                   out_images_dir, out_labels_dir, strategy="closest_center"):
    instance_masks = [polygon_mask_from_plant(p, height, width) for p in plants]

    label_img, fragmented = rasterize_instances(
        instance_masks, height, width, strategy=strategy
    )

    stem = Path(file_name).stem
    tifffile.imwrite(Path(out_labels_dir) / f"{stem}.tif", label_img)

    src_img_path = Path(images_dir) / file_name
    if src_img_path.exists():
        dst = Path(out_images_dir) / f"{stem}.tif"
        if src_img_path.suffix.lower() in (".tif", ".tiff"):
            dst.write_bytes(src_img_path.read_bytes())
        else:
            import imageio.v3 as iio
            tifffile.imwrite(dst, iio.imread(src_img_path))

    return {
        "file_name": file_name,
        "n_instances": len(plants),
        "fragmented_instance_ids": fragmented,
    }


def convert_dataset(parsed, images_dir, out_dir, strategy="closest_center"):
    """
    parsed: parse()'s return value -
        {terrace_key: {file_name: {"plants": [...], "pots": [...]}}}
    date_of_image: optional dict {file_name: "YYYY-MM-DD"} used to route
    each converted pair into train/val/test folders by temporal block,
    per section 4 of the protocol. CURRENTLY RULED OUT HERE
    """
    out_dir = Path(out_dir)
    reports = []
    for terrace_key, images in parsed.items():
        terrace_images_dir = Path(images_dir) / terrace_key
        for file_name, objects in images.items():
            plants = objects["plants"]
            ref = plants[0] if plants else (objects["pots"][0] if objects["pots"] else None)
            if ref is None:
                continue  # no annotations at all, nothing to rasterize or size the canvas from
            height, width = ref.original_height, ref.original_width

            out_images_dir = out_dir / "images" / terrace_key
            out_labels_dir = out_dir / "masks" / terrace_key
            out_images_dir.mkdir(parents=True, exist_ok=True)
            out_labels_dir.mkdir(parents=True, exist_ok=True)

            report = convert_image(
                plants, file_name, height, width,
                terrace_images_dir, out_images_dir, out_labels_dir,
                strategy=strategy,
            )
            report["terrace"] = terrace_key
            reports.append(report)

    n_frag = sum(1 for r in reports if r["fragmented_instance_ids"])
    print(f"Converted {len(reports)} images.")
    if n_frag:
        print(f"WARNING: {n_frag} image(s) contain instances split into "
              f"disconnected components after overlap resolution. "
              f"Inspect 'fragmented_instance_ids' in the returned report.")
    return reports


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotations_dir")
    p.add_argument("images_dir")
    p.add_argument("out_dir")
    p.add_argument("--terraces", type=int, nargs="+", required=True)
    p.add_argument("--strategy", default="closest_center",
                    choices=["closest_center", "z_order"])
    args = p.parse_args()

    sub_folders = [f"ST-{n}" for n in args.terraces]
    file_names = []
    for sub_folder in sub_folders:
        folder = Path(args.annotations_dir) / sub_folder
        if not folder.exists() or not any(folder.iterdir()):
            continue
        file_names.extend(str(f) for f in folder.glob("*"))

    parsed = parse(file_names, args.terraces)
    convert_dataset(parsed, args.images_dir, args.out_dir, strategy=args.strategy)