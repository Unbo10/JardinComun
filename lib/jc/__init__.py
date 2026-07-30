import os as _os

#*Set BEFORE anything imports tensorflow (train_stardist does so at module level,
#*and it is imported below), because TF reads this once at C++ init.
#*  2 = hide INFO and WARNING from TF's C++ layer -- the "Created device ... with
#*      2151 MB memory", "Garbage collection: deallocate free memory regions" and
#*      BFC-allocator dumps that otherwise bury a notebook cell.
#*ERROR and FATAL still get through, and a failing trial is reported by
#*hpo_stardist.objective regardless. `setdefault` so an explicit env var wins.
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .labels import PP, Plant, Pot
from .parser import parse
from .split_images import split, Crop
from .stitch import (
    mask_to_hull_polygon,
    simplify_polygon,
    mask_to_simplified_polygon,
    largest_component_containing,
    crop_polygon_to_full,
    stitch_predictions,
    polygon_to_mask,
    rasterize_polygons,
    stitch_masks,
    plot_stitched,
    plot_masks,
)
from .prompts import ellipse_prompt, pick_mask
from .surface_metrics import (
    NSDResult,
    NSDAccumulator,
    InstanceMask,
    mean_nsd_masks,
    mean_nsd_stardist,
    mean_nsd_ellipse,
    normalized_surface_dice,
    average_symmetric_surface_distance,
    match_instances,
    labels_to_masks,
    ellipses_to_masks,
    ellipse_to_mask,
    tau_report,
)
from .eval_stitch import (
    polygon_iou,
    hull_of_polygon,
    match_plants_to_pots,
    evaluate_stitched,
)
from .eval_sam2 import (
    PredPot,
    polygon_to_instance,
    vertices_to_instance,
    ellipse_params_to_pots,
    load_sam2_predictor,
    load_ellipse_rcnn_fold,
    predict_pots_ellipse_rcnn,
    load_annotations,
    run_sam2_on_crops,
    crop_and_segment,
    image_instance_masks,
    score_image,
    score_terrace,
    score_dataset,
    sweep_box_size,
)
#*No try/except needed: tracking.py keeps cv2, pycpd and pygmtools as function-local
#*imports, so it loads without them and only a call that needs one can fail.
#*`evaluate` is renamed here because at package level it would be too generic next to
#*`evaluate_stitched`; `jc.tracking.evaluate` remains available under its own name.
from .tracking import (
    ALIGNMENTS,
    ASSIGNMENTS,
    build_cost_matrix,
    median_nn,
    reproject,
    track,
    evaluate as evaluate_tracking,
    summarize as summarize_tracking,
)
try:
    from .ls_to_stardist import convert_dataset
    from .train_stardist import finetune, split_1terrace_val
    from .eval_stardist_model import eval_model, convex_hull_instances, convex_hull_dataset
    from .hpo_stardist import (
        run_study,
        objective,
        confirm_top_k,
        train_final,
        quiet_logs,
    )
except ModuleNotFoundError:
    print("Stardist won't be available")