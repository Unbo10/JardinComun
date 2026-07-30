import optuna
from jc import confirm_top_k

# study = optuna.load_study(
#     study_name="stardist_nsd_v2",
#     storage="sqlite:///models/hpo/stardist_nsd_v2.db",
# )

# cv_study, rows = confirm_top_k(
#     study,
#     trial_numbers=[42, 40, 41, 34],
#     prob_threshs=(0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
#     epochs=12,
# )

from jc import train_final

train_final(
    {"train_learning_rate": 0.00016201327923588295, "train_batch_size": 2,
     "steps_per_epoch": 133, "augmentate_data": True, "patch_size": 384},
    prob_thresh=0.35,
    epochs=25,
)
