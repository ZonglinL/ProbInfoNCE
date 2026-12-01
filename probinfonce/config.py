from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "convnext_base.dinov3_lvd1689m"
    # ImageNet-22K initialization can use 1e-3 for 40 epochs. DINOv3
    # initialization uses a lower learning rate and a longer schedule.
    learning_rate: float = 1e-4
    epochs: int = 80
    warmup_epochs: int = 1
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    scale_regularization: float = 0.5
    mining_interval: int = 4
    neighbour_pool: int = 128


OPTIMAL = TrainingConfig()

SPLITS = {
    "cavgeo": ("same", "cross"),
    "vigor": ("same", "cross"),
    "cvact": ("val", "test"),
    "cvusa": ("val",),
}
PAIRED = {"cavgeo", "vigor"}


def batch_size(dataset):
    return 256 if dataset == "cavgeo" else 128
