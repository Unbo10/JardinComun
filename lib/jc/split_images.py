from dataclasses import dataclass
from pathlib import Path
from PIL import Image

from .labels import Pot

@dataclass
class Crop:
    """One cutout around a single pot, plus everything needed to undo the cut.

    `ellipse` is (x_center, y_center, x_radius, y_radius) in CROP-LOCAL pixels
    and `origin` is the crop's top-left corner in FULL-IMAGE pixels, so
    `local + origin` recovers source coordinates.
    """
    image: Image.Image
    ellipse: tuple[float, float, float, float]
    origin: tuple[int, int] #*(left, top) in full-image pixels
    pot: Pot

    @property
    def left(self) -> int:
        return self.origin[0]

    @property
    def top(self) -> int:
        return self.origin[1]

    def to_full(self, x: float, y: float) -> tuple[float, float]:
        """Translate a crop-local (x, y) back to full-image coordinates."""
        return (x + self.origin[0], y + self.origin[1])

def split(file_name: str | Path, pot_preds: list[Pot], box_size: int = 700) -> list[Crop]:
    """Crop a box_size x box_size portion around each pot.

    Returns one Crop per pot, carrying the cutout, the pot's ellipse in the
    crop's own coordinates, and the crop origin needed to map back.
    """
    splits: list[Crop] = []
    max_width: int = pot_preds[0].original_width
    max_height: int = pot_preds[0].original_height
    half: int = box_size // 2
    with Image.open(file_name) as image:
        for pot in pot_preds:
            center: tuple[int, int] = (round(pot.x_center_abs), round(pot.y_center_abs)) #*(x, y)
            #*Assuming max top-left to be (0 px, 0 px); height is measured from the bottom to the top
            #*Clamped to the image bounds, so crops near an edge come out smaller than box_size
            left: int = max(0, center[0] - half)
            top: int = max(0, center[1] - half)
            right: int = min(max_width, center[0] + half)
            bottom: int = min(max_height, center[1] + half)
            box: tuple[int, int, int, int] = (left, top, right, bottom)
            #*Only the origin moves: cropping does not resize, so the radii carry over as they are
            ellipse: tuple[float, float, float, float] = (
                pot.x_center_abs - left,
                pot.y_center_abs - top,
                pot.x_radius_abs,
                pot.y_radius_abs,
            )
            splits.append(Crop(image=image.crop(box), ellipse=ellipse, origin=(left, top), pot=pot))
    return splits
