import fiatlight as fl
import cv2
from enum import Enum
from fiatlight.fiat_types import ImagePath, FilePath
from fiatlight.fiat_kits.fiat_image import ImageRgb
import numpy as np
from typing import cast, Literal
import mrcfile


print("hello")

class Image_type(Enum):
    MRC = "MRC"
    JPG = "JPG"


def read_image(image_path: ImagePath, image_type: Image_type) -> ImageRgb:
    """read image function"""

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cast(ImageRgb, img)

    return img

def load_mrc_volume(path: FilePath) -> np.ndarray:
    """
    Load an MRC volume into a 3D NumPy array.

    Returns:
        volume: ndarray with shape (z, y, x)
    """

    with mrcfile.open(path, permissive=True) as mrc:
        volume = np.array(mrc.data, copy=True)

    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    return volume


class Axis(Enum):
    X = "x"
    Y = "y"
    Z = "z"

@fl.with_fiat_attributes(
    index__range=(0, 500),
    index__edit_type="slider",
    axis__label="Slice Axis",
    index__label="Slice Index",
)
def extract_slice(
    volume: np.ndarray,
    axis: Axis,
    index: int = 0,
) -> np.ndarray:
    """
    Extract a 2D slice from a 3D volume.

    Parameters:
        volume: 3D ndarray
        axis: "x", "y", or "z"
        index: slice index along chosen axis

    Returns:
        2D ndarray slice
    """

    if volume.ndim != 3:
        raise ValueError("Input volume must be 3D")

    max_index = {
        Axis.Z: volume.shape[0] - 1,
        Axis.Y: volume.shape[1] - 1,
        Axis.X: volume.shape[2] - 1,
    }[axis]

    if not 0 <= index <= max_index:
        raise ValueError(
            f"Index {index} is out of bounds for axis {axis.name} with max {max_index}"
        )

    if axis == Axis.Z:
        return volume[index, :, :]

    elif axis == Axis.Y:
        return volume[:, index, :]

    elif axis == Axis.X:
        return volume[:, :, index]

    else:
        raise ValueError(f"Invalid axis: {axis}")

def normalize_array(image: np.ndarray) -> ImageRgb:
    """Normalize ndarray values to 8-bit RGB so the image is visible."""
    if image.ndim == 2:
        out = image.astype(np.float32)
    elif image.ndim == 3 and image.shape[2] == 3:
        out = image.astype(np.float32)
    else:
        raise ValueError("Input must be a 2D grayscale or 3-channel RGB ndarray")

    amin = np.nanmin(out)
    amax = np.nanmax(out)
    if np.isclose(amax, amin):
        out = np.zeros_like(out, dtype=np.uint8)
    else:
        out = (out - amin) * (255.0 / (amax - amin))
        out = np.clip(out, 0, 255).astype(np.uint8)

    if out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)

    return cast(ImageRgb, out)


def display_image(image: np.ndarray) -> ImageRgb:
    """pass-through image function; accepts ndarray and returns ImageRgb."""
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] == 3:
        pass
    else:
        raise ValueError("Input must be a 2D grayscale or 3-channel RGB ndarray")

    return cast(ImageRgb, image)



def detect_edges(image: ImageRgb, 
                 low_threshold: int = 100,
                 high_threshold: int = 200) -> ImageRgb:
    img = cast(ImageRgb, cv2.Canny(image, low_threshold, high_threshold))
    return img

def low_pass_filter(
    image: ImageRgb,
    kernel_size: int = 5,
) -> ImageRgb:
    # kernel_size should usually be odd: 3, 5, 7, ...
    img = cast(
        ImageRgb,
        cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    )
    return img

import cv2
from typing import cast

def increase_contrast(
    image: ImageRgb,
    alpha: float = 1.5,   # contrast
    beta: int = 0         # brightness
) -> ImageRgb:
    """
    alpha > 1.0 increases contrast
    beta shifts brightness
    """
    img = cast(
        ImageRgb,
        cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    )
    return img

def rescale_intensity(
    image: ImageRgb,
    low: int = 150,
    high: int = 200,
) -> ImageRgb:
    """
    Maps:
        low  -> 0
        high -> 255

    Values below low become black.
    Values above high become white.
    """

    img = image.astype(np.float32)

    # Normalize into 0..1
    img = (img - low) / (high - low)

    # Clamp
    img = np.clip(img, 0.0, 1.0)

    # Scale back to 0..255
    img = (img * 255).astype(np.uint8)

    return cast(ImageRgb, img)


graph1 = fl.FunctionsGraph()
graph1.add_function(read_image)
graph1.add_function(detect_edges)
graph1.add_link(read_image, detect_edges)

graph1.add_function(load_mrc_volume)
graph1.add_function(extract_slice)
graph1.add_link(load_mrc_volume, extract_slice)
graph1.add_function(normalize_array)
graph1.add_function(display_image)
graph1.add_link(extract_slice, normalize_array)

graph1.add_function(low_pass_filter)
graph1.add_link(normalize_array, low_pass_filter)
graph1.add_function(increase_contrast)
graph1.add_link(low_pass_filter, increase_contrast)

graph1.add_function(rescale_intensity)
graph1.add_link(increase_contrast, rescale_intensity)




fl.run(graph1, app_name="image manipulation")



