"""erivator: AI image upscaling with ONNX Runtime."""

__version__ = "0.1.0"

from .engine import Upscaler  # noqa: E402
from .imageio import LoadedImage, load_image, save_image  # noqa: E402
from .models import MODELS, ModelError, ModelSpec, fetch, models_dir, resolve_model  # noqa: E402
from .pipeline import ImageTooLarge, upscale_image  # noqa: E402

__all__ = [
    "MODELS",
    "ImageTooLarge",
    "LoadedImage",
    "ModelError",
    "ModelSpec",
    "Upscaler",
    "__version__",
    "fetch",
    "load_image",
    "models_dir",
    "resolve_model",
    "save_image",
    "upscale_image",
]
