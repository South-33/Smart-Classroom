"""SmartCampus doorway prototype package."""

import warnings


# InsightFace can import Matplotlib before the desktop entry point configures
# logging. This optional 3-D projection warning is unrelated to SmartCampus.
warnings.filterwarnings(
    "ignore",
    message=r"Unable to import Axes3D\..*",
    category=UserWarning,
)
