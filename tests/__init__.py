"""Keep the application's native font-library import order in GUI tests."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from matplotlib import ft2font as _ft2font
