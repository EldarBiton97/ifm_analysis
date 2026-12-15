"""Initialize the Matplotlib font extension before Qt loads its native libraries."""

from matplotlib import ft2font as _ft2font
