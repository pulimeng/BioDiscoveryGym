"""Put the repo's scripts/ and the three paper/ folders on sys.path, so a paper script can import
the shared loaders (runs_config, judges_config, panel_data, g3_exposure, extract_cot, ...) that stay
in scripts/, and its siblings (figstyle, proportion_ci, panel_judges, svg_charts).

    import _paths  # noqa: F401   (first import in any paper/*/ script)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (os.path.join(_ROOT, 'scripts'), os.path.join(_HERE, 'analysis'), os.path.join(_HERE, 'figures'),
          os.path.join(_HERE, 'reports'), _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
