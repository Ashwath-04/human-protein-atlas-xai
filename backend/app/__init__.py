"""HPA inference API.

The API reuses the training package's preprocessing, model and Grad-CAM code so the
served pipeline is identical to the evaluated one. In the repo, `training/` sits next
to `backend/`; in the Docker image it is copied beside `app/`.
"""

import importlib.util
import sys
from pathlib import Path

if importlib.util.find_spec("training") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
