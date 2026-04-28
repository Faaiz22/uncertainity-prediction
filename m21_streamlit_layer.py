from __future__ import annotations

import os

os.environ.setdefault("KINASE_SURROGATE_BUNDLE", "outputs_m17/smiles_surrogate_bundle.joblib")

from streamlit_layer import main


if __name__ == "__main__":
    main()
