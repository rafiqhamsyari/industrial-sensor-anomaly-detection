# How to run the AI4I part (FYP 2)

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r fyp2_ai4i/requirements.txt
python scripts/download_ai4i.py      # saves data/raw/ai4i2020.csv
cd fyp2_ai4i
python check_setup.py                # confirms packages and data are found
jupyter lab                          # open Oil_Gas_FYP2_Model_Comparison_v3.ipynb and Run All (2-4 minutes)
streamlit run app.py                 # dashboard at http://localhost:8501
```

`fyp_core.py` holds the shared code (features, models, thresholds, metrics). The notebook and the dashboard both import it,
so they show the same numbers. Running the notebook rewrites the files in `artifacts_v3/`.
