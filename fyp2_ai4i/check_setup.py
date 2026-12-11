"""Run this inside the folder 4_AI4I_Notebook_RUN_THIS:   python3 check_setup.py
It tells you exactly what is missing so the notebook can run."""
import sys, os, importlib
here = os.path.dirname(os.path.abspath(__file__))
print("Python:", sys.version.split()[0], "at", sys.executable)
print("Folder:", here)
print()
need = ["fyp_core.py", "data/ai4i2020.csv", "Oil_Gas_FYP2_Model_Comparison_v3.ipynb", "requirements.txt"]
for f in need:
    print(("OK      " if os.path.exists(os.path.join(here, f)) else "MISSING ") + f)
print()
bad = []
for m in ["numpy", "pandas", "sklearn", "matplotlib", "seaborn", "ipykernel"]:
    try:
        mod = importlib.import_module(m); print("OK      package", m, getattr(mod, "__version__", ""))
    except Exception as e:
        bad.append(m); print("MISSING package", m, "->", type(e).__name__)
print()
sys.path.insert(0, here)
try:
    import fyp_core
    df = fyp_core.load_data(); print("OK      fyp_core loads the data:", df.shape)
except Exception as e:
    print("PROBLEM fyp_core:", type(e).__name__, e)
print()
if bad:
    print("Fix: run this in the same Python, then run this check again:")
    print("   ", sys.executable, "-m pip install -r requirements.txt ipykernel")
else:
    print("Everything needed is installed. In VS Code, pick THIS Python as the kernel:", sys.executable)
