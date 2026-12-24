"""Extract -> preprocess -> train -> evaluate -> build hybrid -> compare. Stops at the first error.

    python run_all.py                 # includes the Fabric extraction (browser login)
    python run_all.py --skip-extract  # use the parquet files already in data/
"""
import subprocess
import sys

STEPS = [
    ["diagnosis/fabric_to_my_machine.py"],
    ["-m", "model.pipelines.module1_preprocess"],
    ["-m", "model.pipelines.module2_train"],
    ["-m", "model.pipelines.module3_predict"],
    ["-c", "from app.hybrid_rank import build; build()"],
    ["-c", "from model import hybrid; hybrid.run().to_csv('model/artifacts/module3/baseline_comparison_after.csv')"],
    ["-c", "from model import experiments; experiments.run()"],
    ["-c", "from app.hybrid_rank import build_neural; build_neural()"],
]
for step in STEPS[1 if "--skip-extract" in sys.argv else 0:]:
    print(">>>", " ".join(step), flush=True)
    subprocess.run([sys.executable, *step], check=True)
print("Pipeline finished.")
