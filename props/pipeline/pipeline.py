"""One-shot (re)build: data -> features -> walk-forward models & projection backtest.
  python src/pipeline.py            # full build (~6-10 min)
  python src/pipeline.py --refresh  # re-download the current season first (do this weekly)"""
import subprocess, sys, pathlib
here = pathlib.Path(__file__).parent
py = sys.executable
steps = [[py, "download.py", "2018", "2026"] + (["--refresh"] if "--refresh" in sys.argv else []),
         [py, "build_base.py"], [py, "features.py"], [py, "backtest_proj.py"], [py, "eval_proj.py"], [py, "make_dash_data.py"]]
for s in steps:
    print(">>", " ".join(s[1:]), flush=True)
    subprocess.run(s, cwd=here, check=True)
