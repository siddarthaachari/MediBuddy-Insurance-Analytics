import subprocess, sys
commands = [
    [sys.executable, "src/data_preprocessing.py"],
    [sys.executable, "src/eda_analysis.py"],
    [sys.executable, "src/model_training.py"]
]
for command in commands:
    subprocess.run(command, check=True)
print("Pipeline completed. See the outputs/ folder.")
