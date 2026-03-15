import subprocess
with open("test_output.txt", "w", encoding="utf-8") as f:
    subprocess.run(["venv\\Scripts\\python", "-m", "pytest", "tests/test_smoke.py", "-v"], stdout=f, stderr=f)
print("Done")
