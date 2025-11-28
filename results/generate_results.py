import subprocess

print("Generating image classification results...")
subprocess.run(["python", "model.py"])
print("Done. See results/ folder.")
