#!/usr/bin/env python3
"""Safely add explicit 128x128 grayscale model-input info to desktop_gui_baseline.py.

Run this from the xray project root:
    python scripts/add_input_info_to_baseline_gui.py

Only desktop_gui_baseline.py is changed. A .bak backup is created first.
"""
from pathlib import Path
import shutil
import sys

target = Path("desktop_gui_baseline.py")

if not target.is_file():
    print("ERROR: desktop_gui_baseline.py not found.")
    print("Run this script from the xray project root folder.")
    sys.exit(1)

source = target.read_text(encoding="utf-8")

old = 'self.input_meta.configure(text=f"{path.name}  ·  {image.width} × {image.height} px", fg=MUTED)'
new = (
    'self.input_meta.configure(\n'
    '            text=(\n'
    '                f"{path.name}  ·  Original: {image.width} × {image.height} px\\n"\n'
    '                "Model input: 128 × 128 px  ·  Grayscale  ·  float32 [0, 1]"\n'
    '            ),\n'
    '            fg=MUTED,\n'
    '        )'
)

if new in source:
    print("No change needed: model-input information is already present.")
    sys.exit(0)

count = source.count(old)
if count != 1:
    print(f"ERROR: expected to find the exact original metadata line once; found {count}.")
    print("No file was changed. Please share the current load_image() section.")
    sys.exit(2)

backup = target.with_name(target.name + ".before_input_info.bak")
if backup.exists():
    print(f"ERROR: backup already exists: {backup}")
    print("No file was changed. Rename the existing backup if you want to proceed.")
    sys.exit(3)

shutil.copy2(target, backup)
updated = source.replace(old, new, 1)
target.write_text(updated, encoding="utf-8")

# Syntax-check the edited GUI without launching Tkinter.
import py_compile
try:
    py_compile.compile(str(target), doraise=True)
except Exception:
    shutil.copy2(backup, target)
    print("ERROR: syntax check failed. Original file restored from backup.")
    sys.exit(4)

print("SUCCESS: desktop_gui_baseline.py updated.")
print(f"Backup: {backup}")
print("The image panel will now show original dimensions and the 128x128 grayscale model input.")
print("Original project files and artifacts/ were not touched.")
