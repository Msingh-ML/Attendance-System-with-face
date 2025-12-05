@echo off
REM Run from the project root. This batch uses python -m PyInstaller to avoid PATH problems.

REM Clean old build folders (silently ignore errors)
if exist dist rmdir /s /q "dist"
if exist build rmdir /s /q "build"
if exist register_face.spec del /q "register_face.spec"
if exist train_model.spec del /q "train_model.spec"
if exist take_attendance.spec del /q "take_attendance.spec"

REM Activate venv if present (uncomment if you want auto-activate)
REM call "venv\Scripts\activate"

REM Build register_face (onedir + console for debugging)
python -m PyInstaller --noconfirm --onedir --console "register_face.py" --add-data "haarcascades\haarcascade_frontalface_default.xml;haarcascades" --add-data "dataset;dataset" --add-data "models;models"

REM Build train_model and take_attendance (optional)
python -m PyInstaller --noconfirm --onedir --console "train_model.py" --add-data "dataset;dataset" --add-data "models;models"
python -m PyInstaller --noconfirm --onedir --console "take_attendance.py" --add-data "haarcascades\haarcascade_frontalface_default.xml;haarcascades" --add-data "models;models"

echo Build finished. Check dist\register_face\register_face.exe
pause
