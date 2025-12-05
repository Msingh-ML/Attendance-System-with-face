Smart Attendance System - Run instructions (short)

1. Use Python 3.10 or 3.11 (recommended). Open a terminal in project folder.

2. Create venv (optional but recommended):
   py -3.10 -m venv venv
   venv\Scripts\activate

3. Install requirements:
   pip install -r requirements.txt

4. Register a user (interactive):
   python register_face.py
   (Type your name when asked. The program will capture images.)

   OR register by argument:
   python register_face.py "Manish Kumar"

5. Train:
   python train_model.py

6. Take attendance (live):
   python take_attendance.py

7. To build EXE (debug):
   See build_exe.bat in repo or:
   pyinstaller --noconfirm --onedir --console register_face.py --add-data "haarcascades\\haarcascade_frontalface_default.xml;haarcascades" --add-data "dataset;dataset"

Notes:
- Use Python 3.10/3.11 because opencv-contrib wheels may not be available on newer Python versions.
- For final submission, create exe(s) with pyinstaller and include models/ and haarcascades/ in distribution with --add-data flags.
