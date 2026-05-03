# Construction Safety Manager

Flask web app for construction PPE detection using a YOLO model. Users can upload an image, detect missing PPE items, view annotated output, and hear translated warning audio.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

Place the YOLO model file in the project root as:

```text
best (2).pt
```

Or set `MODEL_PATH` to another `.pt` file.

## Run

```powershell
.\.venv\Scripts\python app.py
```

Then open:

```text
http://127.0.0.1:5000/
```
