# Traffic Counter

Count cars, motorcycles, buses, and trucks crossing a line in prerecorded video. YOLO26 detects vehicles and ByteTrack assigns IDs. The counter uses the bottom center of each vehicle box and records at most one crossing per track ID.

## Tools used

- **Python 3.11** runs the command-line app, counts line crossings, and exports the CSV.
- **Ultralytics YOLO26 Nano** detects cars, motorcycles, buses, and trucks in each frame.
- **ByteTrack** follows detections across frames and assigns a track ID to each vehicle.
- **PyTorch** runs the detection model on the CPU by default and supports CUDA when configured.
- **OpenCV** reads video frames, draws the overlays, and writes the annotated MP4.

## Night traffic example

[![Annotated nighttime traffic with a yellow counting line](examples/night-traffic-preview.jpg)](examples/night-traffic.mp4)

[Open the annotated video](examples/night-traffic.mp4) · [Download the crossing CSV](examples/night-crossings.csv)

The 25.3-second clip contains six recorded crossings. The model classified five as cars and one as a bus. All six crossed from A to B.

## Run on Windows

Use Python 3.11. Open PowerShell in this folder.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe traffic_counter.py "C:\path\to\traffic.mp4"
```

Supply your own video. The first run downloads YOLO26 nano weights and uses the CPU by default. For GPU use, install the CUDA-enabled PyTorch and torchvision builds in place of the CPU builds, then pass `--device 0` to select the first GPU.

Use `--line x1,y1,x2,y2` to move the counting line. Coordinates range from 0 to 1, starting at the top left. The default line runs left to right across the middle of the image. On that line, A to B means top to bottom, and B to A means bottom to top. The replay labels the two sides.

Each run creates a new folder under `runs/` with `annotated.mp4` and `crossings.csv`. The CSV records the zero-based frame index, the estimated time in seconds based on the video's frame rate, the track ID, vehicle class, and direction. The replay has no audio.

Use a fixed camera and place the line where vehicles are visible on both sides. Occlusion, missed detections, and changes in track ID can affect counts.
