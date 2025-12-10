# Lizard Game Script

## Description

This script performs pose detection using Mediapipe, determines the player's lane position, sends the lane data via UDP (likely to a game engine like Unity), and streams the processed video frames to a virtual camera for use in OBS (Open Broadcaster Software).

## Prerequisites

- Python 3.x
- A webcam
- OBS Studio (Open Broadcaster Software)

### Installing OBS

1. Download OBS Studio from the official website: https://obsproject.com/
2. Follow the installation instructions for your operating system.
3. In OBS, add a "Video Capture Device" source and select the virtual camera created by this script (usually named something like "OBS Virtual Camera").

## Installation

1. Clone the repository from GitHub:
   ```
   git clone <repository-url>
   cd Lizard
   ```

2. Create a virtual environment:
   ```
   python -m venv venv
   ```

3. Activate the virtual environment:
   - On Windows: `venv\Scripts\activate`
   - On macOS/Linux: `source venv/bin/activate`

4. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the script:
```
python lizard.py
```

The script will start listening for UDP messages on 127.0.0.1:9100, capture video from your webcam, perform pose detection, and send frames to the virtual camera.

In your game (e.g., Unity), poll the UDP port for lane data.

## Configuration

You can modify the config variables at the top of `lizard.py` to adjust camera settings, detection parameters, etc.