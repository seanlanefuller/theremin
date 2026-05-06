# Theremin Simulator

A real-time webcam-controlled audio synthesizer that turns motion into music. Use your webcam to control frequency and play polyphonic notes on a pentatonic scale with wind-chime harmonics.

## Features

- **Real-time Motion Detection**: Uses computer vision to detect movement in webcam feed
- **Polyphonic Synthesis**: Play up to 2 simultaneous notes based on motion regions
- **Pentatonic Scale**: Quantized to a pentatonic scale for musical notes
- **Wind-Chime Harmonics**: Adds metallic chime partials for rich tone
- **Resizable GUI**: Tkinter-based interface that scales to window size
- **Camera Fallback**: Runs in demo mode with black frames if no camera available
- **Audio Recording**: Record your performances to WAV files
- **Waveform Selection**: Switch between Sine, Square, and Sawtooth waveforms

## Requirements

- Python 3.7+
- Webcam (optional - runs in demo mode without)
- Audio output device

## Installation

1. Clone or download the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the simulator:
```bash
python theremin.py
```

### Controls

- **Space**: Toggle sound on/off
- **W**: Cycle through waveforms (Sine → Square → Sawtooth)
- **R**: Start/stop audio recording
- **Q**: Quit the application

### How It Works

1. The webcam captures video frames
2. Motion detection identifies areas of change
3. X/Y coordinates of motion regions map to frequency (X: octave range, Y: fine tuning)
4. Frequencies are quantized to the nearest pentatonic note
5. Audio synthesis generates sound with envelope control and harmonics

## Architecture

- **VideoProcessor**: Handles camera capture and motion detection
- **AudioSynthesizer**: Generates real-time audio with polyphonic voices
- **ThereminApp**: Tkinter GUI and main application logic

## Dependencies

- numpy: Numerical computations
- sounddevice: Audio output
- opencv-python: Computer vision
- Pillow: Image processing
- tkinter: GUI (built-in)

## Troubleshooting

- **No camera**: The app will run in demo mode with black frames
- **Audio issues**: Check your system's audio settings
- **Performance**: Reduce frame rate or resolution in ThereminConfig if needed

## License

This project is open source. Feel free to modify and distribute.</content>
<parameter name="filePath">/home/sean/Desktop/Workspace/theremin/README.md