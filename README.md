# Theremin Simulator

A real-time webcam-controlled audio synthesizer that turns motion into music. Use your webcam to control frequency and play polyphonic notes with five different playing modes.

## Features

- **Real-time Motion Detection**: Uses computer vision to detect movement in webcam feed
- **Multi-Mode Playing**: Switch between five different playing modes
  - **Mode 1**: Pentatonic scale mapped continuously across the frame
  - **Mode 2**: 4 quadrants with different chords (C Major, F Major, G Major, A Minor)
  - **Mode 3**: Full chromatic scale across 4 octaves
  - **Mode 4**: 3×3 handpan scale grid
  - **Mode 9**: 3×3 percussion pad
- **Polyphonic Synthesis**: Play up to 2 simultaneous notes based on motion regions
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
- **1**: Switch to Mode 1 (continuous pentatonic scale)
- **2**: Switch to Mode 2 (chord quadrants)
- **3**: Switch to Mode 3 (chromatic scale)
- **4**: Switch to Mode 4 (handpan scale)
- **9**: Switch to Mode 9 (percussion pad)
- **Q**: Quit the application

### Modes

#### Mode 1: Continuous Scale
- Motion anywhere on screen maps to notes on a pentatonic scale
- Horizontal position (X) controls octave (left = lower, right = higher)
- Vertical position (Y) controls fine tuning within the octave
- Best for expressive, theremin-like playing

#### Mode 2: Chord Quadrants
The screen is divided into 4 quadrants, each mapped to a different chord:
- **Top-Left**: C Major (C, E, G)
- **Top-Right**: F Major (F, A, C)
- **Bottom-Left**: G Major (G, B, D)
- **Bottom-Right**: A Minor (A, C, E)

Within each quadrant:
- **Vertical position** cycles through the 3 notes of the chord (top = lowest, bottom = highest)
- **Horizontal position** controls the octave (left = lower octaves, right = higher octaves)
- Each quadrant contains notes across 3 octaves for expressive playing

#### Mode 3: Chromatic Scale (4 Octaves)
- The entire screen maps to the full chromatic scale across 4 octaves (C2 to C6)
- **Horizontal position** (X) controls octave: left = C2, right = C6
- **Vertical position** (Y) controls chromatic semitone: top = C, bottom = B
- Provides access to all 48 notes (12 semitones × 4 octaves)
- Grid lines show octave boundaries and semitone positions
- Labels on the screen indicate the current octave and note name
- Best for precise, full-range melodic playing

#### Mode 4: Handpan Scale (3×3)
- The screen is divided into a 3×3 grid, each cell is a different note on a handpan scale
- Layout based on a D minor handpan scale:
  ```
  [C]   [D]   [E]
  [Bb]  [D']  [F]
  [A]   [G]   [E']
  ```
- Center cell (D') is the root note and is highlighted with a green circle
- Each cell contains 4 octave layers, with the horizontal position inside the cell selecting octave
- Left side of a cell plays the lower octave, right side plays the higher octave
- Ideal for melodic handpan-style playing with fixed notes and octave variation

#### Mode 9: Percussion Pad
- The screen is divided into a 3×3 percussion pad
- Each cell plays a different percussion sound:
  - **Kick**, **Snare**, **Tom**, **Clap**, **Shaker**, **Cowbell**, **Rim**, **Bell**, **HiHat**
- Motion in a cell triggers the corresponding percussion sound
- The sounds use colored noise plus tonal shaping for drum-like timbres
- Best for rhythmic performance and footwork-style play

### How It Works

1. The webcam captures video frames
2. Motion detection identifies areas of change
3. Motion coordinates map to frequencies based on the current mode:
   - **Mode 1**: Maps to pentatonic scale positions
   - **Mode 2**: Maps to chord notes within the appropriate quadrant
   - **Mode 3**: Maps to chromatic scale across 4 octaves
   - **Mode 4**: Maps to the 3×3 handpan grid (9 fixed notes)
4. Frequencies are synthesized in real-time with polyphonic voices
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