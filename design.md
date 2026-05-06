# Theremin Simulator Design Document

## Overview

The Theremin Simulator is a real-time audio synthesizer controlled by webcam motion detection. It transforms visual motion into musical notes using computer vision and audio synthesis techniques.

## Architecture

### Core Components

#### 1. VideoProcessor
**Purpose**: Captures video frames and detects motion regions.

**Key Features**:
- Camera initialization with fallback to demo mode
- Frame differencing for motion detection
- Region-based motion analysis (16x16 pixel cells)
- Polyphonic region tracking (up to 2 simultaneous regions)

**Algorithm**:
1. Convert frames to grayscale and blur
2. Compute absolute difference with previous frame
3. Divide frame into cells and sum motion per cell
4. Threshold motion regions and rank by strength
5. Track top regions for polyphony

#### 2. AudioSynthesizer
**Purpose**: Generates real-time audio from frequency targets.

**Key Features**:
- Polyphonic voice management (up to 2 voices)
- Waveform generation (Sine, Square, Sawtooth)
- ADSR envelope control
- Wind-chime harmonic synthesis
- Vectorized audio computation for performance

**Synthesis Process**:
1. Generate base waveform using phase accumulation
2. Add harmonic partials (4th and 6th harmonics at reduced amplitude)
3. Apply envelope (attack/release only, constant sustain)
4. Mix voices with equal amplitude

#### 3. ThereminApp
**Purpose**: GUI application and coordination.

**Key Features**:
- Tkinter-based resizable window
- Image scaling to fit canvas
- Keyboard controls for interaction
- Audio recording capability
- Real-time frame processing loop

### Data Flow

```
Camera/Video File → VideoProcessor → Motion Regions
                                      ↓
Motion Regions → Frequency Mapping → Quantization → AudioSynthesizer → Sound Output
                                      ↑
GUI Canvas ← Image Scaling ← Frame Display
```

## Design Decisions

### Motion Detection
- **Frame Differencing**: Simple and fast, no complex tracking needed
- **Cell-Based Analysis**: Divides frame into 16x16 regions for coarse motion detection
- **Thresholding**: Configurable sensitivity (MOTION_THRESHOLD)
- **Polyphony**: Top N motion regions become active voices

### Frequency Mapping
- **X-Axis**: Coarse frequency control (4 octaves spread)
- **Y-Axis**: Fine tuning within octave (12 semitones spread)
- **Quantization**: Pentatonic scale for musicality
- **Root Frequency**: 110Hz (A2) as base

### Audio Synthesis
- **Sample Rate**: 22050 Hz (balance between quality and performance)
- **Block Size**: 1024 samples (~46ms latency)
- **Waveforms**: Basic shapes with added harmonics for richness
- **Envelope**: Simple attack/release for natural note transitions
- **Polyphony**: Limited to 2 voices to prevent muddiness

### GUI Design
- **Resizable**: Canvas scales image to window size
- **Minimal UI**: Crosshairs show active motion regions
- **Real-time Updates**: ~30 FPS frame rate
- **Fallback Display**: Black frames in demo mode

### Error Handling
- **Camera Failure**: Graceful fallback to demo mode
- **Audio Issues**: Continue running with status messages
- **Threading**: Separate threads for video capture and audio synthesis

## Performance Considerations

### Optimizations
- **Vectorized Operations**: NumPy for audio generation
- **Frame Skipping**: Potential for reduced processing if needed
- **Region Limiting**: Cap motion regions to prevent overload
- **Memory Reuse**: Shared frame buffers

### Bottlenecks
- **Motion Detection**: O(width * height) per frame
- **Image Scaling**: PIL resize on every frame
- **Audio Callback**: Must complete within block time

## Configuration

All parameters are centralized in `ThereminConfig` class:
- Audio: sample rate, block size, frequency limits
- Video: camera settings, frame dimensions, FPS
- Motion: thresholds, polyphony limits, spread factors

## Future Enhancements

### Potential Features
- More sophisticated motion tracking (optical flow)
- Additional scales and tunings
- MIDI output for external synthesis
- Visual feedback improvements
- Preset configurations

### Technical Improvements
- GPU acceleration for computer vision
- More efficient audio synthesis algorithms
- Network streaming capabilities
- Mobile/web interfaces

## Dependencies

### Core
- **OpenCV**: Computer vision and camera access
- **SoundDevice**: Low-latency audio output
- **NumPy**: Numerical computations
- **Pillow**: Image processing for GUI
- **Tkinter**: Cross-platform GUI

### Why These Choices
- **OpenCV**: Industry standard for computer vision
- **SoundDevice**: Python audio library with good performance
- **NumPy**: Essential for real-time signal processing
- **Pillow/Tkinter**: Built-in Python imaging and GUI

## Testing and Validation

### Manual Testing
- Camera availability scenarios
- Audio output verification
- GUI responsiveness
- Performance under load

### Edge Cases
- No camera connected
- Audio device unavailable
- Extreme lighting conditions
- Window resizing
- Keyboard input handling

## Conclusion

The design prioritizes simplicity, performance, and robustness. The modular architecture allows for easy extension while maintaining real-time performance requirements. The combination of computer vision and audio synthesis creates an intuitive and engaging musical interface.