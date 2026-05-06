"""
THEREMIN SIMULATOR - Real-time Webcam-Controlled Audio Synthesizer
"""

import numpy as np
import sounddevice as sd
import threading
import queue
import time
import wave
from enum import Enum
from datetime import datetime
import os
import sys
import tkinter as tk
from PIL import Image, ImageTk
import math

# Also suppress stderr during cv2 import to catch any remaining warnings
original_stderr = sys.stderr
sys.stderr = open(os.devnull, 'w')
try:
    import cv2
finally:
    sys.stderr = original_stderr

class Waveform(Enum):
    SINE = 0
    SQUARE = 1
    SAWTOOTH = 2

class ThereminConfig:
    # Audio
    SAMPLE_RATE = 22050
    AUDIO_BLOCK_SIZE = 1024  # Increased from 256 to reduce underflow
    MIN_FREQ = 60  # Hz (C2)
    MAX_FREQ = 12000  # Hz (E6)
    
    # Video
    CAMERA_INDEX = 0
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 30
    
    # Hand detection
    MOTION_THRESHOLD = 15  # Lower for more sensitivity
    MOTION_HISTORY = 2  # Frames to smooth motion
    MAX_POLYPHONY = 3
    X_FREQ_SPREAD_OCTAVES = 4
    Y_FREQ_SPREAD_SEMITONES = 12
    BASE_FREQ = 110.0

class AudioSynthesizer:
    
    def __init__(self, config):
        self.config = config
        self.voices = [
            {
                'phase': 0.0,
                'current_freq': 440.0,
                'target_freq': 440.0,
                'enabled': False,
                'env_level': 0.0,
                'env_target': 0.0,
                'sound_type': 'tone',
                'cell': None
            }
            for _ in range(self.config.MAX_POLYPHONY)
        ]
        self.waveform = Waveform.SINE
        self.is_enabled = False
        self.lock = threading.Lock()
        self.rng = np.random.default_rng()
        
    def set_voice_targets(self, targets):
        """Set target frequency, sound type, and volume for each active voice."""
        with self.lock:
            for idx, voice in enumerate(self.voices):
                if idx < len(targets):
                    target = targets[idx]
                    voice['target_freq'] = np.clip(
                        target['freq'],
                        self.config.MIN_FREQ,
                        self.config.MAX_FREQ
                    )
                    voice['enabled'] = True
                    voice['env_target'] = 1.0
                    voice['sound_type'] = target.get('sound_type', 'tone')
                    voice['cell'] = target.get('cell', None)
                else:
                    voice['enabled'] = False
                    voice['env_target'] = 0.0
                    voice['sound_type'] = 'tone'
    
    def set_waveform(self, waveform):
        """Change waveform type"""
        with self.lock:
            self.waveform = waveform
    
    def enable(self, enabled):
        """Enable/disable sound output"""
        with self.lock:
            self.is_enabled = enabled
    
    def generate_block(self, num_samples):
        output = np.zeros(num_samples, dtype=np.float32)
        active_count = 0
        attack_rate = 1.0 / (0.05 * self.config.SAMPLE_RATE)
        release_rate = 1.0 / (1 * self.config.SAMPLE_RATE)

        with self.lock:
            if not self.is_enabled:
                return output
            waveform = self.waveform
            voices = self.voices

            for voice in voices:
                voice['current_freq'] = voice['target_freq']

                if voice['sound_type'] == 'perc':
                    attack_rate = 1.0 / (0.005 * self.config.SAMPLE_RATE)
                    release_rate = 1.0 / (0.18 * self.config.SAMPLE_RATE)
                else:
                    attack_rate = 1.0 / (0.05 * self.config.SAMPLE_RATE)
                    release_rate = 1.0 / (1 * self.config.SAMPLE_RATE)

                if voice['env_target'] > voice['env_level']:
                    voice['env_level'] = min(1.0, voice['env_level'] + attack_rate * num_samples)
                else:
                    voice['env_level'] = max(0.0, voice['env_level'] - release_rate * num_samples)

                if voice['env_level'] < 0.001:
                    continue

                phase_step = voice['current_freq'] / self.config.SAMPLE_RATE
                phases = (voice['phase'] + phase_step * np.arange(num_samples, dtype=np.float32)) % 1.0
                voice['phase'] = (voice['phase'] + phase_step * num_samples) % 1.0

                if voice['sound_type'] == 'perc':
                    noise = self.rng.standard_normal(num_samples).astype(np.float32)
                    carrier = np.sin(2 * np.pi * phases, dtype=np.float32)
                    # Color the noise with pitch and a fast decay-like shape
                    voice_output = 0.45 * noise + 0.55 * carrier
                    voice_output *= 0.75
                else:
                    if waveform == Waveform.SINE:
                        voice_output = np.sin(2 * np.pi * phases, dtype=np.float32)
                    elif waveform == Waveform.SQUARE:
                        voice_output = np.where(phases < 0.5, 1.0, -1.0).astype(np.float32)
                    else:
                        voice_output = (2.0 * phases - 1.0).astype(np.float32)

                    # Add metallic chime partials for a wind-chime tone
                    voice_output += 0.16 * np.sin(4 * np.pi * phases, dtype=np.float32)
                    voice_output += 0.08 * np.sin(6 * np.pi * phases, dtype=np.float32)
                    voice_output *= 0.68

                envelope = voice['env_level']
                output += voice_output * envelope
                active_count += 1

        if active_count == 0:
            return np.zeros(num_samples, dtype=np.float32)

        output *= 1.0 / active_count

        return output


class VideoProcessor:
    
    def __init__(self, config):
        self.config = config
        try:
            self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
            if not self.cap.isOpened():
                print("⚠️  Camera not available. Running in demo mode with black frames.")
                self.cap = None
            else:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                self.cap.set(cv2.CAP_PROP_FPS, config.FPS)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception as e:
            print(f"Camera error: {e}. Running in demo mode.")
            self.cap = None
        
        # Motion detection
        self.prev_frame_gray = None
        self.motion_regions = []
        self.latest_frame = None
        self.lock = threading.Lock()
    
    def process_frame(self, frame):
        # Fallback: Simple motion detection - find the most changed area
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.GaussianBlur(gray, (11, 11), 0)
        
        if self.prev_frame_gray is not None:
            # Calculate frame difference (motion)
            diff = cv2.absdiff(gray_blurred, self.prev_frame_gray)
            
            # Create a heatmap by dividing frame into regions and summing motion
            cell_size = 16  # 32x32 pixel cells
            regions = []
            
            max_possible_motion = cell_size * cell_size * 255
            motion_threshold_ratio = self.config.MOTION_THRESHOLD / 100.0
            
            for y_cell in range(0, h - cell_size, cell_size):
                for x_cell in range(0, w - cell_size, cell_size):
                    cell = diff[y_cell:y_cell+cell_size, x_cell:x_cell+cell_size]
                    motion_sum = int(np.sum(cell))
                    
                    motion_ratio = motion_sum / float(max_possible_motion)
                    if motion_ratio >= motion_threshold_ratio:
                        center_x = x_cell + cell_size // 2
                        center_y = y_cell + cell_size // 2
                        regions.append((motion_ratio, center_x, center_y))
            
            regions.sort(reverse=True, key=lambda item: item[0])
            candidate_limit = max(self.config.MAX_POLYPHONY * 4, 8)
            selected = regions[:candidate_limit]
            
            with self.lock:
                self.motion_regions = [
                    {
                        'x': center_x,
                        'y': center_y,
                        'strength': min(1.0, motion_ratio),
                    }
                    for motion_ratio, center_x, center_y in selected
                ]
        
        self.prev_frame_gray = gray_blurred
    
    def capture_loop(self):
        frame_delay = 1.0 / max(1, self.config.FPS)
        while self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)  # Mirror image
            self.process_frame(frame)
            with self.lock:
                self.latest_frame = frame
            time.sleep(frame_delay)
    
    def wait_for_frame(self, timeout=2.0):
        if self.cap is None:
            # In demo mode, create a black frame immediately
            black_frame = np.zeros((self.config.FRAME_HEIGHT, self.config.FRAME_WIDTH, 3), dtype=np.uint8)
            with self.lock:
                self.latest_frame = black_frame
            return True
        
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if self.latest_frame is not None:
                    return True
            time.sleep(0.05)
        return False

    def get_motion_regions(self):
        with self.lock:
            return [region.copy() for region in self.motion_regions]

    def get_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()
    
    def release(self):
        if self.cap is not None:
            self.cap.release()

class AudioRecorder:
    
    def __init__(self, config):
        self.config = config
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.filename = None
        self.thread = None
        self.lock = threading.Lock()
    
    def start_recording(self):
        with self.lock:
            if self.is_recording:
                return
            
            self.is_recording = True
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.filename = f"theremin_recording_{timestamp}.wav"
            
            self.thread = threading.Thread(target=self._write_thread, daemon=True)
            self.thread.start()
            print(f"Recording started: {self.filename}")
    
    def stop_recording(self):
        with self.lock:
            if not self.is_recording:
                return
            self.is_recording = False
        
        if self.thread:
            self.thread.join(timeout=2.0)
        
        print(f"Recording saved: {self.filename}")
    
    def add_audio(self, audio_block):
        with self.lock:
            if self.is_recording:
                self.audio_queue.put(audio_block.copy())
    
    def _write_thread(self):
        with wave.open(self.filename, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.config.SAMPLE_RATE)
            
            while True:
                with self.lock:
                    if not self.is_recording and self.audio_queue.empty():
                        break
                
                try:
                    audio_block = self.audio_queue.get(timeout=0.1)
                    # Convert float32 to int16
                    audio_int16 = (audio_block * 32767).astype(np.int16)
                    wav_file.writeframes(audio_int16.tobytes())
                except queue.Empty:
                    continue

class ThereminApp:
    
    def __init__(self):
        self.config = ThereminConfig()
        
        # Initialize components
        self.synthesizer = AudioSynthesizer(self.config)
        self.video = VideoProcessor(self.config)
        self.recorder = AudioRecorder(self.config)
        
        # State
        self.is_running = True
        self.frame_count = 0  # For frame skipping
        self.waveform_names = {
            Waveform.SINE: "Sine",
            Waveform.SQUARE: "Square",
            Waveform.SAWTOOTH: "Sawtooth"
        }
        self.note_separation = 2
        
        # Mode system
        self.current_mode = 1
        self.mode_names = {
            1: "Mode 1: Continuous Scale",
            2: "Mode 2: Chord Quadrants",
            3: "Mode 3: Chromatic Scale (4 Octaves)",
            4: "Mode 4: Handpan Scale (3x3)",
            9: "Mode 9: Percussion Pad"
        }
        
        # Chord definitions (semitones from root note)
        self.chords = {
            'C_major': [0, 4, 7],      # C, E, G
            'F_major': [0, 4, 7],      # F, A, C (same intervals)
            'G_major': [0, 4, 7],      # G, B, D
            'A_minor': [0, 3, 7]       # A, C, E
        }
        
        # Root frequencies for each quadrant chord (Mode 2)
        self.quadrant_roots = {
            'top_left': 261.626,      # C4
            'top_right': 349.228,     # F4
            'bottom_left': 391.995,   # G4
            'bottom_right': 440.0     # A4
        }
        
        # Root frequency for Mode 3 (chromatic scale)
        self.mode3_root = 65.406     # C2
        
        # Handpan scale for Mode 4 (3x3 grid, D minor based)
        # Semitone offsets from D root (D = 0)
        self.handpan_scale = [
            [10, 0, 2],      # [C, D, E]     - top row
            [8, 12, 3],      # [Bb, D octave, F] - middle row
            [7, 5, 14]       # [A, G, E octave]  - bottom row
        ]
        self.handpan_notes = [
            ["C", "D", "E"],
            ["Bb", "D'", "F"],
            ["A", "G", "E'"]
        ]
        self.handpan_root = 36.708   # D1, low enough to cover 4 octaves within max frequency range

        # Mode 9 percussion mapping (3x3 percussion pad)
        self.percussion_grid = [
            [
                {'name': 'Kick', 'freq': 60.0},
                {'name': 'Snare', 'freq': 180.0},
                {'name': 'Tom', 'freq': 240.0}
            ],
            [
                {'name': 'Clap', 'freq': 320.0},
                {'name': 'Shaker', 'freq': 420.0},
                {'name': 'Cowbell', 'freq': 540.0}
            ],
            [
                {'name': 'Rim', 'freq': 80.0},
                {'name': 'Bell', 'freq': 660.0},
                {'name': 'HiHat', 'freq': 520.0}
            ]
        ]
        
        # Tkinter GUI
        self.root = tk.Tk()
        self.root.title("Theremin Simulator")
        self.root.resizable(True, True)
        self.canvas = tk.Canvas(self.root)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        blank_image = Image.new("RGB", (self.config.FRAME_WIDTH, self.config.FRAME_HEIGHT), (0, 0, 0))
        self.photo = ImageTk.PhotoImage(blank_image)
        self.canvas_image = self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        
        # Bind keyboard events
        self.root.bind('<Key>', self.handle_key_event)
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Start video processing thread
        self.video_thread = threading.Thread(target=self.video.capture_loop, daemon=True)
        self.video_thread.start()

    def quantize_frequency(self, freq, min_freq, max_freq, root):
        # Pentatonic scale: [0, 2, 4, 7, 9]
        scale_notes = [0, 2, 4, 7, 9]

        # Clamp input
        freq = max(min_freq, min(max_freq, freq))

        # Convert frequency to semitone offset from root
        semitones = 12 * math.log2(freq / root)

        # Find nearest octave
        octave = round(semitones / 12)

        # Normalize within octave
        semitone_in_octave = semitones % 12

        # Find nearest note in scale
        closest_note = min(scale_notes, key=lambda x: abs(x - semitone_in_octave))

        # Reconstruct final semitone value
        final_semitone = octave * 12 + closest_note

        # Convert back to frequency
        quantized_freq = root * (2 ** (final_semitone / 12))

        return quantized_freq
    
    def _map_region_to_freq(self, x, y, w, h):
        if w <= 0 or h <= 0:
            return self.config.MIN_FREQ

        x_ratio = np.clip(x / float(w), 0.0, 1.0)
        y_ratio = np.clip(1.0 - (y / float(h)), 0.0, 1.0)

        coarse_freq = self.config.BASE_FREQ * (2.0 ** (x_ratio * self.config.X_FREQ_SPREAD_OCTAVES))
        fine_tuning = 2.0 ** ((y_ratio * self.config.Y_FREQ_SPREAD_SEMITONES) / 12.0)
        freq = coarse_freq * fine_tuning

        return np.clip(freq, self.config.MIN_FREQ, self.config.MAX_FREQ)

    def _get_quadrant(self, x, y, w, h):
        """Determine which quadrant (x, y) falls into and return normalized coords within that quadrant."""
        mid_x = w / 2.0
        mid_y = h / 2.0
        
        if x < mid_x:
            if y < mid_y:
                quadrant = 'top_left'
            else:
                quadrant = 'bottom_left'
        else:
            if y < mid_y:
                quadrant = 'top_right'
            else:
                quadrant = 'bottom_right'
        
        # Normalize coordinates within the quadrant (0-1)
        if quadrant == 'top_left':
            norm_x = x / mid_x
            norm_y = y / mid_y
        elif quadrant == 'top_right':
            norm_x = (x - mid_x) / mid_x
            norm_y = y / mid_y
        elif quadrant == 'bottom_left':
            norm_x = x / mid_x
            norm_y = (y - mid_y) / mid_y
        else:  # bottom_right
            norm_x = (x - mid_x) / mid_x
            norm_y = (y - mid_y) / mid_y
        
        return quadrant, np.clip(norm_x, 0.0, 1.0), np.clip(norm_y, 0.0, 1.0)
    
    def _map_quadrant_to_chord(self, quadrant, norm_x, norm_y):
        """Map normalized coordinates within a quadrant to a chord note at various octaves."""
        root_freq = self.quadrant_roots[quadrant]
        
        # Determine which chord based on quadrant
        chord_intervals = {
            'top_left': self.chords['C_major'],
            'top_right': self.chords['F_major'],
            'bottom_left': self.chords['G_major'],
            'bottom_right': self.chords['A_minor']
        }
        
        intervals = chord_intervals[quadrant]
        num_notes = len(intervals)
        
        # Divide quadrant into a 3x3 grid: 3 notes × 3 octaves
        note_idx = int(norm_y * num_notes)
        note_idx = min(note_idx, num_notes - 1)
        
        octave_offset = int(norm_x * 3)  # 0, 1, or 2 octaves above root
        
        # Calculate the frequency
        semitone_offset = intervals[note_idx] + (octave_offset * 12)
        freq = root_freq * (2.0 ** (semitone_offset / 12.0))
        
        return np.clip(freq, self.config.MIN_FREQ, self.config.MAX_FREQ)
    
    def _map_region_to_freq_mode2(self, x, y, w, h):
        """Mode 2: Map motion to chord notes within quadrants."""
        quadrant, norm_x, norm_y = self._get_quadrant(x, y, w, h)
        return self._map_quadrant_to_chord(quadrant, norm_x, norm_y)
    
    def _map_region_to_freq_mode3(self, x, y, w, h):
        """Mode 3: Map entire screen to chromatic scale across 4 octaves.
        
        Horizontal (X) position: Controls octave (left = C2, right = C6)
        Vertical (Y) position: Controls semitone within octave (top = C, bottom = B)
        """
        if w <= 0 or h <= 0:
            return self.config.MIN_FREQ
        
        # X maps to 4 octaves (C2 through C6)
        x_ratio = np.clip(x / float(w), 0.0, 1.0)
        octave_offset = int(x_ratio * 4)  # 0, 1, 2, or 3 octaves
        
        # Y maps to 12 semitones (chromatic scale)
        y_ratio = np.clip(1.0 - (y / float(h)), 0.0, 1.0)
        semitone_in_octave = int(y_ratio * 12)
        semitone_in_octave = min(semitone_in_octave, 11)  # Clamp to 0-11
        
        # Calculate total semitone offset from root
        total_semitone_offset = (octave_offset * 12) + semitone_in_octave
        
        # Convert back to frequency
        freq = self.mode3_root * (2.0 ** (total_semitone_offset / 12.0))
        
        return np.clip(freq, self.config.MIN_FREQ, self.config.MAX_FREQ)
    
    def _map_region_to_freq_mode4(self, x, y, w, h):
        """Mode 4: Map screen to 3x3 handpan scale grid.
        
        Screen is divided into a 3x3 grid, each cell is a different handpan note,
        and the horizontal position within the cell selects one of 4 octaves.
        """
        if w <= 0 or h <= 0:
            return self.config.MIN_FREQ
        
        cell_w = w / 3.0
        cell_h = h / 3.0

        # Determine which grid cell (0-2 for both x and y)
        x_cell = int(x / cell_w)
        y_cell = int(y / cell_h)

        # Clamp to valid range
        x_cell = min(max(x_cell, 0), 2)
        y_cell = min(max(y_cell, 0), 2)

        # Local position inside the selected cell
        local_x = x - (x_cell * cell_w)
        local_x_ratio = np.clip(local_x / cell_w, 0.0, 1.0)

        # Determine octave offset inside the cell
        octave_offset = int(local_x_ratio * 4)
        octave_offset = min(octave_offset, 3)

        # Get the semitone offset for this cell
        semitone_offset = self.handpan_scale[y_cell][x_cell] + (octave_offset * 12)

        # Convert to frequency
        freq = self.handpan_root * (2.0 ** (semitone_offset / 12.0))

        return np.clip(freq, self.config.MIN_FREQ, self.config.MAX_FREQ)

    def _map_region_to_percussion(self, x, y, w, h):
        """Mode 9: Map screen to a 3x3 percussion pad.

        Each cell returns a percussion sound with a fixed tonal color.
        """
        if w <= 0 or h <= 0:
            return {'freq': self.config.MIN_FREQ, 'sound_type': 'perc', 'label': 'Perc'}

        cell_w = w / 3.0
        cell_h = h / 3.0
        x_cell = int(x / cell_w)
        y_cell = int(y / cell_h)

        x_cell = min(max(x_cell, 0), 2)
        y_cell = min(max(y_cell, 0), 2)

        sound = self.percussion_grid[y_cell][x_cell]
        return {
            'freq': sound['freq'],
            'sound_type': 'perc',
            'label': sound['name'],
            'cell': (y_cell, x_cell)
        }

    def _get_percussion_cell(self, x, y, w, h):
        cell_w = w / 3.0
        cell_h = h / 3.0
        x_cell = int(x / cell_w)
        y_cell = int(y / cell_h)
        x_cell = min(max(x_cell, 0), 2)
        y_cell = min(max(y_cell, 0), 2)
        return (y_cell, x_cell)

    def _release_ended_percussion_cells(self):
        for voice in self.synthesizer.voices:
            if voice.get('cell') is not None:
                if not voice['enabled'] and voice['env_level'] < 0.01:
                    voice['cell'] = None

    def _is_percussion_cell_busy(self, cell):
        for voice in self.synthesizer.voices:
            if voice.get('cell') == cell and voice['sound_type'] == 'perc':
                if voice['enabled'] or voice['env_level'] >= 0.01:
                    return True
        return False

    def audio_callback(self, outdata, frames, time_info, status):
        if status:
            print(f"Audio status: {status}")
        
        # Generate audio
        audio_block = self.synthesizer.generate_block(frames)
        
        # Record if enabled
        self.recorder.add_audio(audio_block)
        
        outdata[:, 0] = audio_block
    
    def handle_key_event(self, event):
        key = event.keysym.lower()
        
        if key == 'space':
            current = not self.synthesizer.is_enabled
            self.synthesizer.enable(current)
            print(f"{'Theremin ON' if current else 'Theremin OFF'}")
        
        elif key == 'w':
            waves = list(Waveform)
            idx = (waves.index(self.synthesizer.waveform) - 1) % len(waves)
            self.synthesizer.set_waveform(waves[idx])
            print(f"Waveform: {self.waveform_names[waves[idx]]}")
        
        elif key == 'r':
            if self.recorder.is_recording:
                self.recorder.stop_recording()
            else:
                self.recorder.start_recording()
        
        elif key == '1':
            self.current_mode = 1
            print(self.mode_names[1])
        
        elif key == '2':
            self.current_mode = 2
            print(self.mode_names[2])
        
        elif key == '3':
            self.current_mode = 3
            print(self.mode_names[3])
        
        elif key == '4':
            self.current_mode = 4
            print(self.mode_names[4])
        
        elif key == '9':
            self.current_mode = 9
            print(self.mode_names[9])
        
        elif key == 'q':
            self.is_running = False
            self.root.quit()
    
    def run(self):
        # Start audio stream
        with sd.OutputStream(
            channels=1,
            samplerate=self.config.SAMPLE_RATE,
            blocksize=self.config.AUDIO_BLOCK_SIZE,
            callback=self.audio_callback,
            latency='low'
        ):
            if not self.video.wait_for_frame(timeout=2.0):
                print("Unable to access webcam. Please check your camera settings.")
                self.is_running = False
            else:
                # Start the update loop
                self.update_frame()
                self.root.mainloop()
        
        # Cleanup
        self.cleanup()
    
    def update_frame(self):
        if not self.is_running:
            return
        
        try:
            # Get current frame
            frame = self.video.get_frame()
            if frame is None:
                print("Unable to capture video frame")
                frame = np.zeros((self.config.FRAME_HEIGHT, self.config.FRAME_WIDTH, 3), dtype=np.uint8)
            
            h, w = frame.shape[:2]
            
            # Release completed percussion cells before selecting new notes
            if self.current_mode == 9:
                self._release_ended_percussion_cells()

            # Get active motion regions (up to three separate change areas)
            active_regions = self.video.get_motion_regions()
            
            candidates = []
            for region in active_regions:
                region_x = region['x']
                region_y = region['y']

                # Use mode-specific frequency mapping
                if self.current_mode == 1:
                    freq = self._map_region_to_freq(region_x, region_y, w, h)
                    freq = self.quantize_frequency(freq, 10, 12000, 440)
                    sound_type = 'tone'
                    cell = None
                elif self.current_mode == 2:
                    freq = self._map_region_to_freq_mode2(region_x, region_y, w, h)
                    sound_type = 'tone'
                    cell = None
                elif self.current_mode == 3:
                    freq = self._map_region_to_freq_mode3(region_x, region_y, w, h)
                    sound_type = 'tone'
                    cell = None
                elif self.current_mode == 4:
                    freq = self._map_region_to_freq_mode4(region_x, region_y, w, h)
                    sound_type = 'tone'
                    cell = None
                else:  # Mode 9
                    cell = self._get_percussion_cell(region_x, region_y, w, h)
                    if self._is_percussion_cell_busy(cell):
                        continue
                    percussion = self._map_region_to_percussion(region_x, region_y, w, h)
                    freq = percussion['freq']
                    sound_type = percussion['sound_type']

                strength = region['strength']

                def add_candidate(freq, priority, sound_type='tone', cell=None):
                    rank = int(freq)
                    candidates.append({
                        'rank': rank,
                        'freq': freq,
                        'priority': priority,
                        'strength': strength,
                        'sound_type': sound_type,
                        'cell': cell
                    })

                add_candidate(freq, 2, sound_type, cell)

            candidates.sort(key=lambda item: (-item['priority'], -item['strength'], item['rank']))
            selected_notes = []
            selected_ranks = []
            for candidate in candidates:
                if len(selected_notes) >= self.config.MAX_POLYPHONY:
                    break
                if any(abs(candidate['rank'] - chosen) < self.note_separation for chosen in selected_ranks):
                    continue
                selected_ranks.append(candidate['rank'])
                selected_notes.append({
                    'freq': candidate['freq'],
                    'sound_type': candidate.get('sound_type', 'tone'),
                    'cell': candidate.get('cell')
                })

            if self.synthesizer.is_enabled and selected_notes:
                self.synthesizer.set_voice_targets(selected_notes)
            else:
                self.synthesizer.set_voice_targets([])

            # Draw overlays
            self._draw_ui(frame, active_regions)
            
            # Convert to PIL Image and then to PhotoImage for tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Resize image to fit canvas
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            if canvas_width > 1 and canvas_height > 1:
                pil_image = pil_image.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
            
            self.photo = ImageTk.PhotoImage(image=pil_image)
            
            # Update canvas image in place
            self.canvas.itemconfig(self.canvas_image, image=self.photo)
            
            # Increment frame counter
            self.frame_count += 1
            
        except Exception as e:
            print(f"Error in update loop: {e}")
        
        # Schedule next update (approximately 30 FPS)
        if self.is_running:
            self.root.after(33, self.update_frame)
    
    def on_closing(self):
        self.is_running = False
        self.root.quit()
    
    def _draw_ui(self, frame, regions):
        h, w = frame.shape[:2]
        
        # Draw motion region crosshairs
        for idx, region in enumerate(regions):
            color = [(0, 255, 0), (0, 255, 255), (255, 180, 0)][idx % 3]
            x, y = int(region['x']), int(region['y'])
            cv2.circle(frame, (x, y), 8, color, 2)
        
        # Draw mode indicator
        mode_text = f"Mode: {self.current_mode}"
        cv2.putText(frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw quadrant grid for Mode 2
        if self.current_mode == 2:
            mid_x = w // 2
            mid_y = h // 2
            
            # Draw vertical line
            cv2.line(frame, (mid_x, 0), (mid_x, h), (100, 100, 100), 2)
            
            # Draw horizontal line
            cv2.line(frame, (0, mid_y), (w, mid_y), (100, 100, 100), 2)
            
            # Label each quadrant with its chord
            quadrant_labels = [
                ("C Major", (mid_x // 2, mid_y // 2)),
                ("F Major", (mid_x + mid_x // 2, mid_y // 2)),
                ("G Major", (mid_x // 2, mid_y + mid_y // 2)),
                ("A Minor", (mid_x + mid_x // 2, mid_y + mid_y // 2))
            ]
            
            for label, (x, y) in quadrant_labels:
                cv2.putText(frame, label, (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Draw chromatic scale grid for Mode 3
        elif self.current_mode == 3:
            # Draw 4 vertical lines for octaves
            for octave in range(1, 4):
                x_line = int((octave / 4.0) * w)
                cv2.line(frame, (x_line, 0), (x_line, h), (100, 100, 100), 1)
            
            # Draw 12 horizontal lines for semitones
            semitone_notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
            for semitone in range(1, 12):
                y_line = int((1.0 - (semitone / 12.0)) * h)
                cv2.line(frame, (0, y_line), (w, y_line), (60, 60, 60), 1)
            
            # Label octaves at the top
            for octave in range(4):
                x_pos = int((octave + 0.5) / 4.0 * w)
                cv2.putText(frame, f"Oct {2 + octave}", (x_pos - 25, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Label semitones on the left
            for semitone, note in enumerate(semitone_notes):
                y_pos = int((1.0 - (semitone / 12.0)) * h)
                cv2.putText(frame, note, (3, y_pos + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Draw handpan grid for Mode 4
        elif self.current_mode == 4:
            cell_w = w // 3
            cell_h = h // 3
            
            # Draw grid lines
            for i in range(1, 3):
                cv2.line(frame, (i * cell_w, 0), (i * cell_w, h), (100, 100, 100), 2)
                cv2.line(frame, (0, i * cell_h), (w, i * cell_h), (100, 100, 100), 2)
            
            # Draw octave subdivisions inside each cell
            for col in range(3):
                for sec in range(1, 4):
                    x_sub = int(col * cell_w + sec * (cell_w / 4.0))
                    cv2.line(frame, (x_sub, 0), (x_sub, h), (80, 80, 80), 1)
            
            # Draw and label each cell
            for row in range(3):
                for col in range(3):
                    x_start = col * cell_w
                    y_start = row * cell_h
                    x_center = x_start + cell_w // 2
                    y_center = y_start + cell_h // 2
                    
                    note_name = self.handpan_notes[row][col]
                    
                    # Highlight center note (D root) with a circle
                    if row == 1 and col == 1:
                        cv2.circle(frame, (x_center, y_center), 20, (0, 255, 0), 2)
                    
                    cv2.putText(frame, note_name, (x_center - 15, y_center + 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            cv2.putText(frame, "Octaves inside each cell: left=low, right=high", (10, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        # Draw percussion pad for Mode 9
        elif self.current_mode == 9:
            cell_w = w // 3
            cell_h = h // 3
            
            # Draw grid lines
            for i in range(1, 3):
                cv2.line(frame, (i * cell_w, 0), (i * cell_w, h), (100, 100, 100), 2)
                cv2.line(frame, (0, i * cell_h), (w, i * cell_h), (100, 100, 100), 2)
            
            # Draw percussion labels
            for row in range(3):
                for col in range(3):
                    x_start = col * cell_w
                    y_start = row * cell_h
                    x_center = x_start + cell_w // 2
                    y_center = y_start + cell_h // 2
                    note_name = self.percussion_grid[row][col]['name']
                    cv2.putText(frame, note_name, (x_center - 30, y_center + 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            cv2.putText(frame, "Percussion pad: 3x3 cells", (10, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    def cleanup(self):
        self.is_running = False
        if self.recorder.is_recording:
            self.recorder.stop_recording()
        self.video.release()
        if self.root:
            self.root.destroy()
        print("\nTheremin closed. Goodbye!")

def main():
    try:
        app = ThereminApp()
        app.run()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
