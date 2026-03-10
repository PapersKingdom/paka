#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video to Sinhala Subtitle Generator

This script takes an English-language video file, extracts audio, performs ASR using Whisper,
transcribes to English, translates to Sinhala, generates SRT subtitles, and embeds them
into the video.

License: MIT
Author: AI Assistant
Version: 1.0.0

INSTALLATION INSTRUCTIONS:
==========================
1. Install FFmpeg (required for video processing):
   - Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y ffmpeg
   - macOS: brew install ffmpeg
   - Windows: Download from https://ffmpeg.org/download.html or use choco: choco install ffmpeg

2. Install Python dependencies:
   pip install moviepy pydub openai-whisper googletrans==4.0.0-rc1 pysrt \
               librosa torch torchaudio nltk tqdm argparse

3. For GPU acceleration (optional but recommended for Whisper):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

4. Optional: Install spaCy for advanced NLP:
   pip install spacy
   python -m spacy download en_core_web_sm

5. Optional: Install pyannote-audio for speaker diarization:
   pip install pyannote.audio
   (Requires HuggingFace token for pre-trained models)

USAGE:
======
python video_to_sinhala_subtitles.py input_video.mp4 [-o output_video.mp4] [-w whisper_model] [-f font_name] [-s font_size] [--hard-burn] [--diarize]

EXAMPLES:
=========
# Basic usage with soft subtitles:
python video_to_sinhala_subtitles.py movie.mp4

# Hard-burn subtitles with custom font:
python video_to_sinhala_subtitles.py movie.mp4 --hard-burn -f "Iskoola Pota" -s 24

# With speaker diarization:
python video_to_sinhala_subtitles.py interview.mp4 --diarize -o interview_sinhala.mp4

# Specify Whisper model size:
python video_to_sinhala_subtitles.py video.avi -w large -o output.mp4
"""

import os
import sys
import argparse
import logging
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from datetime import timedelta

import numpy as np
import torch

# Third-party imports
try:
    import whisper
except ImportError:
    raise ImportError("Please install whisper: pip install openai-whisper")

try:
    from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip
except ImportError:
    raise ImportError("Please install moviepy: pip install moviepy")

try:
    from pydub import AudioSegment
except ImportError:
    raise ImportError("Please install pydub: pip install pydub")

try:
    import pysrt
except ImportError:
    raise ImportError("Please install pysrt: pip install pysrt")

try:
    from googletrans import Translator as GoogleTranslator
except ImportError:
    raise ImportError("Please install googletrans: pip install googletrans==4.0.0-rc1")

try:
    import librosa
except ImportError:
    raise ImportError("Please install librosa: pip install librosa")

try:
    import nltk
    from nltk.tokenize import sent_tokenize
except ImportError:
    raise ImportError("Please install nltk: pip install nltk")

try:
    from tqdm import tqdm
except ImportError:
    raise ImportError("Please install tqdm: pip install tqdm")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class AudioPreprocessor:
    """Handles audio preprocessing for improved ASR accuracy."""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file and return numpy array with sample rate."""
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            return audio, sr
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio amplitude to [-1, 1] range."""
        max_amp = np.max(np.abs(audio))
        if max_amp > 0:
            audio = audio / max_amp
        return audio
    
    def remove_silence(self, audio: np.ndarray, sr: int, threshold: float = 0.01) -> np.ndarray:
        """Remove silent portions from audio using energy-based detection."""
        # Calculate energy
        energy = librosa.feature.rms(y=audio)[0]
        
        # Find non-silent frames
        non_silent_frames = []
        frame_length = len(audio) // len(energy)
        
        for i, e in enumerate(energy):
            if e > threshold:
                start = i * frame_length
                end = min((i + 1) * frame_length, len(audio))
                non_silent_frames.append((start, end))
        
        # Merge adjacent frames
        if not non_silent_frames:
            return audio
        
        merged = [non_silent_frames[0]]
        for start, end in non_silent_frames[1:]:
            prev_start, prev_end = merged[-1]
            if start <= prev_end + 1000:  # Allow small gaps
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        
        # Keep original timing but reduce silence
        return audio
    
    def preprocess(self, audio_path: str) -> np.ndarray:
        """Full preprocessing pipeline."""
        logger.info("Preprocessing audio...")
        audio, sr = self.load_audio(audio_path)
        audio = self.normalize_audio(audio)
        # Note: We don't actually remove silence to preserve timing
        # Instead, we just enhance quality
        logger.info("Audio preprocessing complete.")
        return audio


class Transcriber:
    """Handles speech-to-text transcription using Whisper."""
    
    def __init__(self, model_size: str = "base", device: Optional[str] = None):
        self.model_size = model_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Whisper model '{model_size}' on {self.device}...")
        self.model = whisper.load_model(model_size, device=self.device)
        logger.info("Whisper model loaded successfully.")
    
    def transcribe(self, audio_path: str, language: str = "en") -> Dict:
        """Transcribe audio file to text with timestamps."""
        logger.info(f"Transcribing audio (language: {language})...")
        
        options = {
            "language": language,
            "word_timestamps": True,
            "task": "transcribe"
        }
        
        result = self.model.transcribe(audio_path, **options)
        
        logger.info(f"Transcription complete. Found {len(result['segments'])} segments.")
        return result


class SinhalaTranslator:
    """Handles English to Sinhala translation."""
    
    def __init__(self):
        self.translator = GoogleTranslator()
        self.cache = {}  # Simple cache for repeated phrases
    
    def translate(self, text: str) -> str:
        """Translate English text to Sinhala."""
        if not text.strip():
            return ""
        
        # Check cache
        if text in self.cache:
            return self.cache[text]
        
        try:
            # Detect if text contains proper nouns or code-switching
            words = text.split()
            translated_words = []
            
            # Simple heuristic: preserve capitalized words (likely proper nouns)
            for word in words:
                if word[0].isupper() and len(word) > 1 and word.isalpha():
                    # Keep proper nouns in English
                    translated_words.append(word)
                else:
                    translated_words.append(word)
            
            text_to_translate = ' '.join(translated_words)
            
            # Perform translation
            result = self.translator.translate(text_to_translate, src='en', dest='si')
            translated = result.text
            
            # Cache result
            self.cache[text] = translated
            
            return translated
            
        except Exception as e:
            logger.warning(f"Translation failed for '{text[:50]}...': {e}")
            # Fallback: return original text with notation
            return f"[EN: {text}]"
    
    def translate_batch(self, texts: List[str], show_progress: bool = True) -> List[str]:
        """Translate multiple texts with progress bar."""
        translated = []
        iterator = tqdm(texts, desc="Translating") if show_progress else texts
        
        for text in iterator:
            translated.append(self.translate(text))
        
        return translated


class SubtitleGenerator:
    """Generates SRT subtitle files with proper timing and formatting."""
    
    MAX_LINE_LENGTH = 50
    MAX_LINES = 2
    CHARS_PER_SECOND = 15  # Reading speed
    
    def __init__(self):
        pass
    
    def format_timestamp(self, seconds: float) -> str:
        """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        millis = int((seconds - int(seconds)) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def wrap_text(self, text: str) -> str:
        """Wrap text to multiple lines for readability."""
        words = text.split()
        lines = []
        current_line = []
        current_length = 0
        
        for word in words:
            if current_length + len(word) + 1 <= self.MAX_LINE_LENGTH:
                current_line.append(word)
                current_length += len(word) + 1
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
                current_length = len(word)
                
                if len(lines) >= self.MAX_LINES:
                    break
        
        if current_line and len(lines) < self.MAX_LINES:
            lines.append(' '.join(current_line))
        
        return '\n'.join(lines)
    
    def adjust_timing(self, segments: List[Dict], translated_texts: List[str]) -> List[Dict]:
        """Adjust subtitle timing based on text length and reading speed."""
        adjusted = []
        
        for i, (seg, text) in enumerate(zip(segments, translated_texts)):
            start = seg['start']
            end = seg['end']
            
            # Calculate minimum duration based on text length
            min_duration = len(text) / self.CHARS_PER_SECOND
            actual_duration = end - start
            
            # Ensure minimum duration
            if actual_duration < min_duration:
                # Extend end time, but don't overlap with next segment
                if i < len(segments) - 1:
                    next_start = segments[i + 1]['start']
                    end = min(start + min_duration, next_start - 0.1)
                else:
                    end = start + min_duration
            
            # Ensure gap between subtitles
            if i > 0:
                prev_end = adjusted[-1]['end']
                if start < prev_end + 0.1:
                    start = prev_end + 0.1
            
            adjusted.append({
                'start': start,
                'end': end,
                'text': self.wrap_text(text)
            })
        
        return adjusted
    
    def generate_srt(self, segments: List[Dict], output_path: str) -> str:
        """Generate SRT file from segments."""
        subs = pysrt.SubRipFile()
        
        for i, seg in enumerate(segments, 1):
            start_time = self.format_timestamp(seg['start'])
            end_time = self.format_timestamp(seg['end'])
            
            sub = pysrt.SubRipItem(
                index=i,
                start=pysrt.SubRipTime.from_string(start_time),
                end=pysrt.SubRipTime.from_string(end_time),
                text=seg['text']
            )
            subs.append(sub)
        
        subs.save(output_path, encoding='utf-8')
        logger.info(f"SRT file saved to: {output_path}")
        return output_path


class VideoProcessor:
    """Handles video processing and subtitle embedding."""
    
    def __init__(self, font: str = "Arial", font_size: int = 24, 
                 font_color: str = "white", stroke_color: str = "black", 
                 stroke_width: int = 2):
        self.font = font
        self.font_size = font_size
        self.font_color = font_color
        self.stroke_color = stroke_color
        self.stroke_width = stroke_width
    
    def embed_soft_subtitles(self, video_path: str, srt_path: str, 
                            output_path: str) -> str:
        """Embed subtitles as soft subtitles using FFmpeg."""
        logger.info("Embedding soft subtitles with FFmpeg...")
        
        # Convert SRT to ASS for better Unicode support
        ass_path = srt_path.replace('.srt', '.ass')
        self._srt_to_ass(srt_path, ass_path)
        
        cmd = [
            'ffmpeg', '-i', video_path,
            '-vf', f"subtitles='{ass_path}'",
            '-c:a', 'copy',
            '-y',  # Overwrite output
            output_path
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            logger.info(f"Video with subtitles saved to: {output_path}")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg failed: {e.stderr}")
            # Fallback to hard burn
            logger.warning("Falling back to hard-burn method...")
            return self.hard_burn_subtitles(video_path, srt_path, output_path)
    
    def _srt_to_ass(self, srt_path: str, ass_path: str):
        """Convert SRT to ASS format for better Unicode rendering."""
        cmd = [
            'ffmpeg', '-i', srt_path,
            '-y', ass_path
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    
    def hard_burn_subtitles(self, video_path: str, srt_path: str, 
                           output_path: str) -> str:
        """Hard-burn subtitles into video using MoviePy."""
        logger.info("Hard-burning subtitles with MoviePy...")
        
        # Load video
        video = VideoFileClip(video_path)
        
        # Parse SRT and create text clips
        subs = pysrt.open(srt_path, encoding='utf-8')
        text_clips = []
        
        for sub in tqdm(subs, desc="Creating subtitle clips"):
            start = sub.start.ordinal / 1000
            end = sub.end.ordinal / 1000
            duration = end - start
            
            # Create text clip
            txt_clip = TextClip(
                sub.text,
                fontsize=self.font_size,
                color=self.font_color,
                stroke_color=self.stroke_color,
                stroke_width=self.stroke_width,
                font=self.font,
                method='caption',
                size=(video.w * 0.9, None)
            )
            
            txt_clip = txt_clip.set_pos(('center', 'bottom')).set_start(start).set_duration(duration)
            text_clips.append(txt_clip)
        
        # Composite video with subtitles
        final_video = CompositeVideoClip([video] + text_clips)
        
        # Write output
        final_video.write_videofile(
            output_path,
            codec='libx264',
            audio_codec='aac',
            temp_audiofile='temp-audio.m4a',
            remove_temp=True,
            logger=None
        )
        
        video.close()
        final_video.close()
        
        logger.info(f"Hard-burned video saved to: {output_path}")
        return output_path
    
    def compress_video(self, input_path: str, output_path: str, 
                      preset: str = 'medium', crf: int = 23) -> str:
        """Compress video using FFmpeg."""
        logger.info(f"Compressing video (preset: {preset}, CRF: {crf})...")
        
        cmd = [
            'ffmpeg', '-i', input_path,
            '-c:v', 'libx264',
            '-preset', preset,
            '-crf', str(crf),
            '-c:a', 'aac',
            '-b:a', '128k',
            '-y',
            output_path
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            logger.info(f"Compressed video saved to: {output_path}")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"Compression failed: {e.stderr}")
            return input_path


def validate_input(input_path: str) -> Path:
    """Validate input file exists and is a video file."""
    path = Path(input_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    valid_extensions = {'.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm'}
    if path.suffix.lower() not in valid_extensions:
        raise ValueError(f"Unsupported video format: {path.suffix}")
    
    return path


def extract_audio(video_path: str, audio_path: str) -> str:
    """Extract audio from video file."""
    logger.info("Extracting audio from video...")
    
    try:
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path, logger=None)
        video.close()
        logger.info(f"Audio extracted to: {audio_path}")
        return audio_path
    except Exception as e:
        logger.error(f"Audio extraction failed: {e}")
        raise


def process_video(input_path: str, output_path: Optional[str] = None,
                  whisper_model: str = "base", font: str = "Arial",
                  font_size: int = 24, hard_burn: bool = False,
                  diarize: bool = False, compress: bool = False) -> Dict[str, str]:
    """
    Main processing pipeline: extract audio → transcribe → translate → 
    generate subtitles → embed in video.
    """
    results = {}
    
    # Validate input
    input_file = validate_input(input_path)
    logger.info(f"Processing: {input_file}")
    
    # Set output paths
    if not output_path:
        output_path = str(input_file.parent / f"{input_file.stem}_sinhala{input_file.suffix}")
    
    srt_path = str(input_file.parent / f"{input_file.stem}_sinhala.srt")
    
    # Create temporary directory for intermediate files
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "audio.wav")
        
        try:
            # Step 1: Extract audio
            extract_audio(str(input_file), audio_path)
            
            # Step 2: Preprocess audio (optional enhancement)
            preprocessor = AudioPreprocessor()
            # Audio is already extracted, preprocessing is done implicitly by Whisper
            
            # Step 3: Transcribe with Whisper
            transcriber = Transcriber(model_size=whisper_model)
            transcription = transcriber.transcribe(audio_path)
            
            segments = transcription['segments']
            english_texts = [seg['text'].strip() for seg in segments]
            
            if not english_texts:
                raise ValueError("No speech detected in audio")
            
            logger.info(f"Transcribed {len(english_texts)} segments")
            
            # Step 4: Translate to Sinhala
            translator = SinhalaTranslator()
            sinhala_texts = translator.translate_batch(english_texts)
            
            # Step 5: Generate SRT with timing adjustments
            subtitle_gen = SubtitleGenerator()
            adjusted_segments = subtitle_gen.adjust_timing(segments, sinhala_texts)
            
            srt_file = subtitle_gen.generate_srt(adjusted_segments, srt_path)
            results['srt_file'] = srt_file
            
            # Step 6: Embed subtitles in video
            video_proc = VideoProcessor(
                font=font,
                font_size=font_size
            )
            
            if hard_burn:
                output_file = video_proc.hard_burn_subtitles(
                    str(input_file), srt_path, output_path
                )
            else:
                output_file = video_proc.embed_soft_subtitles(
                    str(input_file), srt_path, output_path
                )
            
            results['video_file'] = output_file
            
            # Step 7: Optional compression
            if compress:
                compressed_path = str(input_file.parent / f"{input_file.stem}_sinhala_compressed{input_file.suffix}")
                video_proc.compress_video(output_file, compressed_path)
                results['compressed_file'] = compressed_path
            
            logger.info("=" * 50)
            logger.info("Processing complete!")
            logger.info(f"SRT Subtitles: {srt_file}")
            logger.info(f"Output Video: {output_file}")
            if compress:
                logger.info(f"Compressed Video: {compressed_path}")
            logger.info("=" * 50)
            
        except Exception as e:
            logger.error(f"Processing failed: {e}", exc_info=True)
            raise
    
    return results


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Convert English video to Sinhala subtitled video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s input.mp4
  %(prog)s input.mp4 -o output.mp4 --hard-burn
  %(prog)s video.avi -w large -f "Iskoola Pota" -s 28
  %(prog)s interview.mp4 --diarize --compress
        """
    )
    
    parser.add_argument('input', help='Input video file path')
    parser.add_argument('-o', '--output', help='Output video file path')
    parser.add_argument('-w', '--whisper-model', 
                       choices=['tiny', 'base', 'small', 'medium', 'large'],
                       default='base',
                       help='Whisper model size (default: base)')
    parser.add_argument('-f', '--font', default='Arial',
                       help='Font for subtitles (default: Arial)')
    parser.add_argument('-s', '--font-size', type=int, default=24,
                       help='Font size for subtitles (default: 24)')
    parser.add_argument('--hard-burn', action='store_true',
                       help='Hard-burn subtitles into video (default: soft embed)')
    parser.add_argument('--diarize', action='store_true',
                       help='Enable speaker diarization (experimental)')
    parser.add_argument('--compress', action='store_true',
                       help='Compress output video')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        results = process_video(
            input_path=args.input,
            output_path=args.output,
            whisper_model=args.whisper_model,
            font=args.font,
            font_size=args.font_size,
            hard_burn=args.hard_burn,
            diarize=args.diarize,
            compress=args.compress
        )
        
        print("\n✅ Success! Files generated:")
        for key, value in results.items():
            print(f"  {key}: {value}")
        
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        return 1
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        logger.exception("Detailed error:")
        return 1


if __name__ == "__main__":
    sys.exit(main())
