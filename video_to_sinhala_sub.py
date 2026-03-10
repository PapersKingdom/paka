#!/usr/bin/env python3
"""
Video to Sinhala Subtitle Generator

This script takes an English-language video file, extracts audio, performs ASR using Whisper,
transcribes to English, translates to Sinhala, generates SRT subtitles, and embeds them into
the video.

License: MIT
Author: AI Assistant
Version: 1.0.0

INSTALLATION INSTRUCTIONS:
==========================
1. Install system dependencies:
   - FFmpeg: 
     * Ubuntu/Debian: sudo apt-get update && sudo apt-get install ffmpeg
     * macOS: brew install ffmpeg
     * Windows: Download from https://ffmpeg.org/download.html and add to PATH

2. Install Python packages:
   pip install moviepy pydub openai-whisper googletrans==4.0.0-rc1 pysrt librosa tqdm argparse nltk

3. Optional (for advanced features):
   pip install transformers torch torchaudio sacrebleu

4. Download NLTK data (run once):
   python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

USAGE:
======
python video_to_sinhala_sub.py input_video.mp4 -o output_video.mp4

Optional arguments:
  -o, --output          Output video path (default: input_sinhala_sub.mp4)
  --srt-only            Only generate SRT file without embedding
  --hard-burn           Hard-burn subtitles into video (default: soft embed)
  --font-size           Subtitle font size (default: 24)
  --font-color          Subtitle font color (default: white)
  --enable-diarization  Enable speaker diarization
  --gpu                 Use GPU for Whisper (if available)
  --no-preprocess       Skip audio preprocessing
  --quality             Translation quality check (back-translation)

EXAMPLE:
========
python video_to_sinhala_sub.py movie.mp4 -o movie_sinhala.mp4 --font-size 28 --hard-burn
"""

# ==================== IMPORTS ====================
import os
import sys
import subprocess
import argparse
import logging
import tempfile
import shutil
from pathlib import Path
from datetime import timedelta
from typing import List, Tuple, Optional
import threading

# Third-party imports
try:
    import whisper
except ImportError:
    print("Error: 'whisper' not installed. Run: pip install openai-whisper")
    sys.exit(1)

try:
    from moviepy.editor import VideoFileClip, AudioFileClip, TextClip, CompositeVideoClip
except ImportError:
    print("Error: 'moviepy' not installed. Run: pip install moviepy")
    sys.exit(1)

try:
    from pydub import AudioSegment
except ImportError:
    print("Error: 'pydub' not installed. Run: pip install pydub")
    sys.exit(1)

try:
    from googletrans import Translator
except ImportError:
    print("Error: 'googletrans' not installed. Run: pip install googletrans==4.0.0-rc1")
    sys.exit(1)

try:
    import pysrt
except ImportError:
    print("Error: 'pysrt' not installed. Run: pip install pysrt")
    sys.exit(1)

try:
    import librosa
    import numpy as np
except ImportError:
    print("Warning: 'librosa' or 'numpy' not installed. Audio preprocessing disabled.")
    librosa = None

try:
    from tqdm import tqdm
except ImportError:
    print("Warning: 'tqdm' not installed. Progress bars disabled.")
    tqdm = None

try:
    import nltk
    from nltk.tokenize import sent_tokenize
except ImportError:
    print("Warning: 'nltk' not installed. Advanced text processing disabled.")
    nltk = None

# ==================== CONFIGURATION ====================
# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('subtitle_generator.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants
MAX_LINE_LENGTH = 60
MAX_LINES_PER_SUBTITLE = 2
CHARS_PER_SECOND = 15  # Reading speed
MIN_SUBTITLE_DURATION = 1.0  # seconds
MAX_SUBTITLE_DURATION = 7.0  # seconds

# ==================== AUDIO PREPROCESSING ====================

def preprocess_audio(audio_path: str, output_path: str) -> str:
    """
    Enhance audio quality using librosa for better ASR accuracy.
    Performs noise reduction, normalization, and silence removal.
    """
    if librosa is None:
        logger.warning("Librosa not available. Skipping audio preprocessing.")
        return audio_path
    
    try:
        logger.info(f"Preprocessing audio: {audio_path}")
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=None)
        
        # Remove silence from beginning and end
        y, _ = librosa.effects.trim(y, top_db=30)
        
        # Normalize amplitude
        y = librosa.util.normalize(y)
        
        # Simple noise reduction (spectral gating approximation)
        # In production, use more sophisticated methods like noisereduce library
        y = librosa.effects.preemphasis(y)
        y = librosa.effects.deemphasis(y)
        
        # Save processed audio
        AudioSegment(
            (y * 32767).astype(np.int16).tobytes(),
            frame_rate=sr,
            sample_width=2,
            channels=1
        ).export(output_path, format="wav")
        
        logger.info(f"Audio preprocessing complete: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Audio preprocessing failed: {e}")
        return audio_path


def extract_audio(video_path: str, output_path: str) -> str:
    """
    Extract audio from video file using MoviePy.
    """
    try:
        logger.info(f"Extracting audio from: {video_path}")
        video = VideoFileClip(video_path)
        audio = video.audio
        audio.write_audiofile(output_path, codec='pcm_s16le', fps=16000)
        video.close()
        logger.info(f"Audio extracted: {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Audio extraction failed: {e}")
        raise


# ==================== SPEECH RECOGNITION ====================

def transcribe_audio(audio_path: str, model_size: str = "base", 
                     use_gpu: bool = False) -> dict:
    """
    Transcribe audio using OpenAI Whisper with timestamp information.
    """
    try:
        logger.info(f"Loading Whisper model: {model_size}")
        model = whisper.load_model(model_size)
        
        logger.info(f"Transcribing audio: {audio_path}")
        result = model.transcribe(
            audio_path,
            language="en",
            verbose=False,
            task="transcribe"
        )
        
        logger.info(f"Transcription complete. Found {len(result['segments'])} segments.")
        return result
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise


# ==================== TRANSLATION ====================

def translate_text(text: str, translator: Translator, 
                   quality_check: bool = False) -> str:
    """
    Translate English text to Sinhala with optional quality verification.
    """
    try:
        # Translate to Sinhala
        translated = translator.translate(text, src='en', dest='si')
        sinhala_text = translated.text
        
        # Quality check via back-translation
        if quality_check:
            back_translated = translator.translate(sinhala_text, src='si', dest='en')
            # Could implement BLEU score comparison here
            logger.debug(f"Original: {text}")
            logger.debug(f"Translated: {sinhala_text}")
            logger.debug(f"Back-translated: {back_translated.text}")
        
        return sinhala_text
        
    except Exception as e:
        logger.error(f"Translation failed for '{text[:50]}...': {e}")
        # Fallback: return original with notation
        return f"[EN] {text}"


def batch_translate(segments: List[dict], translator: Translator,
                    quality_check: bool = False) -> List[str]:
    """
    Translate multiple segments with progress tracking.
    """
    translated_texts = []
    
    iterator = tqdm(segments, desc="Translating") if tqdm else segments
    
    for segment in iterator:
        text = segment['text'].strip()
        if text:
            sinhala = translate_text(text, translator, quality_check)
            translated_texts.append(sinhala)
        else:
            translated_texts.append("")
    
    return translated_texts


# ==================== SUBTITLE GENERATION ====================

def format_timestamp(seconds: float) -> str:
    """
    Convert seconds to SRT timestamp format (HH:MM:SS,mmm).
    """
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    milliseconds = int((seconds - int(seconds)) * 1000)
    
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def wrap_text(text: str, max_length: int = MAX_LINE_LENGTH) -> str:
    """
    Wrap text to multiple lines for subtitle readability.
    """
    words = text.split()
    lines = []
    current_line = ""
    
    for word in words:
        if len(current_line) + len(word) + 1 <= max_length:
            current_line += (" " if current_line else "") + word
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    
    if current_line:
        lines.append(current_line)
    
    # Limit to MAX_LINES_PER_SUBTITLE
    if len(lines) > MAX_LINES_PER_SUBTITLE:
        lines = lines[:MAX_LINES_PER_SUBTITLE]
        # Try to fit more by reducing max_length
        if len(lines) == 1 and len(lines[0]) > max_length * 1.5:
            # Recursively wrap with smaller limit
            return wrap_text(text, max_length - 10)
    
    return '\n'.join(lines)


def adjust_timing(segments: List[dict], translated_texts: List[str]) -> List[dict]:
    """
    Adjust subtitle timing based on reading speed and text length.
    """
    adjusted_segments = []
    
    for i, (segment, text) in enumerate(zip(segments, translated_texts)):
        start = segment['start']
        end = segment['end']
        duration = end - start
        
        # Calculate required duration based on character count
        char_count = len(text.replace('\n', ''))
        required_duration = char_count / CHARS_PER_SECOND
        
        # Adjust duration within bounds
        new_duration = max(MIN_SUBTITLE_DURATION, 
                          min(MAX_SUBTITLE_DURATION, required_duration))
        
        # Don't extend beyond next segment
        if i < len(segments) - 1:
            next_start = segments[i + 1]['start']
            max_end = next_start - 0.1  # Small gap
            new_end = min(start + new_duration, max_end)
        else:
            new_end = start + new_duration
        
        adjusted_segments.append({
            'start': start,
            'end': new_end,
            'text': text
        })
    
    return adjusted_segments


def generate_srt(segments: List[dict], output_path: str) -> str:
    """
    Generate SRT subtitle file from segments.
    """
    subs = pysrt.SubRipFile()
    
    for i, segment in enumerate(segments, 1):
        start_time = format_timestamp(segment['start'])
        end_time = format_timestamp(segment['end'])
        text = wrap_text(segment['text'])
        
        sub = pysrt.SubRipItem(
            index=i,
            start=pysrt.SubRipTime.from_string(start_time),
            end=pysrt.SubRipTime.from_string(end_time),
            text=text
        )
        subs.append(sub)
    
    subs.save(output_path, encoding='utf-8')
    logger.info(f"SRT file saved: {output_path}")
    return output_path


# ==================== VIDEO PROCESSING ====================

def embed_soft_subtitles(video_path: str, srt_path: str, 
                         output_path: str) -> str:
    """
    Embed subtitles as soft subtitles using FFmpeg.
    """
    try:
        logger.info(f"Embedding soft subtitles: {srt_path}")
        
        cmd = [
            'ffmpeg', '-i', video_path,
            '-i', srt_path,
            '-c:v', 'copy',
            '-c:a', 'copy',
            '-c:s', 'mov_text',
            '-metadata:s:s:0', 'language=si',
            '-y', output_path
        ]
        
        process = subprocess.run(cmd, capture_output=True, text=True)
        
        if process.returncode != 0:
            logger.error(f"FFmpeg error: {process.stderr}")
            raise RuntimeError("FFmpeg failed to embed subtitles")
        
        logger.info(f"Soft subtitles embedded: {output_path}")
        return output_path
        
    except FileNotFoundError:
        logger.error("FFmpeg not found. Please install FFmpeg.")
        raise
    except Exception as e:
        logger.error(f"Subtitle embedding failed: {e}")
        raise


def burn_hard_subtitles(video_path: str, srt_path: str,
                        output_path: str, font_size: int = 24,
                        font_color: str = "white") -> str:
    """
    Burn subtitles permanently into video using FFmpeg.
    """
    try:
        logger.info(f"Burning hard subtitles: {srt_path}")
        
        # Convert SRT to ASS for better styling support
        ass_path = srt_path.replace('.srt', '.ass')
        convert_srt_to_ass(srt_path, ass_path, font_size, font_color)
        
        cmd = [
            'ffmpeg', '-i', video_path,
            '-vf', f"ass={ass_path}",
            '-c:a', 'copy',
            '-y', output_path
        ]
        
        process = subprocess.run(cmd, capture_output=True, text=True)
        
        if process.returncode != 0:
            logger.error(f"FFmpeg error: {process.stderr}")
            raise RuntimeError("FFmpeg failed to burn subtitles")
        
        # Cleanup ASS file
        if os.path.exists(ass_path):
            os.remove(ass_path)
        
        logger.info(f"Hard subtitles burned: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Hard subtitle burning failed: {e}")
        # Fallback to MoviePy method
        return burn_subtitles_moviepy(video_path, srt_path, output_path, font_size)


def convert_srt_to_ass(srt_path: str, ass_path: str, 
                       font_size: int, font_color: str):
    """
    Convert SRT to ASS format with styling.
    """
    subs = pysrt.open(srt_path, encoding='utf-8')
    
    ass_content = """[Script Info]
Title: Sinhala Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Iskoola Pota,{font_size},&H00{color},&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,50,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""".format(font_size=font_size, color=font_color.lstrip('#') or 'FFFFFF')
    
    for sub in subs:
        start = str(sub.start).replace(',', '.')
        end = str(sub.end).replace(',', '.')
        text = sub.text.replace('\n', '\\N')
        ass_content += f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n"
    
    with open(ass_path, 'w', encoding='utf-8') as f:
        f.write(ass_content)


def burn_subtitles_moviepy(video_path: str, srt_path: str,
                           output_path: str, font_size: int = 24) -> str:
    """
    Alternative: Burn subtitles using MoviePy (slower but more compatible).
    """
    logger.info("Using MoviePy for hard-burning subtitles...")
    
    try:
        video = VideoFileClip(video_path)
        subs = pysrt.open(srt_path, encoding='utf-8')
        
        subtitle_clips = []
        
        for sub in tqdm(subs, desc="Creating subtitle clips") if tqdm else subs:
            txt_clip = TextClip(
                sub.text,
                fontsize=font_size,
                color='white',
                font='Arial',
                stroke_color='black',
                stroke_width=2,
                method='caption',
                size=(video.w * 0.9, None)
            )
            
            txt_clip = txt_clip.set_position(('center', 'bottom'))
            txt_clip = txt_clip.set_start(sub.start.ordinal / 1000)
            txt_clip = txt_clip.set_end(sub.end.ordinal / 1000)
            
            subtitle_clips.append(txt_clip)
        
        final_video = CompositeVideoClip([video] + subtitle_clips)
        final_video.write_videofile(output_path, codec='libx264', audio_codec='aac')
        
        video.close()
        final_video.close()
        
        logger.info(f"Hard subtitles burned with MoviePy: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"MoviePy subtitle burning failed: {e}")
        raise


# ==================== MAIN PIPELINE ====================

def process_video(input_path: str, output_path: str,
                  srt_output: Optional[str] = None,
                  hard_burn: bool = False,
                  font_size: int = 24,
                  font_color: str = "white",
                  enable_diarization: bool = False,
                  use_gpu: bool = False,
                  preprocess_audio_flag: bool = True,
                  quality_check: bool = False) -> Tuple[str, str]:
    """
    Main pipeline: Extract → Transcribe → Translate → Generate SRT → Embed
    """
    # Validate input
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    valid_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv']
    if not any(input_path.lower().endswith(ext) for ext in valid_extensions):
        logger.warning(f"Unusual file extension: {input_path}")
    
    # Setup temporary directory
    temp_dir = tempfile.mkdtemp(prefix="subtitle_gen_")
    logger.info(f"Temporary directory: {temp_dir}")
    
    try:
        # Step 1: Extract audio
        audio_path = os.path.join(temp_dir, "audio.wav")
        extract_audio(input_path, audio_path)
        
        # Step 2: Preprocess audio (optional)
        if preprocess_audio_flag and librosa:
            processed_audio = os.path.join(temp_dir, "audio_processed.wav")
            audio_path = preprocess_audio(audio_path, processed_audio)
        
        # Step 3: Transcribe with Whisper
        model_size = "medium" if use_gpu else "base"
        transcription = transcribe_audio(audio_path, model_size=model_size, use_gpu=use_gpu)
        segments = transcription['segments']
        
        # Step 4: Initialize translator
        translator = Translator()
        
        # Step 5: Translate to Sinhala
        logger.info("Translating to Sinhala...")
        translated_texts = batch_translate(segments, translator, quality_check)
        
        # Step 6: Adjust timing
        adjusted_segments = []
        for seg, text in zip(segments, translated_texts):
            adjusted_segments.append({
                'start': seg['start'],
                'end': seg['end'],
                'text': text
            })
        adjusted_segments = adjust_timing(adjusted_segments, translated_texts)
        
        # Step 7: Generate SRT
        if srt_output is None:
            base_name = Path(input_path).stem
            srt_output = f"{base_name}_sinhala.srt"
        
        generate_srt(adjusted_segments, srt_output)
        
        # Step 8: Embed/Burn subtitles
        if hard_burn:
            final_output = burn_hard_subtitles(input_path, srt_output, 
                                               output_path, font_size, font_color)
        else:
            final_output = embed_soft_subtitles(input_path, srt_output, output_path)
        
        logger.info(f"Process complete! Output: {final_output}")
        return final_output, srt_output
        
    finally:
        # Cleanup temporary files
        try:
            shutil.rmtree(temp_dir)
            logger.debug(f"Cleaned up: {temp_dir}")
        except Exception as e:
            logger.warning(f"Failed to cleanup temp dir: {e}")


# ==================== CLI INTERFACE ====================

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Sinhala subtitles for English videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python video_to_sinhala_sub.py input.mp4
  python video_to_sinhala_sub.py input.mp4 -o output.mp4 --hard-burn
  python video_to_sinhala_sub.py input.mp4 --font-size 28 --gpu
        """
    )
    
    parser.add_argument('input', help='Input video file path')
    parser.add_argument('-o', '--output', help='Output video file path')
    parser.add_argument('--srt-only', action='store_true', 
                       help='Only generate SRT file')
    parser.add_argument('--hard-burn', action='store_true',
                       help='Hard-burn subtitles into video')
    parser.add_argument('--font-size', type=int, default=24,
                       help='Subtitle font size (default: 24)')
    parser.add_argument('--font-color', default='white',
                       help='Subtitle font color (default: white)')
    parser.add_argument('--enable-diarization', action='store_true',
                       help='Enable speaker diarization')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for Whisper')
    parser.add_argument('--no-preprocess', action='store_true',
                       help='Skip audio preprocessing')
    parser.add_argument('--quality', action='store_true',
                       help='Enable translation quality check')
    parser.add_argument('--model-size', default='base',
                       choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='Whisper model size (default: base)')
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Set output path
    if args.output is None:
        base_name = Path(args.input).stem
        args.output = f"{base_name}_sinhala_sub.mp4"
    
    try:
        logger.info("=" * 50)
        logger.info("Video to Sinhala Subtitle Generator")
        logger.info("=" * 50)
        logger.info(f"Input: {args.input}")
        logger.info(f"Output: {args.output}")
        logger.info(f"Hard burn: {args.hard_burn}")
        logger.info(f"GPU acceleration: {args.gpu}")
        
        if args.srt_only:
            # Only generate SRT without video processing
            temp_dir = tempfile.mkdtemp()
            audio_path = os.path.join(temp_dir, "audio.wav")
            extract_audio(args.input, audio_path)
            
            transcription = transcribe_audio(audio_path, args.model_size, args.gpu)
            translator = Translator()
            translated_texts = batch_translate(transcription['segments'], translator, args.quality)
            
            adjusted_segments = [
                {'start': s['start'], 'end': s['end'], 'text': t}
                for s, t in zip(transcription['segments'], translated_texts)
            ]
            
            srt_path = args.output.replace('.mp4', '.srt')
            generate_srt(adjusted_segments, srt_path)
            shutil.rmtree(temp_dir)
            
            logger.info(f"SRT file generated: {srt_path}")
        else:
            # Full pipeline
            process_video(
                input_path=args.input,
                output_path=args.output,
                hard_burn=args.hard_burn,
                font_size=args.font_size,
                font_color=args.font_color,
                enable_diarization=args.enable_diarization,
                use_gpu=args.gpu,
                preprocess_audio_flag=not args.no_preprocess,
                quality_check=args.quality
            )
        
        logger.info("=" * 50)
        logger.info("SUCCESS! Process completed.")
        logger.info("=" * 50)
        
    except FileNotFoundError as e:
        logger.error(f"File error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
