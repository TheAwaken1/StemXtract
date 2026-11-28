from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4
import zipfile


AUDIO_FORMATS = ("WAV", "MP3", "FLAC")
DEFAULT_AUDIO_FORMAT = "MP3"
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg", ".wmv", ".3gp", ".ts")


def _run_ffmpeg(source, destination, codec):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Audio extraction and format conversion need FFmpeg in the app environment.")
    return subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-map", "0:a:0", *codec, str(destination)],
        capture_output=True, text=True, errors="replace", check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _encode(source, destination, audio_format):
    codec = ["-c:a", "libmp3lame", "-q:a", "2"] if audio_format == "MP3" else ["-c:a", "flac"]
    result = _run_ffmpeg(source, destination, codec)
    if result.returncode:
        print(f"FFmpeg export failed: {result.stderr.strip()}")
        raise RuntimeError(f"Could not encode this audio as {audio_format}.")


def extract_video_audio(source, output_dir):
    """Save the first audio track from an uploaded video as WAV."""
    source = Path(source)
    if not source.is_file():
        raise ValueError("Choose a video file first.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{source.stem[:100]}_audio_{uuid4().hex[:8]}.wav"
    with TemporaryDirectory(dir=output_dir) as scratch:
        partial = Path(scratch) / target.name
        result = _run_ffmpeg(source, partial, ["-vn", "-c:a", "pcm_s16le"])
        if result.returncode:
            print(f"FFmpeg audio extraction failed: {result.stderr.strip()}")
            if "matches no streams" in result.stderr:
                raise ValueError("This video has no audio track.")
            raise RuntimeError("Could not extract audio from this video.")
        partial.replace(target)
    return str(target)


def export_audio(paths, audio_format, output_dir, *, archive_name=None, filename=None):
    """Export existing WAV renders without processing their source audio again."""
    if audio_format not in AUDIO_FORMATS:
        raise ValueError("Choose WAV, MP3, or FLAC.")
    sources = [Path(path) for path in paths if path]
    if not sources or any(not path.is_file() for path in sources):
        raise ValueError("Process the audio before downloading.")
    if archive_name is None and len(sources) != 1:
        raise ValueError("Select one track to download.")
    if audio_format == "WAV" and archive_name is None and filename is None:
        return str(sources[0])

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = audio_format.lower()
    stem = archive_name or filename or sources[0].stem
    extension = "zip" if archive_name else suffix
    target = output_dir / f"{stem}_{uuid4().hex[:8]}.{extension}"
    with TemporaryDirectory(dir=output_dir) as scratch:
        staging = Path(scratch)
        partial = staging / target.name
        if archive_name:
            with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
                names = set()
                for index, source in enumerate(sources):
                    name = f"{source.stem}.{suffix}"
                    number = 2
                    while name in names:
                        name = f"{source.stem}_{number}.{suffix}"
                        number += 1
                    names.add(name)
                    member = source
                    if audio_format != "WAV":
                        member = staging / f"{index}.{suffix}"
                        _encode(source, member, audio_format)
                    archive.write(member, arcname=name)
        elif audio_format == "WAV":
            shutil.copyfile(sources[0], partial)
        else:
            _encode(sources[0], partial, audio_format)
        partial.replace(target)
    return str(target)
