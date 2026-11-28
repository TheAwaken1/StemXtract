import sys
import unittest
from pathlib import Path
from unittest.mock import patch


APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

import stemxtract  # noqa: E402


class _UnavailableYoutubeDL:
    def __init__(self, _options):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def extract_info(self, _url, download=True):
        raise stemxtract.yt_dlp.utils.DownloadError(
            "ERROR: [youtube] test: This video is not available"
        )


class YoutubeErrorTests(unittest.TestCase):
    def test_unavailable_video_returns_cleanly_with_warning(self):
        with patch.object(stemxtract.yt_dlp, "YoutubeDL", _UnavailableYoutubeDL), patch.object(
            stemxtract.gr, "Warning"
        ) as warning:
            result = stemxtract.download_from_youtube("https://youtu.be/test")

        self.assertIsNone(result)
        warning.assert_called_once()
        self.assertIn("unavailable", warning.call_args.args[0].lower())


if __name__ == "__main__":
    unittest.main()
