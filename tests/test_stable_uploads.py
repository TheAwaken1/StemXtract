import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from stable_uploads import UploadReadyMiddleware, publish_uploads


class UploadReadyTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_reply_waits_for_background_publication(self):
        timeline = []

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b'["track.wav"]'})
            timeline.append("published")

        async def send(message):
            timeline.append(message["type"])

        await UploadReadyMiddleware(app)(
            {"type": "http", "method": "POST", "path": "/gradio_api/upload"}, None, send,
        )
        self.assertEqual(timeline, ["published", "http.response.start", "http.response.body"])


class PublishUploadsTests(unittest.TestCase):
    def test_partial_cache_is_replaced_and_complete_cache_is_reused(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "temporary-upload"
            target = folder / "track.wav"
            source.write_bytes(b"complete audio")
            target.write_bytes(b"partial")

            publish_uploads([source], [target])
            self.assertEqual(target.read_bytes(), b"complete audio")
            self.assertFalse(source.exists())
            self.assertEqual(list(folder.iterdir()), [target])

            source.write_bytes(b"complete audio")
            with patch("stable_uploads.shutil.copyfile") as copy:
                publish_uploads([source], [target])
            copy.assert_not_called()
            self.assertFalse(source.exists())
