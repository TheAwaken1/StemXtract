# StemXtract

StemXtract is a local Pinokio launcher for AI stem separation, remixing, and single-track tempo editing.

## Features

- Separate tracks into vocals, drums, bass, and other with Demucs
- Download source audio from YouTube or upload local files
- Blend the backing track from one song with the vocals from another
- Match tempo and align beats automatically
- Set a track's target BPM while preserving pitch
- Shift pitch, trim silence, apply effects, and compare original and edited audio
- Export audio in MP3, WAV, or FLAC, including all stems as a ZIP

## Updating YouTube downloads

Stop StemXtract, choose **Update**, then **Start**. An older launcher may finish the migration on that first start. Allow time and disk space for another copy of PyTorch. Subsequent updates refresh yt-dlp in the current environment. Gradio stays at 5.27.0.

For Python versions below 3.11, the launcher builds Python 3.11 in `app/.stemxtract-next` and checks the downloader and UI before switching. It leaves exports and model caches alone. If setup fails, retry **Update**. The original environment remains in place until the checks pass. After switching, the old environment is saved under `.stemxtract-backups`. To restore it manually, stop the app, move `app/env` aside and move the saved environment back to `app/env`. Start will retry migration on older Python versions.

## Use

Open the app through Pinokio, install dependencies once, then choose **Start**. In **Add a song**, drop in an audio file, load a YouTube link, or open **Extract audio from video** to upload an MP4, MOV, MKV, WebM, or another supported video. The extracted audio appears in the song player for splitting, changing tempo, or downloading.

- **Split song**. Click **Split song**, then play or download the vocals and instrumental. Open **Individual tracks** for drums, bass, and other instruments, or download everything as a ZIP.
- **Change tempo**. Set the target with the **0–200 BPM** slider or select **Exact BPM** to type it. Zero keeps the original tempo. Click **Apply tempo**, then switch the preview between **Original** and **New tempo** before downloading the edit. Pitch stays the same unless you change it under **Pitch and trimming**.
- **Blend two songs**. Add two full songs. **Blend tracks** removes the vocals from Track 1, isolates the vocals from Track 2, and mixes them. Open **Blend settings** to adjust timing and levels.

After blending, use **Line up the vocals** to drag or nudge the vocals while a section loops. Adjust either track's level, or set a pitch shift and click **Apply vocal key**. Click **Run adjusted mix** to put a playable preview above the automatic blend. Choose **Download adjusted mix** to save your mix.

Use **Format** beside the download controls to choose **MP3** (the default), **WAV**, or **FLAC**. For stem ZIP downloads, this applies to every audio file inside the archive. MP3 and FLAC encoding uses FFmpeg from the Pinokio installation.

The app runs locally and exposes its Gradio web interface through the Pinokio launcher.

YouTube links must point to public, available videos. Private, removed, or region-restricted videos cannot be downloaded; StemXtract now reports those cases in the UI without crashing the request.

## API

Use the Web UI URL shown by Pinokio as `BASE_URL`. The stable Gradio endpoint for YouTube audio is `/download_youtube`.

Python:

```python
from gradio_client import Client

client = Client("BASE_URL")
audio_path = client.predict(
    url="https://www.youtube.com/watch?v=VIDEO_ID",
    api_name="/download_youtube",
)
print(audio_path)
```

JavaScript:

```javascript
import { Client } from "@gradio/client";

const client = await Client.connect("BASE_URL");
const result = await client.predict("/download_youtube", {
  url: "https://www.youtube.com/watch?v=VIDEO_ID",
});
console.log(result.data);
```

Curl (Gradio's call API returns an event ID, then streams the result):

```bash
curl -X POST "BASE_URL/gradio_api/call/download_youtube" \
  -H "Content-Type: application/json" \
  -d '{"data":["https://www.youtube.com/watch?v=VIDEO_ID"]}'

curl -N "BASE_URL/gradio_api/call/download_youtube/EVENT_ID"
```
