from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from gradio import routes
from starlette.middleware import Middleware


def _cached_size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return None


def publish_uploads(files, destinations):
    """Publish cross-volume uploads atomically and reuse complete cached copies."""
    for filename, destination in zip(files, destinations, strict=True):
        source = Path(filename)
        target = Path(destination)
        staged = None
        try:
            size = source.stat().st_size
            if _cached_size(target) == size:
                continue

            # Stage beside the destination so the final rename is on one volume.
            with NamedTemporaryFile(dir=target.parent, prefix=".upload-", delete=False) as partial:
                staged = Path(partial.name)
            shutil.copyfile(source, staged)
            if _cached_size(target) != size:
                try:
                    staged.replace(target)
                except PermissionError:
                    if _cached_size(target) != size:
                        raise
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
            source.unlink(missing_ok=True)


class UploadReadyMiddleware:
    """Send Gradio's short upload reply after its cache move has finished."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or not scope["path"].endswith("/gradio_api/upload")):
            await self.app(scope, receive, send)
            return

        messages = []

        async def hold(message):
            messages.append(message)

        await self.app(scope, receive, hold)
        for message in messages:
            await send(message)


def upload_app_kwargs():
    # Gradio's upload endpoint schedules this function as a background task.
    # Pair atomic cache publication with the response barrier to cover new and repeated uploads.
    if hasattr(routes, "move_uploaded_files_to_cache"):
        routes.move_uploaded_files_to_cache = publish_uploads
    return {"middleware": [Middleware(UploadReadyMiddleware)]}
