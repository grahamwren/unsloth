# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``upload_media``: saved gallery media to the agent's own storage. Turning it off stops every upload."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from fastmcp import Context
from pydantic import ConfigDict, Field

from studio_mcp import profile, uploads
from studio_mcp.caller import current_caller
from studio_mcp.outputs import UploadMediaResult
from studio_mcp.progress import with_heartbeat
from studio_mcp.tools import UPLOADS
from utils.lazy_model import BaseModel


class MediaUpload(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    kind: Literal["image", "audio", "video"]
    id: Annotated[
        str,
        Field(
            pattern = r"^[A-Za-z0-9_-]{1,128}$",
            description = "From list_media or the tool that made it.",
        ),
    ]
    upload_url: Annotated[
        str, Field(description = "Signed HTTPS PUT URL. The PUT replaces what is there.")
    ]


@with_heartbeat("Uploading")
async def upload_media(
    items: Annotated[list[MediaUpload], Field(min_length = 1, max_length = 16)],
    ctx: Optional[Context] = None,
) -> UploadMediaResult:
    """Copy finished images, audio clips and videos from this account's Unsloth Studio galleries to your own storage, each with one HTTPS PUT to a signed URL you made. The original file is sent, up to 256 MiB, with its Content-Type: image/png, audio/wav or video/mp4.
    ``uploads`` reports each item by index; one failure does not stop the others, and nothing is retried or queued. A video must be finished first: wait for it with get_job. The server owner must allow the storage origin."""
    caller = current_caller()
    destinations = await uploads.plan(caller, [item.upload_url for item in items])
    sources = [uploads.GalleryItem(item.kind, item.id) for item in items]
    return UploadMediaResult(uploads = await uploads.send(caller, sources, destinations))


FACTS = {"upload_media": {profile.SENDS_MEDIA_OUT}}

TOOLS = ((upload_media, UPLOADS),)
