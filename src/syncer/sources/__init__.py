"""KnowledgeSource plugins for the syncer service."""

from syncer.sources.gdrive import GoogleDriveSource
from syncer.sources.gdrive_public import PublicGoogleDriveSource
from syncer.sources.local_md import LocalMarkdownSource
from syncer.sources.mediawiki import MediaWikiSource

__all__ = [
    "GoogleDriveSource",
    "LocalMarkdownSource",
    "MediaWikiSource",
    "PublicGoogleDriveSource",
]
