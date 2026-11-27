# -*- coding: utf-8 -*-
"""阶段二：离线建库。本包只负责写入 Chroma，不包含任何在线问答逻辑。"""

from steelrag.ingest.loader import load_documents
from steelrag.ingest.splitter import split_document

__all__ = ["load_documents", "split_document"]
