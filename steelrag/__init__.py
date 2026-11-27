# -*- coding: utf-8 -*-
"""SteelRAG 包。

阶段二：steelrag.ingest 只写 Chroma。
阶段三：steelrag.rag 只读 Chroma。
两者共享 config / types / clients，互不 import。
"""

__version__ = "1.0.0"
