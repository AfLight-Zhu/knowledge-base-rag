"""类型化异常体系。

所有本项目抛出的异常均继承 ``KBRAGError``，便于 API 层统一转换为错误码。
"""


class KBRAGError(Exception):
    """项目异常基类。"""

    code = "KBRAG_ERROR"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        self.message = message
        self.detail = detail
        super().__init__(message)

    def __str__(self) -> str:  # pragma: no cover - 简单格式化
        return f"[{self.code}] {self.message}" + (f" ({self.detail})" if self.detail else "")


class ConfigError(KBRAGError):
    """配置缺失或非法。"""

    code = "CONFIG_ERROR"


class DocumentError(KBRAGError):
    """文档解析或输入非法。"""

    code = "DOCUMENT_ERROR"


class ChunkError(KBRAGError):
    """切分阶段异常。"""

    code = "CHUNK_ERROR"


class EmbeddingError(KBRAGError):
    """向量化阶段异常。"""

    code = "EMBEDDING_ERROR"


class VectorStoreError(KBRAGError):
    """向量库读写异常。"""

    code = "VECTOR_STORE_ERROR"


class GenerationError(KBRAGError):
    """LLM 生成阶段异常。"""

    code = "GENERATION_ERROR"
