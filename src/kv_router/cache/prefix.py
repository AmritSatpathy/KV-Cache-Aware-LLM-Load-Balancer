"""Token-level keys for contiguous, full-block prompt prefixes."""

from collections.abc import Container
from hashlib import sha256

from .model import CacheNamespace

type BlockKey = bytes
type Prefix = tuple[BlockKey, ...]


def prefix_keys(
    tokens: tuple[int, ...], block_size_tokens: int, namespace: CacheNamespace
) -> Prefix:
    namespace_hash = sha256()
    for value in (
        namespace.model,
        namespace.tokenizer,
        namespace.adapter,
        namespace.tenant,
    ):
        encoded = value.encode("utf-8", errors="surrogatepass")
        namespace_hash.update(len(encoded).to_bytes(8, "big"))
        namespace_hash.update(encoded)

    parent = namespace_hash.digest()
    keys = []
    for start in range(0, len(tokens) - block_size_tokens + 1, block_size_tokens):
        block_hash = sha256(parent)
        for token in tokens[start : start + block_size_tokens]:
            encoded = token.to_bytes(max(1, (token.bit_length() + 7) // 8), "big")
            block_hash.update(len(encoded).to_bytes(8, "big"))
            block_hash.update(encoded)
        parent = block_hash.digest()
        keys.append(parent)
    return tuple(keys)


def matching_blocks(prefix: Prefix, resident: Container[BlockKey]) -> int:
    for index, key in enumerate(prefix):
        if key not in resident:
            return index
    return len(prefix)
