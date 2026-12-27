"""Physical widths for layout-only payloads, independent of arithmetic support."""

STORAGE_ONLY = frozenset({'int32', 'int64', 'uint8', 'bool'})
ELEMENT_BYTES = {
    'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1,
    'int32': 4, 'int64': 8, 'uint8': 1, 'bool': 1,
}
