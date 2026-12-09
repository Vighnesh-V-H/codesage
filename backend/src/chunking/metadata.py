import hashlib


def build_metadata(
    *,
    file_path,
    language,
    node,
    symbol,
    parent,
    node_type,
    text,
    start_byte=None,
    end_byte=None,
    source=None,
):
    start_byte = node.start_byte if start_byte is None else start_byte
    end_byte = node.end_byte if end_byte is None else end_byte

    if start_byte == node.start_byte and end_byte == node.end_byte:
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
    elif source is not None:
        newline = b"\n" if isinstance(source, (bytes, bytearray)) else "\n"
        start_line = source.count(newline, 0, start_byte) + 1
        end_line = source.count(newline, 0, end_byte) + 1
    else:
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1

    return {
        "file_path": file_path,
        "language": language,
        "symbol": symbol,
        "parent": parent,
        "node_type": node_type,
        "start_line": start_line,
        "end_line": end_line,
        "start_byte": start_byte,
        "end_byte": end_byte,
        "hash": hashlib.sha256(text.encode()).hexdigest(),
    }
