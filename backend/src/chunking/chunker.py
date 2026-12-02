from src.chunking.config import CHUNK_NODE_TYPES, CLASS_NODE_TYPES
from src.chunking.limits import (
    TARGET_CHUNK_TOKENS,
    split_text_with_overlap,
    token_count,
)
from src.chunking.metadata import build_metadata
from src.chunking.models import Chunk
from src.chunking.parser_factory import ParserFactory


class ASTChunker:
    def __init__(self):
        self.factory = ParserFactory()

    def chunk_file(self, source_code: str, language: str, file_path: str):
        if language not in CHUNK_NODE_TYPES:
            return

        parser = self.factory.get(language)
        source = source_code.encode("utf8")
        tree = parser.parse(source)

        chunk_nodes = CHUNK_NODE_TYPES[language]
        class_nodes = CLASS_NODE_TYPES[language]

        def node_name(node):
            name = node.child_by_field_name("name")
            return source[name.start_byte:name.end_byte].decode() if name else None

        def make_chunk(
            text,
            node,
            symbol,
            parent,
            node_type,
            start_byte=None,
            end_byte=None,
        ):
            return Chunk(
                text=text,
                metadata=build_metadata(
                    file_path=file_path,
                    language=language,
                    node=node,
                    symbol=symbol,
                    parent=parent,
                    node_type=node_type,
                    text=text,
                    start_byte=start_byte,
                    end_byte=end_byte,
                    source=source,
                ),
            )

        def split_chunk(
            text,
            node,
            symbol,
            parent,
            node_type,
            start_byte=None,
            end_byte=None,
        ):
            for piece in split_text_with_overlap(
                text,
                max_tokens=TARGET_CHUNK_TOKENS,
            ):
                yield make_chunk(
                    piece,
                    node,
                    symbol,
                    parent,
                    node_type,
                    start_byte=start_byte,
                    end_byte=end_byte,
                )

        def nearest_chunk_nodes(node):
            """Find nested AST chunks without descending into another chunk."""
            found = []

            def collect(current):
                for child in current.children:
                    if child.type in chunk_nodes:
                        found.append(child)
                    else:
                        collect(child)

            collect(node)
            return found

        def visit(node, parent=None):
            if node.type in chunk_nodes:
                text = source[node.start_byte:node.end_byte].decode()
                symbol = node_name(node)
                next_parent = symbol if node.type in class_nodes else parent

                def emit_scope_fragment(start_byte, end_byte):
                    raw = source[start_byte:end_byte]
                    if not raw:
                        return
                    leading = len(raw) - len(raw.lstrip())
                    trailing = len(raw) - len(raw.rstrip())
                    fragment_start = start_byte + leading
                    fragment_end = end_byte - trailing
                    if fragment_start >= fragment_end:
                        return
                    text = source[fragment_start:fragment_end].decode()
                    yield from split_chunk(
                        text,
                        node,
                        symbol,
                        parent,
                        node.type,
                        start_byte=fragment_start,
                        end_byte=fragment_end,
                    )

                nested_chunks = nearest_chunk_nodes(node)
                if nested_chunks:
                    # Index scope declarations/content separately from methods to
                    # avoid storing the same class/function body twice.
                    cursor = node.start_byte
                    for child in nested_chunks:
                        yield from emit_scope_fragment(cursor, child.start_byte)
                        yield from visit(child, next_parent)
                        cursor = child.end_byte

                    yield from emit_scope_fragment(cursor, node.end_byte)
                    return

                if token_count(text) > TARGET_CHUNK_TOKENS:
                    yield from split_chunk(text, node, symbol, parent, node.type)
                    return

                yield make_chunk(text, node, symbol, parent, node.type)
                for child in node.children:
                    yield from visit(child, next_parent)
                return

            for child in node.children:
                yield from visit(child, parent)

        yield from visit(tree.root_node)
        yield from self.extract_module_level(
            tree.root_node,
            source,
            chunk_nodes,
            file_path,
            language,
        )

    def extract_module_level(self, root, source, chunk_nodes, file_path, language):
        chunks = []
        cursor = 0

        def emit(text):
            for piece in split_text_with_overlap(
                text,
                max_tokens=TARGET_CHUNK_TOKENS,
            ):
                chunks.append(
                    Chunk(
                        text=piece,
                        metadata={
                            "file_path": file_path,
                            "language": language,
                            "node_type": "module_level",
                            "symbol": None,
                            "parent": None,
                        },
                    )
                )

        for child in root.children:
            if child.type not in chunk_nodes:
                continue

            if child.start_byte > cursor:
                text = source[cursor:child.start_byte].decode().strip()
                if text:
                    emit(text)

            cursor = child.end_byte

        if cursor < len(source):
            text = source[cursor:].decode().strip()
            if text:
                emit(text)

        return chunks
