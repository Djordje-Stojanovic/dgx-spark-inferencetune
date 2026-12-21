#!/usr/bin/env python3
"""Pinned, offline, idempotent, reversible overlay for vLLM streaming_parser_engine.py.

Based on mistral/Mistral5-NemoChonk-Preview#24 (51607a8e81a6222866660625b7b2b85a0f050a0c)
against 16916ca8d880553d3fa46e40715654c1b6d2f2c3, hardened to avoid unbounded
config retention and handle non-weakrefable / unhashable objects safely.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

BASE_COMMIT = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
PR24_COMMIT = "51607a8e81a6222866660625b7b2b85a0f050a0c"
ORIG_SHA256 = "a17df2f43c3605ce0999c35a9d299df6e8cd9aaf482cc4d51a8d832764251089"
PATCHED_SHA256 = "0e75ea2f57f6a30b19d35b2737bcf21ea697080c81b6bea2ebfdbd9f6bb59767"

_EDITS: tuple[tuple[str, str], ...] = (
    (
        "from __future__ import annotations\n\n"
        "from collections.abc import Sequence\n"
        "from dataclasses import dataclass\n",
        "from __future__ import annotations\n\n"
        "import threading\n"
        "import weakref\n"
        "from collections import OrderedDict\n"
        "from collections.abc import Sequence\n"
        "from dataclasses import dataclass\n",
    ),
    (
        "    return _DropInfo(\n"
        "        lexer_shape=lexer_shape,\n"
        "        extra_token_ids=extra_token_ids,\n"
        "    )\n\n\n"
        "class StreamingParserEngine:\n",
        "    return _DropInfo(\n"
        "        lexer_shape=lexer_shape,\n"
        "        extra_token_ids=extra_token_ids,\n"
        "    )\n\n\n"
        "# Building the drop-terminal LexerShape compiles one regex per special token,\n"
        "# which is expensive for large tokenizers and identical for every request.\n"
        "# Store weak config refs in a bounded per-tokenizer LRU so ephemeral configs\n"
        "# are never strongly retained or leaked.\n"
        "_MAX_CONFIGS_PER_TOKENIZER = 16\n"
        "_DROP_INFO_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()\n"
        "_DROP_INFO_LOCK = threading.Lock()\n\n\n"
        "def _get_drop_info(\n"
        "    config: ParserEngineConfig,\n"
        "    tokenizer,\n"
        ") -> _DropInfo | None:\n"
        "    try:\n"
        "        cfg_ref = weakref.ref(config)\n"
        "    except TypeError:\n"
        "        return _build_drop_info(config, tokenizer)\n\n"
        "    key = id(config)\n"
        "    with _DROP_INFO_LOCK:\n"
        "        try:\n"
        "            per_tokenizer = _DROP_INFO_CACHE.get(tokenizer)\n"
        "        except TypeError:\n"
        "            return _build_drop_info(config, tokenizer)\n"
        "        if per_tokenizer is not None:\n"
        "            entry = per_tokenizer.get(key)\n"
        "            if entry is not None:\n"
        "                cached_ref, drop_info = entry\n"
        "                if cached_ref() is config:\n"
        "                    per_tokenizer.move_to_end(key)\n"
        "                    return drop_info\n"
        "                del per_tokenizer[key]\n\n"
        "    drop_info = _build_drop_info(config, tokenizer)\n\n"
        "    with _DROP_INFO_LOCK:\n"
        "        try:\n"
        "            per_tokenizer = _DROP_INFO_CACHE.get(tokenizer)\n"
        "            if per_tokenizer is None:\n"
        "                per_tokenizer = OrderedDict()\n"
        "                _DROP_INFO_CACHE[tokenizer] = per_tokenizer\n"
        "        except TypeError:\n"
        "            return drop_info\n"
        "        for stale_key in [\n"
        "            k for k, (ref, _) in per_tokenizer.items() if ref() is None\n"
        "        ]:\n"
        "            del per_tokenizer[stale_key]\n"
        "        if key in per_tokenizer:\n"
        "            existing_ref, existing_info = per_tokenizer[key]\n"
        "            if existing_ref() is config:\n"
        "                per_tokenizer.move_to_end(key)\n"
        "                return existing_info\n"
        "            del per_tokenizer[key]\n"
        "        while len(per_tokenizer) >= _MAX_CONFIGS_PER_TOKENIZER:\n"
        "            per_tokenizer.popitem(last=False)\n"
        "        per_tokenizer[key] = (cfg_ref, drop_info)\n"
        "    return drop_info\n\n\n"
        "class StreamingParserEngine:\n",
    ),
    (
        "        if tokenizer is not None:\n"
        "            drop_info = _build_drop_info(config, tokenizer)\n",
        "        if tokenizer is not None:\n"
        "            drop_info = _get_drop_info(config, tokenizer)\n",
    ),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _transform(text: str, *, reverse: bool) -> str:
    edits = reversed(_EDITS) if reverse else _EDITS
    for old, new in edits:
        src, dst = (new, old) if reverse else (old, new)
        count = text.count(src)
        if count != 1:
            raise ValueError(f"expected 1 anchor match, found {count}")
        text = text.replace(src, dst, 1)
    return text


def _atomic_write(path: Path, data: bytes) -> None:
    mode = path.stat().st_mode
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".spe-overlay-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Path to streaming_parser_engine.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Report state without writing")
    mode.add_argument("--revert", action="store_true", help="Revert overlay to pinned base")
    args = parser.parse_args(argv)

    target: Path = args.target
    if not target.is_file():
        print(f"error: target file not found: {target}", file=sys.stderr)
        return 1

    raw = target.read_bytes()
    digest = _sha256(raw)

    if args.check:
        if digest == ORIG_SHA256:
            print(f"original {digest}")
            return 0
        if digest == PATCHED_SHA256:
            print(f"patched {digest}")
            return 0
        print(f"mismatch {digest}", file=sys.stderr)
        return 1

    if args.revert:
        if digest == ORIG_SHA256:
            print(f"already original {digest}")
            return 0
        if digest != PATCHED_SHA256:
            print(f"error: refusing to revert unexpected sha256 {digest}", file=sys.stderr)
            return 1
        out = _transform(raw.decode("utf-8"), reverse=True).encode("utf-8")
        out_digest = _sha256(out)
        if out_digest != ORIG_SHA256:
            print(f"error: reverted sha256 mismatch: {out_digest}", file=sys.stderr)
            return 1
        _atomic_write(target, out)
        print(f"reverted {ORIG_SHA256}")
        return 0

    if digest == PATCHED_SHA256:
        print(f"already patched {digest}")
        return 0
    if digest != ORIG_SHA256:
        print(f"error: refusing to patch unexpected sha256 {digest}", file=sys.stderr)
        return 1
    out = _transform(raw.decode("utf-8"), reverse=False).encode("utf-8")
    out_digest = _sha256(out)
    if out_digest != PATCHED_SHA256:
        print(f"error: patched sha256 mismatch: {out_digest}", file=sys.stderr)
        return 1
    _atomic_write(target, out)
    print(f"patched {PATCHED_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
