from collections import deque
import json
import re
from datetime import datetime
import os

try:
    from src.logger import get_logger
except ModuleNotFoundError:  # running this file directly as a script
    from logger import get_logger

logger = get_logger(__name__)

TS_RE = re.compile(r'^\("(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"')
LLM_COMMANDS = {
    "append-file",
    "episodes",
    "metta",
    "pin",
    "query",
    "read-file",
    "remember",
    "search",
    "send",
    "shell",
    "tavily-search",
    "technical-analysis",
    "write-file",
    "get-io-policy",
    "write-file-b64",
}
TWO_ARG_COMMANDS = {
    "write-file",
    "append-file",
    "write-file-b64"
}

def extract_timestamp(line):
    m = TS_RE.search(line)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError as e:
        logger.error(f"Line does not carry a parsable timestamp: {e}")
        return None

def around_time(needle_time_str, k):
    needle_time_str = needle_time_str.replace(r'\"', '').replace('"', '').strip()
    filename = "repos/OmegaClaw-Core/memory/history.metta"
    target = datetime.strptime(needle_time_str, "%Y-%m-%d %H:%M:%S")
    best_lineno = None
    best_line = None
    best_diff = None
    buffer = []
    best_idx = None
    with open(filename, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            buffer.append((lineno, line))
            ts = extract_timestamp(line)
            if ts is None:
                continue
            diff = abs((ts - target).total_seconds())
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_lineno = lineno
                best_line = line
                best_idx = len(buffer) - 1
    if best_lineno is None:
        return
    start = max(0, best_idx - k)
    end = min(len(buffer), best_idx + k + 1)
    ret = ""
    for lineno, line in buffer[start:end]:
        ret += f"{lineno}:{line}"
    return ret

def quote_arg(x):
    if x.startswith('"') and x.endswith('"') and "\n" not in x:
        return x
    else:
        return json.dumps(x, ensure_ascii=False)

def starts_command_line(line):
    s = line.lstrip()
    if not s:
        return False
    # allow "(send ...)" as command start too
    if s.startswith("("):
        s = s[1:].lstrip()
    if not s:
        return False
    first = s.split(maxsplit=1)[0].rstrip(")")
    return first in LLM_COMMANDS

def split_command_blocks(s):
    blocks = []
    cur = []
    for raw in s.splitlines():
        if not raw.strip():
            if cur:
                cur.append(raw)
            continue
        if starts_command_line(raw) and cur:
            blocks.append("\n".join(cur).strip())
            cur = [raw]
        else:
            cur.append(raw)
    if cur:
        blocks.append("\n".join(cur).strip())
    return blocks

def balance_parentheses(s):
    s = s.replace("_quote_", '"').replace("_newline_", "\n")
    sexprs = []
    for line in split_command_blocks(s):
        line = line.strip()
        if not line:
            continue
        if line.startswith("(-"):
            line = "(pin " + line[2:]
        elif line.startswith("-"):
            line = "pin " + line[1:]
        # remove one outer (...) if present
        if line.startswith("(") and line.endswith(")"):
            line = line[1:-1].strip()
        elif line.startswith("("):
            line = line[1:].strip()
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        cmd = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""
        if cmd in TWO_ARG_COMMANDS:
            if not rest:
                sexprs.append(f"({cmd})")
                continue
            # filename is first token unless already quoted
            if rest.startswith('"'):
                end = 1
                escaped = False
                while end < len(rest):
                    ch = rest[end]
                    if ch == '"' and not escaped:
                        break
                    escaped = (ch == '\\' and not escaped)
                    if ch != '\\':
                        escaped = False
                    end += 1
                if end < len(rest) and rest[end] == '"':
                    filename = rest[:end+1]
                    content = rest[end+1:].strip()
                else:
                    filename = quote_arg(rest[1:])
                    content = ""
            else:
                split_rest = rest.split(maxsplit=1)
                filename = quote_arg(split_rest[0])
                content = split_rest[1].strip() if len(split_rest) > 1 else ""
            if content:
                sexprs.append(f"({cmd} {filename} {quote_arg(content)})")
            else:
                sexprs.append(f"({cmd} {filename})")
            continue
        if rest:
            sexprs.append(f"({cmd} {quote_arg(rest)})")
        else:
            sexprs.append(f"({cmd})")
    ret = " ".join(sexprs)
    return "(" + ret + ")"

def normalize_string(x):
    try:
        if isinstance(x, bytes):
            return x.decode("utf-8", errors="ignore")
        return str(x).encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    except Exception as e:
        logger.debug(f"Could not normalize value, using its plain string form: {e}")
        return str(x)

def joinPath(parts):
    return os.path.join(*parts)

def projectRootDirectory():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- prefixCaching helpers (opt-in cache-friendly prompt layout) -------------
#
# memory/history.metta is append-only: bytes before any given offset never
# change.  When `prefixCaching` is enabled (src/memory.metta), the HISTORY
# section of the prompt is split at a deterministic "anchor" offset into
#   - archive: up to (max_history - block) bytes ENDING at the anchor.
#     Byte-identical between calls until the file grows past the next
#     block boundary, so providers with automatic prompt-prefix caching
#     can reuse it (complements _stable_cache_key in providers/).
#   - recent: everything after the anchor (at most `block` bytes) —
#     volatile, placed after the archive in the prompt.
# Combined they never exceed max_history bytes, i.e. the model never gets
# more history than the flag-off `read_file_tail(history, maxHistory)`.
#
# Same CWD-relative path convention as around_time() above.
HISTORY_FILE = "repos/OmegaClaw-Core/memory/history.metta"


def is_true(v):
    """Truthiness bridge for configured flags tested in MeTTa conditions.

    Configured values reach MeTTa as Python strings or bools via
    `config.config_get_by_key` (command line > OMEGACLAW_* env >
    config.yaml > code default), and only the source parser normalizes
    `True` -> `true` — so MeTTa-side boolean tests (`(if (prefixCaching)
    ...)`, `(== (prefixCaching) True)`, upstream's `(if (spamShield)
    ...)`) never match a configured value regardless of its source.
    Routing the flag through this bridge normalizes the representation
    drift (True/true/1/yes, quoted or not, native bools included) and
    returns 1/0 for a sound `(== ... 1)` test.
    """
    return 1 if str(v).strip().strip('"').lower() in ("true", "1", "yes", "on") else 0


def _history_anchor(f, size, block):
    """Return the archive/recent split offset for an append-only binary file.

    The raw boundary is the largest multiple of `block` strictly below
    `size` (a file sitting exactly on a boundary keeps its previous anchor
    until it grows past it), snapped forward to just after the next
    newline so the split lands on a line start.  Every byte the snap
    inspects is already written and immutable, so the result depends only
    on (size - 1) // block: it is deterministic, restart-stable, and moves
    only when the file grows past the next block boundary.  If no newline
    follows the raw boundary yet (history.metta appends are always
    newline-terminated, so only reachable with foreign files), it falls
    back to the raw boundary itself.
    """
    if size <= 0 or block <= 0:
        return 0
    raw = ((size - 1) // block) * block
    if raw <= 0:
        return 0
    f.seek(raw)
    newline_at = f.read(size - raw).find(b"\n")
    if newline_at < 0:
        return raw
    return raw + newline_at + 1


def history_archive(max_history, block, path=HISTORY_FILE):
    """Stable part of the history tail: up to (max_history - block) bytes
    ending at the anchor.  Empty string if the file is missing, smaller
    than one block, or block >= max_history leaves no room for an archive.
    """
    max_history = int(max_history)
    block = min(int(block), max_history)
    span = max_history - block
    if block <= 0 or span <= 0:
        return ""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            anchor = _history_anchor(f, size, block)
            start = max(0, anchor - span)
            if anchor <= start:
                return ""
            f.seek(start)
            return f.read(anchor - start).decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""  # legitimate before the first history append
    except OSError as exc:
        logger.warning("[PREFIX_CACHE] history archive read failed: %s", exc)
        return ""


def history_recent(max_history, block, path=HISTORY_FILE):
    """Volatile part of the history tail: everything after the anchor
    (at most `block` bytes).  Empty string if the file is missing.
    """
    max_history = int(max_history)
    block = min(int(block), max_history)
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            if block <= 0:
                start = max(0, size - max(0, max_history))
            else:
                start = _history_anchor(f, size, block)
            f.seek(start)
            return f.read(size - start).decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""  # legitimate before the first history append
    except OSError as exc:
        logger.warning("[PREFIX_CACHE] history recent read failed: %s", exc)
        return ""


def test_balance_parenthesis():
    assert balance_parentheses('(write-file test.txt hello world)') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('(append-file test.txt hello world)') == '((append-file "test.txt" "hello world"))'
    assert balance_parentheses('(write-file-b64 test.txt aGVsbG8=)') == '((write-file-b64 "test.txt" "aGVsbG8="))'
    assert balance_parentheses('write-file-b64 test.txt aGVsbG8=') == '((write-file-b64 "test.txt" "aGVsbG8="))'
    assert balance_parentheses('(write-file "test.txt" hello world)') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('(write-file "test.txt" "hello world")') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('(write-file test.txt "hello world")') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('(send test.xt hello world)') == '((send "test.xt hello world"))'
    assert balance_parentheses('write-file test.txt hello world') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('append-file test.txt hello world') == '((append-file "test.txt" "hello world"))'
    assert balance_parentheses('write-file "test.txt" hello world') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('write-file "test.txt" "hello world"') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('write-file test.txt "hello world"') == '((write-file "test.txt" "hello world"))'
    assert balance_parentheses('send test.xt hello world') == '((send "test.xt hello world"))'
    assert balance_parentheses('send Here are the planets:\n1. Mercury\n2. Venus') == '((send "Here are the planets:\\n1. Mercury\\n2. Venus"))'
    assert balance_parentheses('send Here are the options:\n- MacBook Air\n- ThinkPad X1\npin done') == '((send "Here are the options:\\n- MacBook Air\\n- ThinkPad X1") (pin "done"))'
    assert balance_parentheses('send "Plain text version:"\n**Mars** - red planet\nNote: Pluto is a dwarf planet') == '((send "\\\"Plain text version:\\\"\\n**Mars** - red planet\\nNote: Pluto is a dwarf planet"))'
    assert balance_parentheses('(send Here are the planets:\n1. Mercury\n2. Venus)') == '((send "Here are the planets:\\n1. Mercury\\n2. Venus"))'
    assert balance_parentheses('send "hello" world') == '((send "\\"hello\\" world"))'
    assert balance_parentheses('send "Hello"\nHow are you?') == '((send "\\"Hello\\"\\nHow are you?"))'
    # bare "()" lines yield no tokens after _strip_outer_parens and must be skipped, not crash
    assert balance_parentheses('()') == '()'
    assert balance_parentheses('') == '()'
    assert balance_parentheses('   ') == '()'
    assert balance_parentheses('()\nsend hello') == '((send "hello"))'
    assert balance_parentheses('write-file "test.txt" hello\nworld') == '((write-file "test.txt" "hello\\nworld"))'
    assert balance_parentheses('- Found a bug') == '((pin "Found a bug"))'
    assert balance_parentheses('(- Found a bug)') == '((pin "Found a bug"))'
    assert balance_parentheses('- Found\na\nbug') == '((pin "Found\\na\\nbug"))'
    assert balance_parentheses('(- Found a bug') == '((pin "Found a bug"))'

if __name__ == "__main__":
    test_balance_parenthesis()
