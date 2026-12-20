"""Check that repository Markdown and notebook links (and anchors) resolve."""

import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INLINE_LINK = re.compile(r'!?\[[^\]\n]*\]\((<[^>]+>|[^\s)]+)(?:\s+[^)]*)?\)')
REFERENCE_LINK = re.compile(r'^\s{0,3}\[[^\]^]+\]:\s*(<[^>]+>|\S+)', re.MULTILINE)
HEADING_RE = re.compile(r'^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$')


def _prose(text):
    lines = []
    fence = None
    for line in text.splitlines():
        marker = re.match(r'^\s{0,3}(`{3,}|~{3,})', line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token[0]
            elif token[0] == fence:
                fence = None
            continue
        if fence is None:
            lines.append(re.sub(r'`+[^`]*`+', '', line))
    return '\n'.join(lines)


def _heading_slug(heading: str) -> str:
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', heading)
    text = re.sub(r'[`$*_~]', '', text).strip().lower()
    cleaned = [ch for ch in text if ch.isalnum() or ch in ('-', '_', ' ')]
    return ''.join(cleaned).replace(' ', '-')


def _markdown_anchors(path: Path) -> set[str]:
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for line in _prose(path.read_text(encoding='utf-8')).splitlines():
        match = HEADING_RE.match(line)
        if match:
            base = _heading_slug(match.group(1))
            seen = counts.get(base, 0)
            counts[base] = seen + 1
            slugs.add(base if seen == 0 else f'{base}-{seen}')
    return slugs


def _targets_and_fragments(text):
    prose = _prose(text)
    for regex in (INLINE_LINK, REFERENCE_LINK):
        for match in regex.finditer(prose):
            target = match.group(1).strip('<>')
            parsed = urlsplit(target)
            if not parsed.scheme and not parsed.netloc and (parsed.path or parsed.fragment):
                yield unquote(parsed.path), unquote(parsed.fragment)


def test_local_documentation_links_and_anchors_resolve():
    documents = list(ROOT.glob('*.md'))
    for directory in ('docs', 'experiments', 'tex'):
        documents.extend((ROOT / directory).rglob('*.md'))
    missing = []
    missing_anchors = []
    anchor_cache: dict[Path, set[str]] = {}

    def _check_link(source_path: Path, rel_target: str, fragment: str):
        resolved = (source_path.parent / rel_target).resolve() if rel_target else source_path.resolve()
        if not resolved.exists():
            missing.append(f'{source_path.relative_to(ROOT)}: {rel_target}')
            return
        if fragment and resolved.is_file() and resolved.suffix.lower() == '.md':
            if resolved not in anchor_cache:
                anchor_cache[resolved] = _markdown_anchors(resolved)
            if fragment not in anchor_cache[resolved]:
                missing_anchors.append(
                    f'{source_path.relative_to(ROOT)}: {rel_target}#{fragment}'
                )

    for path in documents:
        for rel_target, fragment in _targets_and_fragments(path.read_text(encoding='utf-8')):
            _check_link(path, rel_target, fragment)
    for path in (ROOT / 'experiments/notebooks').glob('*.ipynb'):
        notebook = json.loads(path.read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'markdown':
                for rel_target, fragment in _targets_and_fragments(''.join(cell['source'])):
                    _check_link(path, rel_target, fragment)

    assert not missing, 'Missing local link targets:\n' + '\n'.join(sorted(missing))
    assert not missing_anchors, 'Missing local anchor targets:\n' + '\n'.join(sorted(missing_anchors))
