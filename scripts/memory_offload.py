#!/usr/bin/env python3
"""Hindsight Memory Offload Script (v3.0 — rule-based).

Runs via cron (no_agent=True). When local MEMORY.md exceeds the capacity
threshold, offloads non-essential entries to Hindsight and removes them
from local memory.

v3.7 (Sep 2026): Least-essential fallback.
  - When MEMORY.md is over the threshold but no entry is rule-offloadable,
    the script now moves the least-essential SOFT essential entries to L2
    until usage <= OFFLOAD_TARGET (env OFFLOAD_TARGET, default = threshold)
  - Soft essentials = classified essential WITHOUT a hard-keep rule (kept
    by weighted scoring or Jev reclassification). Ranked by score
    ascending, then longest-first (max capacity freed per offload)
  - Hard keeps are NEVER touched by the fallback: essential prefixes
    (memory_heuristics.json), [pin] markers, quarantined (secret-like)
    entries — the 2026-09-03 incident cannot recur
  - Same transactional safety: removed from L1 only after confirmed L2
    presence or successful retain; failed retains keep the entry locally

v3.6 (Sep 2026): TypeSafe Jev judge (System One, jev-1.13.0).
  - Replaces the OpenRouter chat-completions judge (v3.2) with TypeSafe
    System One structured decisions: state + typed choice questions ->
    typed answers with confidence. No prompt scaffolding, no JSON parsing.
  - Two decision points: importance classification for weighted-band
    entries (llm_judge.judge_importance) and the offload gate
    (llm_judge.judge_offload_candidates, veto-only)
  - Confidence-gated: a KEEP veto only applies at confidence >=
    JUDGE_MIN_CONFIDENCE (0.6); low-confidence vetoes are ignored
  - Rule-based heuristics remain the hard gate; any Jev failure falls
    back to the rule-based result
  - Privacy: content is PII-redacted; sensitive entries never reach the
    judge (see llm_judge.py + memory_records.prepare_for_judging)
  - Key: TYPESAFE_API_KEY (env -> $HERMES_HOME/.env -> ~/.hermes/.env)
  - Disable with JUDGE_ENABLED=0

v3.2 (Sep 2026): Scoped LLM judge for the offload gate.
  - Rule-based heuristics remain the hard gate (quarantine, pins,
    essential prefixes, offload patterns, weighted scoring)
  - Entries the rules mark OFFLOADABLE are then reviewed by a
    Gemini 2.5 Flash Lite judge (OpenRouter) which confirms which
    are genuinely low-value and safe to move to L2
  - The judge can only VETO an offload (keep in L1) — it can never
    unlock one the rules kept
  - Fail-safe: any judge failure (API down, no key, parse error)
    falls back to the v3.1 rule-based behavior
  - Privacy: content is PII-redacted; sensitive entries never reach
    the judge (see llm_judge.py + memory_records.prepare_for_judging)
  - Disable with JUDGE_ENABLED=0

v3.0 (Sep 2026): LLM-as-judge removed — deterministic heuristics.
  - Classification via memory_heuristics.classify_importance() (weighted
    rule scoring, hard keep/offload rules, explainable decisions)
  - Recall dedup via memory_heuristics.is_duplicate() (exact/strong only)
  - Transactional rewrite: an entry is removed from L1 only after it is
    confirmed to exist in L2 or is successfully retained there; failed
    entries are always kept
  - Atomic MEMORY.md rewrite (temp file + fsync + os.replace)
  - Dry-run mode (MEMORY_HEURISTICS_DRY_RUN=1) reports proposed actions
    without rewriting MEMORY.md
  - Zero external chat-completion calls

v2.2.1 (Sep 2026): Safety patch — data-loss prevention, atomic writes, locking.
  - Fixed mixed-success offload bug: failed entries are ALWAYS kept locally
  - Atomic file writes via temp file + os.replace()
  - Backup before rewriting MEMORY.md
  - Advisory file lock (fcntl) prevents concurrent offload/daily runs
  - Tags now passed in Hindsight retain body
  - Idempotent document_id for retains (content-hash based)
  - Character-count consistency (decode before counting)

Essential entries (kept locally, rule-based):
  - IrisBot host specs (every turn context)
  - Hindsight config (every turn context)
  - Tool quirks / recurring fixes (prevents repeated work)
  - Vision config (every turn context)
  - Explicitly pinned entries ([pin], [pinned], [always inject])

Non-essential entries (offloaded to Hindsight, rule-based):
  - Provider rankings, pricing details, model history
  - One-time debugging lessons, historical state changes
  - Completed tasks, expired incidents, maintenance reports
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import IO, Any

# Rule-based heuristics module (hard gate) + scoped LLM judge (v3.2)
# paths (v3.3) — location-aware resolution, ships with this repo
sys.path.insert(0, str(Path(__file__).parent))
import llm_judge  # noqa: E402
import memory_heuristics  # noqa: E402
import paths  # noqa: E402

# === Config (environment-overridable, location-aware — see paths.py) ===
HERMES_HOME = paths.resolve_hermes_home()
MEMORY_FILE = Path(os.environ.get("MEMORY_FILE", str(HERMES_HOME / "memories" / "MEMORY.md")))
USER_FILE = Path(os.environ.get("USER_FILE", str(HERMES_HOME / "memories" / "USER.md")))
HINDSIGHT_URL = paths.resolve_hindsight_url(HERMES_HOME)
BANK = paths.resolve_hindsight_bank(HERMES_HOME)
CAPACITY_MAX = int(os.environ.get("MEMORY_CHARS", "2200"))  # chars
USER_CAPACITY_MAX = int(os.environ.get("USER_CHARS", "1375"))  # chars
OFFLOAD_THRESHOLD = float(os.environ.get("OFFLOAD_THRESHOLD", "0.75"))  # 75%
# Post-offload target usage (v3.7): the least-essential fallback offloads
# until usage <= this fraction of capacity. Defaults to the threshold.
OFFLOAD_TARGET = float(os.environ.get("OFFLOAD_TARGET", str(OFFLOAD_THRESHOLD)))
# Critical pressure threshold: when usage remains above this even after normal
# offload + soft-essential fallback, Jev-vetoed entries become eligible for
# fallback eviction so L1 cannot deadlock.
CRITICAL_PRESSURE_THRESHOLD = float(os.environ.get("OFFLOAD_CRITICAL_THRESHOLD", "0.90"))
# Warn when hard-kept + quarantined entries alone exceed this share of capacity.
HARD_KEEP_WARN_RATIO = float(os.environ.get("HARD_KEEP_WARN_RATIO", "0.60"))
# L1→L2 pointer compaction bounds (when all remaining entries are hard-kept).
COMPACT_MIN_CHARS = int(os.environ.get("COMPACT_MIN_CHARS", str(memory_heuristics.COMPACT_MIN_CHARS)))
COMPACT_TARGET_CHARS = int(os.environ.get("COMPACT_TARGET_CHARS", str(memory_heuristics.COMPACT_TARGET_CHARS)))
# Rules whose verdicts the least-essential fallback NEVER overrides (v3.7).
# Entries matched by these stay in L1 unconditionally.
HARD_KEEP_RULES = {"RULE_ESSENTIAL_PREFIX", "RULE_EXPLICIT_PIN"}
LOCK_FILE = MEMORY_FILE.with_suffix(".lock")  # MEMORY.lock next to MEMORY.md
BACKUP_DIR = MEMORY_FILE.parent / ".backups"
MAX_BACKUPS = 5  # keep last N backups

# Tags for Hindsight retain
TAG_MAP = {
    "IrisBot:": ["environment", "infra"],
    "Hindsight:": ["hindsight", "infra"],
    "Skills NOT": ["skills", "dev-workflow"],
    "MCP tool_call": ["mcp", "dev-workflow"],
    "HTML via execute_code": ["html", "dev-workflow"],
    "Vision:": ["vision", "infra"],
    "Search fallback:": ["dev-workflow", "search"],
    "Composio MCP:": ["composio", "mcp"],
    "lintlang": ["lintlang", "dev-workflow"],
    "Gemini 2.5 Flash-Lite provider": ["providers", "gemini-2.5-flash-lite"],
    "coding-agent-orchestration": ["skills", "dev-workflow"],
}


# === File locking ===

try:
    import fcntl
    _HAS_FCNTL = True
except ImportError:
    _HAS_FCNTL = False  # Windows — no fcntl


class FileLock:
    """Advisory file lock via fcntl.flock (prevents concurrent offload + daily runs).

    On platforms without fcntl (Windows), this is a no-op — the caller should
    be aware of the race risk in multi-process environments.
    """

    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self._fd: IO[str] | None = None

    def __enter__(self):
        if not _HAS_FCNTL:
            return self
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = open(self.lock_path, "a", encoding="utf-8")
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        except Exception:
            fd.close()
            raise
        self._fd = fd
        return self

    def __exit__(self, *args):
        if self._fd is not None:
            try:
                fcntl.flock(self._fd.fileno(), fcntl.LOCK_UN)
            finally:
                self._fd.close()
                self._fd = None


# === Atomic write + backup ===

def _make_backup(src: Path) -> Path | None:
    """Create a timestamped backup of src. Returns backup path or None on failure."""
    try:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup = BACKUP_DIR / f"{src.stem}_{ts}{src.suffix}"
        backup.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        # Rotate: keep only MAX_BACKUPS
        backups = sorted(BACKUP_DIR.glob(f"{src.stem}_*{src.suffix}"))
        for old in backups[:-MAX_BACKUPS]:
            old.unlink(missing_ok=True)
        return backup
    except Exception:
        return None


def atomic_write_text(path: Path, content: str) -> None:
    """Write content to path atomically via temp file + os.replace().

    Ensures MEMORY.md is never in a half-written state if the process crashes
    mid-write. The temp file is created in the same directory (required for
    os.replace to be atomic on the same filesystem). The old file is
    preserved if any write operation fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.stem}_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(path))
    except Exception:
        # Clean up temp file on failure — never leave partial writes
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_memory_file(path: Path | None = None):
    """Read an L1 memory file (default MEMORY.md) and return list of entries."""
    target = MEMORY_FILE if path is None else path
    if not target.exists():
        return []
    content = target.read_text(encoding="utf-8")
    # v3.6.3: per-entry parsing — §-lines, else blank lines, else one per
    # line. Never treats the whole file as a single bulk entry.
    return memory_heuristics.parse_l1_entries(content)


def get_memory_usage(path: Path | None = None, capacity: int | None = None):
    """Read decoded character count from an L1 memory file (not byte count)."""
    entries = read_memory_file(path)
    total_chars = sum(len(e) for e in entries)
    cap = CAPACITY_MAX if capacity is None else capacity
    return total_chars, cap


def get_tags(entry, default_tags=None):
    """Get appropriate tags for a Hindsight retain based on entry content."""
    for prefix, tags in TAG_MAP.items():
        if entry.startswith(prefix) or prefix in entry:
            return tags
    return list(default_tags) if default_tags else ["offloaded", "memory-management"]


def _stable_document_id(content: str) -> str:
    """Generate a stable document_id for idempotent Hindsight retains.

    Uses SHA-256 of normalized content with an L1-offload namespace prefix.
    This makes retains idempotent — re-offloading the same content won't
    create duplicates even if the dedup-check misses them.
    """
    normalized = " ".join(content.split()).strip().lower()
    return f"l1-offload:{hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]}"


def hindsight_health_check():
    """Check if Hindsight is healthy before offloading."""
    try:
        req = urllib.request.Request(f"{HINDSIGHT_URL}/health")
        with urllib.request.urlopen(req, timeout=15) as resp:  # nosec B310
            data = json.loads(resp.read())
            return isinstance(data, dict) and data.get("status") == "healthy"
    except Exception:
        return False


def hindsight_recall_check(content):
    """Recall + rule-based duplicate check: is content already in Hindsight?

    v3.0+: replaces the LLM semantic-dedup check with
    memory_heuristics.is_duplicate() — exact and strong confidence only.
    Checks results/memories/items keys and top 10 hits for strong L2 dedup.
    If no strong duplicate is found, the caller retains the entry.
    """
    query = content[:120]
    try:
        payload = json.dumps({"query": query, "budget": "low", "max_tokens": 800}).encode()
        req = urllib.request.Request(
            f"{HINDSIGHT_URL}/v1/default/banks/{BANK}/memories/recall",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec B310
            data = json.loads(resp.read())
            results = (
                data.get("results") or data.get("memories") or data.get("items") or []
                if isinstance(data, dict) else []
            )
            if not results:
                return False
            result_texts = [
                r.get("content", "") or r.get("text", "")
                for r in results if isinstance(r, dict)
            ]
            return memory_heuristics.is_duplicate(content, result_texts[:10])
    except Exception:
        return False  # If recall fails, proceed with retain anyway


def hindsight_retain(content, tags=None):
    """Store an entry in Hindsight with tags and stable document_id.

    The document_id makes retains idempotent (re-offloading the same content
    won't create duplicates).
    """
    document_id = _stable_document_id(content)
    body = {
        "items": [{
            "content": content,
            "context": "L1 memory offload",
            "tags": tags or [],
            "document_id": document_id,
        }]
    }
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{HINDSIGHT_URL}/v1/default/banks/{BANK}/memories",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:  # nosec B310
        data = json.loads(resp.read())
        success = data.get("success", False)
        tokens = data.get("usage", {}).get("total_tokens", 0)
        return success and tokens > 0


def rewrite_memory_file(entries_to_keep, path: Path | None = None):
    """Rewrite an L1 memory file (default MEMORY.md) with kept entries (atomic + backup).

    Creates a backup before rewriting, then writes atomically via temp
    file + os.replace(). If the process crashes mid-write, the original
    file is intact and the backup is available for recovery.
    """
    target = MEMORY_FILE if path is None else path
    if target.exists():
        _make_backup(target)
    content = "".join(f"{entry.strip()}\n§\n" for entry in entries_to_keep)
    atomic_write_text(target, content)


def _dedup_l1_entries(
    entries: list[str],
    dry_run: bool = False,
    default_tags: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Tier 1 L1 optimization: deduplicate and supersede stale entries inside L1.

    Runs deterministic exact/structured-claim dedup (no L2 retain needed because
    the canonical copy stays in L1) and high-confidence recency_wins
    contradiction supersession (retains superseded older entry to L2 before
    removing it from L1 — transactional safety).

    Returns (remaining_entries, removed_entries).
    """
    if len(entries) < 2:
        return list(entries), []

    drop_indices: set[int] = set()
    removed: list[str] = []

    # 1. Exact normalized and structured-claim duplicates within L1 itself.
    #    Lexical-only matches are deliberately excluded here because L1 self-dedup
    #    drops without L2 retain and single-char identifiers (e.g. "1" vs "2") are
    #    stripped from significant_tokens.
    for group in memory_heuristics.semantic_dedup(entries):
        if group.get("rule") not in ("DEDUP_EXACT_NORMALIZED", "DEDUP_STRUCTURED_CLAIM"):
            continue
        for dup_idx in group.get("duplicates", ()):
            if 0 <= dup_idx < len(entries) and dup_idx not in drop_indices:
                drop_indices.add(dup_idx)
                dup_entry = entries[dup_idx]
                removed.append(dup_entry)
                if not dry_run:
                    memory_heuristics.audit_log(
                        operation="l1_dedup",
                        memory_id=_stable_document_id(dup_entry),
                        rule="L1_SELF_DEDUP",
                        confidence=str(group.get("confidence", "high")),
                        reason=f"duplicate of L1 canonical entry ({group.get('rule', '')})",
                    )
                print(f"L1 DEDUP: removed duplicate L1 entry ({group.get('rule', '')})")
                print(f"  Entry: {dup_entry[:80]}")

    survivors = [(i, entries[i]) for i in range(len(entries)) if i not in drop_indices]
    survivor_texts = [text for _, text in survivors]

    # 2. High-confidence state-change supersessions within L1 (transactional: retain older to L2 first).
    superseded_pos: set[int] = set()
    for conflict in memory_heuristics.detect_contradictions(survivor_texts):
        if conflict.get("resolution") != "recency_wins" or conflict.get("confidence") != "high":
            continue
        older_pos = conflict.get("older_index")
        if older_pos is None or not (0 <= older_pos < len(survivor_texts)) or older_pos in superseded_pos:
            continue
        older_entry = survivor_texts[older_pos]
        # Never auto-retain secrets to L2.
        if memory_heuristics.SECRET_RE.search(older_entry):
            continue
        if _offload_entry(older_entry, get_tags(older_entry, default_tags), dry_run=dry_run):
            superseded_pos.add(older_pos)
            removed.append(older_entry)
            if not dry_run:
                memory_heuristics.audit_log(
                    operation="l1_supersede",
                    memory_id=_stable_document_id(older_entry),
                    rule="L1_SELF_SUPERSESSION",
                    confidence="high",
                    reason=str(conflict.get("reason", "superseded by newer L1 entry")),
                )
            print("L1 SUPERSEDE: offloaded superseded L1 entry to L2 (rule: L1_SELF_SUPERSESSION)")
            print(f"  Entry: {older_entry[:80]}")

    remaining = [text for pos, text in enumerate(survivor_texts) if pos not in superseded_pos]
    return remaining, removed


def _classify_with_vetoes(entries, decisions=None):
    """Classify entries and return (essential, offloadable, vetoed_idx_set)."""
    if decisions is not None:
        essential_idx = [d.index for d in decisions if d.disposition != "offloadable"]
        offloadable_idx = [d.index for d in decisions if d.disposition == "offloadable"]
    else:
        essential_idx, offloadable_idx = memory_heuristics.classify_importance(entries)

    # Judge confirmation on the rule-offloadable set (fail-safe).
    candidates = [(i, entries[i]) for i in offloadable_idx if 0 <= i < len(entries)]
    confirmed_idx, vetoed_idx, status = llm_judge.judge_offload_candidates(candidates)
    offloadable = [entries[i] for i in confirmed_idx if 0 <= i < len(entries)]

    # Preserve judge-vetoed entries in `essential` (in original file order)
    # so transactional rewrite never drops a vetoed entry from L1.
    vetoed_set = {i for i in vetoed_idx if 0 <= i < len(entries)}
    keep_idx_set = {i for i in essential_idx if 0 <= i < len(entries)} | vetoed_set
    essential = [entries[i] for i in range(len(entries)) if i in keep_idx_set]

    if vetoed_idx:
        judge_kept = [entries[i] for i in vetoed_idx if 0 <= i < len(entries)]
        print(
            f"Judge ({llm_judge.JUDGE_MODEL}, {status}): kept {len(judge_kept)} "
            f"rule-offloadable entries in L1 (vetoed offload)"
        )
        for entry in judge_kept:
            print(f"  kept: {entry[:80]}")
    elif status in ("fallback", "disabled", "skipped"):
        # Silent: judge is an enhancement, not a dependency.
        pass
    return essential, offloadable, vetoed_set


def classify_entries(entries, decisions=None):
    """Classify entries as essential or offloadable (rules + Jev judge, v3.6).

    Stage 1 — hard gate (memory_heuristics.classify_importance_detailed()):
    deterministic weighted rules with hard keep/offload overrides.
    Quarantined (secret-like) entries are kept locally and never
    auto-offloaded.

    Stage 2 — scoped Jev judge (llm_judge.judge_offload_candidates()):
    TypeSafe System One (jev-1.13.0) reviews the rule-offloadable entries
    and confirms which are genuinely low-value (safe to move to L2). The
    judge can only VETO an offload (keep in L1) — it never unlocks one the
    rules kept. Vetoed entries are preserved in `essential` so they remain
    in L1 when MEMORY.md is rewritten. Any judge failure falls back to the
    full rule-based offload set.
    """
    essential, offloadable, _vetoed = _classify_with_vetoes(entries, decisions=decisions)
    return essential, offloadable


def least_essential_candidates(entries, decisions=None):
    """Rank 'soft' essential entries for the fallback offload (v3.7).

    Soft essentials are entries classified essential WITHOUT a hard-keep
    rule — i.e. kept by weighted scoring or by the Jev judge's
    reclassification, not by an essential prefix, [pin] marker, or
    quarantine. Hard-kept entries are never returned here, so the
    fallback can never touch them (2026-09-03 incident protection).

    Ranking: lowest score first (least essential), then longest entry
    first (frees the most capacity per offload).
    """
    if decisions is None:
        try:
            decisions = memory_heuristics.classify_importance_detailed(entries)
        except Exception:
            return []
    soft = []
    for d in decisions:
        if d.disposition != "essential":
            continue  # offloadable/quarantined are handled elsewhere
        if any(r in HARD_KEEP_RULES for r in (d.matched_rules or ())):
            continue  # hard-kept: essential prefix or [pin] — untouchable
        soft.append((d.score, -len(entries[d.index]), d.index))
    soft.sort()
    return [(i, entries[i]) for _, _, i in soft]


def _least_essential_fallback(
    entries, entries_to_keep, safe_to_remove, capacity, dry_run,
    decisions=None, default_tags=None,
):
    """Offload least-essential soft entries until usage <= OFFLOAD_TARGET (v3.7).

    Runs only when the file is still over OFFLOAD_THRESHOLD after the
    normal rule-offloadable pass (or when no entry was rule-offloadable at
    all). Same transactional safety as the main pass: an entry is removed
    from L1 only after confirmed L2 presence or a successful retain; a
    failed retain leaves the entry in entries_to_keep untouched.
    """
    moved: list[str] = []
    if capacity <= 0:
        return moved

    def kept_usage_pct() -> float:
        return float(sum(len(e) for e in entries_to_keep) / capacity)

    if kept_usage_pct() <= OFFLOAD_TARGET:
        return moved

    for _, entry in least_essential_candidates(entries, decisions=decisions):
        if kept_usage_pct() <= OFFLOAD_TARGET:
            break
        if entry not in entries_to_keep:
            continue
        if _offload_entry(entry, get_tags(entry, default_tags), dry_run=dry_run):
            entries_to_keep.remove(entry)
            safe_to_remove.append(entry)
            moved.append(entry)
            if not dry_run:
                memory_heuristics.audit_log(
                    operation="offload",
                    memory_id=_stable_document_id(entry),
                    rule="LEAST_ESSENTIAL_FALLBACK",
                    confidence="high",
                    reason="L1 over threshold; soft essential moved to L2",
                )
            print(
                "FALLBACK: offloaded least-essential entry to L2 "
                "(rule: LEAST_ESSENTIAL_FALLBACK)"
            )
            print(f"  Entry: {entry[:80]}")
            if dry_run:
                print("  (DRY RUN — L1 file not rewritten)")
        else:
            print("FALLBACK: L2 retain failed — keeping entry in L1")
            print(f"  Entry: {entry[:80]}")

    if moved and kept_usage_pct() > OFFLOAD_TARGET:
        print(
            f"WARN: fallback exhausted soft candidates; still at "
            f"{kept_usage_pct():.0%} (target {OFFLOAD_TARGET:.0%}) — "
            f"remaining entries are hard-kept."
        )
    return moved


def _vetoed_fallback(
    entries, entries_to_keep, safe_to_remove, vetoed_indices, capacity, dry_run,
    default_tags=None,
):
    """Critical-pressure fallback for Jev-vetoed entries (usage > CRITICAL_PRESSURE_THRESHOLD).

    Jev vetoes protect borderline offloadable entries under normal pressure
    (75%-90%). If L1 remains above CRITICAL_PRESSURE_THRESHOLD even after normal
    offloads and soft-essential fallback, evict Jev-vetoed entries longest-first
    (transactional L2 retain) to prevent L1 deadlock.
    """
    moved: list[str] = []
    if capacity <= 0 or not vetoed_indices:
        return moved

    def kept_usage_pct() -> float:
        return float(sum(len(e) for e in entries_to_keep) / capacity)

    if kept_usage_pct() <= CRITICAL_PRESSURE_THRESHOLD:
        return moved

    ranked = sorted(
        (entries[i] for i in vetoed_indices if 0 <= i < len(entries)),
        key=len,
        reverse=True,
    )
    for entry in ranked:
        if kept_usage_pct() <= OFFLOAD_TARGET:
            break
        if entry not in entries_to_keep:
            continue
        if _offload_entry(entry, get_tags(entry, default_tags), dry_run=dry_run):
            entries_to_keep.remove(entry)
            safe_to_remove.append(entry)
            moved.append(entry)
            if not dry_run:
                memory_heuristics.audit_log(
                    operation="offload",
                    memory_id=_stable_document_id(entry),
                    rule="CRITICAL_VETO_FALLBACK",
                    confidence="high",
                    reason="L1 above critical pressure; Jev-vetoed entry moved to L2",
                )
            print(
                "FALLBACK (CRITICAL): offloaded Jev-vetoed entry to L2 "
                "(rule: CRITICAL_VETO_FALLBACK)"
            )
            print(f"  Entry: {entry[:80]}")
            if dry_run:
                print("  (DRY RUN — L1 file not rewritten)")
        else:
            print("FALLBACK (CRITICAL): L2 retain failed — keeping entry in L1")
            print(f"  Entry: {entry[:80]}")
    return moved


def _compact_hard_kept_entries(
    entries_to_keep, capacity, dry_run,
    decisions=None, entries=None, default_tags=None,
    force_compact: bool = False, skip_active_pins: bool = False,
):
    """Tier 3 L1 optimization: split verbose L1 entries into L2 + compact L1 pointer.

    Runs when usage is STILL over OFFLOAD_TARGET after normal offload and
    fallbacks, or proactively when force_compact=True. Never touches
    quarantined (secret-like) entries. For each long entry (longest first):
      1. Build a deterministic protected-value-preserving stub via
         memory_heuristics.compact_l1_entry().
      2. Transactionally retain the full original entry to L2 Hindsight.
      3. Replace the L1 entry in-place with the compact pointer stub.
    Stops once usage <= OFFLOAD_TARGET (unless force_compact=True).

    Returns list of (original, stub) pairs compacted.
    """
    compacted: list[tuple[str, str]] = []
    if capacity <= 0:
        return compacted

    def kept_usage_pct() -> float:
        return float(sum(len(e) for e in entries_to_keep) / capacity)

    if not force_compact and kept_usage_pct() <= OFFLOAD_TARGET:
        return compacted

    quarantined_texts: set[str] = set()
    if decisions is not None and entries is not None:
        for d in decisions:
            if d.disposition == "quarantined" and 0 <= d.index < len(entries):
                quarantined_texts.add(entries[d.index])

    # Iterate longest entries first so fewest entries need compaction.
    candidate_positions = sorted(
        range(len(entries_to_keep)),
        key=lambda idx: len(entries_to_keep[idx]),
        reverse=True,
    )
    for pos in candidate_positions:
        if not force_compact and kept_usage_pct() <= OFFLOAD_TARGET:
            break
        entry = entries_to_keep[pos]
        if entry in quarantined_texts or memory_heuristics.SECRET_RE.search(entry):
            continue
        if skip_active_pins and memory_heuristics.has_active_pin(entry):
            continue
        stub = memory_heuristics.compact_l1_entry(
            entry, max_chars=COMPACT_TARGET_CHARS, min_chars=COMPACT_MIN_CHARS
        )
        if stub is None:
            continue
        if _offload_entry(entry, get_tags(entry, default_tags), dry_run=dry_run):
            entries_to_keep[pos] = stub
            compacted.append((entry, stub))
            if not dry_run:
                memory_heuristics.audit_log(
                    operation="compact",
                    memory_id=_stable_document_id(entry),
                    rule="L1_POINTER_COMPACTION",
                    confidence="high",
                    reason=f"retained full entry to L2; compacted L1 {len(entry)}->{len(stub)} chars",
                )
            print(
                f"COMPACT: retained full entry to L2 and compacted L1 "
                f"({len(entry)}→{len(stub)} chars, rule: L1_POINTER_COMPACTION)"
            )
            print(f"  Stub: {stub[:80]}")
            if dry_run:
                print("  (DRY RUN — L1 file not rewritten)")
        else:
            print("COMPACT: L2 retain failed — keeping full entry in L1")
            print(f"  Entry: {entry[:80]}")
    return compacted


def _warn_hard_keep_budget(entries, decisions, capacity):
    """Emit a proactive warning when hard-kept entries alone exceed HARD_KEEP_WARN_RATIO."""
    if capacity <= 0:
        return
    hard_chars = 0
    for d in decisions:
        if not (0 <= d.index < len(entries)):
            continue
        if d.disposition == "quarantined" or any(r in HARD_KEEP_RULES for r in (d.matched_rules or ())):
            hard_chars += len(entries[d.index])
    ratio = hard_chars / capacity
    if ratio > HARD_KEEP_WARN_RATIO:
        print(
            f"WARN: Hard-kept L1 entries use {hard_chars}/{capacity} chars "
            f"({ratio:.0%} > {HARD_KEEP_WARN_RATIO:.0%} budget) — consider tightening "
            f"essential_prefixes or using [pin:YYYY-MM] TTLs."
        )


def _offload_entry(entry, tags, dry_run=False):
    """Offload a single entry to Hindsight. Returns True if safely offloaded.

    True means: already present in L2 (verified by rule-based duplicate
    check) OR successfully retained now. False means the entry MUST stay
    in L1. In dry-run mode, never mutates L2 (skips retain).
    """
    try:
        # Dedup check — skip retain if already in Hindsight (rule-based,
        # exact/strong confidence only)
        if hindsight_recall_check(entry):
            return True  # Already in L2 — safe to remove from L1
        if dry_run:
            return True  # Dry-run: report proposed offload without mutating L2
        return hindsight_retain(entry, tags)
    except Exception:
        return False


def _user_mode_decisions(decisions):
    """Adjust decisions conservatively for USER.md (durable user preferences).

    In USER.md, neutral entries (score == 0) are treated as durable essential
    preferences; only explicit hard-offload patterns/tags or negative-scoring
    entries (score < 0) are marked offloadable.
    """
    adjusted = []
    for d in decisions:
        if d.disposition == "offloadable" and d.score >= 0 and not any(
            r in ("RULE_TAG_OFFLOAD", "RULE_OFFLOAD_PATTERN") for r in (d.matched_rules or ())
        ):
            adjusted.append(memory_heuristics.ImportanceDecision(
                index=d.index,
                disposition="essential",
                score=d.score,
                matched_rules=d.matched_rules + ("RULE_USER_DURABLE_DEFAULT",),
                reason=f"{d.reason}; durable USER.md preference kept locally",
            ))
        else:
            adjusted.append(d)
    return adjusted


def optimize_l1_file(
    file_path: Path,
    capacity: int,
    *,
    default_tags: list[str] | None = None,
    conservative_user_mode: bool = False,
    force_compact: bool = False,
    dry_run: bool | None = None,
) -> dict[str, Any]:
    """Unified transactional L1 optimization pipeline for MEMORY.md and USER.md.

    Escalation ladder (runs when usage > OFFLOAD_THRESHOLD or force_compact=True):
      1. L1 self-dedup (exact + structured claim) & high-confidence supersession
      2. Non-essential offload to L2 (with L2 recall dedup + Jev gate)
      3. Least-essential soft fallback (if still > OFFLOAD_TARGET)
      4. Critical-pressure Jev-veto fallback (if still > CRITICAL_PRESSURE_THRESHOLD)
      5. Protected-value-safe L1→L2 pointer compaction (if still > OFFLOAD_TARGET
         or force_compact=True)

    Returns a structured summary dict; never calls sys.exit().
    """
    is_dry = memory_heuristics.is_dry_run() if dry_run is None else dry_run
    label = file_path.name

    # 1. Check Hindsight health
    if not hindsight_health_check():
        print(f"WARN: Hindsight not healthy — skipping {label} optimization cycle.")
        return {"status": "unhealthy", "file": label}

    # 2. Read local L1 file (single read + parse)
    entries = read_memory_file(file_path)
    if not entries or capacity <= 0:
        return {"status": "empty", "file": label}

    # 3. Check capacity (decoded chars, not bytes)
    used_before = sum(len(e) for e in entries)
    usage_pct = used_before / capacity
    if not force_compact and usage_pct <= OFFLOAD_THRESHOLD:
        return {"status": "under_threshold", "file": label, "used": used_before, "capacity": capacity}

    # 3b. Tier 1: L1 self-dedup & supersession before classifying/offloading.
    entries, l1_deduped = _dedup_l1_entries(entries, dry_run=is_dry, default_tags=default_tags)
    used_after_dedup = sum(len(e) for e in entries)
    if not force_compact and l1_deduped and (used_after_dedup / capacity) <= OFFLOAD_THRESHOLD:
        if not is_dry:
            rewrite_memory_file(entries, path=file_path)
        _report_offload_results(
            l1_deduped, [], entries, entries, capacity, is_dry, compacted=[], label=label
        )
        return {
            "status": "ok", "file": label, "deduped": len(l1_deduped),
            "offloaded": 0, "compacted": 0, "failed": 0,
            "used_before": used_before, "used_after": used_after_dedup, "capacity": capacity,
        }

    # 4. Classify entries ONCE (shared across normal offload, fallback, and compaction).
    decisions = memory_heuristics.classify_importance_detailed(entries)
    if conservative_user_mode:
        decisions = _user_mode_decisions(decisions)
    _warn_hard_keep_budget(entries, decisions, capacity)
    essential, offloadable, vetoed_indices = _classify_with_vetoes(entries, decisions=decisions)

    # 5a. Transactional offload of non-essential entries (with L2 recall dedup)
    entries_to_keep = list(essential)
    safe_to_remove: list[str] = []
    failed: list[str] = []

    for entry in offloadable:
        tags = get_tags(entry, default_tags)
        if _offload_entry(entry, tags, dry_run=is_dry):
            safe_to_remove.append(entry)
            if is_dry:
                print(f"DRY RUN: would remove entry from {label} (already present or retained in L2)")
                print("  Rule: OFFLOAD_SAFE_TO_REMOVE")
                print(f"  Entry: {entry[:80]}")
            else:
                memory_heuristics.audit_log(
                    operation="offload",
                    memory_id=_stable_document_id(entry),
                    rule="OFFLOAD_SAFE_TO_REMOVE",
                    confidence="high",
                    reason=f"offloadable {label} entry retained or present in L2",
                )
        else:
            failed.append(entry)
            entries_to_keep.append(entry)  # never lose data
            if is_dry:
                print(f"DRY RUN: would keep entry in {label} (L2 retain failed)")
                print("  Rule: OFFLOAD_RETAIN_FAILED")
                print(f"  Entry: {entry[:80]}")

    # 5b. Least-essential soft fallback (skipped in conservative USER.md mode so
    #     durable preferences stay in L1 and get compacted rather than evicted).
    if not conservative_user_mode:
        _least_essential_fallback(
            entries, entries_to_keep, safe_to_remove, capacity, is_dry,
            decisions=decisions, default_tags=default_tags,
        )

    # 5c. Critical-pressure Jev-veto fallback (> CRITICAL_PRESSURE_THRESHOLD)
    _vetoed_fallback(
        entries, entries_to_keep, safe_to_remove, vetoed_indices, capacity, is_dry,
        default_tags=default_tags,
    )

    # 5d. Protected-value-safe L1→L2 pointer compaction
    compacted = _compact_hard_kept_entries(
        entries_to_keep, capacity, is_dry,
        decisions=decisions, entries=entries, default_tags=default_tags,
        force_compact=force_compact, skip_active_pins=conservative_user_mode,
    )

    total_removed = l1_deduped + safe_to_remove
    if not (total_removed or compacted):
        if usage_pct > OFFLOAD_THRESHOLD:
            print(
                f"WARN: {label} at {usage_pct:.0%}; no offloadable, soft-essential, "
                f"or compactable entries could be freed."
            )
        return {
            "status": "no_progress", "file": label, "deduped": 0,
            "offloaded": 0, "compacted": 0, "failed": len(failed),
            "used_before": used_before, "used_after": used_before, "capacity": capacity,
        }

    # 6. Atomic rewrite with backup (never on dry-run)
    if (total_removed or compacted) and not is_dry:
        rewrite_memory_file(entries_to_keep, path=file_path)

    used_after = sum(len(e) for e in entries_to_keep)
    # 7. Report
    _report_offload_results(
        total_removed, failed, essential, entries_to_keep, capacity, is_dry,
        compacted=compacted, label=label,
    )
    return {
        "status": "ok", "file": label, "deduped": len(l1_deduped),
        "offloaded": len(safe_to_remove), "compacted": len(compacted),
        "failed": len(failed), "used_before": used_before,
        "used_after": used_after, "capacity": capacity,
    }


def _do_offload(force_compact: bool = False):
    """Optimize MEMORY.md via the unified L1 optimization ladder."""
    return optimize_l1_file(MEMORY_FILE, CAPACITY_MAX, force_compact=force_compact)


def offload_user_file(force_compact: bool = False):
    """Optimize USER.md under its own advisory lock via the unified L1 ladder."""
    user_lock = USER_FILE.with_suffix(".lock")
    with FileLock(user_lock):
        return optimize_l1_file(
            USER_FILE,
            USER_CAPACITY_MAX,
            default_tags=["user-profile", "offloaded"],
            conservative_user_mode=True,
            force_compact=force_compact,
        )


def main(target: str = "all", force_compact: bool = False):
    """Optimize L1 memory files (MEMORY.md and USER.md) against Hindsight L2.

    Safety invariant (v3.0 spec section 12):
        An entry may be removed or compacted from L1 only after it is confirmed
        to exist in L2 or is successfully retained there. Failed entries are
        ALWAYS kept intact.

    Advisory file locks prevent concurrent execution by the 30-min offload cron
    and the daily optimization job.
    """
    results: dict[str, Any] = {}
    if target in ("all", "memory"):
        with FileLock(LOCK_FILE):
            results["memory"] = _do_offload(force_compact=force_compact)
    if target in ("all", "user") and USER_FILE.exists():
        results["user"] = offload_user_file(force_compact=force_compact)
    return results


def _report_offload_results(
    safe_to_remove, failed, essential, kept, capacity, dry_run=False,
    compacted=None, label: str = "MEMORY.md",
):
    """Print offload summary if anything happened."""
    compacted = compacted or []
    if not (safe_to_remove or failed or compacted):
        return
    new_used = sum(len(e) for e in kept)
    new_pct = new_used / capacity if capacity > 0 else 0.0
    kept_essential = max(0, len(kept) - len(failed))
    mode = "rule-based, DRY RUN" if dry_run else "rule-based"
    compact_note = f", {len(compacted)} compacted to L2 pointers" if compacted else ""
    print(
        f"Memory offload [{label}] ({mode}): "
        f"{len(safe_to_remove)} entries moved to Hindsight{compact_note}, "
        f"{len(failed)} failed (kept locally). "
        f"Local: {new_used}/{capacity} ({new_pct:.0%}). "
        f"{kept_essential} essential + {len(failed)} failed entries kept."
    )


def _cli():
    """Command-line entry point for manual or cron invocation."""
    parser = argparse.ArgumentParser(
        description="Optimize L1 memory (MEMORY.md & USER.md): dedup, offload to L2, compact pointers."
    )
    parser.add_argument(
        "--target", choices=("all", "memory", "user"), default="all",
        help="Which L1 file(s) to optimize (default: all).",
    )
    parser.add_argument(
        "--compact", action="store_true",
        help="Proactively compact verbose L1 entries into L2 pointers even below threshold.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview proposed dedup, offload, and compaction actions without mutating L1 or L2.",
    )
    args = parser.parse_args()
    if args.dry_run:
        os.environ["MEMORY_HEURISTICS_DRY_RUN"] = "1"
    main(target=args.target, force_compact=args.compact)


if __name__ == "__main__":
    _cli()
