"""Tests for agent-memory-optimization scripts (v3.0 — rule-based heuristics).

Covers:
  - Memory offload helpers (tags, stable document ID, classification)
  - Offload data-loss prevention (v2.2.1 P0): partial success, all-fail,
    all-success, dedup, retain exception — transactional safety
  - Atomic writes and backup
  - Retain tags and document_id
  - Daily memory optimization: flag fingerprint, walk_tree, HTML escaping
  - Safe memory invalidation fact_type checking (v2.2.1)
  - Destructive flag: rule-based resolver (v3.0)
  - Memory records: structured records, candidate generation, recency (v2.3)
  - Privacy / PII redaction (v2.4)
  - Audit log (v2.4)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

# Ensure scripts directory is in sys.path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import daily_memory_optimization
import memory_heuristics
import memory_offload
import memory_records

# ============================================================================
# Memory Offload: helper functions
# ============================================================================

class TestMemoryOffloadHelpers:
    def test_get_tags_known_prefix(self):
        assert memory_offload.get_tags("IrisBot: Linux 6.8 specs") == ["environment", "infra"]
        assert memory_offload.get_tags("Hindsight: localhost:8888") == ["hindsight", "infra"]

    def test_get_tags_unknown(self):
        assert memory_offload.get_tags("Unknown entry") == ["offloaded", "memory-management"]

    def test_classify_entries_fallback(self):
        entries = ["IrisBot: Linux 6.8 specs", "Random fact to offload"]
        essential, offloadable = memory_offload.classify_entries(entries)
        assert len(essential) == 1
        assert len(offloadable) == 1
        assert "IrisBot" in essential[0]
        assert "Random fact" in offloadable[0]


# ============================================================================
# v3.7 — Least-essential fallback
# ============================================================================

def _decision(index, disposition, score, rules):
    return memory_heuristics.ImportanceDecision(
        index=index, disposition=disposition, score=score,
        matched_rules=rules, reason="test")


class TestLeastEssentialFallback:
    def _patch_detailed(self, decisions):
        return patch.object(
            memory_offload.memory_heuristics, "classify_importance_detailed",
            return_value=decisions)

    def test_candidates_exclude_hard_keeps(self):
        entries = ["EAT DB: hard kept prefix", "Pinned entry [pin]",
                   "soft essential one", "soft essential two"]
        decisions = [
            _decision(0, "essential", 100, ("RULE_ESSENTIAL_PREFIX",)),
            _decision(1, "essential", 100, ("RULE_EXPLICIT_PIN",)),
            _decision(2, "essential", 5, ("RULE_WEIGHTED",)),
            _decision(3, "essential", 8, ("RULE_JEV_IMPORTANCE",)),
        ]
        with self._patch_detailed(decisions):
            cands = memory_offload.least_essential_candidates(entries)
        assert [i for i, _ in cands] == [2, 3]  # hard keeps excluded, score asc

    def test_candidates_quarantined_and_offloadable_excluded(self):
        entries = ["secret-like content", "offloadable entry", "soft essential"]
        decisions = [
            _decision(0, "quarantined", 0, ("RULE_QUARANTINE",)),
            _decision(1, "offloadable", -100, ("RULE_TAG",)),
            _decision(2, "essential", 4, ("RULE_WEIGHTED",)),
        ]
        with self._patch_detailed(decisions):
            cands = memory_offload.least_essential_candidates(entries)
        assert [i for i, _ in cands] == [2]

    def test_candidates_longest_first_on_score_tie(self):
        entries = ["short soft", "a much longer soft essential entry that scores the same"]
        decisions = [
            _decision(0, "essential", 5, ("RULE_WEIGHTED",)),
            _decision(1, "essential", 5, ("RULE_WEIGHTED",)),
        ]
        with self._patch_detailed(decisions):
            cands = memory_offload.least_essential_candidates(entries)
        assert [i for i, _ in cands] == [1, 0]  # longest first frees most capacity

    def test_fallback_moves_soft_entries_until_target(self):
        entries = ["hard [pin]", "soft one", "soft two"]
        decisions = [
            _decision(0, "essential", 100, ("RULE_EXPLICIT_PIN",)),
            _decision(1, "essential", 5, ("RULE_WEIGHTED",)),
            _decision(2, "essential", 9, ("RULE_WEIGHTED",)),
        ]
        kept = list(entries)
        safe = []
        with self._patch_detailed(decisions), \
             patch.object(memory_offload, "_offload_entry", return_value=True):
            moved = memory_offload._least_essential_fallback(
                entries, kept, safe, capacity=30, dry_run=True)
        assert moved == ["soft one"]          # least essential moved first
        assert "soft one" not in kept
        assert "hard [pin]" in kept and "soft two" in kept
        assert safe == ["soft one"]

    def test_fallback_keeps_entry_on_failed_retain(self):
        entries = ["soft one", "soft two"]
        decisions = [
            _decision(0, "essential", 5, ("RULE_WEIGHTED",)),
            _decision(1, "essential", 9, ("RULE_WEIGHTED",)),
        ]
        kept = list(entries)
        safe = []
        with self._patch_detailed(decisions), \
             patch.object(memory_offload, "_offload_entry", return_value=False):
            moved = memory_offload._least_essential_fallback(
                entries, kept, safe, capacity=100, dry_run=True)
        assert moved == []
        assert kept == entries                # nothing lost on retain failure
        assert safe == []

    def test_fallback_noop_when_under_target(self):
        entries = ["soft one"]
        decisions = [_decision(0, "essential", 5, ("RULE_WEIGHTED",))]
        kept = list(entries)
        safe = []
        with self._patch_detailed(decisions), \
             patch.object(memory_offload, "_offload_entry", return_value=True) as off:
            moved = memory_offload._least_essential_fallback(
                entries, kept, safe, capacity=1000, dry_run=True)
        assert moved == []
        off.assert_not_called()
        assert kept == entries

    def test_stable_document_id_deterministic(self):
        """Same content should always produce the same document_id."""
        id1 = memory_offload._stable_document_id("User prefers Python")
        id2 = memory_offload._stable_document_id("User prefers Python")
        assert id1 == id2

    def test_stable_document_id_different_content(self):
        id1 = memory_offload._stable_document_id("User prefers Python")
        id2 = memory_offload._stable_document_id("User prefers Java")
        assert id1 != id2

    def test_stable_document_id_normalizes_whitespace(self):
        """Whitespace differences should not change the document_id."""
        id1 = memory_offload._stable_document_id("User   prefers   Python")
        id2 = memory_offload._stable_document_id("User prefers Python")
        assert id1 == id2

    def test_stable_document_id_has_namespace(self):
        """document_id should have the l1-offload namespace prefix."""
        doc_id = memory_offload._stable_document_id("test content")
        assert doc_id.startswith("l1-offload:")


# ============================================================================
# Memory Offload: data-loss prevention (v2.2.1 P0, v3.0 transactional)
# ============================================================================

class TestOffloadDataLossPrevention:
    """Tests that failed offloads NEVER result in local memory loss."""

    def test_partial_success_keeps_failed_entries(self):
        """Mixed success: 1 succeeds, 4 fail — all 4 failed must be kept locally."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            entries = []
            for i in range(5):
                entries.append(f"IrisBot: essential entry {i} with enough text to fill capacity here")
            for i in range(5):
                entries.append(f"Offloadable entry {i} with some text content here for testing")
            content = "".join(f"{e}\n§\n" for e in entries)
            mem_file.write_text(content)

            with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
                 patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
                 patch.object(memory_offload, "BACKUP_DIR", Path(tmpdir) / ".backups"), \
                 patch.object(memory_offload, "CAPACITY_MAX", 100), \
                 patch.object(memory_offload, "hindsight_health_check", return_value=True), \
                 patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
                 patch.object(memory_offload, "hindsight_retain") as mock_retain:

                # Entry 0 succeeds, entries 1-4 fail
                results = [True, False, False, False, False]
                mock_retain.side_effect = results

                with patch.object(memory_offload, "sys") as mock_sys:
                    mock_sys.exit = lambda code=0: None
                    memory_offload._do_offload()

                result = mem_file.read_text()

                # Essential entries must be present
                for i in range(5):
                    assert f"essential entry {i}" in result

                # Failed entries MUST be present (not lost!)
                for i in range(1, 5):
                    assert f"Offloadable entry {i}" in result

                # Successfully offloaded entry should NOT be present
                assert "Offloadable entry 0" not in result

    def test_all_fail_keeps_everything(self):
        """When all retains fail, no entries should be removed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            entries = [
                "IrisBot: essential entry 0 with enough text to fill capacity",
                "Offloadable entry that will fail to offload",
            ]
            content = "".join(f"{e}\n§\n" for e in entries)
            mem_file.write_text(content)

            with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
                 patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
                 patch.object(memory_offload, "BACKUP_DIR", Path(tmpdir) / ".backups"), \
                 patch.object(memory_offload, "CAPACITY_MAX", 50), \
                 patch.object(memory_offload, "hindsight_health_check", return_value=True), \
                 patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
                 patch.object(memory_offload, "hindsight_retain", return_value=False):

                with patch.object(memory_offload, "sys") as mock_sys:
                    mock_sys.exit = lambda code=0: None
                    memory_offload._do_offload()

                result = mem_file.read_text()
                # Both entries must still be present
                assert "essential entry 0" in result
                assert "Offloadable entry" in result

    def test_all_success_removes_offloadable(self):
        """When all retains succeed, only essential entries remain."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            entries = [
                "IrisBot: essential entry 0 with enough text",
                "Offloadable entry to be removed",
            ]
            content = "".join(f"{e}\n§\n" for e in entries)
            mem_file.write_text(content)

            with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
                 patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
                 patch.object(memory_offload, "BACKUP_DIR", Path(tmpdir) / ".backups"), \
                 patch.object(memory_offload, "CAPACITY_MAX", 50), \
                 patch.object(memory_offload, "hindsight_health_check", return_value=True), \
                 patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
                 patch.object(memory_offload, "hindsight_retain", return_value=True):

                with patch.object(memory_offload, "sys") as mock_sys:
                    mock_sys.exit = lambda code=0: None
                    memory_offload._do_offload()

                result = mem_file.read_text()
                assert "essential entry 0" in result
                assert "Offloadable entry" not in result

    def test_dedup_already_exists_counts_as_offloaded(self):
        """When recall check says entry is already in Hindsight, it's safe to remove."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            entries = [
                "IrisBot: essential entry 0 with enough text",
                "Offloadable entry already in Hindsight",
            ]
            content = "".join(f"{e}\n§\n" for e in entries)
            mem_file.write_text(content)

            with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
                 patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
                 patch.object(memory_offload, "BACKUP_DIR", Path(tmpdir) / ".backups"), \
                 patch.object(memory_offload, "CAPACITY_MAX", 50), \
                 patch.object(memory_offload, "hindsight_health_check", return_value=True), \
                 patch.object(memory_offload, "hindsight_recall_check", return_value=True), \
                 patch.object(memory_offload, "hindsight_retain") as mock_retain:

                mock_retain.return_value = True  # shouldn't be called

                with patch.object(memory_offload, "sys") as mock_sys:
                    mock_sys.exit = lambda code=0: None
                    memory_offload._do_offload()

                result = mem_file.read_text()
                assert "essential entry 0" in result
                assert "Offloadable entry" not in result
                # retain should NOT have been called (dedup said already there)
                mock_retain.assert_not_called()

    def test_retain_exception_keeps_entry(self):
        """When retain raises an exception, the entry must be kept locally."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            entries = [
                "IrisBot: essential entry 0 with enough text",
                "Offloadable entry that will throw",
            ]
            content = "".join(f"{e}\n§\n" for e in entries)
            mem_file.write_text(content)

            with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
                 patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
                 patch.object(memory_offload, "BACKUP_DIR", Path(tmpdir) / ".backups"), \
                 patch.object(memory_offload, "CAPACITY_MAX", 50), \
                 patch.object(memory_offload, "hindsight_health_check", return_value=True), \
                 patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
                 patch.object(memory_offload, "hindsight_retain", side_effect=Exception("network error")):

                with patch.object(memory_offload, "sys") as mock_sys:
                    mock_sys.exit = lambda code=0: None
                    memory_offload._do_offload()

                result = mem_file.read_text()
                assert "Offloadable entry" in result  # kept because retain failed


# ============================================================================
# Memory Offload: atomic writes and backup (v2.2.1)
# ============================================================================

class TestAtomicWrites:
    def test_atomic_write_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.txt"
            memory_offload.atomic_write_text(path, "hello world")
            assert path.read_text() == "hello world"

    def test_atomic_write_overwrites(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.txt"
            path.write_text("old content")
            memory_offload.atomic_write_text(path, "new content")
            assert path.read_text() == "new content"

    def test_atomic_write_no_temp_left(self):
        """No temp files should be left after successful write."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.txt"
            memory_offload.atomic_write_text(path, "content")
            temps = [f for f in Path(tmpdir).iterdir() if f.name.startswith(".test_")]
            assert len(temps) == 0

    def test_backup_created_before_rewrite(self):
        """rewrite_memory_file should create a backup before overwriting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_file = Path(tmpdir) / "MEMORY.md"
            backup_dir = Path(tmpdir) / ".backups"
            mem_file.write_text("original content")

            with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
                 patch.object(memory_offload, "BACKUP_DIR", backup_dir):
                memory_offload.rewrite_memory_file(["new entry"])

                backups = list(backup_dir.glob("MEMORY_*"))
                assert len(backups) == 1
                assert backups[0].read_text() == "original content"
                assert mem_file.read_text() == "new entry\n§\n"


# ============================================================================
# Memory Offload: retain now sends tags (v2.2.1)
# ============================================================================

class TestRetainTags:
    def test_retain_includes_tags_and_document_id(self):
        """hindsight_retain should include tags and document_id in the request body."""
        captured_body = {}

        class MockResp:
            def read(self):
                return json.dumps({"success": True, "usage": {"total_tokens": 100}}).encode()

        class MockUrp:
            def __enter__(self):
                return MockResp()

            def __exit__(self, *args):
                pass

        def mock_urlopen(req, timeout):
            captured_body["data"] = json.loads(req.data.decode())
            return MockUrp()

        with patch.object(memory_offload.urllib.request, "urlopen", mock_urlopen):
            result = memory_offload.hindsight_retain("test content", ["tag1", "tag2"])

        assert result is True
        body = captured_body["data"]
        assert "items" in body
        item = body["items"][0]
        assert item["content"] == "test content"
        assert item["tags"] == ["tag1", "tag2"]
        assert item["context"] == "L1 memory offload"
        assert "document_id" in item
        assert item["document_id"].startswith("l1-offload:")


# ============================================================================
# Daily Memory Optimization: helpers
# ============================================================================

class TestDailyMemoryOptimization:
    def test_flag_fingerprint(self):
        fp1 = daily_memory_optimization.flag_fingerprint(["fact A", "fact B"])
        fp2 = daily_memory_optimization.flag_fingerprint(["fact B", "fact A"])
        assert fp1 == fp2

    def test_walk_tree(self):
        tree = [
            {"name": "root1", "children": [{"name": "child1"}]},
            {"name": "root2"},
        ]
        nodes = list(daily_memory_optimization.walk_tree(tree))
        names = [n["name"] for n in nodes]
        assert names == ["root1", "child1", "root2"]

    def test_issue_dataclass(self):
        """Issue dataclass should have code, severity, message, context."""
        issue = daily_memory_optimization.Issue(
            code="L2_FAILED_OPERATIONS_INCREASED",
            severity="warning",
            message="Hindsight failed operations increased",
            context={"current": 15, "previous": 10},
        )
        assert issue.code == "L2_FAILED_OPERATIONS_INCREASED"
        assert issue.severity == "warning"
        rendered = daily_memory_optimization.render_issue(issue)
        assert "Hindsight failed operations increased" in rendered
        assert "current=15" in rendered

    def test_rule_remediations_allowlist(self):
        """RULE_REMEDIATIONS should contain the spec-defined allowlist (v3.4 expanded)."""
        expected_keys = {
            "L2_CONSOLIDATION_PENDING",
            "L1_CAPACITY_EXCEEDED",
            "SMOKE_TEST_EXPIRED",
            "META_MEMORY_FOUND",
            "EXACT_DUPLICATE",
            "STRONG_DUPLICATE",
            "STATE_CHANGE_HIGH_CONFIDENCE",
            # v3.4: post-action info issues — mark_resolved
            "SMOKE_TEST_CLEANUP",
            "META_MEMORY_CLEANUP",
            "POSSIBLE_DUPLICATE_REPORT",
            "L3_LINT_REPORT",
            # v3.4: KP staleness — trigger_consolidation
            "KP_PAGES_STALE",
            # v3.4: USER.md near capacity — prune_user_md
            "L1_USER_NEAR_CAPACITY",
        }
        assert set(daily_memory_optimization.RULE_REMEDIATIONS.keys()) == expected_keys


# ============================================================================
# Daily Memory Optimization: Telegram HTML escaping (v2.2.1)
# ============================================================================

class TestTelegramHtmlEscaping:
    def test_escape_html_basic(self):
        assert daily_memory_optimization._escape_html("hello world") == "hello world"

    def test_escape_html_special_chars(self):
        """Raw <, >, & must be escaped to prevent Telegram parse errors."""
        assert daily_memory_optimization._escape_html("a < b & c > d") == "a &lt; b &amp; c &gt; d"

    def test_escape_html_script_tag(self):
        """Prompt-injected content in memory text must be neutralized."""
        result = daily_memory_optimization._escape_html("<script>alert('xss')</script>")
        assert "<script>" not in result
        assert "&lt;script&gt;" in result


# ============================================================================
# Daily Memory Optimization: safe memory invalidation (v2.2.1)
# ============================================================================

class TestSafeMemoryInvalidation:
    def test_invalidate_world_fact_directly(self):
        """world/experience facts can be invalidated directly."""
        with patch.object(daily_memory_optimization, "_get_memory", return_value={"fact_type": "world"}), \
             patch.object(daily_memory_optimization, "_patch_invalidate", return_value=True) as mock_patch:
            result = daily_memory_optimization.invalidate_memory("mem-123", "stale")
            assert result is True
            mock_patch.assert_called_once_with("mem-123", "stale")

    def test_invalidate_experience_fact_directly(self):
        with patch.object(daily_memory_optimization, "_get_memory", return_value={"fact_type": "experience"}), \
             patch.object(daily_memory_optimization, "_patch_invalidate", return_value=True) as mock_patch:
            result = daily_memory_optimization.invalidate_memory("mem-456", "duplicate")
            assert result is True
            mock_patch.assert_called_once_with("mem-456", "duplicate")

    def test_invalidate_observation_finds_sources(self):
        """Observations can't be PATCHed directly — find and invalidate source memories."""
        observation = {
            "fact_type": "observation",
            "source_memory_ids": ["src-1", "src-2"],
        }
        with patch.object(daily_memory_optimization, "_get_memory", return_value=observation), \
             patch.object(daily_memory_optimization, "_patch_invalidate", return_value=True) as mock_patch:
            result = daily_memory_optimization.invalidate_memory("obs-789", "stale_observation")
            assert result is True
            assert mock_patch.call_count == 2
            mock_patch.assert_any_call("src-1", "stale_observation")
            mock_patch.assert_any_call("src-2", "stale_observation")

    def test_invalidate_observation_no_sources_returns_false(self):
        """Observation with no source_memory_ids can't be safely invalidated."""
        observation = {
            "fact_type": "observation",
            "source_memory_ids": [],
        }
        with patch.object(daily_memory_optimization, "_get_memory", return_value=observation), \
             patch.object(daily_memory_optimization, "_patch_invalidate") as mock_patch:
            result = daily_memory_optimization.invalidate_memory("obs-000", "stale")
            assert result is False
            mock_patch.assert_not_called()

    def test_invalidate_unknown_fact_type_returns_false(self):
        """Unknown fact types should not be touched."""
        with patch.object(daily_memory_optimization, "_get_memory", return_value={"fact_type": "unknown_type"}), \
             patch.object(daily_memory_optimization, "_patch_invalidate") as mock_patch:
            result = daily_memory_optimization.invalidate_memory("mem-???")
            assert result is False
            mock_patch.assert_not_called()

    def test_invalidate_memory_fetch_failure_returns_false(self):
        """If the GET /memories/{id} fails, don't attempt invalidation."""
        with patch.object(daily_memory_optimization, "_get_memory", return_value=None), \
             patch.object(daily_memory_optimization, "_patch_invalidate") as mock_patch:
            result = daily_memory_optimization.invalidate_memory("mem-fail")
            assert result is False
            mock_patch.assert_not_called()


# ============================================================================
# Daily Memory Optimization: --allow-destructive flag (v3.0 — rule-based)
# ============================================================================

class TestDestructiveFlag:
    def test_destructive_disabled_by_default(self):
        """ALLOW_DESTRUCTIVE should be False by default."""
        assert daily_memory_optimization.ALLOW_DESTRUCTIVE is False

    def test_rule_resolver_skips_invalidate_without_flag(self):
        """When ALLOW_DESTRUCTIVE is False, invalidate actions return None (unresolved)."""
        issue = daily_memory_optimization.Issue(
            code="EXACT_DUPLICATE",
            severity="info",
            message="exact duplicate found",
            context={"memory_id": "mem-123"},
        )
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", False), \
             patch.object(daily_memory_optimization, "invalidate_memory") as mock_invalidate:

            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])

            assert len(unresolved) == 1
            assert len(resolved) == 0
            mock_invalidate.assert_not_called()

    def test_rule_resolver_allows_consolidate_without_flag(self):
        """Consolidation (non-destructive) should always be allowed."""
        issue = daily_memory_optimization.Issue(
            code="L2_CONSOLIDATION_PENDING",
            severity="info",
            message="consolidation pending",
        )
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", False), \
             patch.object(daily_memory_optimization, "http", return_value=(200, {"ok": True})):

            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])

            assert len(resolved) == 1
            assert len(unresolved) == 0

    def test_rule_resolver_unknown_code_unresolved(self):
        """Issues with codes not in the allowlist must remain unresolved."""
        issue = daily_memory_optimization.Issue(
            code="UNKNOWN_PROBLEM",
            severity="warning",
            message="something we don't know how to fix",
        )
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(unresolved) == 1
        assert len(resolved) == 0


# ============================================================================
# Daily Memory Optimization: v3.4 expanded remediation allowlist
# ============================================================================

class TestV34RemediationActions:
    """Tests for v3.4 mark_resolved, KP consolidation, and USER.md prune."""

    def test_mark_resolved_for_smoke_test_cleanup(self):
        """SMOKE_TEST_CLEANUP should be resolved (work already done)."""
        issue = daily_memory_optimization.Issue(
            code="SMOKE_TEST_CLEANUP", severity="info",
            message="Self-pollution cleanup: 1 old smoke-test memories invalidated",
        )
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1
        assert len(unresolved) == 0
        assert "resolved" in resolved[0]

    def test_mark_resolved_for_meta_memory_cleanup(self):
        """META_MEMORY_CLEANUP should be resolved (work already done)."""
        issue = daily_memory_optimization.Issue(
            code="META_MEMORY_CLEANUP", severity="info",
            message="Self-pollution cleanup: 2 meta-memories invalidated",
        )
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1
        assert len(unresolved) == 0

    def test_mark_resolved_for_possible_duplicate_report(self):
        """POSSIBLE_DUPLICATE_REPORT should be resolved (report-only, no action)."""
        issue = daily_memory_optimization.Issue(
            code="POSSIBLE_DUPLICATE_REPORT", severity="info",
            message="Heuristic dedup: 3 possible (report-only) duplicate groups found",
        )
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1
        assert len(unresolved) == 0

    def test_mark_resolved_for_l3_lint_report(self):
        """L3_LINT_REPORT should be resolved (lint already ran)."""
        issue = daily_memory_optimization.Issue(
            code="L3_LINT_REPORT", severity="warning",
            message="L3 lint pass: 61 of 136 active pages stale — 0 errors, 208 warnings",
            context={"error_count": 0, "warning_count": 208, "info_count": 74, "pages_scanned": 134},
        )
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1
        assert len(unresolved) == 0

    def test_kp_pages_stale_triggers_consolidation(self):
        """KP_PAGES_STALE should trigger consolidation (non-destructive)."""
        issue = daily_memory_optimization.Issue(
            code="KP_PAGES_STALE", severity="warning",
            message="Knowledge Pages: 1/1 pages stale",
        )
        with patch.object(daily_memory_optimization, "http", return_value=(200, {"ok": True})):
            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1
        assert len(unresolved) == 0
        assert "consolidation" in resolved[0].lower()

    def test_user_near_capacity_prune_without_flag(self):
        """L1_USER_NEAR_CAPACITY prune requires --allow-destructive."""
        issue = daily_memory_optimization.Issue(
            code="L1_USER_NEAR_CAPACITY", severity="warning",
            message="USER.md at 1332/1375 chars (96%)",
            context={"file": "/tmp/USER.md", "chars": 1332, "cap": 1375},
        )
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", False):
            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(unresolved) == 1
        assert len(resolved) == 0

    def test_user_near_capacity_prune_all_essential(self):
        """When all USER.md entries are durable preferences, prune returns None."""
        issue = daily_memory_optimization.Issue(
            code="L1_USER_NEAR_CAPACITY", severity="warning",
            message="USER.md at 1332/1375 chars (96%)",
            context={"file": "/tmp/USER.md", "chars": 1332, "cap": 1375},
        )
        # Durable preference entry — doesn't match any offload pattern
        durable_entry = "David's honesty rules: never fabricate; if no info, say 'Info not available'."
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", True), \
             patch.object(daily_memory_optimization, "USER_FILE") as mock_user_file:
            mock_user_file.exists.return_value = True
            mock_user_file.read_text.return_value = durable_entry
            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(unresolved) == 1
        assert len(resolved) == 0
        assert "durable preferences" in unresolved[0].message

    def test_user_near_capacity_prune_success(self):
        """Successful USER.md prune offloads entries and rewrites file."""
        issue = daily_memory_optimization.Issue(
            code="L1_USER_NEAR_CAPACITY", severity="warning",
            message="USER.md at 1332/1375 chars (96%)",
            context={"file": "/tmp/USER.md", "chars": 1332, "cap": 1375},
        )
        # One durable preference (kept) + one offloadable (matches "completed task" pattern)
        durable = "David's honesty rules: never fabricate."
        offloadable = "Old completed task that was resolved on 2026-08-01"
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", True), \
             patch.object(daily_memory_optimization, "USER_FILE") as mock_user_file, \
             patch.object(daily_memory_optimization.memory_offload, "hindsight_recall_check",
                          return_value=False), \
             patch.object(daily_memory_optimization.memory_offload, "hindsight_retain",
                          return_value=True), \
             patch.object(daily_memory_optimization, "_atomic_write_text") as mock_write:
            mock_user_file.exists.return_value = True
            mock_user_file.read_text.return_value = f"{durable}\n§\n{offloadable}"
            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1
        assert len(unresolved) == 0
        assert "offloaded" in resolved[0]
        mock_write.assert_called_once()

    def test_all_v34_info_issues_silent_on_success(self):
        """When all issues are v3.4-resolvable, output should be silent (no Telegram)."""
        issues = [
            daily_memory_optimization.Issue(
                code="SMOKE_TEST_CLEANUP", severity="info",
                message="cleanup done", auto_resolvable=True),
            daily_memory_optimization.Issue(
                code="POSSIBLE_DUPLICATE_REPORT", severity="info",
                message="3 possible duplicates", auto_resolvable=True),
            daily_memory_optimization.Issue(
                code="L3_LINT_REPORT", severity="warning",
                message="lint done", auto_resolvable=True),
        ]
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules(issues)
        assert len(resolved) == 3
        assert len(unresolved) == 0


# ============================================================================
# Memory Records: structured records, candidate generation, recency (v2.3)
# ============================================================================

class TestMemoryRecord:
    def test_record_creation(self):
        mr = memory_records
        rec = mr.MemoryRecord(
            id="abc-123",
            content="David prefers concise responses",
            fact_type="world",
            date="2026-09-02T10:00:00+00:00",
        )
        assert rec.fact_type == "world"
        assert rec.is_curable is True
        assert rec.is_observation is False

    def test_record_timestamp_priority(self):
        """timestamp should prefer occurred_start > date > edited_at."""
        mr = memory_records
        rec = mr.MemoryRecord(
            id="abc",
            content="test",
            date="2026-09-02",
            occurred_start="2026-08-01",
        )
        assert rec.timestamp == "2026-08-01"

    def test_record_timestamp_fallback_to_date(self):
        mr = memory_records
        rec = mr.MemoryRecord(id="abc", content="test", date="2026-09-02")
        assert rec.timestamp == "2026-09-02"

    def test_record_timestamp_empty(self):
        mr = memory_records
        rec = mr.MemoryRecord(id="abc", content="test")
        assert rec.timestamp == ""

    def test_observation_not_curable(self):
        mr = memory_records
        rec = mr.MemoryRecord(id="abc", content="test", fact_type="observation")
        assert rec.is_curable is False
        assert rec.is_observation is True

    def test_to_llm_dict_truncates_content(self):
        mr = memory_records
        long_content = "x" * 500
        rec = mr.MemoryRecord(id="abcdef123456", content=long_content)
        d = rec.to_llm_dict()
        assert len(d["content"]) <= 200
        assert len(d["id"]) <= 12


class TestCrossChunkCandidates:
    def test_adjacent_pairs_generated(self):
        """Adjacent records should always be candidates (cross-chunk fix)."""
        mr = memory_records
        records = [
            mr.MemoryRecord(id=f"r{i}", content=f"fact number {i}") for i in range(35)
        ]
        candidates = mr.generate_candidate_pairs(records)
        adjacent = [(i, i + 1) for i in range(34)]
        for pair in adjacent:
            assert pair in candidates, f"Adjacent pair {pair} missing from candidates"

    def test_entity_overlap_generates_candidates(self):
        """Records sharing entities should be candidates."""
        mr = memory_records
        records = [
            mr.MemoryRecord(id="r0", content="Python is preferred", tags=["python"]),
            mr.MemoryRecord(id="r1", content="Java is also used", tags=["java"]),
            mr.MemoryRecord(id="r2", content="Python version updated", tags=["python"]),
        ]
        candidates = mr.generate_candidate_pairs(records)
        assert (0, 2) in candidates

    def test_no_candidates_with_no_overlap(self):
        """Completely unrelated records should only have adjacent pairs."""
        mr = memory_records
        records = [
            mr.MemoryRecord(id="r0", content="zzzzz unrelated"),
            mr.MemoryRecord(id="r1", content="yyyyy different"),
        ]
        candidates = mr.generate_candidate_pairs(records)
        assert (0, 1) in candidates


class TestDeterministicRecency:
    def test_recency_resolved_from_timestamps(self):
        """Newer memory should be identified from timestamps."""
        mr = memory_records
        older = mr.MemoryRecord(id="old", content="old fact", date="2026-01-01")
        newer = mr.MemoryRecord(id="new", content="new fact", date="2026-09-01")
        result_newer, result_older = mr.resolve_recency((older, newer))
        assert result_newer.id == "new"
        assert result_older.id == "old"

    def test_recency_missing_timestamps_returns_none(self):
        """Missing timestamps should return (None, None) — flag for human."""
        mr = memory_records
        a = mr.MemoryRecord(id="a", content="fact a")
        b = mr.MemoryRecord(id="b", content="fact b")
        result_newer, result_older = mr.resolve_recency((a, b))
        assert result_newer is None
        assert result_older is None

    def test_recency_equal_timestamps_returns_none(self):
        """Equal timestamps should return (None, None) — ambiguous."""
        mr = memory_records
        a = mr.MemoryRecord(id="a", content="fact a", date="2026-09-01")
        b = mr.MemoryRecord(id="b", content="fact b", date="2026-09-01")
        result_newer, result_older = mr.resolve_recency((a, b))
        assert result_newer is None
        assert result_older is None

    def test_recency_order_independent(self):
        """Recency resolution should work regardless of pair order."""
        mr = memory_records
        older = mr.MemoryRecord(id="old", content="old", date="2026-01-01")
        newer = mr.MemoryRecord(id="new", content="new", date="2026-09-01")
        n1, o1 = mr.resolve_recency((older, newer))
        n2, o2 = mr.resolve_recency((newer, older))
        assert n1.id == n2.id == "new"
        assert o1.id == o2.id == "old"


# ============================================================================
# Privacy / PII redaction (v2.4)
# ============================================================================

class TestPIIRedaction:
    def test_redact_email(self):
        mr = memory_records
        result = mr.redact_pii("contact me at [EMAIL]")
        assert "[EMAIL]" not in result or result.count("[EMAIL]") == 1
        assert "[EMAIL]" in mr.redact_pii("email: [EMAIL]")

    def test_redact_api_key(self):
        mr = memory_records
        result = mr.redact_pii("the key is [API_KEY]")
        assert "[API_KEY]" in result

    def test_redact_ip(self):
        mr = memory_records
        result = mr.redact_pii("server at [IP]")
        assert "[IP]" in result

    def test_redact_multiple_types(self):
        mr = memory_records
        text = "Email: [EMAIL], IP: [IP], key: [API_KEY]"
        result = mr.redact_pii(text)
        assert "[EMAIL]" in result
        assert "[IP]" in result
        assert "[API_KEY]" in result

    def test_should_exclude_credential_tag(self):
        mr = memory_records
        rec = mr.MemoryRecord(id="x", content="some content", tags=["secret"])
        assert mr.should_exclude_from_judging(rec) is True

    def test_should_exclude_credential_content(self):
        mr = memory_records
        rec = mr.MemoryRecord(id="x", content="the password = hunter2")
        assert mr.should_exclude_from_judging(rec) is True

    def test_should_not_exclude_mention(self):
        mr = memory_records
        rec = mr.MemoryRecord(id="x", content="passwords should be hashed")
        assert mr.should_exclude_from_judging(rec) is False

    def test_prepare_for_judging_excludes_sensitive(self):
        mr = memory_records
        records = [
            mr.MemoryRecord(id="safe", content="safe content", tags=["env"]),
            mr.MemoryRecord(id="secret", content="secret stuff", tags=["credential"]),
        ]
        safe = mr.prepare_for_judging(records)
        assert len(safe) == 1
        assert safe[0]["id"] == "safe"[:12]


# ============================================================================
# Audit log (v2.4)
# ============================================================================

class TestAuditLog:
    def test_audit_entry_serialization(self):
        mr = memory_records
        entry = mr.AuditEntry(
            timestamp="2026-09-02T10:00:00",
            action="invalidate",
            memory_id="abc-123",
            reason="test reason",
        )
        jsonl = entry.to_jsonl()
        parsed = json.loads(jsonl)
        assert parsed["action"] == "invalidate"
        assert parsed["memory_id"] == "abc-123"
        assert parsed["reason"] == "test reason"

    def test_audit_log_write_and_read(self):
        mr = memory_records
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_file = Path(tmpdir) / "audit.jsonl"
            with patch.object(mr, "AUDIT_LOG_FILE", audit_file):
                entry = mr.AuditEntry(
                    timestamp="2026-09-02T10:00:00",
                    action="invalidate",
                    memory_id="test-123",
                    reason="duplicate",
                )
                mr.append_audit_log(entry)
                entries = mr.read_audit_log(limit=10)
                assert len(entries) == 1
                assert entries[0]["memory_id"] == "test-123"
                assert entries[0]["action"] == "invalidate"


# ============================================================================
# L3 stale-page lint trigger (v3.1)
# ============================================================================

class TestL3StalePageLintTrigger:
    """Acceptance criteria for the >=5-stale-pages lint trigger."""

    def _make_wiki(self, tmpdir, stale_count, mtime_days_ago=120,
                    updated_days_ago=None):
        """Create a wiki dir with `stale_count` stale pages + 2 fresh pages."""
        wiki = Path(tmpdir) / "kb"
        wiki.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for i in range(stale_count):
            p = wiki / f"stale{i}.md"
            if updated_days_ago is not None:
                ts = now - updated_days_ago * 86400
                d = time.strftime("%Y-%m-%d", time.localtime(ts))
                p.write_text(f"---\ntitle: Stale {i}\nupdated: {d}\n---\nbody\n")
            else:
                p.write_text(f"---\ntitle: Stale {i}\n---\nbody\n")
                os.utime(p, (now - mtime_days_ago * 86400, now - mtime_days_ago * 86400))
        for i in range(2):
            p = wiki / f"fresh{i}.md"
            p.write_text(f"---\ntitle: Fresh {i}\n---\nbody\n")
        return wiki

    def test_parse_frontmatter_updated_date_only(self):
        ts = daily_memory_optimization._parse_frontmatter_updated(
            "---\nupdated: 2026-01-15\n---\n")
        assert ts is not None
        assert time.strftime("%Y-%m-%d", time.localtime(ts)) == "2026-01-15"

    def test_parse_frontmatter_updated_datetime(self):
        ts = daily_memory_optimization._parse_frontmatter_updated(
            "---\nupdated: 2026-01-15T10:30:00\n---\n")
        assert ts is not None
        assert time.strftime("%Y-%m-%d", time.localtime(ts)) == "2026-01-15"

    def test_parse_frontmatter_updated_invalid(self):
        text = "---\nupdated: not-a-date\n---\n"
        assert daily_memory_optimization._parse_frontmatter_updated(text) is None
        assert daily_memory_optimization._parse_frontmatter_updated("no frontmatter") is None

    def test_page_age_uses_frontmatter_over_mtime(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "page.md"
            # Frontmatter date is relative to today so the test never rots.
            recent = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 4 * 86400))
            p.write_text(f"---\nupdated: {recent}\n---\nbody\n")
            old = time.time() - 120 * 86400
            os.utime(p, (old, old))   # mtime says 120 days; frontmatter says ~4
            age = daily_memory_optimization._page_age_days(p)
            assert age < 10, f"frontmatter should win, got {age} days"

    def test_page_age_invalid_updated_falls_back_to_mtime(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "page.md"
            p.write_text("---\nupdated: garbage\n---\nbody\n")
            old = time.time() - 100 * 86400
            os.utime(p, (old, old))
            age = daily_memory_optimization._page_age_days(p)
            assert 99 < age < 101

    def test_page_age_exactly_90_days_not_stale(self):
        # Deterministic clock: integer-valued `now` makes the 90-day boundary
        # exact in float arithmetic (no sub-second drift across the threshold).
        now = float(int(time.time()))
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=5, mtime_days_ago=91)
            # All five pages exactly 90 days old -> none stale (strictly >)
            for p in wiki.glob("stale*.md"):
                os.utime(p, (now - 90 * 86400, now - 90 * 86400))
            with patch.object(daily_memory_optimization.time, "time",
                              return_value=now), \
                 patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                stale, pages = daily_memory_optimization._find_stale_pages(wiki)
                assert stale == []
                # and the trigger therefore does not fire
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command") as run:
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    run.assert_not_called()
                    assert issues == []

    def test_archive_and_index_pages_excluded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = Path(tmpdir) / "kb"
            wiki.mkdir(parents=True)
            now = time.time()
            old = now - 120 * 86400
            # 3 genuinely stale active pages
            for i in range(3):
                p = wiki / f"active{i}.md"
                p.write_text("body\n")
                os.utime(p, (old, old))
            # 2 stale pages in _archive/ (must not count)
            arch = wiki / "_archive"
            arch.mkdir()
            for i in range(2):
                p = arch / f"arch{i}.md"
                p.write_text("body\n")
                os.utime(p, (old, old))
            # stale index page (must not count)
            idx = wiki / "index.md"
            idx.write_text("index\n")
            os.utime(idx, (old, old))
            stale, pages = daily_memory_optimization._find_stale_pages(wiki)
            assert len(stale) == 3
            assert all("_archive" not in s.parts for s in stale)
            assert all(s.name.lower() != "index.md" for s in stale)

    def test_raw_sources_and_meta_files_excluded(self):
        # raw/ is immutable Layer 1 source material — it must never count as
        # a "stale active page" (it inflated L3 stale counts to 153 of 155).
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = Path(tmpdir) / "kb"
            (wiki / "concepts").mkdir(parents=True)
            (wiki / "raw" / "articles").mkdir(parents=True)
            old = time.time() - 120 * 86400
            active = wiki / "concepts" / "active.md"
            active.write_text("body\n")
            os.utime(active, (old, old))
            for rel in ("raw/articles/src.md", "SCHEMA.md", "log.md", "index.md"):
                p = wiki / rel
                p.write_text("meta/source\n")
                os.utime(p, (old, old))
            stale, pages = daily_memory_optimization._find_stale_pages(wiki)
            assert pages == [active]
            assert stale == [active]

    def test_four_stale_pages_do_not_run_lint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=4)
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command") as run:
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    run.assert_not_called()
                    assert issues == []

    def test_five_stale_pages_run_exactly_one_lint_pass(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=5)
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command",
                                  return_value=(None, None)) as run:
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    run.assert_called_once()
                    assert len(issues) == 1
                    assert issues[0].code == "L3_LINT_CLI_UNAVAILABLE"

    def test_lint_json_report_summarized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=6)
            payload = {
                "pages_scanned": 8,
                "issues": [
                    {"severity": "error", "page": "a.md", "message": "broken link"},
                    {"severity": "warning", "page": "b.md", "message": "missing type"},
                    {"severity": "warning", "page": "c.md", "message": "long page"},
                    {"severity": "info", "page": "d.md", "message": "low confidence"},
                    {"severity": "error", "page": "e.md", "message": "orphan"},
                ],
            }
            proc = subprocess.CompletedProcess(
                ["llmwiki"], 0, stdout=json.dumps(payload), stderr="")
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command",
                                  return_value=(proc, "cli")):
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    assert len(issues) == 1
                    issue = issues[0]
                    assert issue.code == "L3_LINT_REPORT"
                    assert "8 pages scanned" in issue.message
                    assert "2 errors, 2 warnings, 1 info" in issue.message
                    # up to 3 representative issues, not the full dump
                    assert issue.message.count("[error]") <= 3
                    assert "e.md" not in issue.message  # 4th+ issue not included
                    assert issue.context["error_count"] == 2
                    assert issue.context["pages_scanned"] == 8

    def test_lint_nonzero_exit_reported_not_crash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=5)
            payload = {"pages_scanned": 7, "error": 1, "warning": 0, "info": 0}
            proc = subprocess.CompletedProcess(
                ["llmwiki"], 2, stdout=json.dumps(payload), stderr="boom")
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command",
                                  return_value=(proc, "cli")):
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    codes = [i.code for i in issues]
                    assert "L3_LINT_REPORT" in codes
                    assert "L3_LINT_NONZERO_EXIT" in codes

    def test_lint_malformed_output_reported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=5)
            proc = subprocess.CompletedProcess(
                ["llmwiki"], 0, stdout="not json at all", stderr="")
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command",
                                  return_value=(proc, "cli")):
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    assert len(issues) == 1
                    assert issues[0].code == "L3_LINT_MALFORMED_OUTPUT"

    def test_lint_timeout_reported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=5)
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_run_lint_command",
                                  return_value=("timeout", "timeout")):
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    assert len(issues) == 1
                    assert issues[0].code == "L3_LINT_TIMEOUT"

    def test_lint_command_candidates_order(self):
        tail = ["lint", "--wiki-dir", "/data/kb", "--json"]
        cmds = daily_memory_optimization._build_lint_commands(Path("/data/kb"))
        wrapper = daily_memory_optimization.HERMES_HOME / "scripts" / "llmwiki"
        if wrapper.exists():
            # wrapper script preferred (npm llmwiki CLI lacks --wiki-dir/--json)
            assert cmds[0] == [sys.executable or "python3", str(wrapper), *tail]
            assert cmds[1] == ["llmwiki", *tail]
        else:
            assert cmds[0] == ["llmwiki", *tail]
        # final fallback: python <scripts_dir>/llmwiki (same interpreter)
        assert cmds[-1][0] == (sys.executable or "python3")
        assert cmds[-1][2:] == tail

    def test_extract_lint_counts_nested_summary(self):
        payload = {"summary": {"error": 2, "warning": 3, "info": 1},
                   "total_pages": 10}
        pages, counts = daily_memory_optimization._extract_lint_counts(payload)
        assert pages == 10
        assert counts == {"error": 2, "warning": 3, "info": 1}

    def test_extract_lint_counts_flat_lists(self):
        payload = {"pages": ["a.md", "b.md"],
                   "error": [{"x": 1}], "warning": [], "info": [1, 2]}
        pages, counts = daily_memory_optimization._extract_lint_counts(payload)
        assert pages == 2
        assert counts == {"error": 1, "warning": 0, "info": 2}

    def test_check_l3_wiki_never_crashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wiki = self._make_wiki(tmpdir, stale_count=5)
            with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
                 patch.object(daily_memory_optimization, "WIKI_DIR",
                              Path(tmpdir) / "nonexistent"):
                with patch.object(daily_memory_optimization,
                                  "_find_stale_pages",
                                  side_effect=RuntimeError("boom")):
                    issues = []
                    daily_memory_optimization._check_l3_wiki(issues)
                    assert len(issues) == 1
                    assert issues[0].code == "L3_WIKI_CHECK_FAILED"


# ============================================================================
# Audit regressions (offload, records, daily optimization)
# ============================================================================

class TestAuditFixes:
    def test_offload_dry_run_never_retains_to_l2(self, tmp_path):
        """Safety invariant #6: dry-run mode must never mutate Hindsight (L2)."""
        mem_file = tmp_path / "MEMORY.md"
        mem_file.write_text(
            "IrisBot: Linux 6.8 host\n§\nCompleted task from last month\n§\n",
            encoding="utf-8",
        )
        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "CAPACITY_MAX", 40), \
             patch.object(memory_offload.memory_heuristics, "is_dry_run", return_value=True), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
             patch.object(memory_offload, "hindsight_retain") as mock_retain:
            memory_offload._do_offload()
            mock_retain.assert_not_called()
            assert "Completed task from last month" in mem_file.read_text(encoding="utf-8")

    def test_offload_classifies_only_once_with_fallback(self, tmp_path):
        """_do_offload should call classify_importance_detailed once even when fallback runs."""
        mem_file = tmp_path / "MEMORY.md"
        entries = ["IrisBot: Linux host", "Current active model is gpt-5 on server"]
        mem_file.write_text("".join(f"{e}\n§\n" for e in entries), encoding="utf-8")
        decisions = [
            _decision(0, "essential", 100, ("RULE_ESSENTIAL_PREFIX",)),
            _decision(1, "essential", 4, ("SCORE_ACTIVE_STATE",)),
        ]
        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "BACKUP_DIR", tmp_path / ".backups"), \
             patch.object(memory_offload, "CAPACITY_MAX", 30), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
             patch.object(memory_offload, "hindsight_retain", return_value=True), \
             patch.object(memory_offload.memory_heuristics, "classify_importance_detailed",
                          return_value=decisions) as mock_classify:
            memory_offload._do_offload()
            mock_classify.assert_called_once()

    def test_scan_batch_paginates_experience_memories(self, tmp_path):
        """get_scan_batch must advance through BOTH world and experience memories."""
        world = [memory_records.MemoryRecord(id=f"w{i}", content=f"world {i}", fact_type="world")
                 for i in range(3)]
        exp = [memory_records.MemoryRecord(id=f"e{i}", content=f"exp {i}", fact_type="experience")
               for i in range(4)]

        def fake_list(fact_type=None, state="valid", limit=200, offset=0, tags=None):
            src = world if fact_type == "world" else exp
            return src[offset:offset + limit], len(src)

        cursor_file = tmp_path / "cursor.json"
        seen_ids = []
        with patch.object(memory_records, "SCAN_CURSOR_FILE", cursor_file), \
             patch.object(memory_records, "list_memories", side_effect=fake_list):
            for _ in range(4):
                batch, total, new_offset = memory_records.get_scan_batch(max_records=2)
                assert total == 7
                seen_ids.extend(r.id for r in batch)
                memory_records.commit_scan_cursor(new_offset, len(batch))
        assert seen_ids == ["w0", "w1", "w2", "e0", "e1", "e2", "e3"]

    def test_redact_pii_synthetic_patterns(self):
        # Synthetic RFC-2606 / test-only strings (not real secrets)
        raw = (
            "Mail alice@example.com from 192.0.2.42 using "
            "sk-or-v1-1234567890abcdef1234567890abcdef and apikey-1234567890abcdefghij"
        )
        redacted = memory_records.redact_pii(raw)
        assert "alice@example.com" not in redacted
        assert "192.0.2.42" not in redacted
        assert "sk-or-v1-" not in redacted
        assert "apikey-1234567890" not in redacted
        assert redacted.count("[API_KEY]") == 2
        assert "[EMAIL]" in redacted
        assert "[IP]" in redacted

    def test_dedup_invalidated_filtered_before_contradiction_scan_and_summary_resolves(self):
        """Step 8 filters dedup-invalidated IDs before Step 9, and summary issues auto-resolve."""
        memories = [
            {"id": "m1", "content": "Hindsight port is 8888.", "created_at": "2026-07-01"},
            {"id": "m2", "content": "Hindsight port is 8888.", "created_at": "2026-08-01"},
            {"id": "m3", "content": "Hindsight port is 9999.", "created_at": "2026-09-01"},
        ]
        seen_in_contradiction = []

        def fake_contradictions(issues, memories=None):
            seen_in_contradiction.extend(m["id"] for m in (memories or []))

        issues = []
        args = daily_memory_optimization.argparse.Namespace(dry_run=False)
        with patch.object(daily_memory_optimization, "cleanup_smoke_tests"), \
             patch.object(daily_memory_optimization, "recall_all_recent", return_value=memories), \
             patch.object(daily_memory_optimization, "_pending_scan_cursor_offset", None), \
             patch.object(daily_memory_optimization, "invalidate_memory", return_value=True), \
             patch.object(daily_memory_optimization.memory_heuristics, "audit_log"), \
             patch.object(daily_memory_optimization, "heuristic_contradiction_scan",
                          side_effect=fake_contradictions):
            daily_memory_optimization._run_heuristic_passes(args, issues)

        # m1 is older duplicate of m2 -> invalidated in step 7 -> excluded before step 9!
        assert "m1" not in seen_in_contradiction
        assert set(seen_in_contradiction) == {"m2", "m3"}
        # Post-action dedup summary issue must resolve cleanly (no Telegram spam)
        resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules(issues)
        assert len(resolved) == 1
        assert len(unresolved) == 0

    def test_prune_user_md_never_offloads_secret_or_pin(self, tmp_path):
        user_file = tmp_path / "USER.md"
        quarantined_entry = "password=example_value from old migration"
        pinned_entry = "[pin] completed task checklist"
        offload_entry = "Old completed task resolved on 2026-08-01"
        user_file.write_text(
            f"{quarantined_entry}\n§\n{pinned_entry}\n§\n{offload_entry}\n§\n",
            encoding="utf-8",
        )
        issue = daily_memory_optimization.Issue(
            code="L1_USER_NEAR_CAPACITY", severity="warning", message="USER.md near cap"
        )
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", True), \
             patch.object(daily_memory_optimization, "USER_FILE", user_file), \
             patch.object(daily_memory_optimization.memory_offload, "hindsight_recall_check",
                          return_value=False), \
             patch.object(daily_memory_optimization.memory_offload, "hindsight_retain",
                          return_value=True):
            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])
        assert len(resolved) == 1 and len(unresolved) == 0
        remaining = user_file.read_text(encoding="utf-8")
        assert quarantined_entry in remaining
        assert pinned_entry in remaining
        assert offload_entry not in remaining

    def test_extract_lint_counts_no_double_counting_and_ignores_bool(self):
        payload = {
            "pages_scanned": True,  # bool should be ignored as int
            "pages": ["a.md", "b.md"],
            "summary": {"error": 1, "warning": 2, "info": 0},
            "issues": [
                {"severity": "error", "title": "Broken link"},
                {"severity": "warning", "page": "a.md", "message": "Long page"},
                {"severity": "warning", "page": "b.md", "message": "Missing tag"},
            ],
        }
        pages, counts = daily_memory_optimization._extract_lint_counts(payload)
        assert pages == 2
        assert counts == {"error": 1, "warning": 2, "info": 0}
        samples = daily_memory_optimization._extract_lint_issues(payload)
        assert samples[0] == "Broken link [error]"  # no "Broken link: Broken link"

    def test_parse_frontmatter_ignores_body_updated_line(self):
        body_only = "# Heading\n\nupdated: 2020-01-01\n"
        assert daily_memory_optimization._parse_frontmatter_updated(body_only) is None
        fm_and_body = "---\ntitle: Doc\n---\nupdated: 2020-01-01\n"
        assert daily_memory_optimization._parse_frontmatter_updated(fm_and_body) is None

    def test_get_hindsight_version_handles_prefix_and_prerelease(self):
        with patch.object(daily_memory_optimization, "http",
                          return_value=(200, {"api_version": "v0.9.1-rc1"})):
            raw, parts = daily_memory_optimization._get_hindsight_version()
        assert raw == "v0.9.1-rc1"
        assert parts == (0, 9, 1)

    def test_check_l3_wiki_deduplicates_same_directory(self, tmp_path):
        wiki = tmp_path / "wiki"
        wiki.mkdir()
        old = time.time() - 120 * 86400
        for i in range(5):
            p = wiki / f"p{i}.md"
            p.write_text("body\n", encoding="utf-8")
            os.utime(p, (old, old))
        with patch.object(daily_memory_optimization, "KB_DIR", wiki), \
             patch.object(daily_memory_optimization, "WIKI_DIR", wiki), \
             patch.object(daily_memory_optimization, "_run_lint_command",
                          return_value=(None, None)) as mock_run:
            issues = []
            daily_memory_optimization._check_l3_wiki(issues)
            mock_run.assert_called_once()

    def test_run_lint_command_returns_none_when_wrapper_missing(self, tmp_path):
        with patch.object(daily_memory_optimization, "HERMES_HOME", tmp_path), \
             patch("shutil.which", return_value=None):
            proc, kind = daily_memory_optimization._run_lint_command(tmp_path)
        assert proc is None and kind is None


# ============================================================================
# L1 full-essential optimization (self-dedup, supersession, pointer compaction)
# ============================================================================

class TestL1CapacityOptimization:
    def test_l1_self_dedup_frees_space_without_offloading_essentials(self, tmp_path):
        """Duplicate hard-kept entries in MEMORY.md collapse directly without touching L2."""
        mem_file = tmp_path / "MEMORY.md"
        entries = [
            "IrisBot: Linux 6.8 host with 4vCPU and 16GB RAM",
            "  irisbot:   Linux 6.8 host with 4vCPU and 16GB RAM. ",
            "Hindsight port is 8888.",
            "Hindsight: port=8888",
        ]
        mem_file.write_text("".join(f"{e}\n§\n" for e in entries), encoding="utf-8")

        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "BACKUP_DIR", tmp_path / ".backups"), \
             patch.object(memory_offload, "CAPACITY_MAX", 140), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_retain") as mock_retain:
            memory_offload._do_offload()
            mock_retain.assert_not_called()

        remaining = memory_heuristics.parse_l1_entries(mem_file.read_text(encoding="utf-8"))
        assert len(remaining) == 2
        assert any("IrisBot:" in e for e in remaining)
        assert any("8888" in e for e in remaining)

    def test_l1_self_supersession_offloads_older_entry_transactionally(self, tmp_path):
        """Superseded state entry in L1 is retained to L2 before removal."""
        mem_file = tmp_path / "MEMORY.md"
        entries = [
            "2026-07-01: Hindsight provider is direct.",
            "2026-08-01: Hindsight switched from direct to OpenRouter.",
            "IrisBot: Linux 6.8 host",
        ]
        mem_file.write_text("".join(f"{e}\n§\n" for e in entries), encoding="utf-8")
        retained = []

        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "BACKUP_DIR", tmp_path / ".backups"), \
             patch.object(memory_offload, "CAPACITY_MAX", 120), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
             patch.object(memory_offload, "hindsight_retain",
                          side_effect=lambda c, t: retained.append(c) or True):
            memory_offload._do_offload()

        written = mem_file.read_text(encoding="utf-8")
        assert "2026-07-01: Hindsight provider is direct." not in written
        assert "2026-08-01: Hindsight switched from direct to OpenRouter." in written
        assert any("provider is direct" in r for r in retained)

    def test_pointer_compaction_resolves_all_hard_kept_full_l1(self, tmp_path, capsys):
        """When all entries are hard-kept essential, verbose entries compact to L2 pointers."""
        mem_file = tmp_path / "MEMORY.md"
        verbose_hindsight = (
            "Hindsight: localhost:8888, bank main. Runs gpt-oss-120b via Cerebras for extraction, "
            "switched from direct API on 2026-08-01 after rate-limit issues. Knowledge Pages enabled "
            "on v0.9.1; consolidate daily with automatic smoke tests and contradiction scanning."
        )
        short_host = "IrisBot: Linux 6.8 host"
        quarantined = "Vision: " + "x" * 160 + " api_key=example_value_never_leave_l1"
        mem_file.write_text(
            f"{verbose_hindsight}\n§\n{short_host}\n§\n{quarantined}\n§\n",
            encoding="utf-8",
        )
        retained = []

        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "BACKUP_DIR", tmp_path / ".backups"), \
             patch.object(memory_offload, "CAPACITY_MAX", 500), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
             patch.object(memory_offload, "hindsight_retain",
                          side_effect=lambda c, t: retained.append(c) or True):
            memory_offload._do_offload()

        out = capsys.readouterr().out
        assert "Hard-kept L1 entries use" in out
        assert "L1_POINTER_COMPACTION" in out

        # Full verbose entry retained to L2; quarantined secret NEVER retained!
        assert verbose_hindsight in retained
        assert not any("api_key=" in r for r in retained)

        remaining = memory_heuristics.parse_l1_entries(mem_file.read_text(encoding="utf-8"))
        assert len(remaining) == 3
        compacted_hs = [e for e in remaining if e.startswith("Hindsight: localhost:8888")][0]
        assert compacted_hs.endswith("(details in L2)")
        assert len(compacted_hs) < len(verbose_hindsight)
        assert memory_heuristics._extract_protected_values(verbose_hindsight).issubset(
            memory_heuristics._extract_protected_values(compacted_hs)
        )
        # Secret stayed intact locally
        assert quarantined in remaining

    def test_pointer_compaction_keeps_full_entry_on_l2_retain_failure(self, tmp_path):
        """Safety invariant #1: if L2 retain fails during compaction, keep full L1 entry."""
        mem_file = tmp_path / "MEMORY.md"
        verbose = (
            "Hindsight: localhost:8888, bank main. Runs gpt-oss-120b via Cerebras for extraction, "
            "switched from direct API on 2026-08-01 after rate-limit issues. Knowledge Pages enabled "
            "on v0.9.1; consolidate daily with automatic smoke tests and contradiction scanning."
        )
        mem_file.write_text(f"{verbose}\n§\n", encoding="utf-8")

        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "BACKUP_DIR", tmp_path / ".backups"), \
             patch.object(memory_offload, "CAPACITY_MAX", 200), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
             patch.object(memory_offload, "hindsight_retain", return_value=False), \
             patch.object(memory_offload, "sys") as mock_sys:
            mock_sys.exit = lambda code=0: None
            memory_offload._do_offload()

        assert verbose in mem_file.read_text(encoding="utf-8")

    def test_prune_user_md_compacts_verbose_durable_preferences(self, tmp_path):
        """USER.md full of verbose durable preferences compacts to L2 pointers safely."""
        user_file = tmp_path / "USER.md"
        verbose_pref = (
            "David prefers concise responses with three-line summaries in GitHub markdown format, "
            "explicit clickable file links, deterministic test verification before claiming done, "
            "and direct technical explanations without filler or unnecessary hedging in every reply."
        )
        pinned_pref = "[pin] " + "Never fabricate data or unverified metrics when answering questions. " * 4
        user_file.write_text(f"{verbose_pref}\n§\n{pinned_pref}\n§\n", encoding="utf-8")
        issue = daily_memory_optimization.Issue(
            code="L1_USER_NEAR_CAPACITY", severity="warning", message="USER.md near cap"
        )
        retained = []
        with patch.object(daily_memory_optimization, "ALLOW_DESTRUCTIVE", True), \
             patch.object(daily_memory_optimization, "USER_FILE", user_file), \
             patch.object(daily_memory_optimization, "USER_CAP", 500), \
             patch.object(daily_memory_optimization.memory_offload, "hindsight_recall_check",
                          return_value=False), \
             patch.object(daily_memory_optimization.memory_offload, "hindsight_retain",
                          side_effect=lambda c, t: retained.append(c) or True):
            resolved, unresolved = daily_memory_optimization.try_resolve_issues_with_rules([issue])

        assert len(resolved) == 1 and len(unresolved) == 0
        assert "compacted 1 to L2 pointers" in resolved[0]
        assert retained == [verbose_pref]
        remaining = memory_heuristics.parse_l1_entries(user_file.read_text(encoding="utf-8"))
        assert any(e.endswith("(details in L2)") for e in remaining)
        assert pinned_pref.strip() in remaining  # active pin untouched

    def test_main_optimizes_both_memory_and_user_md_with_compact(self, tmp_path):
        """memory_offload.main(target='all', force_compact=True) optimizes MEMORY.md & USER.md."""
        mem_file = tmp_path / "MEMORY.md"
        user_file = tmp_path / "USER.md"
        mem_entries = [
            "Jira and Outline: READ-ONLY access only. Never mutate either system.",
            "  jira and outline:   READ-ONLY access only. Never mutate either system. ",  # L1 dup
            "GNT-EAT project: AWS SaaS (acct 786359465892, ap-southeast-1, gnt-eat.com). "
            "Atlassian: quantix-global.atlassian.net, Jira GE, Confluence QUANTIXEAT. "
            "Jira is SOURCE OF TRUTH; local backup at /home/ubuntu/EAT-project is fallback.",
            "doc-ingest skill SHA256 hash scope: extraction ladder fallback notes.",
        ]
        user_entries = [
            "David prefers concise responses with three-line summaries in markdown format, "
            "direct technical explanations, clickable file links, and explicit verification "
            "output before claiming any engineering task is complete in every reply.",
            "David prefers concise responses with three-line summaries in markdown format, "
            "direct technical explanations, clickable file links, and explicit verification "
            "output before claiming any engineering task is complete in every reply.",  # L1 dup
            "ETT sign-off: reverted to multi-role tables after trial.",  # negative score -> offload
        ]
        mem_file.write_text("".join(f"{e}\n§\n" for e in mem_entries), encoding="utf-8")
        user_file.write_text("".join(f"{e}\n§\n" for e in user_entries), encoding="utf-8")
        retained = []

        with patch.object(memory_offload, "MEMORY_FILE", mem_file), \
             patch.object(memory_offload, "USER_FILE", user_file), \
             patch.object(memory_offload, "LOCK_FILE", mem_file.with_suffix(".lock")), \
             patch.object(memory_offload, "BACKUP_DIR", tmp_path / ".backups"), \
             patch.object(memory_offload, "hindsight_health_check", return_value=True), \
             patch.object(memory_offload, "hindsight_recall_check", return_value=False), \
             patch.object(memory_offload, "hindsight_retain",
                          side_effect=lambda c, t: retained.append((c, t)) or True):
            res = memory_offload.main(target="all", force_compact=True)

        assert res["memory"]["status"] == "ok"
        assert res["memory"]["deduped"] == 1
        assert res["memory"]["offloaded"] == 1
        assert res["memory"]["compacted"] == 1
        assert res["user"]["status"] == "ok"
        assert res["user"]["deduped"] == 1
        assert res["user"]["offloaded"] == 1
        assert res["user"]["compacted"] == 1

        mem_kept = memory_heuristics.parse_l1_entries(mem_file.read_text(encoding="utf-8"))
        user_kept = memory_heuristics.parse_l1_entries(user_file.read_text(encoding="utf-8"))
        assert len(mem_kept) == 2
        assert any(e.startswith("GNT-EAT project:") and e.endswith("(details in L2)") for e in mem_kept)
        assert not any("doc-ingest" in e for e in mem_kept)
        assert len(user_kept) == 1
        assert user_kept[0].endswith("(details in L2)")
        assert any(tags == ["user-profile", "offloaded"] for _, tags in retained)

    def test_hindsight_recall_check_handles_memories_key(self):
        """L2 recall dedup should accept Hindsight responses keyed under 'memories'."""
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({
                    "memories": [{"text": "Hindsight: port=8888"}]
                }).encode()

        with patch.object(memory_offload.urllib.request, "urlopen", return_value=FakeResp()):
            assert memory_offload.hindsight_recall_check("Hindsight port is 8888.") is True
