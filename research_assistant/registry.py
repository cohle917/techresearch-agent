"""Keep each run's immutable evidence independent of model messages."""

import hashlib
import json
from pathlib import Path
from threading import RLock

from pydantic import TypeAdapter

from research_assistant.execution import current_session
from research_assistant.models import UnifiedEvidence, WebEvidence


class EvidenceError(ValueError):
    """Reject forged, damaged or cross-run evidence."""


def file_hash(path: str | Path) -> str:
    """Return the SHA-256 digest of an immutable source snapshot."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class EvidenceRegistry:
    """Accept evidence only from collectors and retain its authoritative metadata."""

    def __init__(self, run_id: str, run_dir: Path) -> None:
        """Create a registry for one invocation, without any global state."""
        self.run_id = run_id
        self.run_dir = run_dir
        self._records: dict[str, UnifiedEvidence] = {}
        self._lock = RLock()
        self._session = current_session()
        if self._session is not None:
            if self._session.run_id != run_id:
                raise EvidenceError("wrong_run_evidence")
            records = self._session.ledger.records(run_id, "evidence")
            self._records = {
                key: TypeAdapter(UnifiedEvidence).validate_python(value)
                for key, value in records.items()
            }
            self.validate()

    def register(self, evidence: UnifiedEvidence) -> None:
        """Verify a collector record before making it available to the writer."""
        if evidence.run_id != self.run_id:
            raise EvidenceError("wrong_run_evidence")
        self._verify(evidence)
        with self._lock:
            existing = self._records.get(evidence.evidence_id)
            if existing is not None and existing != evidence:
                raise EvidenceError("ambiguous_evidence_id")
            if self._session is not None:
                self._session.ledger.put(
                    self.run_id,
                    self._session.epoch,
                    "evidence",
                    evidence.evidence_id,
                    evidence.model_dump(mode="json"),
                )
            self._records[evidence.evidence_id] = evidence

    def values(self) -> list[UnifiedEvidence]:
        """Return records in stable registration order."""
        with self._lock:
            return list(self._records.values())

    def validate(self) -> None:
        """Recheck snapshots immediately before final claim verification."""
        for evidence in self.values():
            self._verify(evidence)

    def save(self) -> None:
        """Persist the trusted manifest, retaining it even if generation fails."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = [item.model_dump(mode="json") for item in self.values()]
        (self.run_dir / "evidence.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, run_id: str, run_dir: Path) -> "EvidenceRegistry":
        """Rebuild the trusted registry from the collector-owned manifest."""
        registry = cls(run_id, run_dir)
        records = TypeAdapter(list[UnifiedEvidence]).validate_json(
            (run_dir / "evidence.json").read_text(encoding="utf-8")
        )
        if registry._session is not None and records != registry.values():
            raise EvidenceError("evidence_manifest_mismatch")
        for record in records:
            registry.register(record)
        return registry

    def _verify(self, evidence: UnifiedEvidence) -> None:
        if not evidence.text.strip() or not evidence.evidence_id:
            raise EvidenceError("empty_evidence")
        location = evidence.location
        if location.start < 1 or location.end < location.start:
            raise EvidenceError("invalid_location")
        if location.kind == "page" and (location.page is None or location.page < 1):
            raise EvidenceError("invalid_page")
        try:
            if file_hash(evidence.snapshot_path) != evidence.content_hash:
                raise EvidenceError("snapshot_hash_mismatch")
            if isinstance(evidence, WebEvidence):
                self._verify_web(evidence)
        except OSError:
            raise EvidenceError("snapshot_unavailable") from None

    def _verify_web(self, evidence: WebEvidence) -> None:
        root = self.run_dir.resolve()
        paths = (Path(evidence.snapshot_path), Path(evidence.raw_snapshot_path))
        if any(not path.resolve().is_relative_to(root) for path in paths):
            raise EvidenceError("web_snapshot_outside_run")
        if file_hash(evidence.raw_snapshot_path) != evidence.raw_content_hash:
            raise EvidenceError("raw_snapshot_hash_mismatch")
        if evidence.location.kind != "lines":
            raise EvidenceError("invalid_web_location")
        lines = (
            Path(evidence.snapshot_path)
            .read_text(encoding="utf-8")
            .splitlines(keepends=True)
        )
        start, end = evidence.location.start, evidence.location.end
        if end > len(lines) or evidence.text not in "".join(lines[start - 1 : end]):
            raise EvidenceError("web_text_location_mismatch")
