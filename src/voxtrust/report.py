"""Gate results. Every case ends as accept, review or refuse, with reasons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum


class Status(StrEnum):
    ACCEPT = "accept"  # no check fired; this does not mean the result is correct
    REVIEW = "review"
    REFUSE = "refuse"


@dataclass(frozen=True)
class Finding:
    code: str
    status: Status
    message: str


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    not_checked: list[str] = field(default_factory=list)

    def review(self, code: str, message: str) -> None:
        self.findings.append(Finding(code, Status.REVIEW, message))

    def refuse(self, code: str, message: str) -> None:
        self.findings.append(Finding(code, Status.REFUSE, message))

    @property
    def status(self) -> Status:
        statuses = {f.status for f in self.findings}
        for status in (Status.REFUSE, Status.REVIEW):
            if status in statuses:
                return status
        return Status.ACCEPT

    @property
    def codes(self) -> set[str]:
        return {f.code for f in self.findings}

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "findings": [asdict(f) for f in self.findings],
            "not_checked": self.not_checked,
        }
