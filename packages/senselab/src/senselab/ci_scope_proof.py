"""Throwaway: a literal fault class the lint sweep must refuse."""

from senselab_core.runtime.execution.executor import FaultRecord

PROOF = FaultRecord(fault="content")
