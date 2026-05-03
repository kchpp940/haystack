# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Generator

if TYPE_CHECKING:
    from haystack.diagnostics.models import RetrievalDiagnostics, RetrievalDiagnosticsSummary

_retrieval_diagnostics_enabled: ContextVar[bool] = ContextVar("_retrieval_diagnostics_enabled", default=False)
_current_retrieval_diagnostics: ContextVar["RetrievalDiagnostics | None"] = ContextVar(
    "_current_retrieval_diagnostics", default=None
)


def enable_retrieval_diagnostics() -> "RetrievalDiagnostics":
    from haystack.diagnostics.models import RetrievalDiagnostics

    diagnostics = RetrievalDiagnostics(run_id=str(uuid.uuid4()))
    _retrieval_diagnostics_enabled.set(True)
    _current_retrieval_diagnostics.set(diagnostics)
    return diagnostics


def disable_retrieval_diagnostics() -> None:
    _retrieval_diagnostics_enabled.set(False)
    _current_retrieval_diagnostics.set(None)


def is_retrieval_diagnostics_enabled() -> bool:
    return _retrieval_diagnostics_enabled.get()


def get_retrieval_diagnostics() -> "RetrievalDiagnostics | None":
    return _current_retrieval_diagnostics.get()


def get_retrieval_diagnostics_summary() -> "RetrievalDiagnosticsSummary | None":
    diagnostics = get_retrieval_diagnostics()
    if diagnostics:
        return diagnostics.to_summary()
    return None


@contextmanager
def retrieval_diagnostics() -> Generator["RetrievalDiagnostics", None, None]:
    """
    Context manager to enable retrieval diagnostics for the duration of the context.

    Usage:
    ```python
    from haystack.diagnostics import retrieval_diagnostics

    with retrieval_diagnostics() as diag:
        result = pipeline.run({...})
        # Diagnostics are automatically collected during pipeline.run()
        # And attached to result["_retrieval_diagnostics"]
        # Also accessible via diag
        print(diag.retrievers)
    ```

    :yields: The current RetrievalDiagnostics instance.
    """
    from haystack.diagnostics.models import RetrievalDiagnostics

    if is_retrieval_diagnostics_enabled():
        diagnostics = get_retrieval_diagnostics()
        if diagnostics:
            yield diagnostics
            return

    diagnostics = enable_retrieval_diagnostics()
    try:
        yield diagnostics
    finally:
        disable_retrieval_diagnostics()
