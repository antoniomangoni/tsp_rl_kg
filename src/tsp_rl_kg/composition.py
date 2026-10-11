"""Explicit, process-local registrations; no plugin discovery or import side effects."""

from typing import Generic, TypeVar

T = TypeVar("T")


class RegisteredName(str):
    """String identifier retaining the enum-like value API used by legacy configs."""

    @property
    def value(self) -> str:
        return str(self)


class Registry(Generic[T]):
    def __init__(self, label: str):
        self.label = label
        self._entries: dict[str, T] = {}

    def register(self, name: str, implementation: T) -> None:
        if not name or name in self._entries:
            raise ValueError(f"Duplicate or empty {self.label} registration: {name!r}")
        self._entries[name] = implementation

    def get(self, name: str) -> T:
        try:
            return self._entries[name]
        except KeyError:
            raise ValueError(
                f"Unknown {self.label} {name!r}; registered: {sorted(self._entries)}"
            ) from None
