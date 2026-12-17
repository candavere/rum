"""Stable diagnostics shared by the compiler and execution API."""

from __future__ import annotations


class RumError(Exception):
    """A public diagnostic. Source spans are supplied by the parser."""

    def __init__(
        self,
        code: str,
        message: str,
        span: object | None = None,
        hint: str = "",
        *,
        related: tuple[object, ...] = (),
    ) -> None:
        self.code = code
        self.message = message
        self.span = span
        self.hint = hint
        self.related = related
        super().__init__(message)

    def __str__(self) -> str:
        at = "" if self.span is None else f" at {self.span}"
        more = "".join(f"\n  related: {item}" for item in self.related)
        hint = f"\n  hint: {self.hint}" if self.hint else ""
        return f"{self.code}{at}: {self.message}{more}{hint}"


class _RuntimeError(RumError):
    CODE: str
    FIX: str

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(self.CODE, message, hint=hint or self.FIX)


class RumShapeError(_RuntimeError):
    CODE = "R0701"
    FIX = "Match each slot's dimensions and batch shape to the signature."


class RumDeviceError(_RuntimeError):
    CODE = "R0702"
    FIX = "Use a supported device and dtype for both the module and its inputs."


class RumModeError(_RuntimeError):
    CODE = "R0703"
    FIX = "Select a supported mode and use a CPU generator when required."


class RumLinkError(_RuntimeError):
    CODE = "R0704"
    FIX = "Check each external module's name, shape and behavior in eval mode."


class RumBoundsError(_RuntimeError):
    CODE = "R0705"
    FIX = "Check the requested bounds and the module's supported input domain."


class CertificateError(_RuntimeError):
    CODE = "R0706"
    FIX = "Check the source, mode and recorded weights against the compiled module."


class RumEvalError(_RuntimeError):
    CODE = "R0707"
    FIX = "Check the typed program and pass a value of the declared type."
