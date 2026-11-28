"""GPU-side trace capture: recorder, snapshot conversion, metadata (torch is injected, not imported)."""

from frag_tax.capture.recorder import CaptureConfig, TraceRecorder

__all__ = ["CaptureConfig", "TraceRecorder"]
