from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from tqdm.auto import tqdm


class ProgressCallback(Protocol):
    def __call__(self, stage: str, current: int, total: int, message: str) -> None: ...


@dataclass
class ProgressReporter:
    """Routes progress either to Streamlit or to visible tqdm bars in the CLI."""

    callback: ProgressCallback | None = None
    _bars: dict[str, object] = field(default_factory=dict, init=False, repr=False)

    def update(self, stage: str, current: int, total: int, message: str) -> None:
        if self.callback:
            self.callback(stage, current, total, message)
            return
        if total <= 0:
            return
        bar = self._bars.get(stage)
        if bar is None:
            bar = tqdm(total=total, desc=stage, unit="item", leave=True)
            self._bars[stage] = bar
        if getattr(bar, "total", total) != total:
            bar.total = total
        delta = max(0, current - int(getattr(bar, "n", 0)))
        if delta:
            bar.update(delta)
        bar.set_postfix_str(message[:80])
        if current >= total:
            bar.close()
            self._bars.pop(stage, None)

    def tqdm(self, iterable, *, stage: str, total: int | None = None, desc: str = ""):
        bar = tqdm(iterable, total=total, desc=desc or stage, unit="item")
        total_value = total or getattr(bar, "total", 0) or 0
        for index, item in enumerate(bar, start=1):
            if self.callback:
                self.callback(stage, index, total_value, str(item))
            yield item
