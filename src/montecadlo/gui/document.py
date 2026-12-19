"""ModelDocument: the open model, its file, undo stack and selection."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from ..core import io
from ..core.model import Model


class _SnapshotCommand(QUndoCommand):
    """Undo by restoring whole-model snapshots: simple and always consistent."""

    def __init__(self, doc: ModelDocument, text: str, before: dict[str, Any],
                 after: dict[str, Any]):
        super().__init__(text)
        self._doc, self._before, self._after = doc, before, after
        self._first = True

    def redo(self) -> None:
        if self._first:  # already applied by ModelDocument.edit
            self._first = False
            return
        self._doc._restore(self._after)

    def undo(self) -> None:
        self._doc._restore(self._before)


class ModelDocument(QObject):
    changed = Signal()  # model contents changed (any edit, undo, load)
    selection_changed = Signal(str)  # uid, "" for none, or pseudo-items "@parameters"/"@settings"
    path_changed = Signal()

    def __init__(self, model: Model | None = None):
        super().__init__()
        self.model = model or Model()
        self.path: Path | None = None
        self.selected = ""
        self.view_dirty = False  # visibility changes are not undoable but still unsaved
        self.undo_stack = QUndoStack(self)

    # -- files -----------------------------------------------------------------

    def load(self, model: Model, path: Path | None = None) -> None:
        self.model, self.path = model, path
        self.undo_stack.clear()
        self.view_dirty = False
        self.select("")
        self.changed.emit()
        self.path_changed.emit()

    def save(self, path: Path | None = None) -> None:
        path = path or self.path
        if path is None:
            raise ValueError("no file name")
        io.save(self.model, path)
        self.path = path
        self.view_dirty = False
        self.undo_stack.setClean()
        self.path_changed.emit()

    @property
    def modified(self) -> bool:
        return self.view_dirty or not self.undo_stack.isClean()

    # -- edits -----------------------------------------------------------------

    def edit(self, text: str, fn: Callable[[Model], object]) -> None:
        """Apply ``fn`` to a copy of the model as one undoable step.

        On any exception the current model is untouched and the exception propagates.
        """
        before = io.to_dict(self.model)
        work = io.from_dict(before)
        fn(work)
        errors = work.validate()
        if errors:
            raise ValueError("; ".join(errors))
        after = io.to_dict(work)
        if after != before:
            self.model = work
            self.undo_stack.push(_SnapshotCommand(self, text, before, after))
            self.changed.emit()

    def _restore(self, snapshot: dict[str, Any]) -> None:
        # visibility is view state, not part of undo history: keep the current toggles
        visible = {e.uid: e.visible for coll in self.model.collections().values()
                   for e in coll.values()}
        self.model = io.from_dict(snapshot)
        for coll in self.model.collections().values():
            for e in coll.values():
                e.visible = visible.get(e.uid, e.visible)
        if self.selected and not self.selected.startswith("@"):
            try:
                self.model.get(self.selected)
            except KeyError:
                self.select("")
        self.changed.emit()

    def set_visible(self, uid: str, visible: bool) -> None:
        entity = self.model.get(uid)
        if entity.visible != visible:
            entity.visible = visible
            self.view_dirty = True
            self.changed.emit()
            self.path_changed.emit()  # title shows the modified marker

    def select(self, uid: str) -> None:
        if uid != self.selected:
            self.selected = uid
            self.selection_changed.emit(uid)
