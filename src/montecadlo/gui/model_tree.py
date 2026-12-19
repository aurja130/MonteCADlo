"""Model tree: groups, universes (with cells), lattices, surfaces, materials; visibility boxes."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QPixmap
from PySide6.QtWidgets import QMenu, QMessageBox, QTreeWidget, QTreeWidgetItem

from ..core.model import (
    Cell,
    Entity,
    Group,
    HexLattice,
    Material,
    Model,
    RectLattice,
    Surface,
    Universe,
)
from ..core.surfaces import KINDS
from .document import ModelDocument
from .library_dialog import LibraryDialog
from .primitives_dialog import PrimitivesDialog

UID = Qt.ItemDataRole.UserRole
PARAMETERS, SETTINGS = "@parameters", "@settings"


def _icon(rgb: tuple[int, int, int]) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(QColor(*rgb))
    return QIcon(pix)


class ModelTree(QTreeWidget):
    def __init__(self, doc: ModelDocument):
        super().__init__()
        self.doc = doc
        self.setHeaderLabels(["Name", "Type"])
        self.setColumnWidth(0, 220)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.itemChanged.connect(self._item_changed)
        self.currentItemChanged.connect(self._current_changed)
        # deferred: rebuilding inside an itemChanged handler would delete the sender
        self._rebuild_timer = QTimer(self, singleShot=True, interval=0)
        self._rebuild_timer.timeout.connect(self.rebuild)
        doc.changed.connect(self._rebuild_timer.start)
        doc.selection_changed.connect(self._select)
        self._building = False
        self._items: dict[str, QTreeWidgetItem] = {}  # first item per uid
        self.rebuild()

    # -- building --------------------------------------------------------------

    def _item(self, parent: QTreeWidgetItem, e: Entity, kind: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [e.name, kind])
        item.setData(0, UID, e.uid)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(0, Qt.CheckState.Checked if e.visible else Qt.CheckState.Unchecked)
        if isinstance(e, (Cell, Material)):
            item.setIcon(0, _icon(e.display_color))
        self._items.setdefault(e.uid, item)
        return item

    def _folder(self, title: str, key: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(self, [title])
        item.setData(0, UID, "#" + key)
        item.setFirstColumnSpanned(True)
        return item

    def rebuild(self) -> None:
        m = self.doc.model
        expanded = {self._key(it) for it in self._all_items() if it.isExpanded()}
        first = not self._items
        self._building = True
        self.clear()
        self._items = {}

        groups = self._folder("Groups", "groups")
        member_of = {mem for g in m.groups.values() for mem in g.members}

        def add_group(parent: QTreeWidgetItem, g: Group) -> None:
            item = self._item(parent, g, "group")
            for uid in g.members:
                if uid in m.groups:
                    add_group(item, m.groups[uid])
                else:
                    try:
                        e = m.get(uid)
                    except KeyError:
                        continue
                    self._item(item, e, m.kind_of(uid))

        for g in m.groups.values():
            if g.uid not in member_of:
                add_group(groups, g)

        universes = self._folder("Universes", "universes")
        for u in m.universes.values():
            item = self._item(universes, u, "root universe" if u.uid == m.root else "universe")
            for c in u.cells:
                cell = m.cells[c]
                self._item(item, cell, f"cell: {self._fill_text(m, cell)}")
        lattices = self._folder("Lattices", "lattices")
        for lat in m.lattices.values():
            if isinstance(lat, HexLattice):
                self._item(lattices, lat, f"hex lattice, {lat.num_rings} rings ({lat.orientation})")
            else:
                nx, ny = lat.shape
                self._item(lattices, lat, f"rect lattice {nx}x{ny}")
        surfaces = self._folder("Surfaces", "surfaces")
        for s in m.surfaces.values():
            bc = "" if s.boundary == "transmission" else f" ({s.boundary})"
            self._item(surfaces, s, KINDS[s.kind].label + bc)
        materials = self._folder("Materials", "materials")
        for mat in m.materials.values():
            self._item(materials, mat, "material")
        for title, key in (("Parameters", PARAMETERS), ("Run settings", SETTINGS)):
            item = QTreeWidgetItem(self, [title])
            item.setData(0, UID, key)

        for it in self._all_items():
            key = self._key(it)
            it.setExpanded(key in expanded or (first and key.startswith("#")))
        self._building = False
        self._select(self.doc.selected)

    @staticmethod
    def _fill_text(m: Model, cell: Cell) -> str:
        if cell.fill_kind == "void" or not cell.fill:
            return "void"
        return m.get(cell.fill).name

    def _key(self, item: QTreeWidgetItem) -> str:
        """Stable identity across rebuilds: uid path from the top."""
        parts = []
        while item is not None:
            parts.append(str(item.data(0, UID)))
            item = item.parent()
        return "/".join(reversed(parts))

    def _all_items(self) -> list[QTreeWidgetItem]:
        out: list[QTreeWidgetItem] = []
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            it = stack.pop()
            out.append(it)
            stack.extend(it.child(i) for i in range(it.childCount()))
        return out

    # -- events ----------------------------------------------------------------

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        uid = item.data(0, UID)
        if self._building or column != 0 or not uid or uid[0] in "#@":
            return
        self.doc.set_visible(uid, item.checkState(0) == Qt.CheckState.Checked)

    def _current_changed(self, current: QTreeWidgetItem | None, _prev) -> None:
        if self._building:
            return
        uid = current.data(0, UID) if current else ""
        self.doc.select("" if not uid or uid.startswith("#") else uid)

    def _select(self, uid: str) -> None:
        item = self._items.get(uid) or next(
            (it for it in self._all_items() if it.data(0, UID) == uid), None) if uid else None
        if item is not None and item is not self.currentItem():
            self._building = True
            self.setCurrentItem(item)
            self.scrollToItem(item)
            self._building = False

    # -- context menu ----------------------------------------------------------

    def _context_menu(self, pos: QPoint) -> None:
        item = self.itemAt(pos)
        uid = item.data(0, UID) if item else ""
        m = self.doc.model
        menu = QMenu(self)
        surf_menu = menu.addMenu("Add surface")
        for kind in KINDS.values():
            surf_menu.addAction(kind.label, lambda k=kind.key: self._add(
                Surface(name=self._fresh_name(m.surfaces.values(), "s"), kind=k)))
        menu.addAction("Add material", lambda: self._add(
            Material(name=self._fresh_name(m.materials.values(), "material"), density=1.0)))
        menu.addAction("Add material from library…", lambda: LibraryDialog(self.doc, self).exec())
        target_universe = uid if uid in m.universes else (
            m.universe_of(uid).uid if uid in m.cells else m.root)
        menu.addAction(f"Add cell to '{m.universes[target_universe].name}'", lambda: self._add(
            Cell(name=self._fresh_name(m.cells.values(), "cell")), universe=target_universe))
        menu.addAction("Add primitive…",
                       lambda: PrimitivesDialog(self.doc, target_universe, self).exec())
        menu.addAction("Add universe", lambda: self._add(
            Universe(name=self._fresh_name(m.universes.values(), "universe"))))
        menu.addAction("Add rectangular lattice", lambda: self._add(RectLattice(
            name=self._fresh_name(m.lattices.values(), "lattice"), universes=[[m.root]])))
        menu.addAction("Add hexagonal lattice", lambda: self._add(HexLattice(
            name=self._fresh_name(m.lattices.values(), "lattice"), rings=[[m.root]])))
        menu.addAction("Add group", lambda: self._add(
            Group(name=self._fresh_name(m.groups.values(), "group")),
            group=uid if uid in m.groups else None))
        if uid and uid[0] not in "#@":
            menu.addSeparator()
            if m.groups:
                to_group = menu.addMenu("Move to group")
                for g in m.groups.values():
                    if g.uid != uid:
                        to_group.addAction(g.name, lambda g=g.uid: self._move_to_group(uid, g))
            if m.group_of(uid):
                menu.addAction("Remove from group", lambda: self._move_to_group(uid, None))
            delete = QAction("Delete", menu)
            delete.triggered.connect(lambda: self._delete(uid))
            menu.addAction(delete)
        menu.exec(self.viewport().mapToGlobal(pos))

    @staticmethod
    def _fresh_name(existing, base: str) -> str:
        names = {e.name for e in existing}
        i = 1
        while f"{base}{i}" in names:
            i += 1
        return f"{base}{i}"

    def _add(self, entity: Entity, universe: str | None = None, group: str | None = None) -> None:
        self._try(f"Add {entity.name}", lambda m: m.add(entity, universe=universe, group=group))
        self.doc.select(entity.uid)

    def _move_to_group(self, uid: str, group: str | None) -> None:
        def move(m: Model) -> None:
            if group and (group == uid or self._is_descendant(m, group, uid)):
                raise ValueError("a group cannot contain itself")
            old = m.group_of(uid)
            if old:
                old.members.remove(uid)
            if group:
                m.groups[group].members.append(uid)
        self._try("Move to group", move)

    @staticmethod
    def _is_descendant(m: Model, uid: str, ancestor: str) -> bool:
        g = m.group_of(uid)
        while g is not None:
            if g.uid == ancestor:
                return True
            g = m.group_of(g.uid)
        return False

    def _delete(self, uid: str) -> None:
        name = self.doc.model.get(uid).name
        self._try(f"Delete {name}", lambda m: m.remove(uid))

    def _try(self, text: str, fn) -> None:
        try:
            self.doc.edit(text, fn)
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "MonteCADlo", str(exc))
