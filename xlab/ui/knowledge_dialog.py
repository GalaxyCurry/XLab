# -*- coding: utf-8 -*-
"""知识学习记录窗口：按 docs 文件夹分组预览 Markdown 文档。"""
import os
from pathlib import Path
from urllib.parse import unquote

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QImage, QTextDocument
from PySide6.QtWidgets import (
    QDialog, QFrame, QLabel, QSplitter, QTextBrowser, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..knowledge import (
    discover_knowledge_groups, docs_root, prepare_markdown,
)


MAX_PREVIEW_IMAGE_WIDTH = 420
_MARKDOWN_SUFFIXES = (".md", ".markdown")


class MarkdownPreview(QTextBrowser):
    """Markdown 预览控件：渲染 Markdown，并按 Markdown 所在目录加载图片。"""

    documentRequested = Signal(str)

    def __init__(self, parent=None, max_image_width=MAX_PREVIEW_IMAGE_WIDTH):
        super().__init__(parent)
        self.max_image_width = int(max_image_width)
        self.current_path = None
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(
            "QTextBrowser { background-color: #ffffff; color: #1f2328; "
            "padding: 18px 22px; border: 1px solid #d0d7de; "
            "border-radius: 6px; }")
        self.document().setDocumentMargin(16)
        self.anchorClicked.connect(self._on_anchor_clicked)

    def load_markdown(self, path):
        """加载并渲染指定 Markdown 文件；读取失败时返回 False。"""
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            self.current_path = None
            self.setPlainText("无法读取文档：%s" % exc)
            return False
        self.setMarkdown(prepare_markdown(text))
        document = self.document()
        self._register_image_resources(document, path.parent)
        self.current_path = path
        self.verticalScrollBar().setValue(0)
        return True

    def _register_image_resources(self, document, base_dir):
        """把文档中引用的本地图片按固定最大宽度注册为文档资源。"""
        names = []
        block = document.begin()
        while block.isValid():
            iterator = block.begin()
            while not iterator.atEnd():
                fragment = iterator.fragment()
                char_format = fragment.charFormat()
                if char_format.isImageFormat():
                    name = char_format.toImageFormat().name()
                    if name:
                        names.append(name)
                iterator += 1
            block = block.next()

        for name in dict.fromkeys(names):
            url = QUrl(name)
            if url.scheme() in ("http", "https", "data"):
                continue
            local = unquote(url.toLocalFile() or name)
            try:
                image_path = (Path(local) if os.path.isabs(local)
                              else base_dir / local)
                if not image_path.is_file():
                    continue
                image = QImage(str(image_path))
            except Exception:
                continue
            if image.isNull():
                continue
            if image.width() > self.max_image_width:
                image = image.scaledToWidth(
                    self.max_image_width,
                    Qt.TransformationMode.SmoothTransformation)
            document.addResource(
                QTextDocument.ResourceType.ImageResource, QUrl(name), image)

    def _on_anchor_clicked(self, url):
        if url.hasFragment() and not url.path():
            self.scrollToAnchor(url.fragment())
            return
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)
            return
        if self.current_path is None:
            return
        path_text = unquote(url.path())
        if not path_text:
            return
        target = Path(path_text)
        if not target.is_absolute():
            target = self.current_path.parent / target
        try:
            target = target.resolve()
        except OSError:
            return
        if target.suffix.lower() in _MARKDOWN_SUFFIXES and target.is_file():
            self.documentRequested.emit(str(target))
        elif target.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))


class KnowledgeDialog(QDialog):
    """知识学习记录窗口：左侧按 docs 文件夹分组，右侧预览 Markdown 文档。"""

    def __init__(self, parent=None, docs_dir=None):
        super().__init__(parent)
        self.setWindowTitle("知识学习记录")
        self.resize(1180, 780)
        self.setMinimumSize(880, 560)
        self._docs_dir = docs_dir
        self._document_items = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("知识文档")
        self.tree.setMinimumWidth(260)
        self.tree.setMaximumWidth(360)
        self.tree.setStyleSheet(
            "QTreeWidget { border: 1px solid #d0d7de; border-radius: 6px; }"
            "QTreeWidget::item { padding: 4px 2px; }")
        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        splitter.addWidget(self.tree)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.path_label = QLabel("")
        self.path_label.setStyleSheet("color: #57606a; padding: 2px 4px;")
        right_layout.addWidget(self.path_label)
        self.preview = MarkdownPreview()
        self.preview.documentRequested.connect(self._open_document_path)
        right_layout.addWidget(self.preview, 1)
        splitter.addWidget(right_panel)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 860])
        layout.addWidget(splitter, 1)

        self.reload()

    def _discover_groups(self):
        return discover_knowledge_groups(self._docs_dir)

    def reload(self):
        """重新扫描 docs 目录并刷新导航树（支持动态新增文件夹/文档）。"""
        previous = self.preview.current_path
        groups = self._discover_groups()

        self.tree.blockSignals(True)
        self.tree.clear()
        self._document_items = {}
        first_document = None
        for group in groups:
            group_item = QTreeWidgetItem(self.tree)
            group_item.setText(0, group.name)
            group_item.setToolTip(0, str(group.path))
            group_item.setFlags(
                group_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            for document in group.documents:
                item = QTreeWidgetItem(group_item)
                item.setText(0, document.title)
                item.setToolTip(0, document.relative_path)
                item.setData(0, Qt.ItemDataRole.UserRole, document)
                self._document_items[str(document.path.resolve())] = item
                if first_document is None:
                    first_document = document
            group_item.setExpanded(True)
        self.tree.blockSignals(False)

        if not groups:
            self.path_label.setText("未发现 docs 文档")
            self.preview.current_path = None
            self.preview.setPlainText(
                "docs 目录不存在或其中没有 Markdown 文档：\n%s"
                % docs_root(self._docs_dir))
            return

        target = None
        if previous is not None:
            target = self._document_items.get(str(Path(previous).resolve()))
        if target is None and first_document is not None:
            target = self._document_items.get(
                str(first_document.path.resolve()))
        if target is not None:
            self.tree.setCurrentItem(target)

    def _on_current_item_changed(self, current, _previous=None):
        if current is None:
            return
        document = current.data(0, Qt.ItemDataRole.UserRole)
        if document is None:
            return
        self._open_document(document)

    def _open_document(self, document):
        self.path_label.setText("%s / %s"
                                % (document.group, document.relative_path))
        self.preview.load_markdown(document.path)

    def _open_document_path(self, path_text):
        try:
            key = str(Path(path_text).resolve())
        except OSError:
            return
        item = self._document_items.get(key)
        if item is None:
            return
        if self.tree.currentItem() is item:
            self._on_current_item_changed(item)
        else:
            self.tree.setCurrentItem(item)


__all__ = [
    "MAX_PREVIEW_IMAGE_WIDTH",
    "MarkdownPreview",
    "KnowledgeDialog",
]
