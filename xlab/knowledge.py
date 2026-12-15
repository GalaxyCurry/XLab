# -*- coding: utf-8 -*-
"""知识学习记录：docs 目录动态发现与 Markdown 预览预处理。

- 以 ``docs`` 下的一级文件夹作为分组，递归收集每个文件夹中的 Markdown 文档；
  不写死文件夹和文档列表，后续新增文件夹/文档会自动被发现。
- ``docs`` 目录不存在、文件夹不可读或没有 Markdown 文档时返回空结果，不抛异常。
- ``prepare_markdown`` 把 docs 中常见的 HTML 片段（``<img>``、``<details>``、
  ``<p>``、``<b>``、``<i>`` 等）转换为 Qt Markdown 可渲染的格式，相对图片
  路径保持不变，由预览控件按 Markdown 所在目录加载并缩放。
"""
import os
import re
from dataclasses import dataclass
from pathlib import Path


DOCS_DIR_NAME = "docs"
DOCS_DIR_ENV = "XLAB_DOCS_DIR"
MARKDOWN_SUFFIXES = (".md", ".markdown")


@dataclass(frozen=True)
class KnowledgeDocument:
    """一篇 Markdown 文档。"""

    title: str
    path: Path
    relative_path: str
    group: str


@dataclass(frozen=True)
class KnowledgeGroup:
    """docs 下的一个一级文件夹分组。"""

    name: str
    path: Path
    documents: tuple = ()


def project_root():
    """项目根目录（xlab 包的上一级）。"""
    return Path(__file__).resolve().parent.parent


def docs_root(root=None):
    """返回 docs 根目录。

    优先级：显式 ``root`` 参数 > 环境变量 ``XLAB_DOCS_DIR`` > 项目根目录/docs。
    """
    if root is not None:
        return Path(root)
    override = os.environ.get(DOCS_DIR_ENV)
    if override:
        return Path(override)
    return project_root() / DOCS_DIR_NAME


def _first_heading(text, fallback):
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip().strip("*").strip()
            if title:
                return title
    return fallback


def _markdown_files(folder):
    """递归收集文件夹中的 Markdown 文档（按相对路径排序）。"""
    try:
        candidates = [path for path in folder.rglob("*")
                      if path.is_file()
                      and path.suffix.lower() in MARKDOWN_SUFFIXES]
    except OSError:
        return []
    candidates.sort(key=lambda path: path.relative_to(folder).as_posix().lower())
    return candidates


def discover_knowledge_groups(root=None):
    """动态扫描 docs 分组及其 Markdown 文档。

    返回 ``KnowledgeGroup`` 元组；无 docs 目录 / 无文档时返回空元组。
    """
    docs_path = docs_root(root)
    try:
        if not docs_path.is_dir():
            return ()
        folders = [entry for entry in docs_path.iterdir()
                   if entry.is_dir()
                   and not entry.name.startswith((".", "_"))
                   and entry.name != "__pycache__"]
    except OSError:
        return ()
    folders.sort(key=lambda entry: entry.name.lower())

    groups = []
    for folder in folders:
        documents = []
        for path in _markdown_files(folder):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            try:
                relative = path.relative_to(folder).as_posix()
            except ValueError:
                relative = path.name
            documents.append(KnowledgeDocument(
                title=_first_heading(text, path.stem),
                path=path,
                relative_path=relative,
                group=folder.name,
            ))
        if documents:
            groups.append(KnowledgeGroup(
                name=folder.name, path=folder, documents=tuple(documents)))
    return tuple(groups)


# ============================ Markdown 预处理 ============================
_IMG_TAG_RE = re.compile(r"<img\b([^>]*)>", re.IGNORECASE)
_ATTR_RE = re.compile(r"""([\w:-]+)\s*=\s*["']([^"']*)["']""")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_BLOCK_RE = re.compile(
    r"</?(?:details|summary|p|div|span|figure|figcaption)\b[^>]*>",
    re.IGNORECASE)
_BOLD_OPEN_RE = re.compile(r"<(?:b|strong)\b[^>]*>", re.IGNORECASE)
_BOLD_CLOSE_RE = re.compile(r"</(?:b|strong)\s*>", re.IGNORECASE)
_ITALIC_OPEN_RE = re.compile(r"<(?:i|em)\b[^>]*>", re.IGNORECASE)
_ITALIC_CLOSE_RE = re.compile(r"</(?:i|em)\s*>", re.IGNORECASE)


def _html_attrs(attrs_text):
    attributes = {}
    for name, value in _ATTR_RE.findall(attrs_text):
        attributes[name.lower()] = value
    return attributes


def _image_markdown(match):
    attributes = _html_attrs(match.group(1))
    src = attributes.get("src", "").strip()
    if not src:
        return ""
    alt = (attributes.get("alt") or attributes.get("title")
           or Path(src).stem)
    alt = alt.replace("[", "").replace("]", "").strip()
    return "\n\n![%s](%s)\n\n" % (alt, src)


def prepare_markdown(text):
    """把 docs Markdown 中的 HTML 片段转换为 Qt Markdown 可渲染的格式。"""
    source = str(text or "")
    source = _IMG_TAG_RE.sub(_image_markdown, source)
    source = _BR_RE.sub("\n", source)
    source = _HTML_BLOCK_RE.sub("\n", source)
    source = _BOLD_OPEN_RE.sub("**", source)
    source = _BOLD_CLOSE_RE.sub("**", source)
    source = _ITALIC_OPEN_RE.sub("*", source)
    source = _ITALIC_CLOSE_RE.sub("*", source)
    return source


__all__ = [
    "DOCS_DIR_NAME",
    "DOCS_DIR_ENV",
    "KnowledgeDocument",
    "KnowledgeGroup",
    "project_root",
    "docs_root",
    "discover_knowledge_groups",
    "prepare_markdown",
]
