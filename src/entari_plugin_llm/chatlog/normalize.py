import re
from collections.abc import Iterable
from datetime import datetime, UTC

from satori.parser import Element

MAX_PLAIN_TEXT = 8000
MAX_ELEMENTS_JSON = 64 * 1024


def utc_now_naive() -> datetime:
    """返回当前 UTC 时间的 naive datetime 对象"""
    return datetime.now(UTC).replace(tzinfo=None)


def to_utc_naive(dt: datetime) -> datetime:
    """将 带时区先转 UTC 再去 tzinfo；无时区视为 UTC"""
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(UTC).replace(tzinfo=None)


_FILTER = re.compile(r"[\x00-\x1F\x7F-\x9F]|[\[\]<>()（）\"]|#|\s+")


# 去 C0/C1/NUL 与换行；去 `[]<>()（）"`；`#` → `＃`；折叠空白；截断 64；空则 `""`
def clean_name(name: str | None) -> str:
    return _FILTER.sub("", name)[:64] if name else ""


# 去 NUL 与控制字符（保留普通空白语义），连续空白折叠为一个空格，`strip()`，可选截断
def sanitize_text(text: str, limit: int | None = None) -> str:
    text = re.sub(r"[\x00-\x1F\x7F-\x9F]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if limit is not None:
        text = text[:limit]
    return text


def normalize_elements(elements: Iterable[Element]) -> str:
    result = ""
    for element in elements:
        type_, attrs, children = element.tag(), element.attrs, element.children
        match type_:
            case "text":
                result += attrs.get("text", "")
            case "br":
                result += " "
            case "p":
                result += " " + normalize_elements(children) + " "
            case "at":
                if attrs.get("type") == "all":
                    result += "@全体成员"
                else:
                    result += "@" + attrs.get("name", attrs.get("id", ""))
            case "img" | "image" | "audio" | "video" | " file":
                url = attrs.get("src") or attrs.get("url")
                name = attrs.get("name") or attrs.get("title")
                content = f":{name}" if name else ""
                if url and not (url.startswith("file://") or url.startswith("data:") or url.startswith("base64:")):
                    result += f"[{type_}{content}]({url})"
                else:
                    result += f"[{type_}{content}]"
            case "face" | "emoji":
                result += f"[{type_}:{attrs['id']}, {attrs.get('name', '')}]"
            case "a" | "link":
                result += f"[{normalize_elements(children)}]({attrs.get('href', '')})"
            case "sharp":
                result += f"#{attrs['id']}"
            case "message":
                if attrs.get("forward", False):
                    result += f"[合并消息]({normalize_elements(children)})"
                else:
                    result += f"[消息]({normalize_elements(children)})"
            case "quote":
                # 引用消息单独处理，忽略内容
                continue
            case _:
                result += f"[{type_}]({normalize_elements(children)})"
    return sanitize_text(result, limit=MAX_PLAIN_TEXT)


# 递归 `{type, attrs, children}`；attrs JSON-safe（非基础类型转 `str`）；跳过 `quote`；序列化超过 `MAX_ELEMENTS_JSON` 返回 `[]`
def dump_elements(elements: Iterable[Element]) -> list[dict]:
    results = []
    for element in elements:
        type_, attrs, children = element.tag(), element.attrs, element.children
        if type_ == "quote":
            continue
        results.append(
            {
                "type": type_,
                "attrs": {k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v) for k, v in attrs.items()},
                "children": dump_elements(children),
            }
        )
    if len(str(results).encode("utf-8")) > MAX_ELEMENTS_JSON:
        return []
    return results


def _parse_element(data: dict) -> Element:
    type_ = data.get("type", "")
    attrs = data.get("attrs", {})
    children_data = data.get("children", [])
    children = [_parse_element(child) for child in children_data]
    return Element(type_, attrs, *children)


def _clean_element(element: Element) -> Element:
    tag = element.tag()
    if tag in ("quote", "message"):
        element.children = [_clean_element(child) for child in element.children]
    elif tag in ("img", "image", "audio", "video", "file"):
        url = element.attrs.get("src") or element.attrs.get("url")
        if url and (url.startswith("file://") or url.startswith("data:") or url.startswith("base64:")):
            element.attrs.pop("src", None)
            element.attrs.pop("url", None)
    elif tag.endswith("json") or tag.endswith("xml") or tag.endswith("ark") or tag.endswith("card"):
        element.attrs.clear()
    return element


def elements_to_chain(data: list[dict], *, text_limit: int = 400) -> str:
    results = ""
    for j in data:
        element = _parse_element(j)
        element = _clean_element(element)
        results += element.dumps(strip=False)
    return results[:text_limit]


if __name__ == '__main__':
    from satori.parser import parse
    msg = """
    <p>这是一个测试消息。</p>
    <p>包含各种元素：</p>
    <p><at type="all" name="全体成员" /></p>
    <p><img src="https://example.com/image.png" name="示例图片" /></p>
    <p><a href="https://example.com">示例链接</a></p>
    <p><sharp id="12345" /></p>
    """
    elements = parse(msg)
    normalized_text = normalize_elements(elements)
    dumped_elements = dump_elements(elements)

    print("Normalized Text:")
    print(normalized_text)
    print("\nDumped Elements:")
    print(dumped_elements)
    print("\nElements to Chain:")
    chain_text = elements_to_chain(dumped_elements)
    print(chain_text)
