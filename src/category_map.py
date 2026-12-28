"""GB/T 19095 垃圾分类四类唯一事实源（阶段 0 起全项目共用）。

四类标准中文名与英文键、展示颜色、投放建议、常见易错物品查询表都在此维护；
GUI、数据清洗与推理封装只从这里读取，不在其他模块另抄一份类别名列表。
"""

from __future__ import annotations

import re

__all__ = [
    "CLASS_NAMES_EN",
    "CLASS_NAMES_ZH",
    "CLASS_IDS",
    "LOW_CONF_THRESHOLD",
    "LOW_CONF_MESSAGE",
    "CATEGORY_INFO",
    "COMMON_MISTAKES",
    "resolve_class_id",
    "get_category_info",
    "color_bgr",
    "lookup_mistake",
]

# 英文类别键顺序即 YOLO 类别 id 顺序 0..3
CLASS_NAMES_EN = ["recyclable", "hazardous", "kitchen", "other"]
CLASS_NAMES_ZH = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]
CLASS_IDS = {"recyclable": 0, "hazardous": 1, "kitchen": 2, "other": 3}

# 低置信度阈值与提示语（GUI / 推理封装统一引用）
LOW_CONF_THRESHOLD = 0.40
LOW_CONF_MESSAGE = "低置信度，请人工核对分类"

# 颜色口径说明：
# - 可回收物 蓝色 #1E88E5；有害垃圾 红色 #E53935；
# - 厨余垃圾 采用棕褐色 #6D4C41（GB/T 19095 国标口径；上海等地现场容器常用绿色，
#   如需地区化展示可在 GUI 侧按本地目录调整，本模块保留国标棕褐色）；
# - 其他垃圾 灰色 #616161。
CATEGORY_INFO: dict[int, dict] = {
    0: {
        "id": 0,
        "en": "recyclable",
        "zh": "可回收物",
        "sh_note": "上海常称可回收物；投放前请清空内容物、简单清洁并压扁。",
        "color_hex": "#1E88E5",
        "color_rgb": (30, 136, 229),
        "advice": "清空、清洁、压扁后投放至蓝色可回收物收集容器。",
        "examples": ["塑料饮料瓶", "易拉罐", "旧报纸", "纸箱", "玻璃瓶"],
    },
    1: {
        "id": 1,
        "en": "hazardous",
        "zh": "有害垃圾",
        "sh_note": "上海常称有害垃圾；请保持包装完整并投入红色有害垃圾收集容器。",
        "color_hex": "#E53935",
        "color_rgb": (229, 57, 53),
        "advice": "保持包装完整，投放至红色有害垃圾收集容器，勿混入其他垃圾。",
        "examples": ["废电池", "过期药品", "废荧光灯管", "废油漆桶", "废水银温度计"],
    },
    2: {
        "id": 2,
        "en": "kitchen",
        "zh": "厨余垃圾",
        "sh_note": "上海常称湿垃圾，具体以当地现行分类目录为准",
        "color_hex": "#6D4C41",
        "color_rgb": (109, 76, 65),
        "advice": "沥干水分、去除包装袋后投放至厨余垃圾（湿垃圾）收集容器。",
        "examples": ["剩菜剩饭", "果皮", "菜叶", "蛋壳", "茶叶渣"],
    },
    3: {
        "id": 3,
        "en": "other",
        "zh": "其他垃圾",
        "sh_note": "上海常称干垃圾，具体以当地现行分类目录为准",
        "color_hex": "#616161",
        "color_rgb": (97, 97, 97),
        "advice": "投放至其他垃圾（干垃圾）收集容器，尽量沥干并扎紧袋口。",
        "examples": ["用过的纸巾", "烟头", "陶瓷碎片", "一次性餐具", "尘土"],
    },
}

# 常见易错物品查询表：
# 用途：供阶段 1 数据清洗 / 43→4 细类映射与 GUI 人工核对参考表查询使用，
# **不是**四类检测模型对物品细名的自动识别能力（检测模型只输出四类）。
# 每个条目：{"id": 类别 id, "en": 英文类别键, "note": 口径说明}。
COMMON_MISTAKES: dict[str, dict] = {
    "大骨头": {
        "id": 3,
        "en": "other",
        "note": "大骨头（如猪腿骨/牛骨）坚硬难腐蚀、难粉碎，属其他垃圾/干垃圾；"
        "极软烂的小骨头、鱼刺等可投厨余垃圾，具体以当地现行目录为准。",
    },
    "充电电池": {
        "id": 1,
        "en": "hazardous",
        "note": "充电电池含重金属与电解液，属有害垃圾，应保持完整投入有害垃圾容器。",
    },
    "纽扣电池": {
        "id": 1,
        "en": "hazardous",
        "note": "纽扣电池含汞/银等重金属，属有害垃圾。",
    },
    "锂电池": {
        "id": 1,
        "en": "hazardous",
        "note": "锂电池（含手机/电动车电池）属有害垃圾，注意防短路并保持完整。",
    },
    "普通干电池": {
        "id": 3,
        "en": "other",
        "note": "无汞碱性普通干电池在多数城市归其他垃圾/干垃圾，以当地现行规定为准；"
        "含汞或标识不明者建议咨询当地收集点。",
    },
    "废纸巾": {
        "id": 3,
        "en": "other",
        "note": "废纸巾/卫生纸遇水即化、纤维短难回收且常沾污，属其他垃圾/干垃圾。",
    },
    "湿巾": {
        "id": 3,
        "en": "other",
        "note": "湿巾含无纺布与化学添加剂，难降解且不可回收，属其他垃圾/干垃圾。",
    },
    "外卖餐盒": {
        "id": 3,
        "en": "other",
        "note": "外卖餐盒严重油污时属其他垃圾/干垃圾；洗净晾干的可回收塑料餐盒"
        "另按可回收物投放，以当地规定为准。",
    },
    "塑料瓶": {
        "id": 0,
        "en": "recyclable",
        "note": "清洁的塑料饮料瓶属可回收物，投放前请清空、压扁。",
    },
    "过期药品": {
        "id": 1,
        "en": "hazardous",
        "note": "过期药品连同包装属有害垃圾，勿随意倾倒或混入其他垃圾。",
    },
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
for _cid, _info in CATEGORY_INFO.items():
    assert _HEX_RE.match(_info["color_hex"]), f"非法 color_hex: {_info['color_hex']}"
    assert len(_info["color_rgb"]) == 3 and all(isinstance(v, int) for v in _info["color_rgb"])


def resolve_class_id(key: int | str) -> int:
    """把 int（0..3）/ 英文键 / 标准中文名解析为类别 id，非法输入抛 ValueError。"""
    if isinstance(key, bool):
        raise ValueError(f"未知类别: {key!r}")
    if isinstance(key, int):
        if 0 <= key <= 3:
            return key
        raise ValueError(f"类别 id 超出范围 0..3: {key!r}")
    if isinstance(key, str):
        k = key.strip()
        if k in CLASS_IDS:
            return CLASS_IDS[k]
        if k in CLASS_NAMES_ZH:
            return CLASS_NAMES_ZH.index(k)
        raise ValueError(f"未知类别: {key!r}")
    raise ValueError(f"未知类别: {key!r}")


def get_category_info(cls_id: int) -> dict:
    """按类别 id（也接受英文键/中文名）返回 CATEGORY_INFO 条目。"""
    return CATEGORY_INFO[resolve_class_id(cls_id)]


def color_bgr(cls_id: int) -> tuple[int, int, int]:
    """返回 OpenCV 使用的 BGR 顺序颜色元组。"""
    r, g, b = get_category_info(cls_id)["color_rgb"]
    return (int(b), int(g), int(r))


def lookup_mistake(item_keyword: str) -> dict | None:
    """精确或子串匹配 COMMON_MISTAKES（如 "厨房大骨头" 命中 "大骨头"），未命中返回 None。"""
    if not isinstance(item_keyword, str):
        return None
    key = item_keyword.strip()
    if not key:
        return None
    if key in COMMON_MISTAKES:
        return COMMON_MISTAKES[key]
    # 关键词包含表中的键（如 "厨房大骨头" 包含 "大骨头"）
    for k, v in COMMON_MISTAKES.items():
        if k in key:
            return v
    # 表中键包含输入关键词（如输入 "骨头" 命中 "大骨头"）
    for k, v in COMMON_MISTAKES.items():
        if key in k:
            return v
    return None
