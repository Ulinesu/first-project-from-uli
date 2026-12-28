# 公开数据审计、华为 44→4 白名单映射与数据集工具链使用指南

> 适用代码入口：`src/data_pipeline.py`（核心流水线）、`src/prelabel.py`（预标注与确认门禁）、`src/data_tools.py`（薄入口，把首参 `check` 转发为 `audit` 并归一化返回码为 `int`）。
> 类别口径：`src/category_map.py` 中 `CLASS_NAMES_EN = ["recyclable", "hazardous", "kitchen", "other"]`、`CLASS_NAMES_ZH = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]`。
> **配置红线**：`configs/data.yaml` 固定为 `path: datasets/yolo` 与上述 4 个英文名，**任何脚本或人工都不要修改它**。`export` 正式导出的目标目录应与之对应（`--out-dir datasets/yolo`）。
> **真实性声明**：本指南只描述工具契约和已核实的代码行为。当前正式真实数据集统计文件 `docs/results/dataset_stats.csv` **尚未生成**（只有将来在真实确认数据上执行 `export`/`stats` 时才产生）。华为原始标注与公开四类原始标签都不等于校园人工标注，论文中须如实区分 `source_label_origin`。

---

## 1. 数据源事实与合规下载方式

### 1.1 公开四类数据集（主训练补充来源，非必需阶段 1 闭环前提，但强烈建议用于预训练）

- 官方页面：https://platform.ultralytics.com/lifei-ke/datasets/garbagedataset
- 平台元数据 API（免登录公开元数据）：https://platform.ultralytics.com/api/datasets/lifei-ke/garbagedataset
  - 实测元数据：`imageCount = 2740`、`annotationCount = 3921`、`totalBytes = 91880874`、`splits = {train: 2191, val: 549, test: 0}`，`classNames = ['recyclable waste', 'hazardous waste', 'kitchen waste', 'other waste']`。
  - 注意原作者在页面上声称的 mAP50（如 0.87455 等）是**原作者在自己划分/配置下的结果**，绝不能写成本项目模型的实验指标。
- **合规下载纪律（2026-12-28 按当前官方平台实测流程更新）**：
  - 当前 Ultralytics 平台页面上的 **Download / Export 按钮直接导出的是 `.ndjson` 快照文件**（约 805 KB），官方文档也明确说明这一点（https://docs.ultralytics.com/zh/platform/data/datasets/ ；官方导出说明 https://www.ultralytics.com/blog/export-labeled-datasets ）。匿名直拉 `/download` 返回 `401 Unauthorized`，必须本人免费账号登录后导出。
  - `.ndjson` 第 1 行是数据集元数据（含类别名与总字节数），其后每行对应一张图，含**官方图床签名下载 URL、宽高、split 与全部标注框**。官方签名链接默认有约 7 天有效期（本次实测 `Expires` 约为导出后 7 天）；过期只需在已登录页面重新点一次 Export 获取新链接。
  - 拿到 `.ndjson` 后需用其官方 URL 把图片本体拉下来落成标准 YOLO 目录（官方转换器 `convert_ndjson_to_yolo` 需要 `aiohttp` 且其源码用系统默认编码读文件，在中文 Windows GBK 下遇到中文描述会报错，所以推荐用 UTF-8 读取 + 多线程下载并提前建好 `images/` 子目录的脚本，脚本中务必对写临时文件前执行 `mkdir`）。标准落盘布局为 `datasets/raw_public4/images/{train,val}/` 与 `datasets/raw_public4/labels/{train,val}/`，外加 4 行类名文件 `source_names.names`。
  - **严禁爬取数据集预览缩略图拼数据集**；用你本人登录后导出的 `.ndjson` 内官方 URL 下载原图属于平台官方推荐的数据导出方式（已实测单图 HEAD 为 `image/jpeg` 原图，落盘后总字节数与元数据 `bytes` 精确相等）。
  - **若拿到的是 zip 压缩包**：zip 本身也可传给 `audit`/`convert` 的 `--extract-to` 自动解压到指定目录后处理。
- **不沿用平台自带的 8:2（2191:549）划分**：平台自带划分没有考虑本项目校园实拍场景与跨源重复。工具链在清洗时保留原始划分到清单字段 `orig_split`（仅作记录参考，子串误判已规避：`train` 精确父目录名归 train，`val`/`valid`/`validation` 归 val，`test` 归 test，其余为 `unknown`；不会对名字含 `test_` 的普通文件夹做子串匹配误判），随后统一走 `split` 按来源与批次/pHash 分组重新做 **7:2:1** 防泄漏划分。
- 类别映射按**类别名称别名**而非硬编码数值顺序：`strip().lower()` 后 `'recyclable waste'`/`'recyclable'`→0、`'hazardous waste'`/`'hazardous'`→1、`'kitchen waste'`/`'kitchen'`→2、`'other waste'`/`'other'`→3。若 `source_names` 中出现无法识别的类名直接抛 `ValueError`，不盲猜。

### 1.2 华为第三方垃圾分类数据集（可选补缺来源，只进 train）

- 第三方网盘分享：https://pan.baidu.com/s/1lh1D1wvXUV3rjJOUpWsBlA （提取码 `znk3`，来源 CSDN 文章 https://blog.csdn.net/qq_38410428/article/details/106974147 ）。
- 上游 GitHub 仓库：`e96031413/HUAWEI-Trash-Detection-YOLOv5`。
- **44 vs 43 的口径差异**：上游 README 文字写“43 类 / 11759 张图”，但随包 yaml 写 `nc: 44`，实际标签 `.names` 有 **44** 项（`source_id` 为 `0..43`）。本项目 `configs/mapping_43_to_4.json` 按 **44 项完整白名单**管理，文件名保留历史约定 `mapping_43_to_4.json`。
- 定位：**仅作可选训练集补缺**，不是阶段 1 必需项；它只进 `train` 绝不进 `val`/`test`，且每类华为训练补充框数受**校园人工训练框 20% 上限**约束（详见 §6.3 `split`）。

---

## 2. 华为 44→4 白名单映射与 `approved` 门禁

### 2.1 白名单策略总览（D / C / X 三档）

`configs/mapping_43_to_4.json` 当前状态：
- `review_status = "approved"`（由主代理完成三层独立核对后批准；`entries` 共 **44** 项，`source_id` 严格 `0..43`）。
- **D（Direct 白名单直映射，29 项）**：类别语义明确无跨类歧义，默认 `enable: true`，映射到固定 `target_id`。分布：目标 0（可回收）15 项、目标 1（有害）**1 项**（仅 `source_id=33` `過期藥物` 直接归有害）、目标 2（厨余）6 项、目标 3（其他）7 项。
- **C（Conditional 条件候选，14 项）**：目标类别随实物材质/使用场景而定（例如“包”可能是织物可回收也可能是复合材质其他，“一次性快餐盒”受油污影响等），**默认 `enable: false`、不直接转标签**：转换时不给 override 就**跳过这些 C 框**（计入 `skipped_pending_C`），只有人工逐框审看图片后通过 `--override-csv` 指定候选集内的目标类才转换。14 项 `source_id` 精确集合：`{0, 2, 4, 6, 10, 11, 13, 20, 24, 26, 27, 31, 32, 41}`。
- **X（Exclude 排除，1 项）**：仅 `source_id = 5`（`Trash Can` 垃圾桶），`candidate_target_ids` 为 `[]`，**禁止映射也禁止 override**，出现即剔框（计入 `dropped_by_X`），防止把“垃圾桶容器”错学成“垃圾”。

相对初版草案的 4 处主代理修正理由（均已核对并落盘）：

| source_id | 源类名 | 修正内容 | 修正理由 |
|---|---|---|---|
| 2 | `充電寶`（Power Bank） | C，候选集 `['hazardous'→1]`，即 `candidate_target_ids=[1]` | 充电宝核心是锂离子电池，涉及电芯安全与重金属/电解液危害，不宜作为普通可回收候选 |
| 13 | `舊衣服` | C，候选集 `[0, 3]`（可回收/其他） | 干净完整旧衣物属可回收（0），污损/严重破旧不可再利用纺织品可归其他（3），需看图条件裁定 |
| 20 | `洗護用品` | C，候选集 `[0, 3]`（可回收/其他） | 洗净排空后的塑料瓶罐本体可归 0，但残留大量洗护液体内容物的整瓶倾向按其他垃圾 3 处理，需人工看图判 |
| 33 | `過期藥物` | D，固定 `target_id = 1`（有害） | 与项目统一口径“过期药品连同包装归有害垃圾（1）”完全一致，故唯一允许直接默认进有害类的源类 |

### 2.2 全部 44 项白名单明细（由 `configs/mapping_43_to_4.json` 自动导出核对）

| source_id | 英文源类名（`source_name_en`） | 上游中文名（繁体原样 `source_name_zh`） | decision | 映射目标 `target_id` | 候选集 `candidate_target_ids` | `enable`（配置字段） | 依据与条件说明（`condition_or_reason`） |
|---|---|---|---|---|---|---|---|
| 0 | `Disposable Fast Food Box` | 一次性快餐盒 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 清洁且纳入专项回收的塑料餐盒→0；油污污损或非专项一次性餐具→3；外观难判清洁度，默认不自动合并 |
| 1 | `Book Paper` | 書籍紙張 | D | 0（可回收） | `[0]` | `true` | 清洁书本报纸纸张→0；严重油污污损样本在抽检中剔除 |
| 2 | `Power Bank` | 充電寶 | C | 默认不直接映射（待人工 override） | `[1]` | `false` | 含锂电池的充电宝整体按 category_map 锂电池口径归1(hazardous)，不按深圳小型电子归0；需人工确认图内确为充电宝 |
| 3 | `Leftovers` | 剩飯剩菜 | D | 2（厨余） | `[2]` | `true` | 剩饭剩菜属厨余湿垃圾 |
| 4 | `Package` | 包 | C | 默认不直接映射（待人工 override） | `[0]` | `false` | 确认为书包/手提包等织物或皮革包袋→0；英文 Package 若实指快递包装/塑料袋或材质不明则排除 |
| 5 | `Trash Can` | 垃圾桶 | X | 排除，不进四类 | `[]` | `false` | 标签多为在用垃圾桶容器而非废弃垃圾本体，非目标物且材质不定，禁止并入 |
| 6 | `Plastic Utensils` | 塑料器皿 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 清洁塑料器皿→0；油污残留或污损塑料餐具→3 |
| 7 | `Plastic Toys` | 塑料玩具 | D | 0（可回收） | `[0]` | `true` | 塑料玩具属清洁塑料制品可回收 |
| 8 | `Plastic Hangers` | 塑料衣架 | D | 0（可回收） | `[0]` | `true` | 塑料衣架属塑料制品可回收 |
| 9 | `Big Bones` | 大骨頭 | D | 3（其他） | `[3]` | `true` | 大骨头难腐归其他垃圾，与 GB/T 19095 及 category_map 一致 |
| 10 | `Dry Battery` | 乾電池 | C | 默认不直接映射（待人工 override） | `[3, 1]` | `false` | 明确无汞普通干电池→3（同 category_map 普通干电池）；明确镍镉/氧化汞/纽扣电池→1；外观难分化学成分时不合并 |
| 11 | `Express Paper Bag` | 快遞紙袋 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 清洁干燥快递纸袋/包装纸→0；油污或严重污损→3 |
| 12 | `Plug Wire` | 插頭電線 | D | 0（可回收） | `[0]` | `true` | 电线插头属小型废弃电子与金属塑料复合物，上海指引列可回收 |
| 13 | `Old Clothes` | 舊衣服 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 清洁外衣裤等织物→0；上海指引中内衣/袜子/毛巾及污损织物→3 |
| 14 | `Can` | 易拉罐 | D | 0（可回收） | `[0]` | `true` | 金属易拉罐可回收 |
| 15 | `Pillow` | 枕頭 | D | 0（可回收） | `[0]` | `true` | 旧枕头属上海可回收织物床品类 |
| 16 | `Peel and Pulp` | 果皮果肉 | D | 2（厨余） | `[2]` | `true` | 果皮果肉属厨余湿垃圾 |
| 17 | `Stuffed Toy` | 毛絨玩具 | D | 0（可回收） | `[0]` | `true` | 毛绒玩具属可回收织物玩具 |
| 18 | `Defiled Plastic` | 污損塑料 | D | 3（其他） | `[3]` | `true` | 源类名明确污损塑料，按上海口径归其他垃圾 |
| 19 | `Contaminated paper` | 污損用紙 | D | 3（其他） | `[3]` | `true` | 源类名明确污损用纸，按上海口径归其他垃圾 |
| 20 | `Toilet care products` | 洗護用品 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 洗发水瓶/沐浴露瓶等普通洗护塑料瓶清洁倒空→0；残留难清或污损→3（英文 Toilet care products 译名宽泛须看图，危险化学容器另议） |
| 21 | `Cigarette butts` | 煙蒂 | D | 3（其他） | `[3]` | `true` | 烟蒂按上海指引归干垃圾（其他） |
| 22 | `Toothpicks` | 牙籤 | D | 3（其他） | `[3]` | `true` | 牙签按上海指引竹制品/干垃圾口径归其他垃圾 |
| 23 | `Glassware` | 玻璃器皿 | D | 0（可回收） | `[0]` | `true` | 玻璃器皿归可回收，注意与陶瓷器皿区分 |
| 24 | `Baffle` | 砧板 | C | 默认不直接映射（待人工 override） | `[0]` | `false` | 英文 Baffle 意为挡板与中文砧板冲突，必须逐图人工确认确为清洁木质砧板才→0；实为挡板/隔板或非木质/不明一律排除 |
| 25 | `Chopsticks` | 筷子 | D | 3（其他） | `[3]` | `true` | 筷子（竹木一次性筷为主）按上海指引及 category_map 一次性餐具示例归其他垃圾 |
| 26 | `Carton box` | 紙盒紙箱 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 清洁干燥纸盒纸箱→0；油污沾染（如油渍披萨盒）或严重污损→3 |
| 27 | `Flower pot` | 花盆 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 塑料或金属花盆→0；陶瓷花盆/硬陶碎片→3；材质不明排除 |
| 28 | `Tea residue` | 茶葉渣 | D | 2（厨余） | `[2]` | `true` | 茶叶渣属厨余湿垃圾 |
| 29 | `Cai Bang Cai Ye` | 菜幫菜葉 | D | 2（厨余） | `[2]` | `true` | 菜帮菜叶属厨余湿垃圾 |
| 30 | `Egg Shell` | 蛋殼 | D | 2（厨余） | `[2]` | `true` | 蛋壳属厨余湿垃圾 |
| 31 | `Sauce Bottle` | 調料瓶 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 玻璃/塑料调料瓶倒空洗净→0；油污酱料残留难清→3 |
| 32 | `Ointment` | 軟膏 | C | 默认不直接映射（待人工 override） | `[1, 3]` | `false` | 过期/残余药膏及其内包装→1（与 category_map 过期药品一致）；完全清空且确认无药剂残留的软管→3（保守不自动归0） |
| 33 | `Expired Medicine` | 過期藥物 | D | 1（有害） | `[1]` | `true` | 过期药物按 category_map 过期药品连同包装口径统一归1(hazardous)，拆分外盒另归0的细则不在跨集自动合并中启用 |
| 34 | `Wine Bottle` | 酒瓶 | D | 0（可回收） | `[0]` | `true` | 酒瓶玻璃容器可回收 |
| 35 | `Metal Kitchenware` | 金屬廚具 | D | 0（可回收） | `[0]` | `true` | 金属厨具属金属可回收物 |
| 36 | `Metal Utensils` | 金屬器皿 | D | 0（可回收） | `[0]` | `true` | 金属器皿属金属可回收物（抽检排除陶瓷混标） |
| 37 | `Metal Food Cans` | 金屬食品罐 | D | 0（可回收） | `[0]` | `true` | 金属食品罐属金属可回收物 |
| 38 | `Pots` | 鍋 | D | 0（可回收） | `[0]` | `true` | 锅具金属制品属金属可回收物（抽检排除陶瓷锅混标） |
| 39 | `Ceramic utensils` | 陶瓷器皿 | D | 3（其他） | `[3]` | `true` | 陶瓷器皿按上海指引归其他垃圾，严禁误并玻璃可回收 |
| 40 | `shoes` | 鞋 | D | 0（可回收） | `[0]` | `true` | 旧鞋属上海可回收织物/鞋类（严重污损破损失去回收价值者抽检剔除） |
| 41 | `edible oil drums` | 食用油桶 | C | 默认不直接映射（待人工 override） | `[0, 3]` | `false` | 食用油桶倒空并清洗干净→0（上海指引塑料瓶罐示例含食用油桶）；油污残留难清→3 |
| 42 | `drink bottles` | 飲料瓶 | D | 0（可回收） | `[0]` | `true` | 饮料瓶属塑料瓶罐可回收，与 category_map 塑料瓶一致（严重污损者抽检复核） |
| 43 | `fish bones` | 魚骨 | D | 2（厨余） | `[2]` | `true` | 鱼骨按上海指引列湿垃圾（厨余），与 category_map 大骨头备注鱼刺可投厨余一致，区别于难腐大骨头 |

### 2.3 三层门禁与两阶段原子落盘机制

1. **映射批准门禁 `approved`**：`convert_dataset(source_kind='huawei43', ...)` 在读取映射表后先执行 `validate_mapping(mapping)` 与 `assert_mapping_approved(mapping)`。只要 `review_status` 不是 `"approved"`（例如 `"draft"`），立即抛 `PermissionError`（实测消息：`映射白名单尚未通过审核（review_status 必须为 approved）`）。草稿/修改映射时切勿为了跑通而擅自绕过；修改任何白名单决策必须记录依据并经复核批准。
2. **源类别名全覆盖校验与未知类拒绝**：华为 YOLO 模式下要求能解析非空 `source_names`（通过 `--source-names` 显式指定 `.names`/yaml，或由工具在源目录树自动发现：`trash.yaml`/`data.yaml`/`*.names` 等候选按内置优先级发现；找不到非空列表抛 `ValueError`）。`source_names` 必须与映射表收录的源类名对应；标签里出现的数值索引越界/负数抛 `ValueError`，VOC `<name>` 在映射表中未收录（例如拼写变体或陌生新类）抛 `ValueError`（消息包含该未知类名原文），**绝不静默归入某一类**。所有映射转换均通过 `_lookup_mapping_entry` 名称键匹配，不硬编码源数字索引位置。
3. **override 权限矩阵与原子失败**：
   - 华为转换（`source_kind='huawei43'`）要求非空 `source_names`（除非走显式完整解析成功分支，总之不要留空）；不传 `--override-csv` 时：D 按 `target_id` 转换，C 全部跳过（`skipped_pending_C`），X 全部丢弃（`dropped_by_X`）。只有非空标签结果的图默认成为 `review_status='confirmed'`、`source_label_origin='huawei_gt_mapped'`、`confirmed_by='approved_mapping_plus_human_override'`。0 框图不加 `--keep-empty` 不保留；即使加 `--keep-empty` 保留，`huawei43` 的 0 框图也一律压回 `review_status='pending'` 且 `verified_empty='1'`。
   - **两阶段原子落盘**：`convert_dataset` 先在内存里完成全部图片扫描、标签解析、白名单与 override 校验、清洗并生成 `plans` 列表；**在 `plans` 为空或发现非法 override 键时立即抛异常，此时既不会清空旧的输出目录，也不会写出误导性的空 `clean_manifest.csv`**（已实测验证旧占位文件保留）。正常有输出时才统一写出清洗图 `<out>/images/`、标签 `<out>/labels/` 与清单 `<out>/clean_manifest.csv`。
   - **0 输出防呆**：当最终没有任何有效图像进入 `plans` 时，抛 `RuntimeError: convert 清洗后有效图像数为 0，拒绝生成空清单（请检查标签是否匹配、--labels-dir/--xml-dir 路径、类别白名单是否全部跳过、源目录是否含图）`；若存在未找到标签文件的图片（`missing_label_images > 0`），还会打印 `[convert][警告] 有 N 张图片未找到对应标签文件而跳过，请确认目录镜像或 --labels-dir/--xml-dir 设置`。
   - 注意小框/越界框清洗规则（与公开审计一致）：轻微越界（不超过边长 0.5%，代码含 `1e-9` 浮点容差）自动裁剪到 `[0,1]` 并在报告 `clipped_boxes` 留痕；严重越界剔除并计 `dropped_oob_boxes`；非法尺寸/过小框计 `dropped_invalid_boxes`/`dropped_too_small_boxes`；完全重复框去重计 `duplicate_boxes_removed`。整图伪框或面积占比很大的框**只做面积分布提示供人工复核，不自动删**（近景单物品本身就可能占画面很大比例）。

---

## 3. `override.csv` 人工裁定契约（仅针对 C 类逐框指定目标）

CSV 编码 UTF-8（带或不带 BOM 均可，`utf-8-sig` 读取），表头严格为：

```csv
rel_path,box_index,target_id
images/hw_02.jpg,0,0
images/hw_07.jpg,2,3
```

三列精确含义：
- `rel_path`：图片相对于 `convert --src` 源根目录的 **POSIX 风格相对路径**（路径分隔符用 `/`；例如源目录为 `raw_huawei/`，图片在 `raw_huawei/images/hw_02.jpg`，则写 `images/hw_02.jpg`，不要写 `image_path` 清洗后的重命名路径——`clean_manifest.csv` 里 `rel_path` 列保留的就是这个原始相对路径，生成 override 时直接按它填最不容易错）。
- `box_index`：该图片标签文件中对应框的序号，**从 0 开始**（`0` 表示标签 `.txt` 有效框序列第 1 行/`<object>` 第 1 个对象——注意：指工具解析该图片得到的标注项序号 `item["box_index"]`，与源标注文件内框的顺序对应）。
- `target_id`：整数 `0..3`，且**必须在该框所属源类的 `candidate_target_ids` 候选集合之内**。

override 严格拒绝规则（全部为实测异常类型）：

| 违规情形 | 异常类型 | 实测/契约说明 |
|---|---|---|
| `--override-csv` 指向的文件不存在 | `FileNotFoundError` | 不进入转换 |
| CSV 内同一 `(rel_path, box_index)` 重复出现多行 | `ValueError` | 报错消息含 `override CSV 存在重复键` |
| 对 **C** 类指定了候选集之外的 `target_id` | `ValueError` | 如候选 `[0, 3]` 指定 `1`，报 `C 类 override 目标 ... 不在候选集` |
| 对 **X** 类（垃圾桶）写 override | `PermissionError` | 报错消息含 `X 类禁止映射，override 也不行`（即使它在候选空集外也优先抛权限错误） |
| 对 **D** 类（固定映射）写 override 篡改 | `ValueError` | 报错消息含 `D 类固定目标不允许 override 篡改` |
| `rel_path` 写错（源目录下不存在该图片相对路径）、`box_index` 超出该图实际标注框数量、或指向缺标签/未成功解析标签的图片 | `ValueError` | **拒绝静默忽略写错的 override 行**：在落盘前统一检查全部 override 键，凡未在源标注中真实匹配到的键直接报错并列出未匹配键示例，不会“没生效却告诉你转换成功”，也不会清除旧输出目录 |
| `target_id` 非整数或超出 `0..3` 等基本格式非法 | `ValueError` | 参数解析即拒绝 |

合规合法 override 实测效果：示例中 `images/hw_02.jpg` 原本含 `[C, D]` 两框，不写 override 时 C 被跳过只剩 `[D]`；指定 `(rel_path='images/hw_02.jpg', box_index=0, target_id=candidate_target_ids[0])` 后，该行标签变为两个目标框且包含指定 `target_id`，`skipped_pending_C` 相应减少 1。

---

## 4. 标签与目录解析规则（避免“跑完了但缺标签”的坑）

### 4.1 YOLO `.txt` 标签查找（`resolve_yolo_label`）

`resolve_yolo_label(image_path, src_root, labels_dir=None)` 按以下顺序查找第一个存在的文件，并跳过名为 `classes.txt` 的文件：

1. 若传了 `--labels-dir <L>`：若图片位于某个名为 `images` 的祖先目录下，取其相对该 `images` 目录的相对路径 `rel`，候选 `<L>/<rel>.txt`；若图片不在 `images` 下则取相对 `src_root` 的相对路径 `rel`，拼 `<L>/<rel>.txt`。
2. 若图片位于某个 `images` 目录下：查 `images目录的同级父目录/labels/<相对images的路径>.txt`（例如 `<root>/images/批次A/x.jpg` → `<root>/labels/批次A/x.txt`）。
3. 查图片同目录同名 `<图片所在目录>/<stem>.txt`。

**三种推荐标准目录布局（照抄就不会错）**：
- **布局 A（推荐，带批次硬分组的 `images/labels` 镜像）**：`<root>/images/<批次>/x.jpg` 配 `<root>/labels/<批次>/x.txt`。**无需传 `--labels-dir`** 即可自动找到，且批次子目录名会被用于批次分组。
- **布局 B（根目录扁平图片 + 独立 labels 目录）**：`<root>/x.jpg` 配 `<root>/labels/x.txt`，传 `--labels-dir <root>/labels`。
- **布局 C（每个批次各自成对 `images/labels`）**：`<root>/<批次>/images/x.jpg` 配 `<root>/<批次>/labels/x.txt`。**无需传 `--labels-dir`**。
- **常见踩坑布局（不要用）**：图片放在 `<root>/batch_食堂A/x.jpg`（不在任何名为 `images` 的目录下），标签却扁平放在 `<root>/labels/x.txt`（或子目录结构不一致），又不传 `--labels-dir` —— 镜像相对路径对不上会被记为 `missing_label_images` 并跳过。记住原则：**相对子目录结构在 `images` 与 `labels` 两侧必须镜像一致**。

### 4.2 VOC XML 标签查找（`resolve_voc_xml`）

按以下优先级查找第一个 `is_file()` 为真的候选，全部未命中返回 `None`（按命中优先级去重）：

1. 若传了 `--xml-dir <X>`：
   - `<X>/<相对 src_root 的路径>.xml`（`src_root` 非空且图片在 `src_root` 下；否则回退 `<X>/<文件名>.xml`）；
   - `<X>/<相对最近 images/JPEGImages 祖先的路径>.xml`；
   - `<X>/<图片 stem>.xml`（扁平兜底）。
2. 若最近祖先目录名为 `images` 或 `jpegimages`（大小写不敏感）且图片在其下：
   - `祖先目录的父目录/Annotations/<相对祖先的路径>.xml`；
   - `祖先目录的父目录/Annotations/<图片 stem>.xml`。
3. 兜底：**图片同目录同名 XML** `<图片所在目录>/<图片 stem>.xml`（LabelImg 把 `Change Save Dir` 设为图片目录时就是这种布局）。

支持 VOC 输入的环节：`audit --format voc`（或 `auto`）与 `convert --format voc`（`--source-kind huawei43` 时按 XML `<name>` 字符串查映射表；`public4`/`yolo_local` 时按名称别名解析到 0..3）。

---

## 5. 16 列共享清单（`MANIFEST_COLUMNS`）

`clean_manifest.csv`（`convert` 输出）、`prelabel` 的 `review_manifest.csv`、`split` 输出的总清单均为**同一套 16 列**（早期口头提过“17 列”系口误，以代码常量 `MANIFEST_COLUMNS` 精确 16 列为准）。CSV 写入编码为 `utf-8-sig`（带 BOM，方便 Excel 直接打开不乱码）。

列顺序固定：

`['image_id', 'rel_path', 'image_path', 'source', 'source_label_origin', 'orig_split', 'group_id', 'sha256', 'phash', 'split', 'label_file', 'n_boxes', 'review_status', 'verified_empty', 'confirmed_by', 'updated_at']`

| 序号 | 字段 | 含义与允许值 |
|---|---|---|
| 1 | `image_id` | 图像 SHA-256 标识（图像内容哈希） |
| 2 | `rel_path` | 图片相对原始输入源根目录的 POSIX 相对路径（追溯原图位置与生成 override 用） |
| 3 | `image_path` | 当前环节管理的图片实际磁盘路径（如清洗池或预标注目录中的重命名副本） |
| 4 | `source` | 来源标签（`--source-tag` 指定，如 `public4`、`huawei43`、`campus`） |
| 5 | `source_label_origin` | **标签来源可追溯核心字段**：`public_gt`（公开集原始真值）、`huawei_gt_mapped`（华为真值经批准白名单映射+人工 override）、`human_manual`（纯人工标注）、`model_prelabel_pending`（模型预标注待审）、`model_prelabel_human_reviewed`（模型预标注经人工修框确认） |
| 6 | `orig_split` | 原始来源自带划分痕迹：`train`/`val`/`test`/`unknown`（精确匹配父目录名），仅留档不决定最终划分 |
| 7 | `group_id` | 显式硬分组标识（如批次分组 `campus/<批次名>`）；非空时默认作为原子组参与并查集硬合并，保证同组绝不跨 train/val/test |
| 8 | `sha256` | 图像文件内容 SHA-256；`split` 会重新读取文件实算校验并修正不一致，跨来源同 sha 去重只保留第一张 |
| 9 | `phash` | 感知哈希（用于 `compute_groups` 近重复微簇聚类，海明距离阈值 `--phash-radius`） |
| 10 | `split` | 最终分配子集：`train` / `val` / `test`；`convert` 与 `prelabel` 刚产出时为空字符串，必须经 `split` 填写后才进 `export` |
| 11 | `label_file` | 当前生效的 YOLO `.txt` 标签文件路径（`import-review` 确认时指向冻结快照 `reviewed_labels/<stem>.txt`） |
| 12 | `n_boxes` | 记录该标签文件的框数（`stats`/`export` 不盲信它，会读取 `label_file` 实际行重算校验） |
| 13 | `review_status` | 审核状态：`pending` 或 `confirmed`（`split` 默认只收 `confirmed`，`export` 强制要求 `confirmed`） |
| 14 | `verified_empty` | 是否已人工确认该图为无目标背景：`'1'` 或 `'0'`。0 框 `.txt` 只有 `verified_empty == '1'` 才能导出；模型 0 预测必须仍为 `'0'` |
| 15 | `confirmed_by` | 确认依据或审核人（如 `source_gt`、`approved_mapping_plus_human_override`、`--confirm-labels`、`--confirmed-by` 传入姓名） |
| 16 | `updated_at` | 该行状态最后更新时间戳（ISO 格式） |

`convert` 不同 `--source-kind` 的默认标签来源与审核状态对照：

| `source_kind` | 默认 `source_label_origin` | 非空有效框图的 `review_status` / `confirmed_by` | 0 框 `--keep-empty` 图 |
|---|---|---|---|
| `public4` | `public_gt` | `confirmed` / `source_gt` | 强制压回 `pending`，`verified_empty='1'` |
| `huawei43` | `huawei_gt_mapped` | `confirmed` / `approved_mapping_plus_human_override` | 强制压回 `pending`，`verified_empty='1'` |
| `yolo_local`（默认不加 `--confirm-labels`） | `human_manual` | `pending` / 空 | 保持 `pending` |
| `yolo_local`（加 `--confirm-labels`） | `human_manual` | `confirmed` / `--confirm-labels` | `confirmed`（仅此处允许 0 框图直接 confirmed） |

---

## 6. CLI 完整参考（参数名、默认值均由源码 `_build_parser` 逐项核对）

统一入口写法：`python -m src.data_pipeline <子命令> ...`；`src/data_tools.py` 是薄包装，`python -m src.data_tools check ...` 等价于 `python -m src.data_pipeline audit ...`，函数返回值统一为 `int` 返回码（成功为 `0`）。

### 6.1 `audit`（只读源审计，绝不删除/修改源文件）

```powershell
python -m src.data_pipeline audit `
  --src datasets/raw_public4 --out .cache/audit_public4 `
  --source-tag public4 --format auto --blur-threshold 60.0
```

参数：
- 必填：`--src`（别名 `--input`）、`--out`。
- 可选：`--source-tag`（默认 `source`）、`--format`（`auto`/`yolo`/`voc`，默认 `auto`）、`--labels-dir`、`--xml-dir`、`--mapping`、`--source-names`、`--extract-to`（源为 zip 时解压目标目录）、`--overwrite`、`--include-unlabeled`（把无标签图也写入源审计清单）、`--nc`（整数）、`--confirm-source-gt`、`--label-origin`（默认 `public_gt`）、`--blur-threshold`（float，默认 `60.0`）。

输出文件（`<out>` 下）：
- `audit_report.json`：审计统计报告。实测主要字段包括：`image_count_scanned`、`unique_images`、`corrupt_images_count`、`missing_label_images`、`total_valid_boxes`、`blur_threshold`、`blur_candidates_csv`、`blur_candidate_count`、`blur_note` 以及 `by_source_class`、`clipped_boxes`、`dropped_invalid_boxes`、`dropped_oob_boxes`、`dropped_too_small_boxes`、`duplicate_boxes_removed`、`duplicate_sha256_images`、`empty_label_files`、`corrupt_label_files` 等。
- `source_audit_manifest.csv`：默认只写有标签的图片行（传 `--include-unlabeled` 才纳入无标签图）。
- `blur_candidates.csv`：所有**成功解码**的图片都列入（不只是模糊图！），按 `laplacian_var` **升序**排列（最模糊的排在第一行，4 位小数字符串输出），共 4 列：`rel_path,image_path,laplacian_var,is_blur_candidate`，其中 `is_blur_candidate` 为字符串 `'1'` 或 `'0'`（拉普拉斯方差低于 `--blur-threshold` 记 `'1'`）。

**重要原则**：`audit` **绝不删除模糊候选图，也不改动任何源文件**（已在自检中对源目录逐文件做前后 SHA-256 快照比对确认完全一致）。`blur_candidates.csv` 只是排序提示，拉普拉斯方差低也可能只是“干净背景纯色桌面”（合法负样本）或“大色块包装”（清晰但平滑），必须由人看图决定是否保留。

### 6.2 `convert`（清洗、类别映射与华为 override 转换）

```powershell
# 公开四类
python -m src.data_pipeline convert `
  --src datasets/raw_public4 --out datasets/clean_public4 `
  --source-kind public4 --source-tag public4 --source-names <names文件或data.yaml路径> `
  --format yolo --overwrite

# 华为 44->4（可选；必须提供 approved 映射，默认即可读 configs/mapping_43_to_4.json 若显式传入）
python -m src.data_pipeline convert `
  --src datasets/raw_huawei --out datasets/clean_huawei `
  --source-kind huawei43 --source-tag huawei43 --format yolo `
  --mapping configs/mapping_43_to_4.json --source-names <huawei_44_names文件> `
  --override-csv configs/huawei_c_overrides_round1.csv --overwrite
```

参数：
- 必填：`--src`（别名 `--input`）、`--out`、`--source-kind`（choices：`public4` / `huawei43` / `yolo_local`）。
- 可选：`--source-tag`（不传按内置来源默认名）、`--format`（dest 为 `fmt`，choices `auto/yolo/voc`，默认 `auto`）、`--mapping`（`huawei43` 必须提供且 `review_status` 为 `approved`）、`--source-names`、`--override-csv`、`--label-origin`（默认 `None` 按来源给默认值）、`--confirm-labels`（store_true，主要用于把 `yolo_local` 纯人工已标数据标记为 `confirmed`）、`--labels-dir`、`--xml-dir`、`--keep-empty`、`--overwrite`、`--extract-to`。
- 产出：`<out>/clean_manifest.csv`、`<out>/images/`、`<out>/labels/`、`<out>/classes.txt` 与 `<out>/convert_report.json`（以上 5 项均已实测确认落盘）。`--overwrite` 成功后仅重建工具自身的 `images/`、`labels/` 与清单/报告文件，输出目录根下用户自放的其他无关文件不会被误删；而在预扫描阶段失败（如非法 override、未匹配 override 键、空产出）时即使传了 `overwrite=True`，连 `images/`、`labels/` 和旧 `clean_manifest.csv` 都不会被清除/覆盖。函数返回值 dict 里统计键有 `skipped_pending_C`、`skipped_pending_C_by_source_class`、`dropped_by_X`、`converted_by_C_override` 等（**返回值里没有 `clean_manifest_path` 键，取清单路径直接写 `<out>/clean_manifest.csv`**）。
- 再次提醒 `yolo_local`：默认是人工已标但未经 `--confirm-labels` 显式确认前，行状态为 `pending`；只有确认这批标签确实由人核对过才加 `--confirm-labels`。本地 `convert` 的普通带标签图（非空框）在默认无 override 时状态见 §5 表格（`huawei43` 的非空框经过 approved 映射与候选门禁后标为 `confirmed`；校园修框则走 `src.prelabel` 的 `import-review` 流程更规范，因为那里才生成防篡改冻结快照）。

### 6.3 `split`（批次+pHash 分组防泄漏 7:2:1 划分）

```powershell
python -m src.data_pipeline split `
  --manifest datasets/manifests/campus_confirmed.csv `
  --manifest datasets/cleaned/public4/clean_manifest.csv `
  --out-manifest datasets/manifests/all_split_manifest.csv `
  --splits-dir datasets/splits/round1 `
  --ratios 0.7,0.2,0.1 --seed 42 --phash-radius 2 --max-group-size 20 --huawei-max-train-ratio 0.2
```

参数与默认值（由源码核对）：
- 必填（`--manifest` 可多次传以合并多个来源清单）：`--manifest`（append，必填）、`--out-manifest`、`--splits-dir`。
- 可选：`--ratios`（默认 `'0.7,0.2,0.1'`）、`--seed`（默认 `42`）、`--phash-radius`（默认 `2`）、`--max-group-size`（默认 `20`）、`--huawei-max-train-ratio`（默认 `0.2`）、`--allow-unconfirmed`（store_true，默认 **False**）、`--respect-input-group-id` / `--no-respect-input-group-id`（BooleanOptionalAction，默认 **True**）、`--overwrite`。

内部处理顺序与严格语义：
1. **字段与状态门禁**：校验每行 `review_status` 属于合法枚举、`sha256/phash/image_path/label_file/source/rel_path` 字段齐全；默认只保留 `review_status == 'confirmed'` 的行，未确认行计入 `excluded_not_confirmed`（只有显式加 `--allow-unconfirmed` 才会临时放行 `pending` 行进划分计算——但注意 `export` 仍然只收 `confirmed`，不要用 `--allow-unconfirmed` 绕过正式导出确认，它只用于预览试算划分比例）。
2. **跨源精确去重与哈希校验**：同 `sha256` 跨来源只保留**排在前面的清单里的第一张**（因此把人工确认的校园清单放在 `--manifest` 最前面最稳妥）。工具还会实读 `image_path` 重算 SHA-256，若与清单记录不一致则修正为真实哈希并计数 `sha256_mismatch_updated`（防陈旧路径清单）。
3. **分组防泄漏 `compute_groups`**：
   - 先按 SHA-256 排序做确定性**leader 海明距离微簇**：每张图只与已建簇的 **leader pHash** 比较海明距离（≤ `phash_radius`），在满足的簇里选距离最小者、距离并列选最早创建的簇，避免 A 近 B、B 近 C 就把 A 和 C 链式绑进一簇；`max_group_size` **只限制自动 pHash 微簇大小**。
   - 然后用**并查集（Union-Find）合并显式硬分组**：当 `--respect-input-group-id` 为 True（默认）时，清单中非空 `group_id`（如拍摄批次 `campus/20270108_...`）作为原子组把相关微簇合并在一起——**显式组不受 `max_group_size` 限制**。最终组 ID 取组内最小 `sha256`。
   - 设计后果（实测出现过）：如果不同批次的图在视觉全局 DCT 图案上高度相似（如同一位置连拍/翻拍），它们可能先被并入同一个 pHash 微簇，再通过并查集把多个批次桥接成一个较大的防泄漏超级组。**这是防泄漏保护的正常保守行为**（宁可整组进同一子集也不让相似图跨集泄漏），切分后看到实际 `train/val/test` 图片比例在 7:2:1 附近浮动是正常的，因为切分是按**整组**分配而不是把组切散凑整数比例。
4. **按来源平衡配额分配**：按来源统计各类框目标比例分配到 `train/val/test`（非华为来源按 `--ratios` 比例设目标框数和目标图数并最小化平方偏差贪心装箱；华为来源的 val/test 目标直接设为 `0`）。
5. **华为只进 train + 20% 校园训练框硬配额（逐类逐图裁剪）**：
   - 判定华为行的 `_is_huawei_row(row)` 精确规则：`source_label_origin == 'huawei_gt_mapped'` **或** `source == 'huawei43'`。因此 `--source-tag` 不要随意写成普通 `source`，用默认或 `huawei43`（`convert` 产出的 `source_label_origin` 本来就是 `huawei_gt_mapped`，双保险）。
   - **20% 配额分母 `campus_train_boxes` 的精确定义（极易误解，务必看清源码）**：只累加 `split == 'train'` 且满足以下任一条件的行——`source_label_origin in ('human_manual', 'model_prelabel_human_reviewed')` **或** `source == 'campus'`。**公开四类 `public_gt` 训练框不计入分母**！这保证了第三方公开/华为数据不能靠抬高公开框分母“注水扩容”来淹没真实校园人工标注分布。
   - 每类配额上限 `cap[c] = int(math.floor(huawei_max_train_ratio * campus_train_boxes[c]))`。若校园该类训练框为 0 则 cap=0（华为该类一张也不补）。华为框供给超过 cap 时按图贪心挑选保留到 cap 为止，多余华为训练图/框被裁掉（自检中实测：华为每类供给 80 框、校园训练每类 100 框时，cap=20，实际保留恰为 20 框/类，每类精确裁掉 60 框）。

### 6.4 `export`（最终 YOLO 训练目录导出与门禁）

```powershell
python -m src.data_pipeline export `
  --manifest datasets/manifests/all_split_manifest.csv `
  --out-dir datasets/yolo `
  --stats-csv docs/results/dataset_stats.csv `
  --overwrite
```

参数：必填 `--manifest`（append，可多个）、`--out-dir`；可选 `--stats-csv`（不传默认写到 `<out_dir>/dataset_stats.csv`）、`--overwrite`。
**正式使用时永远显式传入 `--stats-csv`**（例如正式结果指定 `docs/results/dataset_stats.csv`，或试算时指定 `.cache/...` 下路径），避免默认值把文件写到导出数据目录里找不到。正式训练配置 `configs/data.yaml` 已固定 `path: datasets/yolo`，所以正式 `--out-dir` 就用 `datasets/yolo`。

导出前逐行强制校验（任一不满足即拒绝该行进导出并计入门禁拒绝统计）：
1. `review_status == 'confirmed'`；
2. `source_label_origin` 在许可白名单内（如 `public_gt`、`huawei_gt_mapped`、`human_manual`、`model_prelabel_human_reviewed`，待审的 `model_prelabel_pending` 不在白名单）；
3. `split` 属于合法的 `train`/`val`/`test`（未跑 `split`、`split` 为空串的一律因 `skipped_no_valid_split` 排除）；
4. **华为行（`huawei_gt_mapped`）绝不出现在 `val`/`test`**（门禁拒绝字段 `rejected_huawei_non_train`）；
5. 图片文件存在且标签文件存在；0 框空标签文件必须满足 `verified_empty == '1'`。
6. **伪训练集拒绝**：若全部被过滤后 `train` 为空，抛 `RuntimeError: 导出后训练集为空，拒绝生成伪训练集`（已实测验证：即使把某行手工设为 `split='train'` 但保持 `review_status='pending'`，也会因被过滤光导致 train 空而抛错，导出 train 图片数为 0）。

导出目录布局：`datasets/yolo/images/{train,val,test}/` 与 `datasets/yolo/labels/{train,val,test}/`（导出文件 stem 统一为 `{safe_source}_{sha256前16位}`，避免不同源同名覆盖）。导出完成后自动调用统计写出三件套（见 §7）。

### 6.5 `stats`（按标签文件实际内容独立重算统计）

```powershell
python -m src.data_pipeline stats `
  --manifest datasets/manifests/all_split_manifest.csv `
  --stats-csv docs/results/dataset_stats.csv
```

参数：必填 `--manifest`（append，可多个）与 `--stats-csv`；可选过滤参数 `--split`（仅统计指定子集）与 `--source`（仅统计指定来源，用于分来源局部统计）。`stats` 不依赖清单里 `n_boxes` 的缓存数字，而是逐行打开 `label_file` 读取实际类别行重算。

---

## 7. 统计三件套（`dataset_stats.csv` 等）精确口径

在 `<stats_csv>` 所在目录生成 3 个文件（假设 `--stats-csv` 为 `dataset_stats.csv`）：

### 7.1 主表 `dataset_stats.csv`

- 编码 `utf-8-sig`，精确 **5 个数据行**：第 1–4 行 `class_id` 为 `0,1,2,3`（依次 `recyclable/hazardous/kitchen/other`、`可回收物/有害垃圾/厨余垃圾/其他垃圾`），第 5 行 `class_id = -1, class_name_en = 'total', class_name_zh = '合计'`。
- 精确 **11 列**（顺序固定，`STATS_MAIN_COLUMNS`）：

  `['class_id', 'class_name_en', 'class_name_zh', 'train_images', 'val_images', 'test_images', 'total_images', 'train_boxes', 'val_boxes', 'test_boxes', 'total_boxes']`

- **行口径差异（非常重要，读表写论文别搞错）**：
  - **类别行（0..3）的 `*_images` 是“含该类至少 1 个框的图片数”**（去重后的该类出现图片数，不是该 split 的图片总数！多标签图里既有可回收又有厨余，会在可回收行和厨余行的 `images` 各计 1 次，因此四行类别 `images` 之和通常大于合计行的 `images`）。类别行 `total_images = train_images + val_images + test_images`（按各子集含该类图片数之和）。
  - **合计行（`class_id=-1`）的 `*_images` 是该 split 的清单/导出图片总数**（每张图独立计 1 次，多标签图不重复累加），`total_images = train_images + val_images + test_images`。
  - **所有行的 `*_boxes` 都是对应类别/总体的目标框数总和**，`total_boxes` 为三个子集框数之和，且合计行 `*_boxes` 等于四类的对应 `*_boxes` 之和。

### 7.2 来源长表 `<stem>_by_source.csv`（如 `dataset_stats_by_source.csv`）

- 精确 **7 列**：`['split', 'source', 'class_id', 'class_name_en', 'class_name_zh', 'image_count', 'box_count']`。
- 覆盖所有**实际出现的 `source` × {`train`,`val`,`test`} × 4 个类别**的完整笛卡尔积组合（即使某来源在某子集某类为 0 也保留 0 行，便于完整列表对账），**不含合计行**。其中 `image_count` 为该（来源、子集、类别）组合下含该类框的去重图片数，`box_count` 为该类框数总和。

### 7.3 摘要 `<stem>_summary.json`（如 `dataset_stats_summary.json`）

- 顶层实测键：`total_images`、`total_boxes`、`splits`（按 `train`/`val`/`test` 细分的计数）、`by_source`（按来源细分的计数）、`review_gate`（门禁与过滤统计：含 `total_rows`、`exported_rows`、`rejected_not_confirmed`、`rejected_by_origin_gate`、`rejected_huawei_non_train`、`skipped_no_valid_split`、`skipped_missing_or_corrupt_image`、`skipped_missing_label` 等键）、`filters`（本次 `split`/`source` 过滤条件）、`stats_csv` 与 `by_source_csv` 输出路径。

---

## 8. 与阶段 1 验收分级（A/B/C）的对应关系

- **A 级（工具链与规则契约就绪）**：看单元测试与合成自检契约是否全部通过——包括审计不删源图、白名单 `approved` 门禁、C/X/D override 权限矩阵、未匹配 override 键拒绝、预标注 `pending` 与 `verified_empty` 保护、`check-gate` 拦截、`import-review` 确认与冻结快照、分组防泄漏、华为只进 train 与 20% 配额裁剪、导出对 `pending`/空训练集拒绝、`dataset_stats.csv` 三件套逐格对账。当前进度详见 `docs/results/phase1_progress_status.md`。
- **B 级（真实公开数据 + 无泄漏预标注器）**：需用户本人登录 Ultralytics 平台下载公开四类真实 zip（解压至 `datasets/raw_public4/`），完成真实审计清洗；且只用训练池/无重叠数据训练出真实的 `weights/prelabel.pt` 并跑通真实预标注与人工确认小样例。
- **C 级（线下校园实拍与人工确认闭环）**：需线下完成 800–1500 张校园实拍（≥15–20 批次）、LabelImg 逐张人工修框、`--mark-confirmed` 确认门禁、7:2:1 分组切分与正式导出，产生**真实的** `docs/results/dataset_stats.csv`。工具跑通自检不等于 B/C 级已达成。
