# 校园垃圾分类数据采集、预标注无泄漏与 LabelImg 修框手册

> 适用范围：本科毕业设计《基于深度学习的校园垃圾分类识别系统的设计与实现》阶段 1 数据集构建。
> 分类标准基线：`GB/T 19095—2019` 与上海市生活垃圾分类现行口径（沪绿容〔2024〕278 号指引及市绿化市容局公开问答）。
> **真实性底线**：本机已有按批入库、人工确认与冻结快照的工作流。批次、有效图片、标签风险和缺口随采集而变；请从项目根运行 §7.4 的只读检查，不以手册中的固定数字代替本机清单。已确认不等于已切分或已评估。论文中的样本量、框数、划分与精度须引用相应真实清单或评估结果；公开集结果、测试夹具与校园实测不能混用。

---

## 1. 四类标签空间与上海校园分类口径

项目四类固定定义在 `src/category_map.py`，**顺序与编号全项目唯一，不允许在个别脚本里调换**：

| 类别 ID | 英文名（YOLO `names` / `classes.txt` 严格取值） | 中文名 | 说明 |
|---|---|---|---|
| 0 | `recyclable` | 可回收物 | 宜回收、可资源化利用的纸类、塑料、金属、玻璃、织物等 |
| 1 | `hazardous` | 有害垃圾 | 对人体健康或自然环境造成直接或潜在危害的生活废弃物 |
| 2 | `kitchen` | 厨余垃圾（湿垃圾） | 易腐的生活生物质废弃物（上海称“湿垃圾”，项目标签统一英文 `kitchen`） |
| 3 | `other` | 其他垃圾（干垃圾） | 除上述三类外的其他生活废弃物（上海称“干垃圾”） |

注意类别映射关系：模型内部类别索引 **2 对应厨房/厨余（湿垃圾）**，**3 对应其他（干垃圾）**。给 LabelImg 写 `classes.txt` 时绝不能写成 `0,1,3,2` 的口语顺序，严格按上表 `recyclable → hazardous → kitchen → other` 四行书写。

分类口径来源（写论文“数据集与分类标准”一节时可规范引用）：

- 国家标准《生活垃圾分类标志》`GB/T 19095—2019`：https://zjt.fj.gov.cn/ztzl/wqzt/shljfl/jsbz/202006/P020200608613812960134.pdf
- 上海市绿化和市容管理局《上海市生活垃圾分类投放指引（2024 版）》通知页（沪绿容〔2024〕278 号，2024-07-17 印发）：https://www.shanghai.gov.cn/gwk/search/content/40b9feaa-53db-472f-8a6b-2c3cf0465def ，PDF：https://lhsr.sh.gov.cn/cmsres/cd/cdc13ec3a6514b9da8ed2c9291b5876a/a440fedc1da60e307c230ef0706c40ed.pdf
- 上海市政府生活垃圾分类热点问答（2026-03-25，宝山区示例，含无汞干电池归为干垃圾口径）：https://www.shanghai.gov.cn/nw17239/20260330/434625b15dea4ddaa9e70422e5725216.html

### 1.1 校园常见易混物品统一口径（与 `src/category_map.py` 的 `COMMON_MISTAKES` 对齐）

| 物品 | 统一类别 | ID | 判别要点与易错提醒 |
|---|---|---|---|
| 大骨头、筒骨、排骨棒 | 其他垃圾 | 3 | 质地坚硬不易腐解，不按剩菜厨余处理 |
| 普通一次性干电池（无汞碱性电池、碳性电池） | 其他垃圾 | 3 | 上海现行口径无汞干电池属干垃圾，不要看到“电池”二字就标有害 |
| 充电电池、纽扣电池、锂电池、镉镍电池 | 有害垃圾 | 1 | 含重金属或电化学危害；外观难分辨钮扣/充电电池时记疑难台账统一复核 |
| 过期药品（连同直接接触药品的包装） | 有害垃圾 | 1 | 项目既定口径连同内包装整体归有害，不再拆成纸壳和药片分开标 |
| 干净塑料瓶、饮料瓶（倒空内容物） | 可回收物 | 0 | 透明 PET 瓶、干净塑料桶；重油污塑料瓶需按实际情况记台账 |
| 外卖餐盒、沾油一次性饭盒、脏塑料袋 | 其他垃圾 | 3 | 沾有食物残渣油污的一次性餐盒上海通常归干垃圾，不按“塑料即可回收”错标 |
| 废纸巾、湿巾、用过的餐巾纸 | 其他垃圾 | 3 | 污损纸张不属于可回收纸类 |
| 书籍纸张、干净纸箱、报纸 | 可回收物 | 0 | 快递纸箱倒空、去除大面积胶带团块；严重浸油纸箱归其他 |
| 香蕉皮、果皮、剩菜剩饭、茶叶渣 | 厨余垃圾 | 2 | 易腐食物残余 |

**口径统一纪律**：
1. 校园实地模型面向上海高校场景，优先执行**上海现行地方口径**，在论文中写清与上海指引及 `GB/T 19095—2019` 的对应关系（**这一点列入与导师确认清单**）。
2. 遇到跨类或地方口径有争议的灰色物品（例如覆膜纸杯、净菜塑料托盒、残留内容物的瓶罐等）；注：华为上游映射里“充電寶”（索引 2）列为候选 C 且候选集仅限 `[1]`（因其核心是锂电池按有害处理），而校园实拍若遇到无汞普通干电池仍按上海口径标 `3`（其他垃圾），两者是不同物品不要混淆，先记入个人“疑难物品台账”（记录照片名、物品名、暂定类、理由），集中向导师/标准核对后一次性裁定，**严禁同类物品在 A 批次标 0、在 B 批次标 3**。
3. 垃圾桶桶身本身不是“其他垃圾”实例：在校园拍摄中，**不要给垃圾桶桶身画四类框**，只框桶外/台面上的垃圾物品本体（华为上游把 `Trash Can` 单列为 X 排除项也是这个原因）。

---

## 2. 拍摄安全红线（人身安全高于数据集）

采集校园垃圾图像以**外观观察、不直接接触**为第一原则：

- **破碎玻璃、陶瓷碎片、尖锐金属**：严禁徒手捡拾或捏住拍照。可用长柄夹子拨开、站在安全距离放大拍外观，不为了摆拍拿在手里。
- **鼓包、变形、发热、漏液电池或充电宝**：**严禁挤压、针刺、拆解、弯折**。不要放在口袋里揣走，拍摄后立即远离易燃物并按学校后勤规定投入有害垃圾专用收集容器；若已漏液避免皮肤与电解液接触。
- **废弃药品与针具**：不拆开内包装、不徒手触碰药粉，严禁徒手处理注射针头等锐器（校园拍摄中遇到针头直接放弃近距离摆拍，报告宿管/后勤处理）。
- **腐败厨余与渗滤液**：戴一次性手套、保持通风、不凑近猛闻；拍摄台面垫废报纸或一次性桌垫，拍完及时清理自身产生的摆拍现场，做到“拍完恢复原状、不制造二次乱扔”。
- **环境安全**：不攀爬垃圾桶或垃圾压缩站围栏，不把头伸进大型垃圾桶内，不在车行道、电动车充电棚危险区停留拍摄。
- **隐私保护**：避开人脸、学生证、身份证、快递面单姓名电话、私人信件与手机屏幕；无法避开的单张照片宁可重拍，确需保留则先做人脸/敏感信息打码再入库。

---

## 3. 拍摄规模、场景多样性与批次目录规范

### 3.1 目标规模与覆盖要求（阶段 1 现实目标）

- 校园自建集目标：**800–1500 张**有效实拍（论文核心自建部分；公开四类数据集可作为预训练/补充训练来源，不能替代自建校园测试场景）。
- 批次数量建议：**至少 15–20 个独立批次文件夹**，每批约 **40–120 张**。批次太少（例如只有 3 个批次）会让整组 7:2:1 切分退化为极粗糙的三份分配，某个集合只有 1 个场景；批次足够多才能保证 `train/val/test` 各自覆盖多种日期与地点组合。
- 多样性维度（每批拍摄时有意识地换角度、换背景，不要站在原地转圈扫同一个垃圾桶）：
  - **时间**：跨 ≥8–10 个不同日期，覆盖早晨、中午高峰、傍晚、阴天与晴天（对应课程表允许的空档与寒暑假留校安排，具体留校拍摄安排与导师确认）。
  - **地点**：至少 6–8 个不同校园点位——食堂档口外、食堂收残台附近（不拍餐盘里别人正吃的食物）、宿舍楼下集中投放点外、垃圾房外干净放置台、教学楼走廊垃圾桶旁、图书馆/实验楼外、操场看台、外卖取餐柜周边等。
  - **构图与目标尺度**：近景单品（看包装细节与文字）、中景多品混放（2–5 个物品同框）、少量远景（模拟监控或远距离识别），适当加入少量轻度遮挡与不同光照（顺光/逆光/室内灯光）。
  - **负样本/背景少量保留**：可以拍少量不含四类垃圾的干净背景图（例如干净的空桌面、地面、未投放垃圾的桶盖）作为困难负样本素材，但**必须经人工确认无目标后才允许标记 `verified_empty='1'`**（见 §5）。

**四个评测场景不是四个地点，也不是四个类别。** 在同一采集台账分别标记复杂背景（`complex_bg`）、低光/光照变化（`low_light`）、遮挡（`occlusion`）、多目标（`multi_obj`）。项目计划每场景留出 50–100 张独立标注图；这是补采目标，不是当前完成量。记录同一张图命中的多个场景，总样本量按唯一图计算。定期对照类别与场景补拍，例如餐后收残台的多目标厨余、遮挡的纸箱；不要把连拍或改名副本算成新样本。

### 3.2 批次目录命名铁律

在仓库下按如下结构存放原始实拍：

```text
datasets/
  campus_raw/
    20270108_一食堂_午餐桌面/
      IMG_0001.jpg
      IMG_0002.jpg
    20270108_宿舍北区_傍晚投放点/
      IMG_0001.jpg
    20270110_教学楼A_下午走廊/
      IMG_0001.jpg
```

- 目录名格式：`YYYYMMDD_地点_场景时段`，用下划线分隔三段，**不要在目录名里再塞嵌套多层随机文件夹**（推荐直接放图片）。
- **批次目录一旦建立，绝不改名、不合并两个批次、不把新拍的图塞进老批次**。`src/prelabel.py` 与 `data_pipeline` 会把批次目录作为硬分组 `group_id`（校园预标注批次 `group_id` 形如 `campus/20270108_一食堂_午餐桌面`）。同一批次的连拍相似图必须始终一起进同一个数据子集。
- 后续在同一场景补拍时，新建带新日期或 `_补拍2` 后缀的新文件夹，例如 `20270112_一食堂_午餐桌面_补拍2/`。
- 不要用文件名裸跨批次重名后扁平拷贝到同一个目录：`import-review` 强制要求清单内图片 stem 唯一（防止同名覆盖错配标签）；在 `campus_raw` 保留独立批次子目录并交给 `run` 递归处理，工具会在 `out/images/` 下自动按序复制并保证清单 stem 可追踪（若同名冲突请先保证源文件名清晰，或不同批次加前缀）。

---

## 4. `prelabel.pt` 无泄漏口径（论文答辩最容易被追问的部分）

### 4.1 `prelabel.pt` 是什么、不是什么

`weights/prelabel.pt` 在系统中只有一个角色：**帮助人工节省拉框时间的“草稿预标注器”**。它不是最终模型，更不是可以用来生成免人工审核标签的“自动标注机”。

- `py -3.10 -B -S tools/venv_py_boot.py -m src.prelabel run` 加载真实权重文件推理，如果文件不存在会抛 `FileNotFoundError` 并提示不得拿 COCO 权重冒充四类模型。
- **严禁把 Ultralytics 官方 COCO 预训练权重（`yolo*.pt`，80 类 COCO 类别空间）直接改名为 `prelabel.pt` 使用**：COCO 的 0 类是 person、39 类才是 bottle，类别语义与 4 类垃圾分类完全不同，直接推理只会产生大量错误框或越界类别。
- 无论模型预测出几个框，`run_prelabel` 生成的清单行一律为：
  - `review_status = 'pending'`
  - `source_label_origin = 'model_prelabel_pending'`
  - `verified_empty = '0'` —— **即使某张图模型 0 预测、工具写出了 0 字节空 `.txt`，`verified_empty` 也强制为 `'0'`**（已实测验证），防止把模型漏检静默当成“已确认背景”。
  - 这些行会被 `check-gate`、`split`（默认）与 `export` **全部拦截在数据集之外**。

### 4.2 为什么“先分组切分、再人工确认”的先后关系不能乱

学术界公认的数据泄漏陷阱是：**用包含测试集图像/标签（或测试集近重复连拍图）的数据训练了预标注模型 → 用该模型给测试集打预标注 → 人工只顺手改几笔 → 最终测试精度虚高**。因为测试标签从诞生起就带着模型自身的预测偏好，评测时相当于部分在测“模型和自己预测的一致性”。

阶段 1 推荐以下**两种合规路线之一**，优先推荐 **路线 A**（冷启动最简单、答辩最容易讲清楚）：

#### 路线 A（首选）：用“完全不含校园实拍的外部训练池”训练 `prelabel.pt`

1. 先整理公开四类数据集（`public4`）与可选的华为 44→4 白名单 D 类数据，统一做分组切分；
2. **只用公开四类的训练子集（以及白名单 D 类转换样本）** 短训一个初始四类检测模型，保存为 `weights/prelabel.pt`；
3. 这个权重**从未见过任何校园实拍图**，拿它去对 `datasets/campus_raw` 的全部批次做预标注、再由人在 LabelImg 里逐张修框确认，校园图像本身没有向预标注器泄漏任何标注信息；
4. 最后对人工确认后的校园清单做 **7:2:1 批次 + pHash 防泄漏切分**，`val` 和 `test` 里的图片对训练主模型的训练集而言是全新未见的校园批次。
5. 即便后续用主训练流程迭代出更强模型，也**不要反过来用全量校园数据重训 `prelabel.pt` 再回头重标测试集**。若后期为了加快后续批次修框速度要更新预标注器，只用训练池数据训练新版本。

#### 路线 B（备选）：若预标注器需要使用校园图训练

1. **先对 `campus_raw` 按批次硬分组划分 train/val/test 并冻结划分清单**；
2. 只从 **train 批次** 中取子集训练 `prelabel.pt`，且该预标注器只允许用于辅助标注 train 批次图像；
3. **`val` 与 `test` 批次的所有图像一律纯人工从零拉框标注，不运行 `prelabel.pt` 预标注**，避免任何模型提示锚定；
4. 论文中如实写明预标注器训练集边界。

---

## 5. LabelImg 修框操作与目录/类别文件精确约定

### 5.1 准备干净环境，保护预标注原始证据

建议单独在独立 Python 环境安装 LabelImg（避免其 PyQt5 等依赖污染训练用 `.venv`）。如果后续要写论文“预标注减少人工工作量”的分析，**请保留工具输出的原始 `prelabel_out` 目录完全不动**，把修框结果另存到一个新的 review 目录：

```text
datasets/
  campus_prelabel_r1/        # 预标注原始输出：只读留档，绝不在这里改框
    images/                  # 平铺的全部图片副本
    labels/                  # 模型原始预测 .txt（0 框也有空 .txt）
    classes.txt              # 已写好四行英文名
    review_manifest.csv      # 16 列共享清单（全 pending）
  review_round1/             # 人工修框工作目录（--review-dir 指向它）
    labels/                  # 修框后另存到这里（--labels-subdir 默认就是 labels）
    classes.txt              # 四行严格顺序
```

### 5.2 LabelImg 关键按钮与避坑

1. **切换 YOLO 格式**：打开 LabelImg 后看左侧工具栏底部的格式按钮（会在 `PascalVOC` ↔ `YOLO` ↔ `CreateML` 循环切换），**必须点成 `YOLO`**。在 PascalVOC 模式下保存的是 `.xml`，而 `import-review` 只读取 `.txt`！
2. **打开图片目录**：菜单 `File → Open Dir`（快捷键 `Ctrl+u`），选择 `datasets/campus_prelabel_r1/images`。
3. **修改保存目录**：菜单 `File → Change Save Dir`（快捷键 `Ctrl+r` 或在左侧按钮 `Change Save Dir`），选择 `datasets/review_round1/labels`。**不要直接保存回 `campus_prelabel_r1/labels`**。
4. **`classes.txt` 位置与严格内容**（`import_review` 会校验）：
   - 查找位置：`<review_dir>/classes.txt`（推荐放在 `review_round1/classes.txt`）或 `<review_dir>/<labels-subdir>/classes.txt`（即 `review_round1/labels/classes.txt`），两处存在时工具优先读取的校验顺序已在代码内固定，**最稳妥的做法是只在 `review_round1/classes.txt` 放一份，且保证 `labels/` 里 LabelImg 自动生成的 `classes.txt`（若有）内容也一致**。
   - 严格四行内容（顺序错一个直接抛 `ValueError` 拒绝导入，已实测）：

     ```text
     recyclable
     hazardous
     kitchen
     other
     ```

   - **LabelImg 的坑**：LabelImg 保存时会在 Save Dir 自动重写 `classes.txt`，类别顺序按它内存里预定义类别的顺序。如果第一次保存时列表顺序不对，它就会把错序的 `classes.txt` 写进去。启动 LabelImg 前先准备好只含上面四行的 `predefined_classes.txt` 并用 `labelImg <图片目录> <类别文件路径> <保存目录>` 启动，或者保存第一轮后**立刻手动打开 `review_round1/classes.txt` 和 `review_round1/labels/classes.txt` 核对四行顺序**，确保与上面完全一致，同时拉框时类别下拉框选中文义对应的那个类（确认 LabelImg 的类名列表里 `0:recyclable 1:hazardous 2:kitchen 3:other`）。

### 5.3 逐张修框质量标准

- **拉框紧贴外接矩形**：框住目标完整可见边缘（瓶盖、把手、盒角都算入），既不要留一圈很宽背景，也不要把边角切掉。
- **宁多查一遍漏标，不只挑显眼的框**：画面里所有属于四类的可见垃圾实例都要框全。目标检测训练里**漏标会被当成背景负样本惩罚模型**，一张漏了 2 个瓶子的图比框稍微偏一点危害更大。
- **框可见部分还是完整轮廓**：全数据集统一框“可见部分外接矩形”（严重遮挡、露出面积不足约 30% 且难以判断类别的物体不强行标框，记入疑难台账）。
- **非四类物品不画框**：人手、桌面、袋口提手绳、非目标包装、垃圾桶桶身本身均不画框。
- **空背景图的确认**：人工检查某张图确实没有任何四类目标后，在 LabelImg 中删除所有框并按 `Ctrl+S` 保存（生成 0 字节空 `.txt`），**先保持原样即可**——只有当后续执行 `import-review --mark-confirmed` 时，工具才会把这张空 `.txt` 图的 `verified_empty` 设为 `'1'` 并计入 `n_boxes=0` 的确认记录。未走确认门禁的空 `.txt` 一律不准进训练集。
- **漏审保护**：如果某张清单图片在 review 目录里没找到对应 `<stem>.txt`（例如忘了保存就跳到下一张），`import-review` 会**保持该行所有原始字段不动**（仍是 `pending`、`verified_empty='0'`），绝不会替它做确认。

---

## 6. 全流程实操命令（子命令名与参数名均已逐一对照源码核对）

以下命令均从项目根目录运行，`python` 指项目的 `.venv\Scripts\python.exe`。

### 6.1 预标注草稿生成（模型推理真实加载 `weights/prelabel.pt`）

```powershell
py -3.10 -B -S tools/venv_py_boot.py -m src.prelabel run `
  --images-dir datasets/campus_raw `
  --out datasets/campus_prelabel_r1 `
  --weights weights/prelabel.pt `
  --conf 0.25 --iou 0.45 --imgsz 640 `
  --device cpu --workers 0 `
  --source-tag campus
```

- 参数默认值：`--weights weights/prelabel.pt`、`--conf 0.25`、`--iou 0.45`、`--imgsz 640`、`--device cpu`、`--workers 0`、`--source-tag campus`；默认递归遍历 `--images-dir` 下的批次子目录（加 `--no-recursive` 才关闭递归）。
- **当前 `weights/prelabel.pt` 已真实训练好（2026-12-28，仅用公开四类 `train` 训练、`val` 早停选优，未见过任何校园图，符合上方“路线 A”）**，上述命令可直接运行；有 NVIDIA GPU 时可加 `--device 0` 大幅提速。
- **`--conf` 实操建议（基于 137 张未参与训练/选优的公开留出图实测，非校园集指标）**：
  - 对**单目标或少目标（1–2 个物品）校园照片**，推荐先用 **`--conf 0.10`** 生成草稿：在该留出集上单目标图分类精确召回达 93.65%，误框在 LabelImg 里选中删除远比从零画框快。
  - 对**一图很多物品（≥3 个密集堆叠）的照片**，当前模型因公开训练子集偏单目标图而存在漏框（多目标子集类无关召回约 47.7%），在 LabelImg 里**务必人工逐个补画漏框**（重点看厨余、其他类易混/漏检），不要看见已有框就直接确认。
  - `--conf` 越低误框会相应增多（`conf=0.10` 时留出集类无关精确率约 72.6%、预测框数约为 GT 的 75.2%；`conf=0.25` 时精确率约 80.5%、框数比约 61.6%），按自己删框顺手程度在 `0.10–0.20` 间微调即可，**所有草稿都必须人工修框并 `--mark-confirmed`**。
- 输出固定为：`<out>/images/`（平铺图）、`<out>/labels/`（含空 `.txt`）、`<out>/classes.txt` 和清单 CSV（当前实现文件名为 `<out>/review_manifest.csv`，可用 `Get-ChildItem -Recurse datasets/campus_prelabel_r1 -Filter *.csv` 确认实际路径）。

### 6.2 修框门禁检查与回写（注意子命令叫 `check-gate`，不是 `gate`）

```powershell
# 1) 修框前检查：预期 eligible = 0，rejected_not_confirmed = 全部图片数
py -3.10 -B -S tools/venv_py_boot.py -m src.prelabel check-gate `
  --manifest datasets/campus_prelabel_r1/review_manifest.csv `
  --out-report .cache/gate_before_review.json

# 2) 预导入核对（不加 --mark-confirmed：只写快照和 label_file 指向，review_status 仍为 pending）
py -3.10 -B -S tools/venv_py_boot.py -m src.prelabel import-review `
  --review-dir datasets/review_round1 `
  --manifest datasets/campus_prelabel_r1/review_manifest.csv `
  --out-manifest datasets/manifests/campus_unconfirmed.csv `
  --labels-subdir labels

# 3) 确认所有图均已人工审核后正式确认（加 --mark-confirmed，--confirmed-by 写真实审核人）
py -3.10 -B -S tools/venv_py_boot.py -m src.prelabel import-review `
  --review-dir datasets/review_round1 `
  --manifest datasets/campus_prelabel_r1/review_manifest.csv `
  --out-manifest datasets/manifests/campus_confirmed.csv `
  --mark-confirmed `
  --confirmed-by "<真实审核人>" `
  --labels-subdir labels

# 4) 修框后再检查门禁报告
py -3.10 -B -S tools/venv_py_boot.py -m src.prelabel check-gate `
  --manifest datasets/manifests/campus_confirmed.csv `
  --out-report .cache/gate_after_review.json
```

**务必理解 `check-gate` 的返回码语义**：`check-gate` 内部调用 `eligible_for_export` 统计并写出 JSON 报告，**子命令本身返回码为 0（它不会用非零退出码替你拦 CI）**。判断能否放行必须打开 `--out-report` 指定的 JSON 看里面的键值（以下 7 个键名均为实测真实键名）：

| JSON 键 | 含义 |
|---|---|
| `total` | 清单总行数 |
| `eligible` | 满足导出资格（已 `confirmed`、来源合法、标签存在有效等）的行数 |
| `rejected_not_confirmed` | 因 `review_status != 'confirmed'` 被拒的行数（未修框确认时等于全部行数） |
| `rejected_label_origin` | 因 `source_label_origin` 不在许可来源内被拒的行数 |
| `rejected_huawei_non_train` | 因华为来源但被分到非 train 子集被拒的行数 |
| `rejected_missing_label` | 因标签文件缺失被拒的行数 |
| `rejected_invalid_label` | 因标签内容非法被拒的行数 |

（报告顶层即上述 7 个扁平键；例：未修框自检时实测输出 `{"total": 32, "eligible": 0, "rejected_not_confirmed": 32, "rejected_label_origin": 0, "rejected_huawei_non_train": 0, "rejected_missing_label": 0, "rejected_invalid_label": 0}`。）

`import-review` 行为要点：
- 先在 `<review_dir>/<labels-subdir>/<stem>.txt>` 与 `<review_dir>/<stem>.txt>` 按清单 `image_path` 的 stem 查找修框 `.txt`；
- 只有显式传入 `--mark-confirmed` 才会把已处理行更新为 `review_status='confirmed'`、`source_label_origin='model_prelabel_human_reviewed'`、`confirmed_by=<参数>`、时间戳刷新，并在空 `.txt` 时写 `verified_empty='1'`；
- 无论是否 `--mark-confirmed`，找到 `.txt` 的行都会把标签内容**快照复制**到 `<out_manifest所在目录>/reviewed_labels/<stem>.txt` 并把清单 `label_file` 指向该快照——所以之后哪怕继续改 review 目录里的文件，已经确认的快照也不会被意外篡改（已实测验证）；
- 批次硬分组 `group_id` 在整个过程中保持不变；切分前这些行 `split` 为空字符串，**必须先 `split` 分配 train/val/test 再 `export`**。

### 6.3 与公开数据合并切分、导出与生成统计（详见《数据与映射指南》）

以下是已独立授权并锁定方案后才可用的低层写入示例，不是日常采集检查命令。按批工作流的输入是各批次各自的 `campus_confirmed.csv`。切分器先按相对路径稳定排序再按 SHA-256 去重，不能指望参数顺序解决跨来源或跨批重复；先人工核对并选定来源，不能用静默去重掩盖标签冲突或独立测试集交叉。

```powershell
# 已有书面审批的开发池候选：将每个获准的批次写入数组；保留测试批不能加入
$campusBatches = @('20270108_一食堂_午餐桌面', '20270110_教学楼A_下午走廊') # 示例，换成核准批次
$campusArgs = @()
foreach ($b in $campusBatches) {
    $campusArgs += @('--manifest', "datasets/manifests/campus_batches/$b/campus_confirmed.csv")
}
# 7:2:1 是开发池候选的组划分；华为只进 train，默认排除未确认行
# split 会重新分组和分配，不是固定保留批的实现；独立校园测试集另行冻结评估
py -3.10 -B -S tools/venv_py_boot.py -m src.data_pipeline split `
  @campusArgs `
  --manifest datasets/cleaned/public4/clean_manifest.csv `
  --out-manifest datasets/manifests/all_split_manifest.csv `
  --splits-dir datasets/splits/round1 `
  --ratios 0.7,0.2,0.1 --seed 42 --huawei-max-train-ratio 0.2

# 导出到 configs/data.yaml 固定的 path: datasets/yolo，并生成真实统计三件套
# 注意：只有拿到真实确认数据后才执行下面这条正式命令；正式统计表为 docs/results/dataset_stats.csv
py -3.10 -B -S tools/venv_py_boot.py -m src.data_pipeline export `
  --manifest datasets/manifests/all_split_manifest.csv `
  --out-dir datasets/yolo `
  --stats-csv docs/results/dataset_stats.csv
```

切分后、导出前务必人工核查三件事：
1. `train`、`val`、`test` 三个子集**都非空**（`export` 只硬性拒绝 `train` 为空抛 `RuntimeError: 导出后训练集为空，拒绝生成伪训练集`；如果因为批次分组太少导致 `val` 或 `test` 分到 0 张，`export` 不会报错拦截空 `val`，必须自己在切分清单里检查并增加批次/调整分组后再导出；还要确认三个子集都含有真实 `campus` 来源图片，不能 val/test 全是公开图）。
2. 校园测试集/验证集与训练集的批次不重叠、无近重复连拍跨集（`split` 自动调用 `assert_no_leakage` 检查，且同组不跨集）。
3. 统计表 `dataset_stats.csv` 中四类框数分布与预期相符（小类有害垃圾如果太少，需要在拍摄中专门补拍，而不是把普通垃圾错标成有害凑数）。

---

## 7. 方案 A 锁定后的按批次实操流程（2026-12-28 小文拍板，推荐日常使用）

> 2026-12-28 已拍板 **方案 A**：不重训 `weights/prelabel.pt`，固定使用 `--conf 0.10` 与 GPU `--device 0` 辅助预标注。日常拍一批、预标一批、修一批、确认一批，**不要一次性把上千张混在一个修框目录里攒到最后**。

### 7.1 为什么日常要用“按批次闭环 + EXIF 先转正”

1. **手机竖拍 EXIF 方向陷阱**：`predict_with_yolo`（Ultralytics `imread` → `cv2.imdecode(..., IMREAD_COLOR)`）会自动按 EXIF 转正像素，而 `run_prelabel` 只是原样 `shutil.copy2` 图片；LabelImg（Qt5 `QImage`）默认**不按 EXIF 旋转**。若直接把带 EXIF orientation=6/8 的手机原图丢进 `campus_raw`，LabelImg 里看到的方向和模型预测/后续训练读图的方向会差 90°。
   - `tools/campus_pipeline/import_photos.py` 在入库前统一处理：无 EXIF 旋转的原图**直接字节复制（零重压缩）**；带旋转标记的用 `ImageOps.exif_transpose` 物理转正后高质量存 JPG 并去掉方向标签；HEIC 自动转 JPG。这样 OpenCV、YOLO、LabelImg 看到完全一致的像素。
2. **预填草稿框后的“漏审误确认”陷阱**：LabelImg 只有保存目录（Save Dir）里已有 `<stem>.txt` 才会在打开图片时显示草稿框；但 `import_review` 也只认 `<review_dir>/labels/<stem>.txt` 存在与否，一旦加 `--mark-confirmed` 就会把里面有 `.txt` 的行全标 `confirmed`。
   - 因此脚本把**原始草稿留档**（`datasets/campus_prelabel/<批次>/`，永不改动）与**修框工作区**（`datasets/campus_review/<批次>/labels/`，预填草稿 `.txt` 供 LabelImg 显示）分开；**只有你本人明确说“这一批修完了”后才运行 `confirm_batch.py`**，个别跳过/不要的图片用 `--exclude-stems` 剔除后再确认，绝不靠 `.txt` 是否存在替你猜有没有审过。

### 7.2 目录约定

```text
datasets/
  campus_inbox/<YYYYMMDD_地点_场景时段>/       # 手机导图的暂存入口（原文件只读不删）
  campus_raw/<YYYYMMDD_地点_场景时段>/         # EXIF 转正后的正式批次原图（每文件夹=硬分组 group_id）
  campus_prelabel/<批次>/                      # 每批独立预标注输出（images/ labels/ review_manifest.csv，原始留档不改）
  campus_review/<批次>/                        # 修框工作区（labels/*.txt 供 LabelImg 编辑保存，classes.txt 四行固定）
  manifests/campus_batches/<批次>/             # 该批确认清单 campus_confirmed.csv 与独立 reviewed_labels/ 快照
```

### 7.3 每批工作流与人工确认门禁

- **拍完一批**：把图放进 `datasets/campus_inbox/<YYYYMMDD_地点_场景时段>/`，明确授权该批入库、生成草稿，再按 §7.4 的两个入口操作：
  - 自动校验批次目录名、转正/转格式入库 `campus_raw`、核对 `weights/prelabel.pt` sha256 锁定指纹、GPU `conf=0.10` 预标注、预填修框目录与两处 `classes.txt`，并自动打开 LabelImg（强制 YOLO 格式、勾选自动保存，Save Dir 指向 `campus_review/<批次>/labels`）。
  - 修框脚本**只补缺、不覆盖**已存在的 `.txt`，重复执行不会冲掉你改到一半的框。
  - LabelImg 已内置防污染守卫：只用预定义下拉框的四个类别（`recyclable=0, hazardous=1, kitchen=2, other=3`），若手动输入新类别导致类别表超出固定 4 类，脚本会拒绝保存并在状态栏提示，避免写乱类别下标；修框目录检测到 `.xml` 时拒绝启动确认。正常点右上角 X 关闭窗口即可（已修复上游 settings 保存崩溃问题）。
- **修完一批**：确认 LabelImg 左下角为 `YOLO`、每张都人工过目并按 `Ctrl+S` 保存后，由本人明确确认 **“这一批修完了”**，逐一列出未审/不要的图片：
  - 获得该批确认授权后才运行 `confirm_batch.py`：校验 `classes.txt` 与标签格式 → 剔除 `--exclude-stems`（若有）→ `import_review(..., mark_confirmed=True, confirmed_by=<真实审核人>)` → 校验 `eligible_for_export` 7 键报告（`eligible == 确认行数`、`rejected_not_confirmed == 0`、`rejected_invalid_label == 0`）→ 打印累计进度与四类缺口看板（不提前生成正式 `docs/results/dataset_stats.csv`）。

### 7.4 现场操作卡（Windows PowerShell，项目根目录）

**拍摄与备份。** 为每次采集建一个新批次：日期、地点、场景/时段；事先把留作独立测试的独立采集轮次登记为保留批，不能用它们调阈值、选模型或训练。排除隐私与危险画面。把手机原图复制到本机 `campus_inbox`，保留手机原件。对提前锁定的独立测试保留批，不运行模型预测来选样或修标，从零独立人工标注、另行冻结与评估；下文预标注命令适用于经批准的开发池批次。以下示例中 `$batch` 换成实际批次；备份选你自己的、可写的另一块私有磁盘，不是仓库或共享云盘。

```powershell
$batch = '20270108_一食堂_午餐桌面'
$inbox = "datasets/campus_inbox/$batch"
$disk = Read-Host '已挂载的私有备份根目录'
if (-not (Test-Path -LiteralPath $disk -PathType Container)) { throw '请先挂载备份盘' }
$backup = Join-Path $disk ($batch + '_' + (Get-Date -Format yyyyMMdd_HHmmss))
if (Test-Path -LiteralPath $backup) { throw '备份位置已存在，请换一个新位置' }
New-Item -ItemType Directory -Path $backup -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath $inbox -Destination (Join-Path $backup 'inbox') -Recurse -ErrorAction Stop
```

人工核对备份的文件数；抽几张从备份中实际打开，核对横竖方向、可见目标。重要批次用 `Get-FileHash -Algorithm SHA256 -LiteralPath <文件>` 对照原件与备份。全程不删除手机原图；确认后还需备份审后工作区、源草稿和冻结清单，恢复时保留目录关系（清单可含原机器路径）。

**入库、草稿、逐图修框。** 以下命令会写入该批目录，不能当作进度查询；仅在本人授权对该批执行相应步骤时运行。继续使用项目自带的 LabelImg。

```powershell
py -3.10 -B -S tools/venv_py_boot.py tools/campus_pipeline/import_photos.py --batch $batch
py -3.10 -B -S tools/venv_py_boot.py tools/campus_pipeline/prepare_prelabel.py --batch $batch
# 以后继续修同一批（不会重新生成草稿）
& ./tools/campus_pipeline/start_labelimg.cmd "datasets/campus_prelabel/$batch/images" "datasets/campus_review/$batch/labels"
```

逐图检查漏框、错类、重复框、遮挡边界和空背景，按 §5 的 YOLO 四类顺序，保存到 `campus_review` 而非原始草稿。记录有疑问或未审的 stem；有标签文件并不证明有人审过。**只有本人明确说该批修完、核对排除项后，才可执行以下写操作**：

```powershell
py -3.10 -B -S tools/venv_py_boot.py tools/campus_pipeline/confirm_batch.py --batch $batch
# 如有未审/弃用图，在同一条确认命令末尾追加 --exclude-stems IMG_0005 IMG_0012
```

排除项保存在该批状态中；只有补审且再次明确授权，才用 `--unexclude-stems`。人工确认门禁报告的 eligible 等于本次确认数、各 rejected 均为零。初次确认后把这些目录备份至本次新建的 $backup 中；任何再次确认或重做都应重新创建新的版本目录，不覆盖旧版本：

```powershell
Copy-Item -LiteralPath "datasets/campus_prelabel/$batch" -Destination (Join-Path $backup 'prelabel') -Recurse -ErrorAction Stop
Copy-Item -LiteralPath "datasets/campus_review/$batch" -Destination (Join-Path $backup 'review') -Recurse -ErrorAction Stop
Copy-Item -LiteralPath "datasets/manifests/campus_batches/$batch" -Destination (Join-Path $backup 'confirmed') -Recurse -ErrorAction Stop
```

**只读查询与切分前核验。** 下面两条不生成任何新清单或快照，也不做确认/切分/导出。第一条轻量查询按记录统计的进度；第二条读取冻结清单、图片及标签、重新核对图片摘要与标签，再按同一套目标报告缺口。也可用 `--manifests-root <清单根目录>` 指向私有副本（须保持清单引用可用）；`readiness --json` 输出匿名汇总。

```powershell
py -3.10 -B -S tools/venv_py_boot.py -m tools.campus_pipeline.progress
py -3.10 -B -S tools/venv_py_boot.py -m tools.campus_pipeline.readiness
$LASTEXITCODE
```

| readiness 退出码 | 如何行动 |
|---|---|
| 3 采集未达标 | 看图片/批次/日期/地点的最低目标缺口，以及唯一有效图片上的四类框数。先补缺失/稀少类和缺场景，不从连拍复制样本。 |
| 1 数据异常 | 查冻结标签缺失、格式/框数不符、同图标注冲突、缺少批次硬分组或跨批重复等。保留原快照并由本人复核，不能只看样本总数。 |
| 2 检查未完成 | 检查输入目录、读取权限与清单编码；未取得结果。 |
| 0 可进入人工复核 | 不是准许切分。重新核对备份、四场景覆盖、逐张标注质量、独立批次和所有者授权。 |

记录数与真实唯一图片数不能互换；标签框分布分别按合法记录与经校验去重图片统计，有冲突的摘要不计入唯一有效图。日期和地点来自规范批次名，需由采集台账印证；检查只检验已记录 pHash 的格式，不重新提取指纹。框数、SHA 完好均不能证明类别判对、标框贴合或没有近重复。

**独立测试隔离与后续真实建集（需另行授权）。** 先按整次拍摄/日期地点冻结保留批次，而非随机按图切。近重复连拍、同一物品的改名副本及重编码图不要跨集合。预标模型、阈值、数据增强与选模决定不得用校园独立测试集；测试标签需独立人工复核，最终只作冻结后评估，不能用公开集的留出结果代替。核对场景台账和数据来源，华为补充只进 train。人工同意后才由项目负责人按 §6.3 生成**开发池新版本候选**；现有 split 会重新分配集合，不能把预先锁定的独立测试保留批放进去再指望其固定在 test。独立保留批应单独冻结和评估，并与开发池核对摘要、近重复及采集台账；不得覆盖冻结版本。已有候选时，可仅打印摘要和硬分组跨集合冲突数、近似图片对数（不改文件）：

```powershell
py -3.10 -B -S tools/venv_py_boot.py -c "from src.data_pipeline import read_manifest,find_leakage; r=find_leakage(read_manifest('datasets/manifests/all_split_manifest.csv')); print(len(r['cross_split_sha256']), len(r['cross_split_group_ids']), r['cross_split_near_phash_pairs'])"
```

前两项都应为零；近 pHash 是告警而非自动判定，逐对人工核查。复核候选各集非空、每个原始批次只在一集；独立保留批另行核验不与开发池重叠、四场景可用，再签字冻结。预检不生成真实切分，本工具的测试仅使用临时合成夹具，不能代替这些人工步骤。
