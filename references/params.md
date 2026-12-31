# 参数与配置说明 · fanburst-words

## 1. JSON 输入字段（`--config-json`）

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `photos` | `string[]` | 是 | 无 | 工作区相对路径数组，取第 1 张原图（兼容 `photo` / `source` 字符串别名）。禁止传入 URL 或绝对路径。 |
| `text` | `string[]` | 否 | `["I", "LOVE", "THIS", "SKY", "AT NIGHT"]` | 5 组可改词语槽位，自动分配到 23 个三层扇形辐射节点（少于 5 词自动循环补齐）；默认纯英文（仅用户明确要求时支持中文兜底）。 |
| `anchor` | `[number, number]` | 否 | 自动检测 | 扇形爆发中心坐标 `[x, y]`（归一化 `0.0~1.0` 或像素坐标）。省略时由随包模型自动锚定在主体头顶/焦点上方。 |
| `head_box` | `[number, number, number, number]` | 否 | `null` | 可选主体头部包围框 `[x0, y0, x1, y1]`（归一化 `0~1`），用于精准定位头顶扇心。 |
| `mask` | `string` | 否 | `null` | 可选等尺寸人物遮罩相对路径，提供时严格保护前景主体原像素不被底部扇叶覆盖。 |
| `focus` | `[number, number]` | 否 | `[0.5, 0.45]` | 3:4 裁切焦点归一化坐标。 |
| `spread` | `number` | 否 | `1.0` | 扇形半径展开倍率（范围 `0.65~1.30`），自动执行边界防裁切保护。 |
| `palette` | `object` | 否 | 自适应 | 可选 `{"light": ["#fffefd", "#eac6dd"], "dark": ["#181a25", "#5e1e41"]}` 自定义明暗双套字色。 |
| `speed` | `number` | 否 | `1.0` | 爆发展开速度倍率（范围 `0.5~2.0`）。 |
| `seed` | `number` | 否 | `1401` | 确定性随机种子，控制节点微扰与浮动相位。 |

## 2. 扇形布局、超采样旋转与自适应显色

1. **23 节点三层扇形冠冕**：覆盖 `-72°` 至 `+72°` 扇面，内圈 6 词、中圈 8 词、外圈 9 词错峰弹性展开（Ease-Out-Back 缩放 + 淡入 + 落定微浮），长词自动等比缩字并向内收缩防止边缘截断。
2. **3× 超采样预乘旋转**：每个词语先在 3 倍分辨率下渲染并预乘透明度后再旋转缩小，确保所有斜向字体边缘锐利无锯齿、无暗边杂晕。
3. **局部亮度自适应显色**：在每个节点落点采样邻域均值亮度 `L`——当 `L > 142`（明亮天空/白墙）自动切换深色高对比字色 `#181a25` / `#5e1e41`；否则采用纯白 `#fffefd` 与柔粉 `#eac6dd`，确保夜景与日景皆清晰醒目。

## 3. 输出规范与 stdout 状态机

- **成品视频**：`<out>/outputs/final.mp4`（852×1136，30 fps，106 帧，3.533 秒，H.264 `yuv420p`，`+faststart`，无声）。
- **内部质检图**：`<out>/work/qa_keyframes.png`（2×3 六帧联系表，展示从萌芽到全扇盛放的完整节奏，仅限私下核验，严禁发布）。
- **stdout JSON**：返回 `status`、`artifact`、`qa.keyframes_relative_path`、`metadata.anchor`、`checks`、`visual_review: "not_performed"`。

## 4. 常见错误码与单次修正建议

| 错误码 | 原因 | 修正方向 |
| :--- | :--- | :--- |
| `FILE_NOT_FOUND` | 原图或遮罩路径不存在 | 确认已投放到沙箱工作区并核对相对路径。 |
| `MASK_SIZE_MISMATCH` | 遮罩与原图尺寸不一致 | 重新抠图或省略 `mask` 改用内置离线模型。 |
| `FFMPEG_NOT_FOUND` | 环境缺少 `ffmpeg` | 停止并如实说明，不联网安装。 |

## 5. 随包字体与离线许可

- `assets/fonts/MPLUSRounded1c-ExtraBold.ttf`（SIL Open Font License 1.1）
- `assets/fonts/ZCOOLKuaiLe-Regular.ttf`（SIL Open Font License 1.1，仅在用户明确指定中文文案时的字形兜底）
- `assets/fonts/OFL.txt`（完整许可正文）
- `assets/seg_model.npz`（离线轻量纯 NumPy 主体轮廓与头顶锚点模型）
