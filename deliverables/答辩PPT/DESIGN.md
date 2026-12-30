# DESIGN.md — 答辩 PPT（学术风 · 学术蓝）

- 场景 / 风格：academic（学术蓝兜底），大学课程综合项目答辩，受众为课程教师
- 画布：1280×720，padding 60；内容区 x 60–1220（宽 1160），y 60–660
- 母版：顶条 8px 主色 `#1E4FA8`；A3 页眉（主标 34px Bold `#0E3F8C` + 右侧章节索引 15px）+ 1px 分隔线 `#D6DCE5`；页脚 y=675：左「项目 · 黄锴昊」14px 灰，右「NN / 16」14px 主色
- 色板：主色 `#1E4FA8` / 深色 `#0E3F8C` / 浅色 `#E8EFF8` / 更浅 `#F0F5FC` / 中色 `#3D7BD9` / 警示 `#D9534F`（单页 ≤1 处）/ 数据黄 `#FFC107`（仅图表，少量）/ 文本 `#1A2230 / #4A5568 / #64748B` / 线框 `#D6DCE5 / #E5EAF1` / 背景 `#FFFFFF / #F7F9FC`
- 字体：中文 Microsoft YaHei（本机可嵌入的思源黑等效替代），西文 Arial；封面英文长标题 Times New Roman
- 字号阶梯：封面主标 58 / 页面主标 34 / 卡片小标 22–24 / 正文 18–22 / 表格 18 / 注解 14–16 / KPI 46–56
- 视觉母题：顶条 + 贯通细线 + 右上章节索引；卡片统一浅底 `#F7F9FC` 或白底 + 1px `#D6DCE5` 描边、圆角 14–16
- 配图清单：
  | 文件 | 用途 | 生成方式 | 内容 | 页 |
  |---|---|---|---|---|
  | `assets/chart_lr.png` | 数据图表主图 | make_charts.py（logs/lr_search.json） | LR 5 折平均损失曲线（对数纵轴，4 组配置） | P07 |
  | `assets/chart_cold.png` | 数据图表主图 | make_charts.py（reports/cold_start.json） | 冷启动 P@10 5 种子均值 ± 标准差（6 方法，理论上限 0.085） | P09 |
  | `assets/ui_login.png` | 界面证据 | 无头 Edge 实际页面截图 | 登录页 | P12 |
  | `assets/ui_feed.png` | 界面证据 | 同上 | 推荐流（理由/兜底徽标） | P12 |
  | `assets/ui_publish.png` | 界面证据 | 同上 | 发布审核结果 + 证据高亮 | P12 |
  | `assets/ui_audit.png` | 界面证据 | 同上 | 审核记录筛选与高亮 | P12 |

## 页面清单（16 页）

| # | 标题 | type | role | rhythm | layout | 密度 |
|---|---|---|---|---|---|---|
| 01 | 封面：面向校园社群的大模型推荐与内容审核平台设计与优化 | cover | hero | peak | 左标题 + 右侧系统一览四层卡 | 约 120 字 / 4 卡 / 留白 25% |
| 02 | 目录 | catalog | transition | transition | 左标题 + 右 6 条编号目录 | 约 150 字 / 留白 20% |
| 03 | 任务与完成度 | content | supporting | valley | 左五必做清单 + 右 2×2 KPI + 硬约束 | 约 300 字 / 留白 10% |
| 04 | 系统架构四层 + 接口 + SQLite 三表 | content | supporting | valley | 四栏架构 + 两栏接口/表 | 约 420 字 / 留白 8% |
| 05 | 数据底座与特征口径 | content | supporting | valley | 2×2 数据集卡 + 右侧口径卡 + 结论条 | 约 380 字 / 留白 8% |
| 06 | D1–D8 缺陷定位表 | content | supporting | valley | 表格 + 底部修正原则条 | 约 460 字 / 留白 8% |
| 07 | LR 超参搜索 | content | hero | peak | 左曲线图 + 右 KPI/结论卡 | 约 260 字 + 1 图 / 留白 12% |
| 08 | K-Means 超参搜索 | content | supporting | valley | 左上 raw/l2 条形对比 + 右上设计 + 底部三判据 | 约 330 字 / 留白 10% |
| 09 | 冷启动复现与改进 | content | hero | peak | 左柱状图 + 右诊断/改进卡 | 约 280 字 + 1 图 / 留白 10% |
| 10 | 审核模块改造 | content | supporting | valley | 左 JSON/高亮/状态流 + 右指标卡 | 约 360 字 / 留白 10% |
| 11 | 性能优化与 P95 分解 | content | supporting | valley | 左成对条形 + 分阶段堆叠条 + 右措施/KPI | 约 320 字 / 留白 8% |
| 12 | 四页面闭环 | content | supporting | valley | 4 截图横排 + 3 说明卡 | 约 280 字 + 4 图 / 留白 8% |
| 13 | 工程化与八天里程碑 | content | supporting | valley | 8 节点时间轴 + 3 卡 | 约 360 字 / 留白 8% |
| 14 | 可复现性对照 | content | supporting | valley | 6 行对照表 + 复现命令/现场抽检卡 | 约 380 字 / 留白 8% |
| 15 | 总结、局限与下一步 | content | supporting | valley | 三卡并列 + 底部结论条 | 约 320 字 / 留白 8% |
| 16 | 致谢 | ending | hero | transition | 深色全幅居中 | 约 40 字 / 留白 50% |

配色纪律：主色仅用于标题、编号、KPI 数字、选中条形；警示色仅 P07 图中的发散曲线与 P09 图中理论上限线；数据黄仅用于 P11 分阶段条的 serialize 段（小面积）。卡片填充只用白 / `#F7F9FC` / `#F0F5FC`，不使用渐变。
