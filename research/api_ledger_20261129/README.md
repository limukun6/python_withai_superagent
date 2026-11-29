# 本机累计 API 账本公开导出

2026-11-29。汇集本机累计账本中已接续的历史实验、DeepSeek 接续阶段及 Codex 后续调用。按真实请求 ID 去重。作者身份没有逐请求认证，因此按原 scope 和账本快照定位，不凭文件所在目录猜测执行人。

| 范围 | 记录数 | 已知 | 未知 | 确认未发出 | 已知课程折算 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本机累计 | 526 | 506 | 17 | 3 | ¥8.428396 |
| 自本机旧 335 条快照之后 | 191 | 185 | 6 | 0 | ¥1.9363425 |
| 自 B 交回的 357 条快照之后 | 169 | 164 | 5 | 0 | ¥1.7169485 |
| 自 A151 汇总的 437 条节点之后 | 89 | 88 | 1 | 0 | ¥0.749701 |

增量行相互重叠，累计金额直接采用第一行。17 条未知记录的 token 和费用保留原空值。总费用和学校实际扣费仍为 null，课程折算采用原账本整数单位（每单位 0.000000001 元）。

## 文件

- requests.jsonl 为 526 条累计记录，包括请求 ID、scope、状态、模型、已知 token、课程折算金额和原始行 SHA-256。
- requests.csv 为同一累计记录的表格格式。
- increment_since_b357.csv 为收到 B 的 357 条账本之后新增的 169 条。
- summary.json 包含按 scope 汇总、四份旧账本的 SHA-256 和 ID 包含检查、累计来源及已知缺口。
- 上层 scripts/export_public_api_ledger.py 可从本机只读 SQLite 重建本导出。SQLite 源文件在整个导出前后 SHA-256 相同。

导出使用字段白名单，包含费用核对所需元数据。可公开文件经过密钥检查。原始 SQLite、提示词、模型回复和本机凭据仍保存在本机。

## DeepSeek 接续记录如何查

A151 原汇总记录的节点为 437 条、已知 ¥7.678695、16 条未知。当前前 437 条的合计与这个节点一致。此后还存在 A151 后续探索，因此当前 a151_ 前缀共有 58 条、已知 ¥0.751497、1 条未知。这个 scope 合计包含汇总后的后续记录。

按 summary.json 的 scope_summary，或筛选 CSV 中的 a151_ scope，可以查阅接续实验。语义自主恢复的后续请求以 sa5_ 至 sa24_ 等 scope 登记。完整明细保留原 scope。

## 团队覆盖缺口

B 已在 research/joint_feedback_1127/results.json 报告请求 b77d6d15-a6cc-4eb5-a1d7-6fcd8a830070，状态 unknown。该请求尚未出现在本机 526 条主账本中，原始 SQLite 行也尚未接收，因此单列在 summary.json 的 teammate_reported_gap，未加入累计费用。其他 B 侧尚未交回的请求仍需以原始交接核对。team_coverage_complete 为 false。

## 复跑

在此 Git 分支根目录运行以下命令，输出到新的目录。

~~~powershell
& "D:/codex/python_withai/.venv/Scripts/python.exe" scripts/export_public_api_ledger.py --root D:/codex/python_withai --output research/api_ledger_reexport
~~~

本次仅核对及导出已有记录，新增训练 0，模型 API 调用 0。
