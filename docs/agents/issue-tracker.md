# Issue tracker: Local Markdown (docs/issues/)

本仓库的 issue 和 PRD 以 markdown 文件形式存于 `docs/`。

## 约定

- Issue: `docs/issues/<NNN>-<slug>.md`,编号从 `001` 零填充,slug 用 kebab-case
  (例:`001-project-scaffold-test-infra.md`)。
- PRD:`docs/prd.md`(单一,issue 通过 `## Parent: docs/prd.md` 反向链接)。
- 设计笔记:`docs/design.md`。
- ADR:`docs/adr/<NNNN>-<slug>.md`(与 issue 分开)。
- 每个 issue 的章节:`# Issue N: 标题`、`## Parent`、`## What to build`、
  `## Acceptance criteria`(checkbox)、`## Blocked by`。
- Triage 状态:issue 文件顶部的 `Status:` 行(见 `triage-labels.md`)。
- 评论/讨论:追加到文件底部 `## Comments` 下。

## skill 说「发布到 issue tracker」时

在 `docs/issues/` 下用下一个空闲编号 `NNN` 新建文件,按上述格式填写。

## skill 说「取相关 ticket」时

读取被引用路径对应的文件;用户通常直接给路径或 issue 号。
号 `N` → `docs/issues/<NNN>-*.md`(零填充)。
