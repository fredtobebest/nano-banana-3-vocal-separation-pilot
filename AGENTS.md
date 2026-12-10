# 项目维护约定

本文件适用于 `fredtobebest/nano-banana-3-vocal-separation-pilot`。从本仓库根目录维护项目，先用 `git status --short --branch` 和 `git remote -v` 确认工作区、分支和远端。

## 工具优先级

1. **Git** 用于本地文件修改、差异核对、提交、分支和推送。提交前检查变更范围，并核对三语 README 的互链和受影响的附件路径。推送后确认目标分支的提交。
2. **官方 GitHub CLI（`gh`）** 用于读取和修改仓库设置、管理 Release、查询工作流和检查部署。操作前用 `gh auth status --hostname github.com` 确认授权账号。处理仓库级操作时明确指定本仓库，例如 `gh repo view fredtobebest/nano-banana-3-vocal-separation-pilot`。
3. **GitHub REST API** 用于没有对应 `gh` 子命令、需要结构化结果或需要更精确地配置的操作。优先通过 `gh api` 调用官方端点。修改设置后重新读取对应资源，核对实际生效的值。
4. **浏览器** 仅用于人工登录或授权、验证页面的实际视觉效果，或 Git、CLI 与 API 都无法完成的操作。人工授权完成后，后续维护回到命令行和 API。

## 常用维护流程

- **仓库设置** 先用 `gh repo view` 或 `gh api repos/fredtobebest/nano-banana-3-vocal-separation-pilot` 查看现状。使用 `gh repo edit` 或对应 REST 端点完成所需修改，并读取更新后的设置。
- **文件更新** 在本地改动并检查 `git diff`，再提交和推送。三语报告的入口为 `README.md`、`README.ja.md` 和 `README.en.md`，资源链接使用仓库相对路径。
- **Release** 用 `gh release` 管理版本与附件。发布前核对标签、目标提交和附件清单，发布后用 `gh release view` 验证。
- **GitHub Pages** 用 GitHub REST API 读取或配置 Pages 的部署来源。用 `gh run` 或 API 检查 Actions 运行、部署状态和发布地址；实际页面的排版和交互需要视觉核验时再打开浏览器。
- **凭据** 使用 `gh auth login` 的官方授权流程，并通过系统凭据存储或 `gh` 的凭据助手使用授权。保持令牌和密钥在版本控制及日志之外。
