# bitchange

bitchange 是一个加密货币永续合约自动化交易研究项目。它把行情接入、特征构建、策略协调、风控、纸交易、回测验证和受保护的实盘执行拆成独立模块，默认以 paper trading 和离线验证为先。

> 交易有高风险。本项目是研究和工程框架，不构成投资建议；任何实盘使用都需要先完成独立验证、密钥隔离、额度控制和人工监督。

## 功能概览

- 多交易所公开行情接入：Binance、Bybit、OKX，以及 synthetic market。
- 短线特征构建：收益率、波动率、盘口不平衡、跨所价差、趋势质量、市场状态等。
- 策略层：机会评分、市场情绪、事件过滤、币种类型路由、市场 regime guard、组合级质量控制。
- 风控层：仓位、杠杆、止损/止盈、亏损冷却、kill switch、实盘双确认开关。
- 执行层：纸交易、实盘 shadow dry-run、Binance Futures live broker。
- 研究工具：Binance 历史回测、walk-forward validation、参数搜索、meta model / GBM 训练脚本。
- 测试覆盖：核心风控、策略过滤、纸交易、实盘保护单、dashboard、回测工具等。

## 项目结构

```text
configs/     策略和运行配置
docs/        需求、设计、评估和路线图
models/      小型模型与模型元数据
scripts/     训练、回测和参数搜索脚本
src/         Python 包源码
tests/       单元测试
runs/        本地运行输出，默认不提交到 Git
```

## 安装

要求 Python 3.9 或更高版本。

使用 `uv`：

```bash
uv sync --extra dev
```

使用 `pip`：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

模型训练或扩展交易所依赖按需安装：

```bash
python -m pip install -e ".[dev,models,exchange]"
```

## 常用命令

运行 synthetic paper trading：

```bash
PYTHONPATH=src python3 -m bitchange.cli run-paper --config configs/paper.toml
```

运行公开市场数据 paper trading：

```bash
PYTHONPATH=src python3 -m bitchange.cli run-real-paper --config configs/real_paper.toml
```

扫描高波动合约池：

```bash
PYTHONPATH=src python3 -m bitchange.cli scan-universe --config configs/real_paper.toml
```

运行 Binance 历史回测：

```bash
PYTHONPATH=src python3 -m bitchange.cli backtest-binance \
  --config configs/real_paper.toml \
  --symbols BTCUSDT,ETHUSDT,SOLUSDT \
  --days 7 \
  --interval 5m
```

运行滚动样本外验证：

```bash
PYTHONPATH=src python3 -m bitchange.cli validate-binance \
  --config configs/real_paper.toml \
  --days 30 \
  --validation-days 7 \
  --folds 4 \
  --gate 60
```

本地 dashboard：

```bash
PYTHONPATH=src python3 -m bitchange.cli live-dashboard --log runs/live/live_decisions.jsonl
```

## 实盘相关安全开关

默认情况下，实盘下单不会开启。需要实盘账号读取或 live broker 时，先复制模板：

```bash
cp .env.live.example .env.live.local
```

`.env.live.local` 必须只保存在本机，不能提交到 GitHub。实盘开仓需要同时满足：

- `BITCHANGE_LIVE_TRADING_ENABLED=true`
- `BITCHANGE_LIVE_CONFIRM_ACCOUNT=true`
- kill-switch 文件不存在，默认路径为 `runs/live/KILL_SWITCH`

查看账号状态但不下单：

```bash
PYTHONPATH=src python3 -m bitchange.cli check-live-account --env .env.live.local
```

开启或清除 kill switch：

```bash
PYTHONPATH=src python3 -m bitchange.cli live-kill-switch engage --reason "manual stop"
PYTHONPATH=src python3 -m bitchange.cli live-kill-switch clear
```

## 测试

```bash
PYTHONPATH=src pytest -q
```

## GitHub Actions

`docs/github-actions-ci.example.yml` contains a ready-to-use CI workflow. To enable it,
copy it to `.github/workflows/ci.yml` with a GitHub token that has `workflow` scope,
then push the change.

## GitHub 上传

本仓库忽略了 `.env*`、`.venv/`、`runs/`、缓存和构建产物。首次推送到你的 GitHub 仓库时：

```bash
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

如果你希望我直接推送，需要提供目标仓库 URL，并在本机安装并登录 GitHub CLI：

```bash
brew install gh
gh auth login
```

## 文档

- [需求与产品设计](docs/requirements.md)
- [API 与模型评估](docs/api_model_evaluation.md)
- [实现 Review](docs/implementation_review.md)
- [60 分验证标准](docs/60_score_validation.md)
- [90 分路线图](docs/90_score_roadmap.md)
