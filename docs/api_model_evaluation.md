# 外部 API、模型能力与可用性评估

## 1. 评估目标

本文件用于回答两个问题：

- bitchange 需要哪些外部 API 和数学模型能力？
- 哪些 API 和模型适合第一阶段使用，哪些应延后？

评估标准：

- 数据质量。
- 实时性。
- 稳定性。
- 接入成本。
- 与短线交易的相关性。
- 是否能被回测验证。
- 是否适合作为自动交易系统的核心依赖。

## 2. 外部 API 罗列与评估

### 2.0 数据源分层原则

bitchange 的信息获取和交易执行必须解耦。

交易执行可以集中在 Binance，但数据源应分成四类：

- 官方交易所数据：Binance、OKX、Bybit、Deribit。
- 聚合衍生品数据：CoinGlass、Coinalyze、Laevitas、Amberdata、Kaiko、CoinAPI。
- 模型型风险数据：liquidation heatmap、liquidity map、max pain zone。
- 宏观/链上/社交数据：Glassnode、CryptoQuant、Santiment、LunarCrush 等。

每个数据点必须记录：

- 来源。
- 更新时间。
- 延迟。
- 是否为交易所原始事实数据。
- 是否为第三方估算/模型输出。
- 是否需要 API key。
- 是否可回测。
- 是否能用于自动交易过滤。

不能把 liquidation heatmap 这类估算数据当作确定事实，只能作为风险区间和交易过滤。

### 2.1 Binance Futures API

能力：

- USD-M Futures 行情。
- WebSocket 实时 ticker、kline、trade、aggTrade、order book、mark price。
- REST 下单、撤单、查询订单、查询账户、修改杠杆。
- User Data Stream 订单和账户状态推送。
- 情绪/衍生品指标：mark price、funding rate、open interest、global long/short ratio。
- 主动买卖量、OI 历史、top trader 多空比例、强平订单流。

官方资料：

- Futures WebSocket: https://developers.binance.com/docs/derivatives/usds-margined-futures/websocket-market-streams
- New Order: https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/New-Order
- Change Initial Leverage: https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/Change-Initial-Leverage
- Exchange Info: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Exchange-Information
- Mark Price / Funding Rate: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Mark-Price
- Open Interest: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Open-Interest
- Long/Short Ratio: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Long-Short-Ratio
- Taker Buy/Sell Volume: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Taker-BuySell-Volume
- Open Interest Statistics: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Open-Interest-Statistics
- Liquidation Streams: https://developers.binance.com/docs/derivatives/usds-margined-futures/websocket-market-streams/Liquidation-Order-Streams

评估：

- 数据质量：高。
- 实时性：高。
- 执行相关性：最高，因为目标交易平台是 Binance。
- 风险：账户权限、地区合规、API 限频、异常行情、真实成交滑点。

结论：

- 第一阶段必须接入。
- 但第一阶段只开启公开行情和纸交易。
- 实盘下单模块应默认禁用。

### 2.7 CoinGlass API

能力：

- 聚合 open interest。
- funding rate。
- liquidation history。
- liquidation heatmap / liquidation map。
- global long/short account ratio。
- top trader position/account ratio。
- 多交易所衍生品指标。

官方资料：

- CoinGlass API Guide: https://www.coinglass.com/learn/CoinGlass-API-Full-Guide-en
- Liquidation Heatmap: https://docs.coinglass.com/reference/liquidation-aggregate-heatmap

评估：

- 数据覆盖：高。
- 对爆仓热力图、跨所 OI、跨所 long/short 非常有价值。
- 成本：通常需要 API key 和付费额度。
- 风险：heatmap 是估算模型，不是交易所直接公开的真实强平价位。

结论：

- 第二阶段优先接入。
- 用于爆仓压力、拥挤交易、支撑阻力风险区过滤。

### 2.8 Coinalyze API

能力：

- open interest。
- funding rate。
- long/short liquidations。
- liquidation history。
- 多交易所衍生品指标。

官方资料：

- Coinalyze API Docs: https://api.coinalyze.net/v1/doc/

评估：

- 数据覆盖：中高。
- 免费 API 有速率限制，适合作为早期验证源。
- 文档明确包括 liquidation-history 等接口。

结论：

- 第二阶段优先接入。
- 适合先拿 liquidation history、OI、funding 做低成本验证。

### 2.9 Hyblock Capital API

能力：

- liquidation heatmap。
- liquidity / risk zone。
- price bucket liquidation risk。

官方资料：

- Hyblock Liquidation Heatmap: https://docs.hyblockcapital.com/liquidation-heatmap

评估：

- 对“爆仓热力图”和清算密集价格区很有价值。
- 需要 API key / OAuth。
- 输出是预测型清算风险区，不能当作确定订单簿或真实挂单。

结论：

- 第二或第三阶段接入。
- 优先作为风险过滤和目标价位避让工具。

### 2.10 Amberdata / Kaiko / CoinAPI

能力：

- 机构级行情、衍生品、OI、funding、历史数据。
- 更稳定的历史数据和回测数据。

评估：

- 数据质量：高。
- 成本：较高。
- 更适合回测、模型训练和生产级数据稳定性。

结论：

- 第三阶段评估。
- 当策略有初步正期望后再考虑付费接入。

### 2.11 链上与社交情绪

候选：

- Glassnode。
- CryptoQuant。
- Santiment。
- LunarCrush。
- The Tie。

能力：

- 交易所净流入/流出。
- 稳定币流动性。
- 鲸鱼地址行为。
- 社交热度、情绪、叙事强度。

评估：

- 对分钟级交易的直接作用弱于 OI、taker flow、liquidation。
- 对风险过滤和主题行情识别有帮助。

结论：

- 暂不进入短线自动下单核心。
- 后续做市场 regime 和事件过滤。

### 2.2 OKX API

能力：

- 现货、永续、交割合约行情。
- WebSocket order book、trades、tickers、mark price、funding rate。
- REST 获取产品信息、资金费率、open interest 等。

官方资料：

- OKX API Docs: https://www.okx.com/docs-v5/en/

评估：

- 数据质量：高。
- 实时性：高。
- 与 Binance 跨所价差、盘口领先滞后分析相关性高。
- 接入复杂度：中等，symbol 格式需要映射，例如 `BTC-USDT-SWAP`。

结论：

- 第一阶段建议接入公开行情。
- 优先拿 ticker、trades、books、funding rate、open interest。

### 2.3 Bybit API

能力：

- 现货和合约行情。
- WebSocket orderbook、public trade、ticker、kline、liquidation。
- 衍生品指标。

官方资料：

- Bybit API Docs: https://bybit-exchange.github.io/docs/v5/intro
- Orderbook WebSocket: https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook

评估：

- 数据质量：高。
- 实时性：高。
- 与 OKX 类似，可用于交叉验证 Binance 价格冲击。
- 风险：API 更新频繁，需要版本适配。

结论：

- 第一阶段建议接入公开行情。
- 优先级略低于 Binance 和 OKX，但适合作为第三个价格确认源。

### 2.4 Deribit API

能力：

- BTC/ETH 期货和期权行情。
- 隐含波动率、期权链、衍生品市场情绪。
- WebSocket 和 REST。

官方资料：

- Deribit API Docs: https://docs.deribit.com/

评估：

- 数据质量：高。
- 对 BTC/ETH 波动率判断有价值。
- 对 SOL/DOGE/XRP 等 altcoin 短线直接帮助有限。
- 接入复杂度：中等。

结论：

- 第二阶段接入。
- 用于 BTC/ETH 波动率环境和风险过滤，不作为第一版核心依赖。

### 2.5 CoinGlass / Laevitas / Kaiko 等数据商

能力：

- 爆仓数据。
- 全市场 funding rate。
- open interest。
- 期权数据。
- 更完整的历史数据。

评估：

- 数据质量：取决于付费等级。
- 对建模价值高。
- 成本可能较高。
- API 权限和历史数据范围需要单独确认。

结论：

- 第三阶段评估。
- 如果免费接口质量不足，再引入付费数据商。

### 2.6 新闻、公告、社交媒体 API

能力：

- 交易所公告。
- 项目公告。
- X/Twitter、Telegram、Reddit 情绪。
- 宏观新闻。

评估：

- 对突发行情有价值。
- 噪声极高。
- 容易被假消息和提示注入污染。
- 不适合作为第一阶段自动下单核心信号。

结论：

- 第一阶段不用于自动交易。
- 可以只做风险提醒和人工复盘。

## 3. 数学模型能力罗列与评估

### 3.1 EWMA 波动率

能力：

- 快速估计短期波动。
- 用于动态止损、仓位缩放、异常波动检测。

优点：

- 简单、稳定、可解释。
- 实时计算容易。

缺点：

- 不能预测方向。
- 对突发跳变反应滞后。

结论：

- 第一阶段保留。
- 作为基础风险模型。

### 3.2 GARCH / EGARCH / GJR-GARCH

能力：

- 预测未来条件波动率。
- 识别波动聚集。

优点：

- 金融时间序列经典模型。
- 适合风险控制。

缺点：

- 对高频盘口特征利用不足。
- 参数估计成本高于 EWMA。

结论：

- 第二阶段加入。
- 第一版可先用 EWMA 替代。

### 3.3 Logistic Regression 方向模型

能力：

- 用盘口不平衡、价差、短期收益等特征预测涨跌概率。

优点：

- 可解释。
- 不容易过拟合。
- 适合作为基线模型。

缺点：

- 非线性表达能力有限。

结论：

- 第一阶段保留。
- 用作方向预测基线。

### 3.4 LightGBM / XGBoost / CatBoost

能力：

- 处理大量非线性特征。
- 预测方向、收益分布、是否值得交易。

优点：

- 表格特征强。
- 训练速度快。
- 可解释性相对较好。

缺点：

- 容易因时间泄漏过拟合。
- 需要严格 walk-forward 验证。

结论：

- 第一阶段设计接口，第二阶段训练上线。
- 若历史数据足够，可作为主力模型。

### 3.5 Kalman Filter

能力：

- 建模跨交易所价差的动态均值。
- 识别价格领先滞后和短期偏离。

优点：

- 实时性好。
- 适合价差和状态估计。

缺点：

- 线性假设较强。

结论：

- 第一阶段保留。
- 用于跨所价差信号。

### 3.6 Hidden Markov Model

能力：

- 识别市场状态：趋势、震荡、高波动、低波动。

优点：

- 适合 regime detection。
- 能帮助决定是否启用某类策略。

缺点：

- 状态解释需要人工校验。
- 训练不稳定时可能产生伪状态。

结论：

- 第二阶段加入。
- 第一版先用规则版 regime classifier。

### 3.7 Change Point Detection

能力：

- 发现市场结构突变。
- 用于暂停策略或切换模型。

优点：

- 适合作为风控过滤器。

缺点：

- 短线环境误报较多。

结论：

- 第二阶段加入。

### 3.8 LSTM / GRU / TCN

能力：

- 序列建模。
- 预测短期收益、波动、状态。

优点：

- 能处理时间依赖。

缺点：

- 数据需求大。
- 调参成本高。
- 在短线交易中很容易过拟合。

结论：

- 不进入第一阶段。
- 等基础模型跑出稳定数据后再评估。

### 3.9 Temporal Fusion Transformer / N-BEATS / N-HiTS

能力：

- 多变量时间序列预测。
- 适合更复杂的多交易所、多币种建模。

优点：

- 表达能力强。

缺点：

- 工程复杂度高。
- 对数据质量要求高。
- 很难作为 MVP 核心。

结论：

- 第三阶段研究。

### 3.10 Hawkes Process / 微观结构模型

能力：

- 建模成交、撤单、爆仓的事件簇集。
- 预测短期冲击延续。

优点：

- 与分钟级交易高度相关。

缺点：

- 实现复杂。
- 需要高质量 tick/order book 数据。

结论：

- 第二或第三阶段加入。
- 第一阶段只实现简单 order flow imbalance。

### 3.11 Reinforcement Learning

能力：

- 学习策略和仓位决策。

优点：

- 理论上可以端到端优化交易。

缺点：

- 极易过拟合。
- 仿真环境和真实市场差距大。
- 风险不可解释。

结论：

- 暂不使用。
- 不适合作为早期实盘交易核心。

### 3.12 GPT / LLM

能力：

- 汇总多模型输出。
- 解释交易计划。
- 生成复盘。
- 处理自然语言配置和策略说明。
- 发现模型冲突和风险异常。

优点：

- 适合作为策略协调器。
- 能把复杂信息转为可读决策。

缺点：

- 不确定性高。
- 不适合直接控制下单权限。
- 容易受外部文本污染。

结论：

- 第一阶段保留为协调层接口。
- 不作为价格预测主模型。
- 不允许绕过风控。

### 3.13 市场情绪过滤

能力：

- 用全市场涨跌广度、BTC/ETH 大盘方向、目标币 24h 动量、资金费率和 long/short account ratio 判断环境。
- 在交易意图进入风控前过滤掉逆情绪、拥挤方向和数据缺失场景。

优点：

- 对小账户有用，能减少高波动噪音交易。
- 不直接预测价格，只决定“是否适合交易”。

缺点：

- 情绪指标可能滞后。
- 过严会错过快速反转行情。

结论：

- 1000U 实盘前必须启用。
- 作为交易过滤器，而不是独立下单信号。

### 3.14 市场结构判断

能力：

- 判断整体行情是趋势、震荡、去杠杆、逼空、杀多、分化还是流动性枯竭。
- 综合价格、主动买卖量、OI、funding、多空比例、爆仓流、热力图。

核心规则示例：

- 价格下跌 + OI 上升 + 主动卖出强：空头压制，禁止普通做多。
- 价格下跌 + OI 快速下降 + 多头爆仓集中：去杠杆，禁止立即抄底，等待吸收确认。
- 价格上涨 + OI 上升 + 主动买入强：趋势多头，可允许顺势做多。
- funding 极端 + long account 过高：多头拥挤，降低做多仓位或禁止追多。
- 当前价格靠近下方长爆仓热区：做多要降低杠杆或等热区扫完。
- 当前价格靠近上方空爆仓热区：做空要降低杠杆或等逼空释放。

结论：

- 必须作为 1000U 实盘前的核心过滤层。
- 优先级高于更复杂的深度学习价格预测。

## 4. 第一阶段保留清单

外部 API：

- Binance Futures public market data。
- Binance paper execution adapter。
- OKX public market data。
- Bybit public market data。

模型能力：

- EWMA volatility。
- Logistic direction baseline。
- Kalman-style spread tracker。
- Rule-based regime classifier。
- Simple order book imbalance。
- LLM strategy coordinator interface。
- Market sentiment filter。
- Deterministic risk engine。

## 5. 第二阶段候选清单

外部 API：

- Binance testnet / live execution。
- Deribit volatility data。
- CoinGlass liquidation / OI。

模型能力：

- LightGBM / XGBoost direction and meta-labeling。
- GARCH volatility。
- HMM regime detection。
- Change point detection。
- Slippage model。

## 6. 暂缓清单

- Reinforcement learning。
- 新闻自动下单。
- 社交媒体情绪自动下单。
- 高复杂度 Transformer。
- 无风控 LLM 直接交易。

## 7. 最终取舍

MVP 使用“低复杂度、高可解释、易验证”的组合：

```text
多源行情数据
    -> 标准化特征
    -> EWMA 波动率
    -> Logistic / 规则方向信号
    -> 跨所价差跟踪
    -> LLM 生成交易意图
    -> 风控否决或调整
    -> 纸交易执行
    -> 日志和回放
```

这样可以最快验证产品闭环，也能避免把复杂模型误当成盈利能力。
