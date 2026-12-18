# CNEquity 本地数据湖：表关系图与存储结构图

> 下面两张图分别展示：**① 核心业务表之间怎么关联（ER 关系图）**，以及 **② 数据从采集、清洗、落盘到查询的完整物理结构（流程图）**。

---

## 一、核心表实体关系图（ER 图）

所有表都围绕两个“万能连接键”展开：**`symbol`（证券代码，如 `600519.SH`）** 和 **`trade_date`（交易日）**。

```mermaid
erDiagram
    instruments ||--o{ daily_bars : "symbol (1:N)"
    instruments ||--o{ adj_factors : "symbol (1:N)"
    instruments ||--o{ trading_status : "symbol (1:N)"
    instruments ||--o{ valuation_metrics : "symbol (1:N)"
    instruments ||--o{ financial_statement_items : "symbol (1:N)"
    instruments ||--o{ index_constituents : "member_symbol (1:N)"
    trading_calendar ||--o{ daily_bars : "trade_date (1:N)"
    trading_calendar ||--o{ trading_status : "trade_date (1:N)"

    instruments {
        string symbol PK "证券代码 600519.SH"
        string name "股票简称"
        string exchange "SH / SZ / BJ"
        string asset_type "stock / etf / index"
        date list_date "上市日期"
        date delist_date "退市日期(防幸存者偏差)"
    }

    trading_calendar {
        date trade_date PK "交易日期"
        bool is_trading "是否开市"
    }

    daily_bars {
        string symbol PK,FK "证券代码"
        date trade_date PK,FK "交易日期"
        float open "未复权开盘价"
        float high "未复权最高价"
        float low "未复权最低价"
        float close "未复权收盘价"
        float pre_close "官方前收盘(除权核对)"
        int volume "成交量(统一单位:股)"
        float amount "成交额(人民币元)"
        string source "行级溯源:数据源"
        timestamp fetched_at "行级溯源:抓取时间"
    }

    adj_factors {
        string symbol PK,FK "证券代码"
        date trade_date PK,FK "交易日期"
        float adj_factor "复权因子(与日线分离)"
        string source "数据源"
    }

    trading_status {
        string symbol PK,FK "证券代码"
        date trade_date PK,FK "交易日期"
        bool is_trading "当日可否交易"
        string status "normal / suspended / delisted"
        bool risk_warning "是否ST或*ST"
    }

    valuation_metrics {
        string symbol PK,FK "证券代码"
        date trade_date PK,FK "交易日期"
        float pe_ttm "滚动市盈率"
        float pb "市净率"
        float total_mv "总市值"
    }

    financial_statement_items {
        string symbol PK,FK "证券代码"
        date report_date PK "报告期(如年报/季报)"
        date announce_date PK "实际披露日(PIT防未来函数)"
        string metric_name PK "财务指标名"
        float value "指标数值"
    }

    index_constituents {
        string index_symbol PK "指数代码(如000300.SH)"
        string member_symbol PK,FK "成分股代码"
        date trade_date PK "生效日期(历史成分)"
        float weight "成分权重"
    }
```

> [!TIP]
> **怎么把这些表拼起来用？**
> - **做技术形态选股 & 复权回测**：`daily_bars` JOIN `adj_factors`（动态算前/后复权）JOIN `trading_status`（过滤停牌、退市、ST 股）。
> - **做基本面/多因子选股**：再加上 `valuation_metrics`（看估值）和 `financial_statement_items`（严格按 `announce_date <= 回测当日` 过滤，杜绝偷看未披露财报）。

---

## 二、物理存储与数据流向结构图

```mermaid
flowchart LR
    subgraph S1["1. 多源免费采集"]
        A1["通达信协议 (主日线/分钟线)"]
        A2["新浪财经 (复权因子/新闻)"]
        A3["BaoStock (退市股/估值回填)"]
        A4["沪深北交易所官网 (权威核对)"]
        A5["东财/巨潮/同花顺 (财报/资金/公告)"]
    end

    subgraph S2["2. 清洗与三层质检"]
        B1["暂存区 staging/ (支持断点续跑)"]
        B2["写入校验: 单位转股 / 拦 high小于low / 缺值转NULL"]
        B3["脏数据隔离区 _quarantine/"]
    end

    subgraph S3["3. 本地数据湖 (硬盘开放格式)"]
        C1["lake/catalog.sqlite (DuckLake 快照目录与覆盖台账)"]
        C2["lake/data/main/ (按数据集与日期分区的 Parquet 文件)"]
    end

    subgraph S4["4. 统一查询与下游消费"]
        D1["DuckDB SQL / Python load() (动态复权 + PIT 对齐)"]
        D2["my_quant 选股 / 回测 / 风控引擎"]
        D3["cne mcp (AI 助手只读查数)"]
    end

    A1 & A2 & A3 & A4 & A5 --> B1
    B1 --> B2
    B2 -- "脏行拦截" --> B3
    B2 -- "校验通过: 原子提交" --> C1 & C2
    C1 & C2 --> D1
    D1 --> D2
    D1 --> D3
```

> [!IMPORTANT]
> **一眼看懂为什么这套结构“不踩坑”：**
> 1. **存算分离**：`daily_bars` 存原始价，`adj_factors` 单独存因子，查询时现算复权——分红再多也不会把历史库搞虚高。
> 2. **脏净分离**：有问题的数据直接进 `_quarantine/`，永远不会混进 `lake/data/main/` 的正式 Parquet 文件里。
> 3. **读写隔离**：每次 `cne sync` 都是原子快照提交，采集一半断网也不会损坏已有历史数据。
