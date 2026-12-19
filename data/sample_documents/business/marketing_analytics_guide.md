# Marketing Analytics Guide

Marketing analytics measures how marketing activities create awareness, engagement and revenue, so that
budgets can be moved to the channels that work. This guide defines the core metrics, the attribution
models and the methods for measuring true incremental impact.

## The Marketing Funnel

The funnel describes the stages a prospect moves through: awareness, interest, consideration, conversion
and loyalty. Each stage has its own metrics, and the conversion rate between stages shows where prospects
drop out. Improving the stage with the largest drop-off usually has the greatest effect on revenue.

## Core Metrics

| Metric | Formula |
|---|---|
| Click-through rate (CTR) | Clicks / impressions |
| Conversion rate | Conversions / sessions (or visitors) |
| Cost per click (CPC) | Ad spend / clicks |
| Cost per acquisition (CPA) | Ad spend / conversions |
| Return on ad spend (ROAS) | Revenue attributed to ads / ad spend |
| Average order value (AOV) | Revenue / number of orders |

For example, a campaign with an ad spend of 20,000 that generates 90,000 of attributed revenue has a ROAS of
4.5. Paid campaigns are expected to reach a ROAS of at least 3; campaigns below that target for two
consecutive months are paused and reviewed. ROAS ignores product costs, so a campaign with a high ROAS can
still be unprofitable for low-margin products.

## Attribution Models

Attribution assigns credit for a conversion to the marketing touchpoints that preceded it.

- **Last-touch attribution** gives all credit to the final touchpoint before conversion. It is simple but
  undervalues channels that create awareness.
- **First-touch attribution** gives all credit to the first touchpoint and undervalues channels that close
  sales.
- **Linear attribution** splits the credit equally across all touchpoints.
- **Time-decay attribution** gives more credit to touchpoints closer to the conversion.
- **Position-based attribution** gives 40% of the credit to the first touchpoint, 40% to the last
  touchpoint and divides the remaining 20% among the touchpoints in between.

All rule-based models describe correlation rather than causation, so they cannot show what would have
happened without a channel.

## Incrementality Testing

Incrementality measures the conversions that would not have happened without the marketing activity. It is
measured with a holdout experiment: a random group of customers or regions is excluded from the campaign,
and the difference in conversion rate between the exposed and holdout groups is the incremental effect.
Incrementality tests follow the same statistical rules as other A/B tests and are the reference for judging
whether the attribution model over-credits a channel.

## Marketing Mix Modelling

Marketing mix modelling uses regression on weekly sales and spend data to estimate the contribution of each
channel, including offline channels that cannot be tracked per user. It requires at least two years of
weekly data and is used for annual budget planning.

## Reporting

Marketing dashboards report spend, CPA, ROAS and conversion rate per channel and campaign each week. Metric
definitions follow the central metric catalogue described in the Business KPI Handbook.

Synthetic document created for a demonstration knowledge base.
