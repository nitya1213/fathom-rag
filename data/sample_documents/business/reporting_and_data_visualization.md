# Reporting and Data Visualization Standards

Reports and dashboards turn data into decisions only when they are trustworthy, consistent and easy to
read. These standards apply to every recurring report and dashboard.

## Reports and Dashboards

A dashboard is an interactive, regularly refreshed view used to monitor KPIs. A report is a fixed document
that explains results for a period and usually includes commentary. Operational dashboards are refreshed
daily or more often, weekly business reports summarise the previous week, and the monthly business review
report covers every KPI against its target.

## Data Sources and Freshness

Dashboards read only from gold-layer tables, which contain validated, business-level data. Every dashboard
shows the time of the last successful data refresh. If the underlying data fails a critical data quality
check, the dashboard keeps the previous day's figures and displays a stale-data banner until the issue is
resolved, rather than showing figures that may be wrong. Metric definitions come from the central metric
catalogue so that the same KPI has the same value on every dashboard.

## Choosing a Chart

| Purpose | Recommended chart |
|---|---|
| Trend over time | Line chart |
| Comparison between categories | Bar chart, sorted by value |
| Part of a whole with few categories | Stacked bar chart, or a pie chart with at most 5 categories |
| Distribution of values | Histogram or box plot |
| Relationship between two measures | Scatter plot |
| Single headline number | KPI card with comparison to target and previous period |

## Design Principles

Each dashboard screen shows between 5 and 7 KPIs, with the most important at the top left. Bar charts
always start at zero, because a truncated axis exaggerates differences. Pie charts are not used for more
than 5 categories. Every chart has a title that states the insight, labelled axes and units. Colour is used
sparingly and consistently, and status uses a traffic-light scheme: green when the KPI meets its target,
amber when it is within 10% of the target and red when it is further away. Colour is never the only way of
conveying information, so status is also shown as text or an icon for colour-blind readers.

## Comparisons and Context

A number without context cannot be interpreted. KPI cards show the value together with the target, the
previous period and the same period last year. Percentage changes are accompanied by absolute values,
because a 50% increase from a very small base may be unimportant.

## Commentary

Weekly and monthly reports include written commentary that explains what changed, why it changed and what
action is being taken. Commentary distinguishes facts from interpretation.

## Ownership and Lifecycle

Every dashboard has an owner listed in the dashboard catalogue. Dashboards that have not been viewed for 90
days are archived after notifying the owner, which keeps the catalogue small and trustworthy.

Synthetic document created for a demonstration knowledge base.
