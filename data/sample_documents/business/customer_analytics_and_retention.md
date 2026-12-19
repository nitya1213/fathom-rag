# Customer Analytics and Retention

Customer analytics uses transaction and behaviour data to understand which customers create value, why
customers leave and which actions keep them. This guide describes segmentation, cohort analysis, churn
measurement and retention strategy.

## Customer Segmentation and RFM

Segmentation groups customers with similar characteristics so that each group can be served differently.
RFM analysis is a simple behavioural segmentation based on three measures: Recency (how recently the
customer purchased), Frequency (how often the customer purchases) and Monetary value (how much the customer
spends). Each measure is scored from 1 to 5 using quintiles, where 5 is best. Customers with scores of 5-5-5
are champions; customers with a low recency score but high frequency and monetary scores are valuable
customers at risk of churning and should be contacted first.

## Cohort Analysis

A cohort is a group of customers who share a starting point, usually the month of their first purchase.
Cohort analysis tracks the share of each cohort that is still active in each subsequent month. Comparing
cohorts shows whether retention is improving over time and separates the effect of growth from the effect
of retention, which aggregated totals hide.

## Defining and Measuring Churn

For subscription products, a customer churns when the subscription is cancelled or not renewed. For
non-subscription products, a customer is considered churned when they have made no purchase in the last
90 days. The monthly churn rate is the number of customers who churned during the month divided by the
number of customers at the start of the month.

The expected customer lifetime is the inverse of the churn rate. With a monthly churn rate of 5%, the
expected lifetime is 1 / 0.05 = 20 months. Halving churn therefore doubles the expected lifetime and the
customer lifetime value.

## Customer Lifetime Value

Customer lifetime value (CLV) combines spending, margin and lifetime. Using the formula from the Business
KPI Handbook, a customer with an ARPU of 40 per month, a gross margin of 75% and a monthly churn rate of 5%
has a lifetime value of 40 x 0.75 x 20 = 600. Predictive CLV models estimate future purchases for each
customer individually and are used to set acquisition budgets per segment.

## Churn Prediction

Churn prediction models estimate the probability that each customer will churn in the next period, using
features such as recency, usage trends, support tickets and payment failures. Because churners are a
minority, these models are evaluated with precision and recall rather than accuracy. The model's purpose is
to prioritise retention actions, so the threshold is set according to the capacity of the retention team.

## Retention Strategies

Acquiring a new customer typically costs about five times as much as retaining an existing one, so
retention is usually the cheaper way to grow. Effective strategies include onboarding programmes that help
new customers reach value quickly, proactive outreach to at-risk customers identified by RFM scores or a
churn model, loyalty programmes, and win-back campaigns for recently churned customers. The effect of every
retention campaign must be measured against a randomly selected holdout group that does not receive the
campaign; otherwise customers who would have stayed anyway are counted as saved.

Synthetic document created for a demonstration knowledge base.
