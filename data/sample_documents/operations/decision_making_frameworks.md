# Decision-Making Frameworks

Good decisions depend on a clear process as much as on good information. This guide describes how to
classify decisions, who makes them, and which tools help compare options and avoid common biases.

## One-Way and Two-Way Doors

Decisions differ in how reversible they are. A two-way door decision can be reversed cheaply, such as
changing the wording of an email campaign; it should be made quickly by the person closest to the work. A
one-way door decision is costly or impossible to reverse, such as choosing a core database technology or
signing a multi-year contract; it deserves careful analysis, wider consultation and a documented rationale.
Treating every decision as a one-way door slows the organisation down.

## Decision Roles

The RAPID model assigns five decision roles: Recommend (proposes a decision), Agree (must sign off, used
sparingly for legal or regulatory concerns), Perform (carries out the decision), Input (provides facts and
advice) and Decide (makes the final call and commits the organisation). Exactly one person holds the Decide
role. RAPID is used for individual important decisions, whereas a RACI matrix, described in the workflow
documentation standards, assigns responsibilities for recurring activities.

## Weighted Decision Matrix

A weighted decision matrix compares options against criteria that are agreed before the options are scored.
Each criterion receives a weight, each option is scored from 1 to 5 on each criterion, and the weighted
scores are summed.

| Criterion | Weight | Option A score | Option B score |
|---|---|---|---|
| Cost | 40% | 4 | 3 |
| Quality | 35% | 3 | 5 |
| Speed | 25% | 5 | 3 |
| Weighted total | 100% | 3.90 | 3.70 |

Option A scores 0.40 x 4 + 0.35 x 3 + 0.25 x 5 = 3.90 and Option B scores 0.40 x 3 + 0.35 x 5 + 0.25 x 3 =
3.70, so Option A is preferred. Because the totals are close, a sensitivity check is done: if quality were
weighted 45% and cost 30%, Option B would win, so the weights must be agreed before scoring.

## Cost-Benefit Analysis

Cost-benefit analysis compares the total expected costs and benefits of an option, including one-off and
recurring items, expressed in money where possible. Benefits that arrive in future years are discounted to
their present value. Options are compared on net benefit and payback period, and benefits that cannot be
quantified are listed explicitly rather than ignored.

## Prioritisation: The Eisenhower Matrix

The Eisenhower matrix sorts tasks by urgency and importance. Urgent and important tasks are done
immediately; important but not urgent tasks are scheduled; urgent but not important tasks are delegated; and
tasks that are neither are dropped.

## Pre-Mortems

In a pre-mortem, the team imagines that the decision or project has failed a year from now and writes down
the reasons why. This surfaces risks that people hesitate to raise, and every credible risk identified in a
pre-mortem is added to the risk register.

## Cognitive Biases

Common biases include confirmation bias (seeking information that supports an existing view), anchoring
(relying too heavily on the first number heard), sunk cost fallacy (continuing because of past investment)
and groupthink (suppressing disagreement to maintain harmony). Mitigations include assigning a devil's
advocate, collecting independent estimates before discussion and defining decision criteria in advance.

## Decision Log

Important decisions are recorded in a decision log with the date, the decision, the options considered, the
rationale and the decision maker, so that they can be revisited when circumstances change. Technical
decisions use Architecture Decision Records for the same purpose.

Synthetic document created for a demonstration knowledge base.
