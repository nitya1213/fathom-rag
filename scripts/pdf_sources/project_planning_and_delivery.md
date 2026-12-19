# Project Planning and Delivery

This guide describes how projects are planned, estimated, governed and tracked from initiation to closure.

## Project Lifecycle

Every project passes through five phases: initiation, planning, execution, monitoring and control, and
closure. Initiation produces a project charter that states the objectives, scope, sponsor, budget and
success criteria. Planning produces the schedule, resource plan, risk register and communication plan.
Monitoring and control run in parallel with execution, and closure records lessons learned and hands the
result over to operations.

## Work Breakdown Structure

The work breakdown structure (WBS) decomposes the project scope into deliverables and then into work
packages. A work package should take between 8 and 80 hours of effort, so that it is small enough to
estimate reliably and large enough to be worth tracking. The WBS covers 100% of the scope: work that is
not in the WBS is not part of the project.

## Estimation with PERT

Three-point estimation reduces optimism in estimates. For each task the team estimates an optimistic
duration (O), a most likely duration (M) and a pessimistic duration (P). The PERT estimate is
(O + 4M + P) / 6. For a task with O = 4 days, M = 6 days and P = 14 days, the estimate is
(4 + 24 + 14) / 6 = 7 days. The standard deviation, (P - O) / 6, here about 1.7 days, expresses the
uncertainty of the estimate.

## Critical Path

The critical path is the longest chain of dependent tasks from the start to the end of the project; it
determines the shortest possible project duration. Tasks on the critical path have zero float, so any delay
to them delays the whole project. Tasks off the critical path have float and can slip without affecting the
end date, up to the amount of their float.

## Agile and Waterfall

Waterfall delivers in sequential phases, with requirements fixed at the start. It suits projects with
stable, well-understood requirements and regulatory sign-off points, such as infrastructure migrations.
Agile delivers in short iterations, with requirements refined continuously based on feedback. It suits
projects with uncertain requirements, such as new digital products. Agile teams at the organisation work in
two-week sprints, each starting with sprint planning and ending with a review and a retrospective. Many
projects use a hybrid: a fixed overall plan and budget with agile delivery inside each phase.

## Earned Value Management

Earned value management compares progress with plan in cost terms. Planned value (PV) is the budgeted cost
of the work scheduled to date, earned value (EV) is the budgeted cost of the work actually completed, and
actual cost (AC) is what the completed work actually cost. The cost performance index is CPI = EV / AC and
the schedule performance index is SPI = EV / PV; values below 1 mean the project is over budget or behind
schedule.

| Measure | Value |
|---|---|
| Planned value (PV) | 60,000 |
| Earned value (EV) | 45,000 |
| Actual cost (AC) | 50,000 |
| CPI = EV / AC | 0.90 |
| SPI = EV / PV | 0.75 |

In this example the project gets 0.90 of value for every unit spent and has completed only 75% of the work
planned for this point, so it is both over budget and behind schedule.

## Governance

Each project has a sponsor who owns the business case and a project manager who runs the project day to
day. A project steering committee, chaired by the sponsor, meets monthly to review progress, decide on
escalated issues and approve scope changes. Any change that increases the budget by more than 10% requires
steering committee approval. Project managers publish a weekly status report showing progress against
milestones, budget, the top risks and a traffic-light status.

## Risk Management in Projects

Every project maintains a risk register, created during planning according to the risk management
framework. In agile projects the risk register is reviewed at every sprint planning meeting.

Synthetic document created for a demonstration knowledge base.
