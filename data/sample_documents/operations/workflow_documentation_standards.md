# Workflow Documentation Standards

Documented workflows make work repeatable, auditable and transferable between people. These standards
define the documents every team maintains and how they are written, approved and reviewed.

## Types of Workflow Documentation

- **Standard operating procedure (SOP)**: step-by-step instructions for a routine task, such as monthly
  invoice processing.
- **Runbook**: instructions for operating or troubleshooting a system, used by engineers responding to
  alerts and incidents.
- **Process map**: a diagram of the steps, roles and decisions in a process, as described in the business
  process management guide.
- **Policy**: a rule that states what must or must not be done, without describing the steps.

## SOP Structure

Every SOP contains the following sections in this order: purpose, scope, roles and responsibilities,
prerequisites, step-by-step procedure, exceptions and escalation, related documents and revision history.
Steps are numbered, start with a verb and describe one action each. Decision points state the condition and
the step to go to for each outcome.

## RACI Matrix

Roles and responsibilities are documented in a RACI matrix that lists, for each activity, who is:

- **Responsible**: the people who do the work.
- **Accountable**: the single person who owns the outcome and approves the work.
- **Consulted**: people whose input is sought before the work is done.
- **Informed**: people who are told about progress or the result.

Each activity has exactly one Accountable person. Activities with no Accountable person or with several
Accountable people are the most common cause of dropped work and must be corrected when the matrix is
reviewed.

| Activity | Process owner | Analyst | Team lead | Finance |
|---|---|---|---|---|
| Update the SOP | A | R | C | I |
| Approve exceptions | A | I | R | C |
| Monthly reconciliation | I | R | A | C |

## Runbooks

Every production alert links directly to a runbook that explains what the alert means, how to diagnose the
cause and how to resolve or escalate it. Runbooks are tested by having an engineer who did not write them
follow them, and they are updated after every incident in which they were missing or wrong.

## Writing Style

Documents are written in plain language for the least experienced person expected to use them. Each
document has a single topic, avoids undefined abbreviations and includes examples or screenshots where they
remove ambiguity.

## Ownership, Approval and Review

Each document has a named owner. New documents and significant changes are approved by the process owner
before publication. Every document is reviewed at least every 12 months, and immediately after a process
change or an incident that revealed a gap. Documents that are past their review date are flagged in the
document repository. Older versions are retained in the revision history for audit purposes.

## Storage

Workflow documents are stored in the central document repository with metadata for owner, process, last
review date and next review date, so that they can be searched and their review status can be reported.

Synthetic document created for a demonstration knowledge base.
