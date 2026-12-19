# Data Engineering Pipelines

Data pipelines move data from source systems into the analytics platform, where it is cleaned, modelled
and published for reporting, analysis and machine learning. This document describes how pipelines are
designed and operated.

## ETL and ELT

In ETL (extract, transform, load), data is transformed before it is loaded into the target system. In
ELT (extract, load, transform), raw data is loaded first and transformed inside the warehouse using SQL.
ELT is the default for new pipelines because modern warehouses have ample compute, raw data stays
available for reprocessing, and transformations are easier to version and test. ETL is still used when
data must be filtered or masked before it reaches the warehouse, for example to remove personal data.

## Batch and Streaming

Batch pipelines process data in scheduled intervals, typically hourly or daily, and are simpler to build
and operate. Streaming pipelines process events continuously with latency of seconds. Streaming is only
used when the business needs fresh data within minutes, such as fraud detection or live operational
monitoring, because it costs more to run and is harder to debug.

## The Medallion Architecture

Data in the analytics platform is organised into three layers:

- **Bronze layer**: raw data exactly as received from the source, stored append-only so that it can be
  replayed.
- **Silver layer**: cleaned, de-duplicated and conformed data with consistent types and keys. Data
  quality checks run on silver tables before data is promoted to the gold layer.
- **Gold layer**: business-level tables and aggregates that feed dashboards, reports and machine learning
  features.

The silver layer is built from the bronze layer, and the gold layer is built from the silver layer.
Dashboards and reports read only from gold tables, never directly from bronze or silver.

## Orchestration

Pipelines are defined as directed acyclic graphs (DAGs) of tasks in an orchestrator, which handles
scheduling, dependencies, retries and alerting. A failed task is retried 3 times with exponential backoff
before the pipeline is marked as failed and the on-call engineer is alerted.

## Idempotency and Partitioning

Every task must be idempotent: rerunning it for the same input produces the same result without creating
duplicates. Loads achieve this with MERGE statements keyed on a business key or by overwriting a whole
date partition. Large tables are partitioned by event date, which makes reprocessing a single day cheap
and lets queries skip irrelevant partitions.

## Late-Arriving Data

Events can arrive late when source systems or devices are offline. Daily pipelines therefore reprocess a
3-day lookback window on every run, so that late events are included within three days. Backfills older
than the lookback window require approval from the data platform team.

## Freshness SLAs

Gold tables used by daily reports must be refreshed by 06:00 local time. Each table has a named owner who
is responsible for its freshness and correctness. Lineage metadata records which upstream tables every
table is derived from, which makes it possible to find all downstream dashboards affected by an incident.

## Schema Changes

Additive schema changes, such as new nullable columns, are allowed at any time. Removing or renaming a
column is a breaking change: it must be announced to downstream owners two weeks in advance and released
together with updated downstream queries.

Synthetic document created for a demonstration knowledge base.
