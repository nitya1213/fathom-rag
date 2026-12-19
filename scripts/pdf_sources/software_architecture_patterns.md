# Software Architecture Patterns

This guide describes the architecture patterns used for building backend systems, when each pattern is
appropriate and which resilience practices every service must implement.

## Layered Architecture

A layered architecture separates presentation, application, domain and infrastructure code.
Dependencies point inward: the domain layer contains business rules and does not depend on databases,
web frameworks or external services. This separation lets teams test business logic without
infrastructure and replace an infrastructure component, such as a database, without rewriting the rules.

## Monoliths and Microservices

A monolith is deployed as a single unit. It is simpler to develop, test and deploy, and calls between
modules are fast in-process function calls. Its weaknesses appear as the organisation grows: every change
requires redeploying the whole application, and teams contend for the same codebase.

Microservices split the system into independently deployable services, each owning its data. They allow
teams to deploy and scale services independently, but they add network latency, distributed data
consistency problems and significant operational overhead for monitoring, tracing and deployment.

The recommended starting point is a modular monolith with clear module boundaries. A module is extracted
into a separate service only when there is a concrete reason, such as a different scaling profile or more
than three teams contending for the same codebase.

## Event-Driven Architecture

In an event-driven architecture, producers publish events such as OrderPlaced to a message broker and
consumers react to them asynchronously. Producers do not need to know which consumers exist, which
reduces coupling. Most brokers guarantee at-least-once delivery, so the same event can arrive twice and
every consumer must be idempotent. Data across services becomes eventually consistent rather than
immediately consistent.

## CQRS

Command Query Responsibility Segregation (CQRS) uses separate models for writes (commands) and reads
(queries). The read model can be denormalised and optimised for the screens that use it. CQRS adds
complexity and is only justified when read and write workloads differ strongly.

## Caching

Caching stores the results of expensive operations closer to the consumer. In the cache-aside pattern the
application reads from the cache, and on a miss it loads the value from the database and writes it to the
cache. Every cached entry has a time-to-live (TTL) so that stale data eventually expires. User-facing API
endpoints target a p95 latency below 300 milliseconds, and caching is the first tool for meeting that
target on read-heavy endpoints.

## Resilience Patterns

Every call to another service must have a timeout. Retries use exponential backoff with jitter so that
many clients do not retry at the same moment, and only idempotent operations are retried automatically.
A circuit breaker stops calling a failing dependency: it opens after 5 consecutive failures, rejects calls
immediately while open, and moves to a half-open state after 30 seconds to test whether the dependency has
recovered. Bulkheads isolate resources such as connection pools so that one slow dependency cannot exhaust
the capacity needed by others.

## Architecture Decision Records

Significant technical decisions are documented as Architecture Decision Records (ADRs). Each ADR states the
context, the decision, the alternatives considered, the consequences and a status such as proposed,
accepted or superseded. ADRs are stored in the same repository as the code, so the reasoning behind the
architecture remains available after the original authors have moved on.

Synthetic document created for a demonstration knowledge base.
