# SQL and Relational Databases

## The Relational Model

Relational databases store data in tables made of rows and columns. Each table has a primary key that
uniquely identifies a row, and foreign keys link rows in different tables. SQL (Structured Query
Language) is the declarative language used to define, query and modify relational data: the query
states what result is wanted and the database's query planner decides how to compute it.

## Logical Query Order

A SELECT statement is logically evaluated in this order: FROM and JOIN, WHERE, GROUP BY, HAVING,
SELECT, ORDER BY and finally LIMIT. This order explains why a column alias defined in SELECT cannot be
used in WHERE, and why HAVING, not WHERE, is used to filter on aggregates such as `COUNT(*) > 10`.

## Join Types

| Join | Rows returned |
|---|---|
| INNER JOIN | Only rows with a match in both tables |
| LEFT JOIN | All rows from the left table, with NULLs where the right table has no match |
| RIGHT JOIN | All rows from the right table, with NULLs where the left table has no match |
| FULL OUTER JOIN | All rows from both tables |
| CROSS JOIN | Every combination of rows (the Cartesian product) |

A LEFT JOIN followed by a WHERE condition on a column of the right table silently behaves like an inner
join, because the rows filled with NULLs are filtered out. Such conditions belong in the ON clause.

## Window Functions

Window functions compute values across a set of related rows without collapsing them, unlike GROUP BY.
`ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date)` numbers each customer's orders, and
`SUM(amount) OVER (ORDER BY order_date)` produces a running total. Typical uses are de-duplication
(keep only row number 1), ranking and period-over-period comparisons with `LAG`.

## Indexes

An index is a separate data structure, usually a B-tree, that lets the database find rows without
scanning the whole table. Indexes speed up reads on filtered and joined columns but slow down inserts
and updates, because every index must be maintained on each write. A composite index on (a, b) can
serve queries that filter on a alone or on a and b together, but not queries that filter on b alone.

## Normalisation

Normalisation organises tables to reduce redundancy. First normal form (1NF) requires atomic values
with no repeating groups; second normal form (2NF) removes partial dependencies on part of a composite
key; third normal form (3NF) removes transitive dependencies between non-key columns. Transactional
systems are usually normalised to 3NF, while analytical warehouses often denormalise into star schemas
with fact tables and dimension tables, which makes analytical queries simpler and faster.

## Transactions and ACID

A transaction groups statements that must succeed or fail together. Relational databases guarantee the
ACID properties: Atomicity (all or nothing), Consistency (constraints always hold), Isolation
(concurrent transactions do not interfere) and Durability (committed data survives a crash).

Isolation levels trade correctness for concurrency. READ COMMITTED prevents dirty reads, REPEATABLE READ
also prevents non-repeatable reads, and SERIALIZABLE additionally prevents phantom reads, at the highest
cost in throughput.

## Upserts and Idempotent Loads

The MERGE statement (written INSERT ... ON CONFLICT in some databases) inserts new rows and updates
existing ones in a single operation. Data pipelines use MERGE keyed on a business key to make loads
idempotent: running the same load twice leaves the table in exactly the same state.

Synthetic document created for a demonstration knowledge base.
