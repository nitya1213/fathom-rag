# Python Programming Guide

Python is a general-purpose, dynamically typed programming language that emphasises readability. This
guide summarises the language features that data and backend teams use most often and the conventions
they are expected to follow.

## Core Data Types

Python's built-in collection types differ mainly in mutability and ordering. Mutability matters because
mutable objects can be changed in place, which affects function arguments, default values and
dictionary keys.

| Type | Mutable | Ordered | Typical use |
|---|---|---|---|
| list | Yes | Yes | Sequences that grow or change |
| tuple | No | Yes | Fixed records, dictionary keys |
| dict | Yes | Insertion order (since Python 3.7) | Key-value lookups |
| set | Yes | No | Membership tests, de-duplication |
| frozenset | No | No | Hashable sets |

A list and a tuple can both hold items of any type. The practical difference is that a tuple cannot be
modified after creation, so a tuple is hashable when all of its items are hashable and can be used as a
dictionary key or set member. Lists use slightly more memory because they over-allocate space to make
appends fast.

Dictionary and set lookups are hash-based and take constant time on average, whereas searching a list
takes linear time. Membership tests on large collections should therefore use a set rather than a list.

## Comprehensions and Generators

A list comprehension builds a whole list in memory, for example `[x * x for x in values if x > 0]`. A
generator expression uses parentheses instead of brackets and produces items lazily, one at a time.
Generators are preferred for large or streaming inputs because their memory use does not grow with the
number of items. A function becomes a generator function when it contains the `yield` keyword.

## Functions and Default Arguments

Default argument values are evaluated once, when the function is defined. Using a mutable default such
as an empty list causes the same list to be shared between calls, which is a common source of bugs. The
recommended pattern is to use `None` as the default and create the list inside the function.

## Error Handling

Exceptions should be caught as narrowly as possible. A bare `except:` also catches `KeyboardInterrupt`
and `SystemExit`, so code should catch specific exception classes such as `ValueError` or `KeyError`.
The `finally` block runs whether or not an exception occurred and is used to release resources. Context
managers (`with` statements) are the preferred way to manage files, locks and database connections.

## Concurrency and the GIL

The CPython interpreter has a Global Interpreter Lock (GIL) that allows only one thread to execute
Python bytecode at a time. Threads are therefore useful for I/O-bound work such as network calls, while
CPU-bound work should use multiprocessing or native libraries such as NumPy that release the GIL. The
`asyncio` library provides cooperative concurrency for programs that handle many simultaneous network
connections.

## Environments and Dependencies

Every project should use an isolated virtual environment created with `python -m venv`, so that
dependencies of different projects do not conflict. Dependencies are pinned to exact versions in a
requirements file or lock file, which makes builds reproducible. Type hints (PEP 484) are not enforced
at runtime, but they allow static type checkers to find errors before the code runs.

## Python in Data Work

Most data pipelines are written in a combination of Python and SQL. Python handles orchestration, API
calls and transformations that are awkward to express in SQL, while heavy set-based transformations run
as SQL inside the data warehouse. pandas is used for analysing data that fits in memory; datasets larger
than memory are processed in the warehouse or with a distributed engine.

Synthetic document created for a demonstration knowledge base.
