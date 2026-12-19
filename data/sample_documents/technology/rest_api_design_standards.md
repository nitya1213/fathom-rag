# REST API Design Standards

These standards apply to every HTTP API that is exposed to other teams or to external clients. Their
purpose is to make APIs predictable, so that a developer who has used one of our APIs can use the next
one without surprises.

## Resources and URLs

APIs are organised around resources identified by URLs. Resource names are plural nouns, such as
`/v1/customers` and `/v1/customers/{id}/orders`; verbs do not appear in paths because the HTTP method
expresses the action. Nesting is limited to one level of parent and child.

## HTTP Methods

| Method | Purpose | Safe | Idempotent |
|---|---|---|---|
| GET | Read a resource or collection | Yes | Yes |
| POST | Create a resource or trigger an action | No | No |
| PUT | Replace a resource completely | No | Yes |
| PATCH | Partially update a resource | No | No |
| DELETE | Remove a resource | No | Yes |

A safe method does not change server state. An idempotent method can be repeated with the same result as
a single call, which allows clients to retry it safely after a timeout. Because POST is not idempotent,
endpoints that create payments or orders must accept an `Idempotency-Key` header; the server stores the
key for 24 hours and returns the original response if the same key is sent again.

## Status Codes

Responses use standard status codes: 200 OK, 201 Created (with a Location header), 204 No Content, 400
Bad Request for malformed input, 401 Unauthorized when credentials are missing or invalid, 403 Forbidden
when the caller is authenticated but not allowed, 404 Not Found, 409 Conflict, 422 Unprocessable Entity
for validation errors, 429 Too Many Requests and 500 Internal Server Error. A 503 Service Unavailable
response indicates a temporary outage or overload.

## Error Format

Every error response has the same JSON body with three fields: `error` (a stable machine-readable code),
`message` (a human-readable explanation) and `request_id` (used to find the request in the logs). Stack
traces and internal details are never returned to clients.

## Pagination

Collections are always paginated. Cursor-based pagination is required for large or frequently changing
collections, because offset pagination becomes slow at high offsets and can skip or repeat items when
rows are inserted. The default page size is 50 items and the maximum page size is 200 items.

## Versioning

The major version is part of the URL path, for example `/v1/`. Adding optional fields is not a breaking
change. Removing or renaming a field, or changing its type, is a breaking change and requires a new major
version. A deprecated version remains supported for 12 months after its replacement is released.

## Rate Limiting

Each API key may make up to 1,000 requests per minute. Limits are enforced with a token bucket, which
allows short bursts while keeping the average rate bounded. When a client exceeds its limit the API
returns 429 Too Many Requests with a `Retry-After` header that states how many seconds to wait.

## Authentication and Security

Service-to-service calls use OAuth 2.0 with the client credentials flow. API keys are only allowed for
server-side integrations and must never be embedded in mobile or browser applications. All traffic uses
TLS 1.2 or newer, and secrets are loaded from environment variables or a secret manager rather than
stored in code.

Synthetic document created for a demonstration knowledge base.
