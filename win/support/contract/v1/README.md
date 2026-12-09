# Brilliance support API v1

Use `policy.json` for byte limits, artifact identities and error codes. The JSON
schemas define the envelope and wire messages. `fixtures` contains fabricated
wire examples. Keep changes to these files coordinated between clients and the service.

- Accept `application/json` with optional UTF-8 charset for JSON POSTs. Refuse a
  BOM, malformed UTF-8, NUL bytes (including escaped NUL), lone JSON surrogates,
  duplicate keys, and fields outside the schemas. Enforce the body cap while
  streaming, regardless of the presence or accuracy of Content-Length.
- `POST /api/support/v1/ticket` accepts the ticket request in `wire.schema.json`.
  After a successful challenge it returns HTTP 200 and the ticket object. The
  browser saves that object as the CLI ticket file. The ticket expires in 15
  minutes. The expiry is an RFC 3339 timestamp and the service enforces the
  signed expiry independently of the local ticket file.
- `POST /api/support/v1/reports` accepts the exact UTF-8 envelope bytes with
  `Authorization: Bearer <ticket>`. Treat the issue number as an unverified
  hint. Artifacts must have distinct kinds. Each consists of kind and content.
  The server derives size and any digest from the decoded content re-encoded
  as UTF-8. Use the fixed names in the policy for stored attachments.
- Issue one receipt per ticket with conditional creation. Return 201 for first
  creation and 200 for retries with the same SHA-256 of the exact envelope bytes
  while the ticket is valid. Both return the same receipt object, including its
  nominal 30-day expiry. Return 409 for changed bytes and 410 for a tombstone.
  The receipt is a public locator. Read access requires owner authorization.
- Error responses use the error object in `wire.schema.json`. The 405 response
  includes an Allow header. A 429 may include Retry-After. A 503 may mean intake
  is disabled or the service is unavailable. Direct users to the GitHub form
  in either case. Owner reads remain available when intake is paused.

BetterBench content is UTF-8 JSON with integer `schema: 2` and maximum nesting
depth 40. Each phase is optional. `single_stream` is an object mapping each
category to an array of record objects. `prefill` and `concurrency` are arrays of
row objects. Keep the exporter metadata. Only the listed fields in `policy.json` are accepted
within phase records. All fields in a phase record are optional. Scalar strings,
numbers and counts in records may be null. Count fields and count series are
integers. Series items must be numbers or counts within the respective ranges.
Bounds are inclusive. Count Unicode code points for string lengths. The root
object is depth 1, and each nested object or array increments depth by one. An HTTP
response-body excerpt in an `error` string has the shape `HTTP <status>: <body>`.

The two retry fixtures differ by a trailing newline. Read them as bytes and
use `retry-digests.json` to check both hashes. Use the boundary and state
recipes in `fixtures/cases.json` to generate cases without storing large blobs.
Use separate fixtures for redaction of private values before preparing wire data.

The `consent_text` field in `policy.json` contains the verbatim policy version
1 wording shown to the person sending the report. A ticket does not replace
review and consent.
