# Service tiers

A client can say how urgent a request is. Studio uses that to order **waiting** work on
the local server. Supported endpoints:

- `POST /v1/embeddings`
- `POST /v1/images/tags`
- `POST /v1/images/segments`

Chat and all other endpoints do not have tiers yet.

## Request

Both JSON fields are optional.

| Field | Values | Meaning |
|---|---|---|
| `service_tier` | `auto`, `default`, `flex`, `priority` | Latency preference while queued |
| `max_queue_ms` | Positive integer | Give up if the work has not started in this many milliseconds |

- **`auto`**, or leaving the field out, keeps the server's normal order.
- **`default`** asks for normal order by name.
- **`flex`** is work that can wait. It yields to default work.
- **`priority`** goes ahead of default and flex work.

```sh
curl "$STUDIO_URL/v1/embeddings" \
  -H "Authorization: Bearer $STUDIO_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "index me later", "service_tier": "flex", "max_queue_ms": 20000}'
```

An unknown tier, a wrong type or a non-positive limit is refused: HTTP 400 from
embeddings and HTTP 422 from the image endpoints. `null` counts as omitted.

A tier is a preference about latency. It does not select a model, device, precision or
price, and a client cannot use it to choose where work runs.

## Response

When the request has `service_tier`, the response has `X-Unsloth-Service-Tier` with the
tier that was applied: `default`, `flex` or `priority`. `auto` reports `default`. Errors
after validation carry the header too. Response bodies do not change.

Monitor shows the applied tier on live jobs, in `service_tier` on each row of
`GET /api/inference/schedule`. Rows for requests without the field are unchanged.

## Ordering

- Work of the same tier runs in submission order.
- Flex competes as default after waiting 10 seconds.
- Default and flex work that has waited 10 seconds, or that priority has overtaken three
  times, runs before any priority request submitted after it.
- Background jobs keep their own rule: they yield for 30 seconds, then compete in order.
- Running work is never paused, stopped or evicted to make room for a tier.
- Tiers order only work that competes for the same resource. Work that can share a
  resource still runs together.

## Limits

`max_queue_ms` can only shorten the server's limit, which is 30 seconds on these
endpoints. When it expires the server returns HTTP 503 with `Retry-After`. It covers only
the wait for a turn. It does not cover the upload, an automatic model load or running
work, and once work starts the limit no longer applies.

Each account can have two priority requests in progress. More are accepted and run as
`default`, which the response header shows. The server owner can change the number with
`UNSLOTH_PRIORITY_REQUESTS_PER_ACCOUNT`. `0` turns priority off.

Tiers do not raise any other limit. The per-account and total queue sizes, model access
and authentication are the same for every tier, and a full queue returns HTTP 429.

## Where embeddings wait

- **Studio's embedding model on a GPU** waits in the GPU scheduler.
- **Studio's embedding model on the CPU, or on a saved connection,** waits for one of
  four local slots. The tier is never sent to the connection's provider.
- **A loaded embedding GGUF** is served by llama-server, which has its own queue and no
  tiers. Studio holds tiered requests until a model slot is free. Requests without a tier
  still go straight through, unless one that ranks ahead of them is waiting. Neither field
  is sent to llama-server. If the model changes during the wait, the request returns HTTP
  503 instead of vectors from a different model.

## Adding an endpoint or another worker

`core/inference/service_tier.py` holds the contract and knows nothing about hardware.

1. Inherit `AdmissionFields` in the request model, or call `parse(body)` on a raw body.
2. Wrap the work in `with admit(admission(body)) as granted:` to apply the priority policy,
   and add `granted.headers` to the response.
3. Pass `admission = granted` to `scheduler.run`. For work without a scheduler lease use
   `TierGate`.
4. Call `without_fields(body)` before sending a body to another server.

A queue for a different kind of worker can rank its own waiters with `next_in_line` and
report grants with `record_grant`. It should receive the granted tier, not the requested one.
