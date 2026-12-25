# Kev runtime

Aiah's Node API can send typed decision requests to a local Kev server. Kev loads and runs the model. Aiah checks answer types, option keys, probabilities, input truncation, and optional checkpoint IDs.

The client follows the Kev 1.0 `/v1/systemone` and `/v1/models` APIs.

## Start Kev

From a Kev checkout, install serving deps and start champion C:

```sh
uv sync --extra serve
uv run --extra serve python -m kev.serve --run runs/kev-accuracy-75-20260928/calibration-C-lr2e6 --host 127.0.0.1 --port 8009
```

The checkpoint is a local run folder. Keep the server on `127.0.0.1`. Aiah checks this run ID by default and rejects any other checkpoint. Pass `expectedRun` to pick a different run.

## Request typed decisions

```ts
import { createKevClient } from '@aiah/node'

const kev = createKevClient()
const result = await kev.decide({
  state: 'A package arrived late and the card shows two charges.',
  questions: {
    route: {
      type: 'choice',
      criteria: {
        billing: 'Payment issues',
        shipping: 'Delivery issues',
      },
    },
    urgent: { type: 'noul', instructions: 'Does this need urgent review?' },
    severity: { type: 'score', criteria: ['low', 'medium', 'high'] },
  },
})

console.log(result.answers.route)
```

Set `AIAH_KEV_URL` to change the local server URL. Set `KEV_API_KEY` if the server needs a bearer token. Pass `expectedRun` to verify the loaded checkpoint via `/v1/models` before each call.

The client blocks remote URLs and truncated inputs. It never downloads weights, trains models, or starts the Kev server.

## Upstream reference

Kev is pinned as a lazy sparse submodule. To fetch its pinned files for reading, run:

```sh
node scripts/update/submodule/pins.mts init kev
```

To check for a newer Kev release without changing the pin, run:

```sh
node scripts/update/submodule/pins.mts check kev
```

Only the paths listed in the pin script are fetched. Regular installs and tests do not need it, and the Kev client works without a Kev checkout.
