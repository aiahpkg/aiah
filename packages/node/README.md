# 🐦‍🔥 @aiah/node

<picture><img src="https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/packages/node/assets/coverage.svg?v=4b7ce6d0e5bf" height="20" alt="Coverage" /></picture>

Node.js runtime, `aiah` CLI, Kev decision client, and native macOS Apple Foundation Models shim for [`@aiah/core`](../../README.md).

## Install

```sh
pnpm install @aiah/core @aiah/node
```

## Usage

```ts
import { createKevClient } from '@aiah/node'

const kev = createKevClient()
const decision = await kev.decide({
  state: 'A package arrived late and the card shows two charges.',
  questions: {
    route: {
      type: 'choice',
      criteria: { billing: 'Payment issues', shipping: 'Delivery issues' },
    },
  },
})
```
