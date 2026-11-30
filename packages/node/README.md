# 🐦‍🔥 @aiah/node

<picture><img src="assets/coverage.svg?v=7831682268f9" height="20" alt="Source line coverage" /></picture>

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
