import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { it } from 'vitest'

const testFile = fileURLToPath(
  new URL('../../../scripts/test_metal_serve.py', import.meta.url),
)
const guestTestFile = fileURLToPath(
  new URL('../../../scripts/test_metal_guest.py', import.meta.url),
)

it('validates the metal HTTP adapter contract', () => {
  execFileSync('python3', [testFile], { stdio: 'pipe', timeout: 90_000 })
})

it('checks PAE guest memory and the sampler handoff in QEMU', () => {
  execFileSync('python3', [guestTestFile], { stdio: 'pipe', timeout: 75_000 })
})
