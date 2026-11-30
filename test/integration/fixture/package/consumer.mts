import assert from 'node:assert/strict'
import * as browser from '@aiah/browser'
import * as core from '@aiah/core'
import * as bench from '@aiah/core/bench'
import * as node from '@aiah/node'

const model: core.AiahModel = node.createMockModel(
  '{"summary":"ready","keyPoints":[]}',
)
const result = await core.summarizeText(model, 'A consumer example.')
assert.equal(result.ok, true)
assert.equal(result.data?.summary, 'ready')
const report: bench.EvalReport = await bench.runEval({
  model,
  scenarios: [
    {
      name: 'packed summary',
      async run(candidate) {
        const answer = await core.summarizeText(
          candidate,
          'A consumer example.',
        )
        return {
          assertion: 'the packed helper returns its summary',
          name: 'packed summary',
          score: answer.ok ? 1 : 0,
          ok: answer.ok,
          raw: answer.raw,
        }
      },
    },
  ],
})
assert.equal(report.score, 1)
assert.equal(bench.allScenarios.length > 0, true)
assert.equal(typeof node.runCli, 'function')
assert.equal(typeof node.createKevClient, 'function')

for (const create of [browser.createConversation, core.createConversation]) {
  const factory = new core.LanguageModelSimulator({
    fallback: 'READY',
    rules: [
      {
        when: text =>
          text.includes('PACKED_CONTEXT') &&
          text.includes('Recall the saved code'),
        response: 'PACKED_CONTEXT',
      },
    ],
  })
  const conversation: core.Conversation = await create(factory)
  await conversation.prompt('Remember PACKED_CONTEXT')
  assert.equal(
    await conversation.prompt('Recall the saved code'),
    'PACKED_CONTEXT',
  )
  const transcript: core.Message[] = conversation.messages()
  transcript[0]!.content = 'changed copy'
  assert.equal(conversation.messages()[0]!.content, 'Remember PACKED_CONTEXT')
  const restored = await create(factory, {
    initialPrompts: conversation.messages(),
  })
  conversation.destroy()
  assert.equal(
    (await restored.promptStreaming('Recall the saved code')).raw,
    'PACKED_CONTEXT',
  )
  restored.reset([])
  assert.equal(await restored.prompt('Recall the saved code'), 'READY')
  restored.destroy()
}

const candidates = [
  { id: 'inspect', description: 'Inspect the project dependencies.' },
  { id: 'repair', description: 'Repair dependency issues.' },
]
for (const classify of [browser.classifyIntent, core.classifyIntent]) {
  const classified = await classify(
    node.createMockModel('{"actionId":"inspect"}'),
    { query: 'Inspect this project.', candidates },
    { retries: 0 },
  )
  assert.equal(classified.ok, true)
  assert.equal(classified.data?.actionId, 'inspect')

  const abstained = await classify(
    node.createMockModel('{"actionId":null}'),
    { query: 'Describe the weather.', candidates },
    { retries: 0 },
  )
  assert.equal(abstained.ok, true)
  assert.equal(abstained.data?.actionId, null)

  for (const response of [
    '{"actionId":"unknown"}',
    '{"actionId":"inspect","command":"unexpected"}',
    '{"actionId":42}',
  ]) {
    const invalid = await classify(
      node.createMockModel(response),
      { query: 'Inspect this project.', candidates },
      { retries: 0 },
    )
    assert.equal(invalid.ok, false)
    assert.equal(invalid.data, undefined)
  }
}

const lockstep: core.LockstepInput = core.parseLockstepInput({
  version: 1,
  row: {
    id: 'packed-node',
    kind: 'feature-parity',
    materialization: 'sparse',
    upstream: 'example',
    baseSha: 'a'.repeat(40),
    targetSha: 'b'.repeat(40),
    localAreas: ['src/parser'],
    testAreas: ['test/parser'],
    deviations: [],
    sparseCone: ['crates/parser'],
  },
  evidence: [],
  truncated: false,
})
const analysis = await core.analyzeLockstep(model, lockstep)
assert.equal(analysis.ok, true)
assert.equal(
  browser.validateLockstepAnalysis(lockstep, analysis.data).verdict,
  'abstain',
)
