import {
  analyzeLockstep,
  buildQ4_0MatvecShader,
  classifyIntent,
  parseLockstepInput,
  planModelChunks,
  validateLockstepAnalysis,
  createAppleFmBackend,
  createConversation,
  createAiahModel,
  createSimulatorBackend,
  createWebGpuBackend,
  LanguageModelSimulator,
  summarizeText,
} from '@aiah/browser'
import { allScenarios, runEval } from '@aiah/core/bench'

export async function runBrowserSmoke(): Promise<boolean> {
  const backend = createSimulatorBackend({
    fallback: '{"summary":"browser ready","keyPoints":[]}',
    rules: [
      {
        when: text => text.includes('PACKED_BROWSER_INTENT'),
        response: '{"actionId":"inspect"}',
      },
      {
        when: text => text.includes('use a template literal'),
        response: JSON.stringify({
          explanation: 'Use interpolation.',
          patch:
            '--- a/greet.js\n+++ b/greet.js\n@@ -1,4 +1,4 @@\n function greet(name) {\n   const safeName = `${name}`\n-  console.log("Hello " + safeName);\n+  console.log(`Hello ${safeName}`);\n }\n',
        }),
      },
    ],
  })
  const model = await createAiahModel({ backend })
  try {
    const result = await summarizeText(model, 'A browser consumer example.')
    if (!result.ok || result.data?.summary !== 'browser ready') {
      return false
    }
    const intent = await classifyIntent(
      model,
      {
        query: 'PACKED_BROWSER_INTENT inspect this project',
        candidates: [
          { id: 'inspect', description: 'Inspect the project dependencies.' },
        ],
      },
      { retries: 0 },
    )
    if (!intent.ok || intent.data?.actionId !== 'inspect') {
      return false
    }
    const input = parseLockstepInput({
      version: 1,
      row: {
        id: 'packed-browser',
        kind: 'feature-parity',
        materialization: 'full',
        upstream: 'example',
        baseSha: 'a'.repeat(40),
        targetSha: 'b'.repeat(40),
        localAreas: ['src/parser'],
        testAreas: ['test/parser'],
        deviations: [],
        sparseCone: [],
      },
      evidence: [],
      truncated: false,
    })
    const analysis = await analyzeLockstep(model, input)
    if (
      !analysis.ok ||
      validateLockstepAnalysis(input, analysis.data).verdict !== 'abstain'
    ) {
      return false
    }
    const scenario = allScenarios.find(candidate => candidate.task === 'patch')
    if (
      scenario === undefined ||
      (await runEval({ model, scenarios: [scenario] })).score !== 1
    ) {
      return false
    }
  } finally {
    model.rawSession().destroy?.()
  }
  return checkConversation()
}

async function checkConversation(): Promise<boolean> {
  const conversation = await createConversation(
    new LanguageModelSimulator({
      fallback: 'READY',
      rules: [
        {
          when: text =>
            text.includes('PACKED_CONTEXT') &&
            text.includes('Recall the saved code'),
          response: 'PACKED_CONTEXT',
        },
      ],
    }),
  )
  try {
    await conversation.prompt('Remember PACKED_CONTEXT')
    const recall = await conversation.promptStreaming('Recall the saved code')
    if (
      recall.raw !== 'PACKED_CONTEXT' ||
      conversation.messages().length !== 4
    ) {
      return false
    }
    conversation.reset([])
    if ((await conversation.prompt('Recall the saved code')) !== 'READY') {
      return false
    }
  } finally {
    conversation.destroy()
  }
  const chunks = planModelChunks(512 * 1024 * 1024, {
    chunkBytes: 256 * 1024 * 1024,
  })
  if (
    chunks.length !== 2 ||
    !buildQ4_0MatvecShader().includes('@compute') ||
    (await createWebGpuBackend().availability()).available
  ) {
    return false
  }
  return !(await createAppleFmBackend().availability()).available
}
