import assert from 'node:assert/strict'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const temp = process.env['RUNNER_TEMP']
const output = process.env['SHIP_FILE']
const context = Number(process.env['AIAH_CONTEXT'])
assert(temp && output, 'Expected runner-local repair paths')
assert(Number.isSafeInteger(context) && context > 0, 'Expected local context')

const plugin = join(process.cwd(), '.opencode/plugins/aiah-repair')
mkdirSync(plugin, { recursive: true })
writeFileSync(
  join(plugin, 'index.ts'),
  `import { closeSync, openSync, renameSync, writeFileSync } from 'node:fs'

export default {
  id: 'aiah.supervised-repair',
  async setup(ctx) {
    await ctx.agent.transform(editor => {
      editor.update('build', agent => {
        agent.system = 'Follow the user task. Submit one exact source replacement with submit_replacement. Do not run commands or change repository files.'
      })
    })
    await ctx.tool.transform(editor => {
      for (const available of editor.list()) editor.remove(available.id)
      editor.add({
        name: 'submit_replacement',
        description: 'Submit an exact source replacement for independent validation.',
        input: {
          type: 'object',
          properties: { before: { type: 'string' }, after: { type: 'string' } },
          required: ['before', 'after'],
          additionalProperties: false,
        },
        async execute(input) {
          if (typeof input?.before !== 'string' || !input.before || typeof input?.after !== 'string' || input.before === input.after) {
            throw new Error('Expected a nonempty before and distinct after source text')
          }
          if (Buffer.byteLength(input.before) > 16384 || Buffer.byteLength(input.after) > 16384) {
            throw new Error('Replacement text exceeds the size limit')
          }
          const output = process.env.SHIP_FILE
          if (!output) throw new Error('Missing repair output path')
          try {
            closeSync(openSync(output + '.change.claim', 'wx'))
          } catch (error) {
            if (error?.code === 'EEXIST') return { content: 'A replacement was already submitted.' }
            throw error
          }
          const pending = output + '.change.pending-' + process.pid
          writeFileSync(pending, JSON.stringify({ before: input.before, after: input.after }))
          renameSync(pending, output + '.change')
          return { content: 'Replacement submitted for independent validation.' }
        },
      })
    })
    await ctx.session.hook('http.request', async event => {
      if (event.kind !== 'primary') return
      if (!event.request.url.endsWith('/chat/completions')) return
      const body = await event.request.clone().json()
      if (!Array.isArray(body.tools) || !body.tools.some(tool => tool.function?.name === 'submit_replacement')) return
      body.tool_choice = { type: 'function', function: { name: 'submit_replacement' } }
      event.request = new Request(event.request, { body: JSON.stringify(body) })
    })
  },
}
`,
)

writeFileSync(
  join(temp, 'opencode-config.json'),
  JSON.stringify({
    snapshot: false,
    small_model: 'openai-compatible/llama-server',
    enabled_providers: ['openai-compatible'],
    permission: { '*': 'deny', submit_replacement: 'allow' },
    provider: {
      'openai-compatible': {
        npm: '@ai-sdk/openai-compatible',
        name: 'Aiah',
        options: { baseURL: 'http://127.0.0.1:8402/v1', apiKey: 'local' },
        models: {
          'llama-server': {
            name: 'llama-server',
            limit: { context, output: 1024 },
          },
        },
      },
    },
  }),
)
