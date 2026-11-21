// Run the providers' own generated resource tests against Aiah. The SDKs and
// upstream checkouts are only needed by this opt-in conformance command.
import assert from 'node:assert/strict'
import { execFile, execFileSync } from 'node:child_process'
import { copyFile, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { startShimServer } from '../../src/shim/server.mts'
import { createScriptedBackend } from '../shim/_shared/scripted-backend.mts'

const root = fileURLToPath(new URL('../../', import.meta.url))
const suites = [
  {
    name: 'openai-node',
    sdk: 'openai',
    file: 'tests/api-resources/chat/completions/completions.test.ts',
    count: 2,
  },
  {
    name: 'anthropic-sdk-typescript',
    sdk: '@anthropic-ai/sdk',
    file: 'tests/api-resources/messages/messages.test.ts',
    count: 4,
  },
]
const scratch = await mkdtemp(path.join(tmpdir(), 'aiah-sdk-'))
const run = promisify(execFile)
const git = (...args: string[]) =>
  execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim()
try {
  await writeFile(
    path.join(scratch, 'package.json'),
    '{"private":true,"type":"module"}',
  )
  // Keep test selection independent of developer and parent workspace configs.
  await writeFile(
    path.join(scratch, 'vitest.config.mjs'),
    'export default {test:{globals:true}}',
  )
  for (const suite of suites) {
    const module = 'upstream/' + suite.name
    const pin = git('ls-files', '--stage', '--', module).split(/\s+/)[1]
    assert.match(pin ?? '', /^[0-9a-f]{40}$/)
    // Configure sparsity before Git checks out the first tree. Git only fetches
    // the blobs for the two paths. No hooks or upstream test scripts are run.
    try {
      await readFile(path.join(root, module, '.git'), 'utf8')
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        throw error
      }
      git(
        '-c',
        'submodule.' +
          module +
          '.update=!git sparse-checkout set --no-cone /package.json /' +
          suite.file +
          ' && git checkout --detach',
        'submodule',
        'update',
        '--init',
        '--depth=1',
        '--filter=blob:none',
        '--',
        module,
      )
    }
    assert.equal(
      git('-C', module, 'rev-parse', 'HEAD'),
      pin,
      'SDK checkout differs from gitlink',
    )
    assert.equal(
      git(
        '-C',
        module,
        'status',
        '--porcelain',
        '--',
        'package.json',
        suite.file,
      ),
      '',
      'Upstream test or package metadata has local edits',
    )
    const manifest = JSON.parse(
      await readFile(path.join(root, module, 'package.json'), 'utf8'),
    )
    assert.equal(manifest.name, suite.sdk)
    await run(
      'pnpm',
      [
        'add',
        '--save-exact',
        '--ignore-scripts',
        suite.sdk + '@' + manifest.version,
      ],
      { cwd: scratch },
    )
    const test = suite.name + '.test.ts'
    await copyFile(
      path.join(root, module, suite.file),
      path.join(scratch, test),
    )
    const backend = createScriptedBackend(['Hello', 'Hello'])
    const server = await startShimServer({ backend })
    try {
      const report = path.join(scratch, 'result.json')
      const pattern =
        '(?:create|countTokens): (?:only required params|required and optional params)$'
      try {
        await run(
          path.join(root, 'node_modules/.bin/vitest'),
          [
            'run',
            '--config',
            'vitest.config.mjs',
            test,
            '-t',
            pattern,
            '--reporter=json',
            '--outputFile',
            report,
          ],
          {
            cwd: scratch,
            env: {
              ...process.env,
              TEST_API_BASE_URL:
                server.url + (suite.sdk === 'openai' ? '/v1' : ''),
            },
          },
        )
      } catch (error) {
        const details = await readFile(report, 'utf8').catch(() =>
          String(error),
        )
        throw new Error(details, { cause: error })
      }
      const results = JSON.parse(await readFile(report, 'utf8'))
      assert.equal(results.numPassedTests, suite.count)
      assert.equal(
        backend.prompts.length,
        2,
        'Both creation tests must reach Aiah inference',
      )
      console.log(
        suite.sdk +
          '@' +
          manifest.version +
          ': ' +
          suite.count +
          ' upstream tests passed',
      )
    } finally {
      await server.close()
    }
  }
} finally {
  await rm(scratch, { recursive: true, force: true })
}
