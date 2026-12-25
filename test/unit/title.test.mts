import { describe, expect, it } from 'vitest'

import { createConversation, LanguageModelSimulator } from '@aiah/core'
import { suggestChatTitle, titleConversation } from '@aiah/core/title'

describe('@aiah/core/title', () => {
  it('names a message on CPU and respects maxLength, minLength, images, and files', () => {
    const basic = suggestChatTitle(
      'Can you explain how the server replays chats to the window?',
    )
    expect(basic).toBe('How the server replays chats to the window')

    const bounded = suggestChatTitle(
      'Show me all users who signed up last week but never placed an order',
      { maxLength: 30, minLength: 10 },
    )
    expect(bounded.length).toBeGreaterThan(0)
    expect(bounded.length).toBeLessThanOrEqual(30)

    const fromScreenshot = suggestChatTitle('[Image #1]', {
      images: [
        "localhost:3000\nUnhandled Runtime Error\nTypeError: Cannot read properties of undefined (reading 'map')",
      ],
    })
    expect(fromScreenshot).toContain('Cannot read properties of undefined')

    const fromScreenshotBounded = suggestChatTitle('[Image #1]', {
      images: [
        'Settings\nBilling\nPayment failed. Your card was declined. Update your payment method.',
      ],
      maxLength: 30,
    })
    expect(fromScreenshotBounded.length).toBeGreaterThan(0)
    expect(fromScreenshotBounded.length).toBeLessThanOrEqual(30)

    expect(
      suggestChatTitle('[Image #1]', {
        files: ['error-report.log'],
      }),
    ).toBe('error-report.log')

    expect(suggestChatTitle('')).toBe('')
  })

  it('rejects non-string messages and invalid length bounds', () => {
    expect(() => suggestChatTitle(null as unknown as string)).toThrow(TypeError)
    expect(() => suggestChatTitle('Hello world', { maxLength: -1 })).toThrow(
      RangeError,
    )
  })

  it('titles a Conversation or Message[] transcript from its first user turn', async () => {
    const conversation = await createConversation(
      new LanguageModelSimulator({ fallback: 'Look in tests/fixtures.' }),
      { systemPrompt: 'Help maintain this repo.' },
    )
    try {
      expect(titleConversation(conversation)).toBe('')
      expect(
        titleConversation(conversation, { files: ['draft-notes.md'] }),
      ).toBe('draft-notes.md')

      await conversation.prompt(
        'Can you explain how the server replays chats to the window?',
      )
      await conversation.prompt('And what about retries?')

      expect(titleConversation(conversation)).toBe(
        'How the server replays chats to the window',
      )
      expect(
        titleConversation(conversation, { maxLength: 30 }).length,
      ).toBeLessThanOrEqual(30)
      expect(titleConversation(conversation.messages())).toBe(
        'How the server replays chats to the window',
      )
    } finally {
      conversation.destroy()
    }

    expect(
      titleConversation([
        { role: 'system', content: 'System rules.' },
        { role: 'user', content: '   ' },
        {
          role: 'user',
          content: 'Why is this query so slow? SELECT * FROM orders',
        },
      ]),
    ).toBe('Why is this query so slow')
  })
})
