import { expect, test } from '@playwright/test'
import { mockApi } from './support.js'

const batchId = '11111111-1111-4111-8111-111111111111'
const batches = [{
  batch_id: batchId,
  source_file: 'synthetic.csv',
  file_format: 'CSV',
  status: 'SUCCEEDED',
  total_records: 1,
}]

test('submits a batch-scoped analyst question and renders the result', async ({ page }) => {
  const { calls, assertNoBrowserErrors } = await mockApi(page, {
    batches,
    handleRequest: ({ method, path }) => {
      if (method === 'POST' && path === '/api/ai/chat/jobs') {
        return {
          body: {
            status: 'completed',
            stage: 'complete',
            result: {
              answer: 'Synthetic analysis result: 1 employee in Engineering.',
              execution_status: 'COMPLETE',
              conversation_id: 'synthetic-conversation',
              supporting_data: {
                columns: ['department', 'employees'],
                rows: [{ department: 'Engineering', employees: 1 }],
              },
            },
          },
        }
      }
      return null
    },
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'AI Data Analyst' }).click()
  await page.getByLabel('Ask the AI Data Analyst').fill('How many employees are in Engineering?')
  await page.getByRole('button', { name: 'Ask analyst' }).click()

  await expect(page.getByText('Synthetic analysis result: 1 employee in Engineering.')).toBeVisible()
  expect(calls).toContainEqual({ method: 'POST', path: '/api/ai/chat/jobs' })
  assertNoBrowserErrors()
})

test('New Chat resets stale batch to latest successful batch, preserves restored conversation batch, and supports manual selection', async ({ page }) => {
  const batchA = '11111111-1111-4111-8111-111111111111'
  const batchB = '22222222-2222-4222-8222-222222222222'
  const convA = 'conv-batch-a'
  const currentBatches = [
    { batch_id: batchB, source_file: 'batch_b.csv', file_format: 'CSV', status: 'SUCCEEDED', total_records: 10 },
    { batch_id: batchA, source_file: 'batch_a.csv', file_format: 'CSV', status: 'SUCCEEDED', total_records: 5 },
  ]
  const postedBodies = []

  // Seed stale localStorage selection pointing to batchA
  await page.addInitScript(({ userId, batch }) => {
    window.localStorage.setItem(`hrdw.selected-batch.${userId}`, batch)
  }, { userId: 'synthetic-user', batch: batchA })

  const { assertNoBrowserErrors } = await mockApi(page, {
    batches: currentBatches,
    handleRequest: async ({ method, path, request }) => {
      if (method === 'GET' && path === '/api/ai/conversations') {
        return {
          body: {
            conversations: [{
              conversation_id: convA,
              batch_id: batchA,
              title: 'Batch A chat',
              updated_at: '2026-12-24T12:00:00Z',
            }],
          },
        }
      }
      if (method === 'GET' && path === `/api/ai/conversations/${convA}`) {
        return {
          body: {
            conversation_id: convA,
            batch_id: batchA,
            messages: [{ role: 'user', content: 'Question on A' }, { role: 'assistant', content: 'Answer on A' }],
          },
        }
      }
      if (method === 'POST' && path === '/api/ai/chat/jobs') {
        const body = request.postDataJSON()
        postedBodies.push(body)
        return {
          body: {
            status: 'completed',
            stage: 'complete',
            result: {
              answer: `Answered for ${body.batch_id}`,
              execution_status: 'COMPLETE',
              conversation_id: body.conversation_id || `conv-${body.batch_id.slice(0, 4)}`,
              supporting_data: { batch_id: body.batch_id, columns: ['department'], rows: [] },
            },
          },
        }
      }
      return null
    },
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'AI Data Analyst' }).click()
  // Initially restored stale batchA from localStorage
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_a.csv')

  // Clicking New Chat must clear stale batchA and select latest successful batchB
  await page.getByRole('button', { name: '＋ New Chat' }).click()
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_b.csv')
  expect(await page.evaluate(() => window.localStorage.getItem('hrdw.selected-batch.synthetic-user'))).toBe(batchB)

  // AI request sends batchB's exact ID
  await page.getByLabel('Ask the AI Data Analyst').fill('Count employees on B')
  await page.getByRole('button', { name: 'Ask analyst' }).click()
  await expect(page.getByText(`Answered for ${batchB}`)).toBeVisible()
  expect(postedBodies.at(-1).batch_id).toBe(batchB)

  // Restore conversation bound to batchA -> must still use batchA
  await page.getByRole('button', { name: /Batch A chat/ }).click()
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_a.csv')
  await expect(page.getByText('Answer on A')).toBeVisible()

  await page.getByLabel('Ask the AI Data Analyst').fill('Follow up on A')
  await page.getByRole('button', { name: 'Ask analyst' }).click()
  await expect(page.getByText(`Answered for ${batchA}`)).toBeVisible()
  expect(postedBodies.at(-1).batch_id).toBe(batchA)
  expect(postedBodies.at(-1).conversation_id).toBe(convA)

  // Click New Chat again -> returns to latest successful batchB
  await page.getByRole('button', { name: '＋ New Chat' }).click()
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_b.csv')

  // Manually select batchA -> new conversation uses batchA
  await page.getByLabel('Select upload batch').selectOption(batchA)
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_a.csv')
  await page.getByLabel('Ask the AI Data Analyst').fill('Manual batch A question')
  await page.getByRole('button', { name: 'Ask analyst' }).click()
  await expect(page.getByText(`Answered for ${batchA}`)).toBeVisible()
  expect(postedBodies.at(-1).batch_id).toBe(batchA)

  assertNoBrowserErrors()
})

test('older refresh response cannot overwrite a newer batch selection', async ({ page }) => {
  const batchA = '11111111-1111-4111-8111-111111111111'
  const batchB = '22222222-2222-4222-8222-222222222222'
  let batchesCallCount = 0
  let releaseSlowFirstRefresh

  await page.addInitScript(({ userId, batch }) => {
    window.localStorage.setItem(`hrdw.selected-batch.${userId}`, batch)
  }, { userId: 'synthetic-user', batch: batchA })

  const { assertNoBrowserErrors } = await mockApi(page, {
    handleRequest: async ({ method, path }) => {
      if (method === 'GET' && path === '/api/batches') {
        batchesCallCount += 1
        if (batchesCallCount === 1) {
          // Hold the initial refresh open while user triggers New Chat
          await new Promise((resolve) => { releaseSlowFirstRefresh = resolve })
          return {
            body: {
              batches: [
                { batch_id: batchA, source_file: 'batch_a.csv', file_format: 'CSV', status: 'SUCCEEDED', total_records: 5 },
              ],
            },
          }
        }
        return {
          body: {
            batches: [
              { batch_id: batchB, source_file: 'batch_b.csv', file_format: 'CSV', status: 'SUCCEEDED', total_records: 10 },
              { batch_id: batchA, source_file: 'batch_a.csv', file_format: 'CSV', status: 'SUCCEEDED', total_records: 5 },
            ],
          },
        }
      }
      return null
    },
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'AI Data Analyst' }).click()
  // Trigger New Chat while the first /api/batches request is still pending
  await page.getByRole('button', { name: '＋ New Chat' }).click()
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_b.csv')

  // Now resolve the older slow refresh; it must NOT overwrite batchB with batchA
  if (releaseSlowFirstRefresh) releaseSlowFirstRefresh()
  await page.waitForTimeout(150)
  await expect(page.locator('.analyst-batch strong')).toHaveText('batch_b.csv')
  expect(await page.evaluate(() => window.localStorage.getItem('hrdw.selected-batch.synthetic-user'))).toBe(batchB)
  assertNoBrowserErrors()
})
