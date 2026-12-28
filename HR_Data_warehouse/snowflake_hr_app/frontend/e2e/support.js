import { expect } from '@playwright/test'

const apiOrigin = 'http://127.0.0.1:8000'
const user = { user_id: 'synthetic-user', email: 'synthetic@example.test' }

export async function mockApi(page, {
  authenticated = true,
  batches = [],
  handleRequest = () => null,
  allowExpectedAuthFailure = false,
} = {}) {
  const calls = []
  const browserErrors = []

  page.on('pageerror', (error) => browserErrors.push(error.message))
  page.on('console', (message) => {
    if (message.type() !== 'error') return
    const text = message.text()
    if (allowExpectedAuthFailure && text.includes('401 (Unauthorized)')) return
    browserErrors.push(text)
  })

  await page.route(`${apiOrigin}/**`, async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname
    const method = request.method()
    calls.push({ method, path })

    if (method === 'OPTIONS') {
      await route.fulfill({ status: 204, headers: corsHeaders() })
      return
    }

    const customResponse = await handleRequest({ method, path, request, url })
    if (customResponse) {
      await fulfillJson(route, customResponse)
      return
    }

    if (path === '/api/auth/me') {
      await fulfillJson(route, authenticated ? { body: user } : { status: 401, body: { detail: 'Authentication required' } })
    } else if (path === '/health' || path === '/api/health') {
      await fulfillJson(route, { body: { status: 'healthy' } })
    } else if (path === '/api/batches') {
      await fulfillJson(route, { body: { batches } })
    } else if (path.startsWith('/api/batches/')) {
      const batchId = path.split('/')[3]
      const batch = batches.find((item) => item.batch_id === batchId)
      await fulfillJson(route, { body: batch || { batch_id: batchId, status: 'QUEUED' } })
    } else if (path === '/api/analytics') {
      await fulfillJson(route, { body: { batch_id: url.searchParams.get('batch_id'), metrics: {} } })
    } else if (path === '/api/quality') {
      await fulfillJson(route, { body: { batch_id: url.searchParams.get('batch_id'), checks: [] } })
    } else if (path === '/api/ai/conversations') {
      await fulfillJson(route, { body: { conversations: [] } })
    } else if (path.startsWith('/api/ai/suggested-questions/')) {
      await fulfillJson(route, { body: { suggested_questions: [] } })
    } else {
      await fulfillJson(route, { body: {} })
    }
  })

  return {
    calls,
    assertNoBrowserErrors: () => expect(browserErrors).toEqual([]),
  }
}

async function fulfillJson(route, { status = 200, body = {} }) {
  await route.fulfill({
    status,
    contentType: 'application/json',
    headers: corsHeaders(),
    body: JSON.stringify(body),
  })
}

function corsHeaders() {
  return {
    'access-control-allow-origin': 'http://127.0.0.1:4173',
    'access-control-allow-credentials': 'true',
    'access-control-allow-methods': 'GET, POST, DELETE, OPTIONS',
    'access-control-allow-headers': 'content-type',
  }
}
