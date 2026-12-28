import { expect, test } from '@playwright/test'
import { mockApi } from './support.js'

test('shows the backend login error without losing the sign-in form', async ({ page }) => {
  const { calls, assertNoBrowserErrors } = await mockApi(page, {
    authenticated: false,
    allowExpectedAuthFailure: true,
    handleRequest: ({ method, path }) => {
      if (method === 'POST' && path === '/api/auth/login') {
        return { status: 401, body: { detail: 'Invalid email or password' } }
      }
      return null
    },
  })

  await page.goto('/')
  await page.getByLabel('Email address').fill('synthetic@example.test')
  await page.getByLabel('Password').fill('synthetic-password')
  await page.getByRole('button', { name: 'Log in' }).click()

  await expect(page.getByRole('alert')).toHaveText('Invalid email or password')
  await expect(page.getByRole('heading', { name: 'Sign in' })).toBeVisible()
  expect(calls).toContainEqual({ method: 'POST', path: '/api/auth/login' })
  assertNoBrowserErrors()
})

test('loads the workspace after a successful login', async ({ page }) => {
  const { calls, assertNoBrowserErrors } = await mockApi(page, {
    authenticated: false,
    allowExpectedAuthFailure: true,
    handleRequest: ({ method, path }) => {
      if (method === 'POST' && path === '/api/auth/login') {
        return { body: { user_id: 'synthetic-user', email: 'synthetic@example.test' } }
      }
      return null
    },
  })

  await page.goto('/')
  await page.getByLabel('Email address').fill('synthetic@example.test')
  await page.getByLabel('Password').fill('synthetic-password')
  await page.getByRole('button', { name: 'Log in' }).click()

  await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible()
  await expect(page.getByText('synthetic@example.test')).toBeVisible()
  expect(calls).toContainEqual({ method: 'POST', path: '/api/auth/login' })
  assertNoBrowserErrors()
})
