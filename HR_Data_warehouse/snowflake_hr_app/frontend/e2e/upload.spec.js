import { Buffer } from 'node:buffer'
import { expect, test } from '@playwright/test'
import { mockApi } from './support.js'

const batchId = '22222222-2222-4222-8222-222222222222'

test('validates a synthetic file and submits the returned batch', async ({ page }) => {
  const { calls, assertNoBrowserErrors } = await mockApi(page, {
    handleRequest: ({ method, path }) => {
      if (method === 'POST' && path === '/api/uploads') {
        return {
          body: {
            uploads: [{
              batch_id: batchId,
              file_name: 'synthetic.csv',
              total_records: 1,
              columns: ['employee_number', 'department'],
              dataset_type: 'employees',
              profile: {
                total_rows: 1,
                total_columns: 2,
                total_missing_values: 0,
                duplicate_rows: 0,
                invalid_records: 0,
              },
              preview: [{ employee_number: 'SYN-001', department: 'Engineering' }],
            }],
          },
        }
      }
      if (method === 'POST' && path === `/api/batches/${batchId}/run`) {
        return { body: { status: 'QUEUED', orchestrator: 'Airflow' } }
      }
      return null
    },
  })

  await page.goto('/')
  await page.getByRole('button', { name: 'File Upload' }).click()
  await page.locator('#file-picker').setInputFiles({
    name: 'synthetic.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('employee_number,department\nSYN-001,Engineering\n'),
  })
  await page.getByRole('button', { name: 'Validate and preview' }).click()

  await expect(page.getByText('synthetic.csv').last()).toBeVisible()
  await expect(page.getByText('Queued', { exact: true })).toBeVisible()
  expect(calls).toContainEqual({ method: 'POST', path: '/api/uploads' })
  expect(calls).toContainEqual({ method: 'POST', path: `/api/batches/${batchId}/run` })
  assertNoBrowserErrors()
})
