import { apiClient } from './client'

export async function uploadDocumentFile(file, threadId) {
  const form = new FormData()
  form.append('file', file)
  if (threadId) {
    form.append('thread_id', threadId)
  }
  const { data } = await apiClient.post('/api/files/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}
