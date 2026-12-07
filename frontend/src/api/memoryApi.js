import { apiClient } from './client'

export async function listMemories(params = {}) {
  const { data } = await apiClient.get('/api/memory', { params })
  return data
}

export async function createMemory(payload) {
  const { data } = await apiClient.post('/api/memory', payload)
  return data
}

export async function updateMemory(memoryId, payload) {
  const { data } = await apiClient.patch(`/api/memory/${encodeURIComponent(memoryId)}`, payload)
  return data
}

export async function deleteMemory(memoryId) {
  const { data } = await apiClient.delete(`/api/memory/${encodeURIComponent(memoryId)}`)
  return data
}

export async function clearMemories() {
  const { data } = await apiClient.delete('/api/memory')
  return data
}
