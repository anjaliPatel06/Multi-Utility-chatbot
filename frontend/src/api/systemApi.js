import { apiClient } from './client'

export async function getHealthLive() {
  const { data } = await apiClient.get('/health/live')
  return data
}

export async function getHealthReady() {
  const { data } = await apiClient.get('/health/ready')
  return data
}
