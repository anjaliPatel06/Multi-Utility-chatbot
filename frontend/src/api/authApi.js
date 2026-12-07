import { apiClient, setStoredAccessToken } from './client'

export async function registerUser(username, password) {
  const { data } = await apiClient.post('/auth/register', { username, password })
  return data
}

export async function loginUser(username, password) {
  const { data } = await apiClient.post('/auth/login', { username, password })
  if (data?.access_token) {
    setStoredAccessToken(data.access_token)
  }
  return data
}

export async function logoutUser() {
  try {
    const { data } = await apiClient.post('/auth/logout', {})
    return data
  } finally {
    setStoredAccessToken('')
  }
}

export async function getCurrentUser() {
  const { data } = await apiClient.get('/auth/me')
  return data
}
