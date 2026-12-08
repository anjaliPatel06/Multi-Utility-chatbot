import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import toast from 'react-hot-toast'
import { getCurrentUser, loginUser, logoutUser, registerUser } from '../api/authApi'
import { extractApiError, setStoredAccessToken } from '../api/client'
import { listApprovals } from '../api/approvalsApi'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)
  const [pendingApprovalsCount, setPendingApprovalsCount] = useState(0)

  const refreshPendingCount = useCallback(async () => {
    try {
      const res = await listApprovals({ status: 'PENDING' })
      setPendingApprovalsCount(Number(res?.count ?? res?.approvals?.length ?? 0))
    } catch {
      setPendingApprovalsCount(0)
    }
  }, [])

  const checkSession = useCallback(async () => {
    setLoading(true)
    try {
      const me = await getCurrentUser()
      setUser(me)
      await refreshPendingCount()
    } catch {
      setUser(null)
      setPendingApprovalsCount(0)
    } finally {
      setLoading(false)
    }
  }, [refreshPendingCount])

  useEffect(() => {
    checkSession()
  }, [checkSession])

  useEffect(() => {
    const onExpired = () => {
      setUser((prev) => {
        if (prev) {
          toast.error('Session expired on server. Please sign in again.')
        }
        return null
      })
      setPendingApprovalsCount(0)
    }
    window.addEventListener('auth:session-expired', onExpired)
    return () => window.removeEventListener('auth:session-expired', onExpired)
  }, [])

  const login = async (username, password) => {
    const res = await loginUser(username, password)
    setUser({ user_id: res.user_id, role: res.role })
    await refreshPendingCount()
    return res
  }

  const register = async (username, password) => {
    return registerUser(username, password)
  }

  const logout = async () => {
    try {
      await logoutUser()
    } catch (err) {
      setStoredAccessToken('')
      throw new Error(extractApiError(err, 'Logout failed'))
    } finally {
      setUser(null)
      setPendingApprovalsCount(0)
    }
  }

  return (
    <AuthContext.Provider
      value={{
        user,
        isAuthenticated: Boolean(user),
        isAdmin: user?.role === 'admin',
        loading,
        pendingApprovalsCount,
        refreshPendingCount,
        checkSession,
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  return useContext(AuthContext)
}
