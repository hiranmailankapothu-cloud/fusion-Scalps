import { useMemo, useState } from 'react'
import { AuthContext } from './AuthContext'

const STORAGE_KEY = 'fusionScalpUser'

function readStoredAuth() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (!stored) return null
    const parsed = JSON.parse(stored)
    if (!parsed?.token || !parsed?.user) return null
    return parsed
  } catch {
    localStorage.removeItem(STORAGE_KEY)
    return null
  }
}

export function AuthProvider({ children }) {
  const [authData, setAuthData] = useState(readStoredAuth)

  const login = (userData) => {
    const normalized = {
      user: userData.user,
      token: userData.token || userData.access_token,
    }
    setAuthData(normalized)
    localStorage.setItem(STORAGE_KEY, JSON.stringify(normalized))
  }

  const logout = () => {
    setAuthData(null)
    localStorage.removeItem(STORAGE_KEY)
  }

  const value = useMemo(() => ({
    user: authData?.user || null,
    token: authData?.token || null,
    login,
    logout,
  }), [authData])

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
