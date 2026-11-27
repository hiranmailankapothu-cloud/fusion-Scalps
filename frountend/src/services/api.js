import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '',
})

export function authConfig(token) {
  return { headers: { Authorization: `Bearer ${token}` } }
}

export default api
