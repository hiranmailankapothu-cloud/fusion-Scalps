import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Menu, X, Shield, Stethoscope, UserRound } from 'lucide-react'
import { useAuth } from '../context/useAuth'
import logo from '../assets/logo.png'

function Navbar() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const [menuOpen, setMenuOpen] = useState(false)
  const closeMenu = () => setMenuOpen(false)
  const handleLogout = () => { logout(); closeMenu(); navigate('/login') }

  const links = user?.role === 'admin'
    ? [{ to: '/dashboard', label: 'Admin Dashboard', icon: Shield }]
    : user?.role === 'doctor'
      ? [{ to: '/dashboard', label: 'Doctor Dashboard', icon: Stethoscope }]
      : user
        ? [{ to: '/dashboard', label: 'Dashboard' }, { to: '/analysis', label: 'New Analysis' }, { to: '/history', label: 'My History' }, { to: '/privacy', label: 'Privacy & Sharing' }, { to: '/hair-care', label: 'Hair Care' }, { to: '/nearby-hospitals', label: 'Nearby Hospitals' }]
        : [{ to: '/', label: 'Home' }, { to: '/hair-care', label: 'Hair Care' }]

  const linkClass = 'text-sm font-semibold text-slate-700 transition hover:text-teal-700'
  return <nav className="fixed left-0 top-0 z-50 w-full border-b border-slate-200 bg-white/95 shadow-sm backdrop-blur">
    <div className="mx-auto flex h-20 max-w-[1500px] items-center justify-between px-4 sm:px-6 lg:px-10">
      <Link to="/" onClick={closeMenu} className="flex items-center gap-3"><img src={logo} alt="Fusion Scalp" className="h-12 w-12 object-contain"/><span><strong className="block text-xl font-bold text-slate-900">Fusion <span className="text-teal-600">Scalp</span></strong><small className="block text-xs text-slate-500">AI Scalp Analysis</small></span></Link>
      <div className="hidden items-center gap-6 lg:flex">{links.map(({to,label}) => <Link key={to} to={to} className={linkClass}>{label}</Link>)}{user ? <><span className="max-w-36 truncate text-xs text-slate-500">{user.name} · {user.role}</span><button onClick={handleLogout} className="rounded-full bg-teal-600 px-5 py-2.5 text-sm font-bold text-white hover:bg-teal-700">Logout</button></> : <><Link to="/login" className="rounded-full border border-teal-600 px-5 py-2.5 text-sm font-bold text-teal-700">Sign in</Link><Link to="/signup" className="rounded-full bg-teal-600 px-5 py-2.5 text-sm font-bold text-white">Sign up</Link></>}</div>
      <button onClick={() => setMenuOpen(!menuOpen)} className="rounded-lg p-2 text-slate-700 hover:bg-slate-100 lg:hidden" aria-label={menuOpen ? 'Close menu' : 'Open menu'}>{menuOpen ? <X size={25}/> : <Menu size={25}/>}</button>
    </div>
    {menuOpen && <div className="border-t border-slate-200 bg-white px-5 py-5 shadow-lg lg:hidden"><div className="flex flex-col gap-4">{links.map(({to,label}) => <Link key={to} to={to} onClick={closeMenu} className={linkClass}>{label}</Link>)}{user ? <button onClick={handleLogout} className="rounded-xl bg-teal-600 px-5 py-3 font-bold text-white">Logout</button> : <><Link to="/login" onClick={closeMenu} className={linkClass}>Sign in</Link><Link to="/signup" onClick={closeMenu} className={linkClass}>Sign up</Link></>}</div></div>}
  </nav>
}
export default Navbar
