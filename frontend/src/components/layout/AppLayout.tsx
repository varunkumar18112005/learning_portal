import { roleLabel } from "@/lib/roles";
import { AnimatePresence, motion } from "framer-motion";
import {
  BarChart3,
  BookOpen,
  Code2,
  FolderKanban,
  LayoutDashboard,
  Library,
  LogOut,
  Map,
  Menu,
  MessagesSquare,
  Moon,
  Search,
  Settings as SettingsIcon,
  Shapes,
  Sun,
  X,
} from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { Kbd } from "@/components/ui";
import { useAuth } from "@/context/AuthContext";
import { useTheme } from "@/context/ThemeContext";
import { cn } from "@/lib/utils";
import { SearchDialog } from "./SearchDialog";

const PRIMARY = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/learn", label: "Learning", icon: BookOpen },
  { to: "/projects", label: "Projects", icon: FolderKanban },
  { to: "/interview", label: "Interview Prep", icon: MessagesSquare },
  { to: "/coding", label: "Coding Lab", icon: Code2 },
  { to: "/resources", label: "Resources", icon: Library },
  { to: "/progress", label: "Progress Tracker", icon: BarChart3 },
];
const SECONDARY = [
  { to: "/roadmap", label: "Roadmap", icon: Map },
  { to: "/visual-lab", label: "Visual Lab", icon: Shapes },
  { to: "/settings", label: "Settings", icon: SettingsIcon },
];

function NavItem({ to, label, icon: Icon, end, onClick }: { to: string; label: string; icon: typeof BookOpen; end?: boolean; onClick?: () => void }) {
  return (
    <NavLink
      to={to}
      end={end}
      onClick={onClick}
      className={({ isActive }) =>
        cn(
          "group flex items-center gap-3 rounded-lg px-3 py-2.5 text-[14px] transition-colors",
          isActive ? "bg-primary-soft text-primary font-medium" : "text-muted hover:bg-surface-2 hover:text-fg",
        )
      }
    >
      <Icon className="h-4 w-4 shrink-0" />
      {label}
    </NavLink>
  );
}

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2.5 px-5 py-5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary">
          <svg viewBox="0 0 32 32" className="h-5 w-5">
            <path d="M8 22 L16 8 L24 22" stroke="white" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" />
            <circle cx="16" cy="18" r="2.5" fill="white" />
          </svg>
        </div>
        <div className="leading-tight">
          <div className="text-sm font-semibold text-fg">AI Engineer</div>
          <div className="text-[11px] text-subtle">Mastery Hub</div>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 overflow-y-auto px-3">
        {PRIMARY.map((n) => (
          <NavItem key={n.to} {...n} onClick={onNavigate} />
        ))}
        <div className="mx-3 my-3 border-t border-border" />
        {SECONDARY.map((n) => (
          <NavItem key={n.to} {...n} onClick={onNavigate} />
        ))}
      </nav>
      <div className="border-t border-border p-3">
        <div className="flex items-center gap-3 rounded-lg px-2 py-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-full bg-accent-soft text-xs font-semibold text-accent">
            {user?.name.slice(0, 1).toUpperCase()}
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium text-fg">{user?.name}</div>
            <div className="truncate text-[11px] text-subtle">{roleLabel(user?.profile.target_role)}</div>
          </div>
          <button
            aria-label="Sign out"
            title="Sign out"
            className="rounded-md p-1.5 text-subtle hover:bg-surface-2 hover:text-fg cursor-pointer"
            onClick={async () => {
              await logout();
              navigate("/login");
            }}
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}

export function AppLayout() {
  const { theme, toggle } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [location.pathname]);

  return (
    <div className="flex min-h-full">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 border-r border-border bg-bg-elev lg:block">
        <SidebarContent />
      </aside>

      <AnimatePresence>
        {mobileOpen && (
          <>
            <motion.div className="fixed inset-0 z-40 bg-black/50 lg:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setMobileOpen(false)} />
            <motion.aside
              className="fixed inset-y-0 left-0 z-50 w-64 border-r border-border bg-bg-elev lg:hidden"
              initial={{ x: -280 }}
              animate={{ x: 0 }}
              exit={{ x: -280 }}
              transition={{ type: "tween", duration: 0.2 }}
            >
              <button className="absolute right-3 top-5 rounded-md p-1 text-muted hover:text-fg cursor-pointer" onClick={() => setMobileOpen(false)} aria-label="Close menu">
                <X className="h-5 w-5" />
              </button>
              <SidebarContent onNavigate={() => setMobileOpen(false)} />
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      <div className="flex min-w-0 flex-1 flex-col lg:pl-60">
        <header className="sticky top-0 z-20 flex h-14 items-center gap-3 border-b border-border bg-bg-elev/90 px-4 backdrop-blur sm:px-6">
          <button className="rounded-md p-1.5 text-muted hover:text-fg lg:hidden cursor-pointer" onClick={() => setMobileOpen(true)} aria-label="Open menu">
            <Menu className="h-5 w-5" />
          </button>
          <button
            onClick={() => setSearchOpen(true)}
            className="flex h-9 w-full max-w-md items-center gap-2 rounded-lg border border-border bg-surface px-3 text-sm text-subtle hover:border-border-strong cursor-pointer"
          >
            <Search className="h-4 w-4" />
            <span className="flex-1 text-left">Search topics, projects, questions…</span>
            <span className="hidden sm:inline">
              <Kbd>Ctrl K</Kbd>
            </span>
          </button>
          <div className="ml-auto flex items-center gap-1">
            <button onClick={toggle} className="flex h-9 w-9 items-center justify-center rounded-lg text-muted hover:bg-surface-2 hover:text-fg cursor-pointer" aria-label="Toggle theme" title="Toggle theme">
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div key={location.pathname} className="page-enter"><Outlet /></div>
        </main>
      </div>
      <SearchDialog open={searchOpen} onClose={() => setSearchOpen(false)} />
    </div>
  );
}
