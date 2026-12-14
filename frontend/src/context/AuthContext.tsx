import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api } from "@/lib/api";
import type { User } from "@/lib/types";

interface PublicConfig {
  google_client_id: string | null;
  clerk_publishable_key: string | null;
}

interface AuthState {
  user: User | null;
  loading: boolean;
  config: PublicConfig | null;
  login: (email: string, password: string) => Promise<void>;
  register: (name: string, email: string, password: string, targetRole?: string) => Promise<void>;
  googleLogin: (credential: string) => Promise<void>;
  clerkLogin: (token: string) => Promise<void>;
  logout: () => Promise<void>;
  updateProfile: (patch: Partial<User["profile"]> & { name?: string }) => Promise<void>;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [config, setConfig] = useState<PublicConfig | null>(null);

  useEffect(() => {
    api.get<PublicConfig>("/api/auth/config").then(setConfig).catch(() => setConfig({ google_client_id: null, clerk_publishable_key: null }));
    api
      .get<User>("/api/auth/me")
      .then(setUser)
      .catch(() => setUser(null))
      .finally(() => setLoading(false));
    const onExpired = () => setUser(null);
    window.addEventListener("auth:expired", onExpired);
    return () => window.removeEventListener("auth:expired", onExpired);
  }, []);

  const login = useCallback(async (email: string, password: string) => setUser(await api.post<User>("/api/auth/login", { email, password })), []);
  const register = useCallback(async (name: string, email: string, password: string, targetRole?: string) =>
    setUser(await api.post<User>("/api/auth/register", { name, email, password, target_role: targetRole })), []);
  const googleLogin = useCallback(async (credential: string) => setUser(await api.post<User>("/api/auth/google", { credential })), []);
  const clerkLogin = useCallback(async (token: string) => setUser(await api.post<User>("/api/auth/clerk", { token })), []);
  const logout = useCallback(async () => {
    await api.post("/api/auth/logout");
    setUser(null);
  }, []);
  const updateProfile = useCallback(async (patch: Partial<User["profile"]> & { name?: string }) => setUser(await api.patch<User>("/api/auth/me", patch)), []);

  return <AuthContext.Provider value={{ user, loading, config, login, register, googleLogin, clerkLogin, logout, updateProfile }}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
