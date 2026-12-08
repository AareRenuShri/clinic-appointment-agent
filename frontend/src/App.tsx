import { FormEvent, useEffect, useState } from "react";

interface User {
  id: number;
  email: string;
  full_name: string;
}

interface Appointment {
  appointment_id: string;
  doctor_name: string;
  specialty: string;
  slot_datetime: string;
  reason: string;
}

interface PendingAction {
  action: string;
  summary: string;
  args: Record<string, unknown>;
}

interface ChatMessage {
  role: "user" | "assistant";
  text: string;
  toolTraces?: { tool: string }[];
  ragSources?: { id: string; score: number }[];
}

export default function App() {
  const [token, setToken] = useState<string>(() => localStorage.getItem("clinic_token") || "");
  const [user, setUser] = useState<User | null>(null);

  const [isRegister, setIsRegister] = useState(false);
  const [email, setEmail] = useState("patient@example.com");
  const [password, setPassword] = useState("ClinicDemo123!");
  const [fullName, setFullName] = useState("");
  const [authError, setAuthError] = useState("");

  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "assistant",
      text: "Hello! I'm your Harborview Clinic assistant. Ask about clinic hours, insurance, available doctors, or ask to book/cancel an appointment.",
    },
  ]);
  const [input, setInput] = useState("");
  const [threadId, setThreadId] = useState<string | null>(null);
  const [pendingAction, setPendingAction] = useState<PendingAction | null>(null);
  const [loading, setLoading] = useState(false);

  const authHeaders: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {};

  async function loadProfileAndAppointments(authToken: string) {
    try {
      const [meRes, aptRes] = await Promise.all([
        fetch("/api/auth/me", { headers: { Authorization: `Bearer ${authToken}` } }),
        fetch("/api/appointments", { headers: { Authorization: `Bearer ${authToken}` } }),
      ]);
      if (!meRes.ok) {
        logout();
        return;
      }
      setUser(await meRes.json());
      if (aptRes.ok) {
        const data = await aptRes.json();
        setAppointments(data.appointments || []);
      }
    } catch {
      // Ignore transient load error
    }
  }

  useEffect(() => {
    if (token) {
      loadProfileAndAppointments(token);
    }
  }, [token]);

  function logout() {
    localStorage.removeItem("clinic_token");
    setToken("");
    setUser(null);
    setAppointments([]);
    setThreadId(null);
    setPendingAction(null);
  }

  async function handleAuth(e: FormEvent) {
    e.preventDefault();
    setAuthError("");
    const endpoint = isRegister ? "/api/auth/register" : "/api/auth/login";
    const body = isRegister ? { email, password, full_name: fullName } : { email, password };

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      setAuthError(data.detail || "Authentication failed");
      return;
    }
    localStorage.setItem("clinic_token", data.access_token);
    setToken(data.access_token);
    setUser(data.user);
  }

  async function sendMessage(e: FormEvent) {
    e.preventDefault();
    if (!input.trim() || loading || pendingAction) return;

    const text = input.trim();
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text }]);
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders },
        body: JSON.stringify({ message: text, thread_id: threadId }),
      });
      const data = await res.json();
      setThreadId(data.thread_id);

      if (data.status === "awaiting_approval" && data.pending_action) {
        setPendingAction(data.pending_action);
      } else {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: data.reply,
            toolTraces: data.tool_traces,
            ragSources: data.rag_sources,
          },
        ]);
      }
    } finally {
      setLoading(false);
    }
  }

  async function handleApproval(approved: boolean) {
    if (!threadId || !pendingAction) return;
    setLoading(true);
    try {
      const res = await fetch("/api/chat/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders },
        body: JSON.stringify({ thread_id: threadId, approved }),
      });
      const data = await res.json();
      setPendingAction(null);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.reply,
          toolTraces: data.tool_traces,
          ragSources: data.rag_sources,
        },
      ]);
      if (approved) {
        await loadProfileAndAppointments(token);
      }
    } finally {
      setLoading(false);
    }
  }

  if (!token) {
    return (
      <div className="auth-wrap">
        <form className="auth-card" onSubmit={handleAuth}>
          <h1>Harborview Clinic</h1>
          <p className="subtitle">
            {isRegister ? "Create a patient account" : "Sign in to chat with the appointment agent"}
          </p>
          {authError && <div className="error-banner">{authError}</div>}
          {isRegister && (
            <div className="field">
              <label>Full Name</label>
              <input value={fullName} onChange={(e) => setFullName(e.target.value)} required />
            </div>
          )}
          <div className="field">
            <label>Email</label>
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
          </div>
          <div className="field">
            <label>Password</label>
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
          </div>
          <button className="btn btn-primary" type="submit">
            {isRegister ? "Register" : "Sign In"}
          </button>
          <button
            type="button"
            className="btn btn-link"
            onClick={() => setIsRegister((prev) => !prev)}
          >
            {isRegister ? "Already have an account? Sign in" : "New patient? Create an account"}
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h2>Harborview Clinic Assistant</h2>
          <span>Signed in as {user?.full_name || user?.email}</span>
        </div>
        <button className="btn btn-secondary" onClick={logout}>
          Sign Out
        </button>
      </header>

      <section className="appointments-bar">
        <strong>Upcoming:</strong>
        {appointments.length === 0 ? (
          <span>No confirmed appointments</span>
        ) : (
          appointments.map((apt) => (
            <span key={apt.appointment_id} className="apt-pill">
              {apt.appointment_id} · {apt.doctor_name} · {apt.slot_datetime}
            </span>
          ))
        )}
      </section>

      <main className="chat-box">
        <div className="messages">
          {messages.map((m, idx) => (
            <div key={idx} className={`msg ${m.role}`}>
              <div>{m.text}</div>
              {(m.toolTraces?.length || m.ragSources?.length) ? (
                <div className="meta-row">
                  {m.toolTraces?.map((t, i) => (
                    <span key={`t-${i}`} className="badge">
                      tool: {t.tool}
                    </span>
                  ))}
                  {m.ragSources?.map((s, i) => (
                    <span key={`s-${i}`} className="badge">
                      rag: {s.id} ({s.score})
                    </span>
                  ))}
                </div>
              ) : null}
            </div>
          ))}

          {pendingAction && (
            <div className="approval-card">
              <h4>Human Approval Required ({pendingAction.action})</h4>
              <p>{pendingAction.summary}</p>
              <div className="approval-actions">
                <button
                  className="btn btn-primary"
                  style={{ width: "auto" }}
                  disabled={loading}
                  onClick={() => handleApproval(true)}
                >
                  Approve
                </button>
                <button
                  className="btn btn-danger"
                  disabled={loading}
                  onClick={() => handleApproval(false)}
                >
                  Reject
                </button>
              </div>
            </div>
          )}
        </div>

        <form className="chat-input" onSubmit={sendMessage}>
          <input
            placeholder={
              pendingAction
                ? "Please approve or reject the pending action above..."
                : "Ask about clinic hours, insurance, doctors, or book an appointment..."
            }
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading || Boolean(pendingAction)}
          />
          <button className="btn btn-primary" type="submit" disabled={loading || Boolean(pendingAction)}>
            {loading ? "..." : "Send"}
          </button>
        </form>
      </main>
    </div>
  );
}
