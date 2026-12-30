"use client";

import {
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import Link from "next/link";
import ChatMarkdown from "./chat-markdown";
import { visibleToolCalls } from "./tool-activity.mjs";
import {
  authHeader,
  fetchCurrentUser,
  loginAccount,
  logoutAccount,
  parseAllergens,
  registerAccount,
  validateLoginForm,
  validateRegistrationForm,
} from "./auth-client.mjs";

type CurrentUser = {
  user_id: string;
  email: string | null;
  profile: {
    user_id: string;
    name: string;
    city: string;
    delivery_address: string;
    diet: string;
    allergens: string[];
    default_budget: number;
  };
};

type AuthMode = "login" | "register";

type CartItem = {
  item_id: string;
  dish_id: string;
  name: string;
  quantity: number;
  unit_price: number;
  line_total: number;
};

type Cart = {
  restaurant_id: string | null;
  items: CartItem[];
  subtotal: number;
  total: number;
};

type ToolCall = {
  name: string;
  arguments: Record<string, unknown>;
  result: Record<string, unknown>;
};

type Order = {
  id: string;
  status: string;
  subtotal: number;
  total: number;
  items: Array<{
    dish_id: string;
    dish_name: string;
    quantity: number;
    unit_price: number;
    line_total: number;
  }>;
};

type ChatResponse = {
  conversation_id: string;
  message: string;
  tool_calls: ToolCall[];
  cart: Cart | null;
  order: Order | null;
};

type Message = {
  id: string;
  role: "user" | "assistant" | "error";
  text: string;
  toolCalls?: ToolCall[];
  order?: Order;
  preview?: {
    total: number;
    confirmationRequired: boolean;
  };
};

type AuthStatus = "disconnected" | "checking" | "connected" | "invalid" | "error";

type ApiFailure = Error & { status?: number };

const ACCESS_TOKEN_KEY = "twiggy-access-token";

const suggestedPrompts = [
  "Find vegetarian restaurants in Bengaluru",
  "Show me what's in my cart",
  "Help me choose a Jain-friendly meal",
];

const toolLabels: Record<string, string> = {
  search_restaurants: "Finding restaurants",
  get_menu: "Checking the menu",
  add_to_cart: "Updating your cart",
  view_cart: "Checking your cart",
  preview_order: "Getting your order ready",
  place_order: "Placing your confirmed order",
  track_order: "Checking on your order",
  cancel_order: "Cancelling your order",
};

function formatCurrency(amount: number): string {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(amount);
}

function createMessageId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function readApiFailure(
  response: Response,
  { confirmingOrder = false }: { confirmingOrder?: boolean } = {},
): Promise<ApiFailure> {
  let detail: unknown;
  try {
    const payload: unknown = await response.json();
    if (isRecord(payload)) {
      detail = payload.detail;
    }
  } catch {
    detail = undefined;
  }

  const messages: Record<number, string> = {
    401: "This chat connection has expired. Reconnect your account and we'll keep going.",
    404: "I can't find that chat anymore. Start a new one and I'll help from there.",
    409: "I lost track of this chat for a moment. Please send that message again.",
    502: confirmingOrder
      ? "I'm having a little trouble just now. If you were confirming an order, I can't tell whether it went through, so please check before trying again."
      : "I'm having a little trouble reaching Genie right now. Please try again in a moment.",
    503: "I'm taking a short breather. Please try again in a moment.",
    504: confirmingOrder
      ? "That took longer than expected. If you were confirming an order, please check whether it went through before trying again."
      : "That took longer than expected. Please try again in a moment.",
  };
  const message =
    messages[response.status] ??
    (typeof detail === "string"
      ? detail
      : "I couldn't finish that just now. Please try again in a moment.");
  return Object.assign(new Error(message), { status: response.status });
}

async function requestCart(token: string): Promise<Cart> {
  const response = await fetch("/api/cart", {
    headers: authHeader(token),
    cache: "no-store",
  });
  if (!response.ok) {
    throw await readApiFailure(response);
  }
  return (await response.json()) as Cart;
}

function activityStatus(call: ToolCall): string {
  const error = call.result.error;
  if (typeof error === "string") {
    if (error === "explicit_confirmation_required") {
      return "Waiting for your go-ahead";
    }
    if (error === "preview_requires_user_confirmation") {
      return "Show the order preview first";
    }
    return "I hit a snag";
  }
  if (call.result.confirmation_required === true) {
    return "One more total check needed";
  }
  return "Done";
}

function toolLabel(name: string): string {
  return toolLabels[name] ?? "Checking a few details";
}

function collectRestaurantNames(
  calls: ToolCall[],
  current: Record<string, string>,
): Record<string, string> {
  const names = { ...current };
  for (const call of calls) {
    if (call.name === "get_menu") {
      const id = call.result.restaurant_id;
      const name = call.result.restaurant_name;
      if (typeof id === "string" && typeof name === "string") {
        names[id] = name;
      }
    }
    if (call.name === "search_restaurants" && Array.isArray(call.result.restaurants)) {
      for (const restaurant of call.result.restaurants) {
        if (
          isRecord(restaurant) &&
          typeof restaurant.id === "string" &&
          typeof restaurant.name === "string"
        ) {
          names[restaurant.id] = restaurant.name;
        }
      }
    }
  }
  return names;
}

function isConfirmationMessage(message: string): boolean {
  const normalized = message
    .toLowerCase()
    .replace(/[^a-z0-9 ]/g, " ")
    .trim()
    .replace(/\s+/g, " ");
  return [
    "confirm",
    "confirm order",
    "yes",
    "yes confirm",
    "yes confirm order",
    "yes place order",
    "yes place my order",
    "place order",
    "place my order",
  ].includes(normalized);
}

function ToolActivity({ calls }: { calls: ToolCall[] }) {
  const visibleCalls = visibleToolCalls(calls);
  if (visibleCalls.length === 0) {
    return null;
  }

  return (
    <details className="tool-activity">
      <summary>
        <span className="activity-mark" aria-hidden="true">
          ✓
        </span>
        What I checked
        <span className="activity-chevron" aria-hidden="true">
          ⌄
        </span>
      </summary>
      <ul>
        {visibleCalls.map((call, index) => (
          <li key={`${call.name}-${index}`}>
            <span className="tool-dot" aria-hidden="true" />
            <span className="tool-name">{toolLabel(call.name)}</span>
            <span className="tool-status">{activityStatus(call)}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

function OrderReceipt({ order }: { order: Order }) {
  return (
    <section className="order-receipt" aria-label="Order confirmation">
      <div className="receipt-icon" aria-hidden="true">
        ✓
      </div>
      <div className="receipt-copy">
        <strong>Order placed</strong>
        <span>
          Order {order.id} · {order.status.replaceAll("_", " ")}
        </span>
      </div>
      <strong className="receipt-total">{formatCurrency(order.total)}</strong>
    </section>
  );
}

function PreviewCard({
  total,
  confirmationRequired,
}: {
  total: number;
  confirmationRequired: boolean;
}) {
  return (
    <section className="preview-card" aria-label="Order preview">
      <div className="preview-heading">
        <div>
          <span className="preview-eyebrow">YOUR ORDER PREVIEW</span>
          <strong>{formatCurrency(total)}</strong>
        </div>
        <span className="preview-check" aria-hidden="true">
          ✓
        </span>
      </div>
      {confirmationRequired && (
        <p className="high-value-note">
          This order is over ₹2,000. After you confirm, Genie will run the
          backend&apos;s additional total check before placing it.
        </p>
      )}
      <span className="confirm-caption">
        Review the cart, then use the confirmation control below. No order has
        been placed.
      </span>
    </section>
  );
}

export default function Home() {
  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const [loginEmail, setLoginEmail] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [regName, setRegName] = useState("");
  const [regEmail, setRegEmail] = useState("");
  const [regPassword, setRegPassword] = useState("");
  const [regConfirmPassword, setRegConfirmPassword] = useState("");
  const [regCity, setRegCity] = useState("Bengaluru");
  const [regDiet, setRegDiet] = useState("veg");
  const [regAllergens, setRegAllergens] = useState("");
  const [regBudget, setRegBudget] = useState("5000");
  const [currentUser, setCurrentUser] = useState<CurrentUser | null>(null);
  const [tokenInput, setTokenInput] = useState("");
  const [token, setToken] = useState("");
  const [authStatus, setAuthStatus] = useState<AuthStatus>("disconnected");
  const [authError, setAuthError] = useState("");
  const [cart, setCart] = useState<Cart | null>(null);
  const [cartError, setCartError] = useState("");
  const [restaurantNames, setRestaurantNames] = useState<Record<string, string>>(
    {},
  );
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [pendingPreview, setPendingPreview] = useState<{
    total: number;
    confirmationRequired: boolean;
  } | null>(null);
  const busyRef = useRef(false);
  const authAttemptRef = useRef(0);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const resetUserState = useCallback(() => {
    setCart(null);
    setMessages([]);
    setConversationId(null);
    setPendingPreview(null);
    setRestaurantNames({});
    setCurrentUser(null);
    setCartError("");
  }, []);

  const establishSession = useCallback(
    async (rawToken: string, initialUser?: CurrentUser | null) => {
      const candidate = rawToken.trim();
      if (!candidate) {
        setAuthError("Enter the access token issued by your Twiggy Genie account.");
        return;
      }

      const attempt = ++authAttemptRef.current;
      setAuthStatus("checking");
      setAuthError("");
      resetUserState();
      setToken(candidate);
      try {
        window.sessionStorage.removeItem(ACCESS_TOKEN_KEY);
      } catch {
        setAuthError("This browser cannot update its saved session.");
      }

      try {
        const [me, nextCart] = await Promise.all([
          initialUser
            ? Promise.resolve(initialUser)
            : (fetchCurrentUser(candidate) as Promise<CurrentUser>),
          requestCart(candidate),
        ]);
        if (attempt !== authAttemptRef.current) {
          return;
        }
        setCurrentUser(me);
        setCart(nextCart);
        setAuthStatus("connected");
        try {
          window.sessionStorage.setItem(ACCESS_TOKEN_KEY, candidate);
        } catch {
          setAuthError(
            "Signed in for now, but this browser could not save the session for this tab.",
          );
        }
      } catch (error) {
        if (attempt !== authAttemptRef.current) {
          return;
        }
        const failure = error as ApiFailure;
        setAuthStatus(failure.status === 401 ? "invalid" : "error");
        setAuthError(
          failure.status === 401
            ? "Your session has expired. Please sign in again."
            : failure.message ||
                "I couldn't reach Twiggy Genie just now. Please try again in a moment.",
        );
        setToken("");
        try {
          window.sessionStorage.removeItem(ACCESS_TOKEN_KEY);
        } catch {
          setAuthError(
            "Could not reach Twiggy Genie, and this browser could not clear its saved session.",
          );
        }
      }
    },
    [resetUserState],
  );

  const connectWithToken = useCallback(
    async (rawToken: string) => {
      await establishSession(rawToken);
    },
    [establishSession],
  );

  const handleLogin = useCallback(
    async (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      const validationError = validateLoginForm({
        email: loginEmail,
        password: loginPassword,
      });
      if (validationError) {
        setAuthError(validationError);
        return;
      }

      setAuthStatus("checking");
      setAuthError("");
      try {
        const result = (await loginAccount({
          email: loginEmail,
          password: loginPassword,
        })) as CurrentUser & { access_token: string };
        setLoginPassword("");
        await establishSession(result.access_token, {
          user_id: result.user_id,
          email: result.email,
          profile: result.profile,
        });
      } catch (error) {
        const failure = error as ApiFailure;
        setAuthStatus(failure.status === 401 ? "invalid" : "error");
        setAuthError(failure.message || "Invalid email or password.");
      }
    },
    [establishSession, loginEmail, loginPassword],
  );

  const handleRegister = useCallback(
    async (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      const validationError = validateRegistrationForm({
        name: regName,
        email: regEmail,
        password: regPassword,
        confirmPassword: regConfirmPassword,
        city: regCity,
        defaultBudget: regBudget,
      });
      if (validationError) {
        setAuthError(validationError);
        return;
      }

      setAuthStatus("checking");
      setAuthError("");
      try {
        const result = (await registerAccount({
          name: regName.trim(),
          email: regEmail,
          password: regPassword,
          city: regCity.trim(),
          delivery_address: "Not specified",
          diet: regDiet,
          allergens: parseAllergens(regAllergens),
          default_budget: Number(regBudget),
        })) as CurrentUser & { access_token: string };
        setRegPassword("");
        setRegConfirmPassword("");
        await establishSession(result.access_token, {
          user_id: result.user_id,
          email: result.email,
          profile: result.profile,
        });
      } catch (error) {
        const failure = error as ApiFailure;
        setAuthStatus("error");
        setAuthError(
          failure.message || "Could not create your account right now.",
        );
      }
    },
    [
      establishSession,
      regAllergens,
      regBudget,
      regCity,
      regConfirmPassword,
      regDiet,
      regEmail,
      regName,
      regPassword,
    ],
  );

  useEffect(() => {
    let restoreTimer: number | undefined;
    try {
      const savedToken = window.sessionStorage.getItem(ACCESS_TOKEN_KEY);
      if (savedToken) {
        restoreTimer = window.setTimeout(() => {
          void connectWithToken(savedToken);
        }, 0);
      }
    } catch {
      restoreTimer = window.setTimeout(() => {
        setAuthError("Session storage is unavailable. Enter your token to connect.");
      }, 0);
    }
    return () => {
      if (restoreTimer !== undefined) {
        window.clearTimeout(restoreTimer);
      }
    };
  }, [connectWithToken]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isSending]);

  useEffect(() => {
    const restaurantId = cart?.restaurant_id;
    if (!restaurantId || !token || restaurantNames[restaurantId]) {
      return;
    }

    let cancelled = false;
    void fetch(`/api/restaurants/${encodeURIComponent(restaurantId)}`, {
      headers: authHeader(token),
      cache: "no-store",
    })
      .then(async (response) => {
        if (!response.ok) {
          throw await readApiFailure(response);
        }
        return (await response.json()) as { id: string; name: string };
      })
      .then((restaurant) => {
        if (!cancelled && restaurant.id === restaurantId) {
          setRestaurantNames((current) => ({
            ...current,
            [restaurant.id]: restaurant.name,
          }));
        }
      })
      .catch(() => {
        if (!cancelled) {
          setCartError("Restaurant details could not be loaded.");
        }
      });

    return () => {
      cancelled = true;
    };
  }, [cart?.restaurant_id, restaurantNames, token]);

  const disconnect = useCallback(async () => {
    if (busyRef.current) {
      return;
    }
    const activeToken = token;
    authAttemptRef.current += 1;
    try {
      await logoutAccount(activeToken);
    } catch {
      // Clear local session regardless of network response on sign out.
    }
    try {
      window.sessionStorage.removeItem(ACCESS_TOKEN_KEY);
    } catch {
      setAuthError("Could not clear this tab's saved session.");
    }
    setToken("");
    setTokenInput("");
    setLoginPassword("");
    setRegName("");
    setRegEmail("");
    setRegPassword("");
    setRegConfirmPassword("");
    setRegCity("Bengaluru");
    setRegDiet("veg");
    setRegAllergens("");
    setRegBudget("5000");
    setAuthMode("login");
    setAuthStatus("disconnected");
    setAuthError("");
    resetUserState();
  }, [resetUserState, token]);

  async function refreshCart(accessToken: string) {
    try {
      const latestCart = await requestCart(accessToken);
      setCart(latestCart);
      setCartError("");
    } catch {
      setCartError("I couldn't refresh your cart just now.");
    }
  }

  async function sendMessage(rawMessage: string) {
    const message = rawMessage.trim();
    if (!message || busyRef.current || authStatus !== "connected" || !token) {
      return;
    }

    busyRef.current = true;
    setIsSending(true);
    setDraft("");
    setCartError("");
    setMessages((current) => [
      ...current,
      { id: createMessageId(), role: "user", text: message },
    ]);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: {
          ...authHeader(token),
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message,
          ...(conversationId ? { conversation_id: conversationId } : {}),
        }),
      });
      if (!response.ok) {
        throw await readApiFailure(response, {
          confirmingOrder: isConfirmationMessage(message),
        });
      }

      const result = (await response.json()) as ChatResponse;
      setConversationId(result.conversation_id);
      setRestaurantNames((current) =>
        collectRestaurantNames(result.tool_calls, current),
      );
      if (result.cart) {
        setCart(result.cart);
      }

      const previewCall = result.tool_calls.find(
        (call) =>
          call.name === "preview_order" &&
          typeof call.result.error !== "string",
      );
      const previewTotal =
        previewCall && typeof previewCall.result.total === "number"
          ? previewCall.result.total
          : result.cart?.total;
      const confirmationRequired =
        previewCall?.result.confirmation_required === true;
      const isConfirmation = isConfirmationMessage(message);

      if (result.order) {
        setPendingPreview(null);
        void refreshCart(token);
      } else if (previewCall && !isConfirmation) {
        setPendingPreview(
          typeof previewTotal === "number"
            ? { total: previewTotal, confirmationRequired }
            : null,
        );
      } else if (
        result.tool_calls.some(
          (call) =>
            call.name === "add_to_cart" &&
            typeof call.result.error !== "string",
        )
      ) {
        setPendingPreview(null);
      } else if (isConfirmation) {
        setPendingPreview(null);
      }

      setMessages((current) => [
        ...current,
        {
          id: createMessageId(),
          role: "assistant",
          text: result.message,
          toolCalls: result.tool_calls,
          order: result.order ?? undefined,
          preview:
            previewCall && !isConfirmation && !result.order
              ? typeof previewTotal === "number"
                ? { total: previewTotal, confirmationRequired }
                : undefined
              : undefined,
        },
      ]);
    } catch (error) {
      const failure = error as ApiFailure;
      if (failure.status === 401) {
        setAuthStatus("invalid");
        setAuthError(
          "This chat connection has expired. Reconnect your account and we'll keep going.",
        );
      }
      const errorMessage =
        failure.status === undefined
          ? isConfirmationMessage(message)
            ? "I couldn't confirm whether that order went through. Please check before confirming again."
            : "I'm having trouble reaching Twiggy Genie just now. Please try again in a moment."
          : failure.message;
      setMessages((current) => [
        ...current,
        {
          id: createMessageId(),
          role: "error",
          text: errorMessage,
        },
      ]);
    } finally {
      busyRef.current = false;
      setIsSending(false);
    }
  }

  function handleSend(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendMessage(draft);
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage(draft);
    }
  }

  function handleConnect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void connectWithToken(tokenInput);
  }

  const restaurantName =
    cart?.restaurant_id && restaurantNames[cart.restaurant_id]
      ? restaurantNames[cart.restaurant_id]
      : cart?.restaurant_id
        ? "Loading restaurant details…"
        : null;

    if (authStatus !== "connected") {
      return (
        <div className="auth-gate">
          <main className="auth-card" aria-label="Twiggy Genie account access">
            <div className="auth-card-brand">
              <span className="brand-mark" aria-hidden="true">
                <svg viewBox="0 0 40 40" fill="none">
                  <path
                    d="M29.5 9.5c-10.8.3-18 4.1-18 12.1 0 4.4 3.2 7.4 7.6 7.4 8.4 0 10.5-10.3 10.4-19.5Z"
                    fill="currentColor"
                  />
                  <path
                    d="M11.5 31c3.1-6.7 7.1-10.7 13.8-15"
                    stroke="white"
                    strokeLinecap="round"
                    strokeWidth="2.2"
                  />
                </svg>
              </span>
              <span className="brand-name">
                twiggy<span>genie</span>
              </span>
            </div>
            <h1>{authMode === "login" ? "Welcome back" : "Create your account"}</h1>
            <p className="auth-card-subtitle">
              {authMode === "login"
                ? "Sign in to chat with Genie and manage your cart."
                : "Set up your dining profile to get safe, personalized picks."}
            </p>
            <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
              <button
                aria-selected={authMode === "login"}
                className={`auth-tab ${authMode === "login" ? "is-active" : ""}`}
                onClick={() => {
                  setAuthMode("login");
                  setAuthError("");
                }}
                role="tab"
                type="button"
              >
                Sign in
              </button>
              <button
                aria-selected={authMode === "register"}
                className={`auth-tab ${authMode === "register" ? "is-active" : ""}`}
                onClick={() => {
                  setAuthMode("register");
                  setAuthError("");
                }}
                role="tab"
                type="button"
              >
                Create account
              </button>
            </div>

            {authMode === "login" ? (
              <form className="auth-fields" onSubmit={(e) => void handleLogin(e)} noValidate>
                <div className="auth-field">
                  <label htmlFor="login-email">Email</label>
                  <input
                    autoComplete="email"
                    id="login-email"
                    onChange={(event) => setLoginEmail(event.target.value)}
                    placeholder="you@example.com"
                    required
                    type="email"
                    value={loginEmail}
                  />
                </div>
                <div className="auth-field">
                  <label htmlFor="login-password">Password</label>
                  <input
                    autoComplete="current-password"
                    id="login-password"
                    onChange={(event) => setLoginPassword(event.target.value)}
                    placeholder="Enter your password"
                    required
                    type="password"
                    value={loginPassword}
                  />
                </div>
                {authError && (
                  <p className="auth-error" role="alert">
                    {authError}
                  </p>
                )}
                <button
                  className="auth-submit"
                  disabled={authStatus === "checking"}
                  type="submit"
                >
                  {authStatus === "checking" ? "Signing in…" : "Sign in"}
                </button>
              </form>
            ) : (
              <form className="auth-fields" onSubmit={(e) => void handleRegister(e)} noValidate>
                <div className="auth-field">
                  <label htmlFor="register-name">Name</label>
                  <input
                    autoComplete="name"
                    id="register-name"
                    onChange={(event) => setRegName(event.target.value)}
                    placeholder="Your name"
                    required
                    type="text"
                    value={regName}
                  />
                </div>
                <div className="auth-field">
                  <label htmlFor="register-email">Email</label>
                  <input
                    autoComplete="email"
                    id="register-email"
                    onChange={(event) => setRegEmail(event.target.value)}
                    placeholder="you@example.com"
                    required
                    type="email"
                    value={regEmail}
                  />
                </div>
                <div className="auth-field-row">
                  <div className="auth-field">
                    <label htmlFor="register-password">Password</label>
                    <input
                      autoComplete="new-password"
                      id="register-password"
                      minLength={8}
                      onChange={(event) => setRegPassword(event.target.value)}
                      placeholder="Min 8 characters"
                      required
                      type="password"
                      value={regPassword}
                    />
                  </div>
                  <div className="auth-field">
                    <label htmlFor="register-confirm-password">Confirm</label>
                    <input
                      autoComplete="new-password"
                      id="register-confirm-password"
                      minLength={8}
                      onChange={(event) => setRegConfirmPassword(event.target.value)}
                      placeholder="Repeat password"
                      required
                      type="password"
                      value={regConfirmPassword}
                    />
                  </div>
                </div>
                <div className="auth-field-row">
                  <div className="auth-field">
                    <label htmlFor="register-city">City</label>
                    <input
                      id="register-city"
                      onChange={(event) => setRegCity(event.target.value)}
                      required
                      type="text"
                      value={regCity}
                    />
                  </div>
                  <div className="auth-field">
                    <label htmlFor="register-diet">Diet</label>
                    <select
                      id="register-diet"
                      onChange={(event) => setRegDiet(event.target.value)}
                      value={regDiet}
                    >
                      <option value="veg">Vegetarian</option>
                      <option value="jain">Jain</option>
                      <option value="eggetarian">Eggetarian</option>
                      <option value="nonveg">Non-vegetarian</option>
                    </select>
                  </div>
                </div>
                <div className="auth-field-row">
                  <div className="auth-field">
                    <label htmlFor="register-allergens">Allergens (optional)</label>
                    <input
                      id="register-allergens"
                      onChange={(event) => setRegAllergens(event.target.value)}
                      placeholder="peanut, dairy"
                      type="text"
                      value={regAllergens}
                    />
                  </div>
                  <div className="auth-field">
                    <label htmlFor="register-budget">Default budget (₹)</label>
                    <input
                      id="register-budget"
                      min={0}
                      onChange={(event) => setRegBudget(event.target.value)}
                      type="number"
                      value={regBudget}
                    />
                  </div>
                </div>
                {authError && (
                  <p className="auth-error" role="alert">
                    {authError}
                  </p>
                )}
                <button
                  className="auth-submit"
                  disabled={authStatus === "checking"}
                  type="submit"
                >
                  {authStatus === "checking" ? "Creating account…" : "Create account"}
                </button>
              </form>
            )}

            <details className="auth-legacy">
              <summary>Connect with an existing access token</summary>
              <form className="auth-fields" onSubmit={handleConnect} style={{ marginTop: 12 }}>
                <div className="auth-field">
                  <label htmlFor="access-token">Legacy bearer token</label>
                  <input
                    autoComplete="off"
                    id="access-token"
                    onChange={(event) => setTokenInput(event.target.value)}
                    placeholder="Paste your existing bearer token"
                    type="password"
                    value={tokenInput}
                  />
                </div>
                <button
                  className="connect-button"
                  disabled={authStatus === "checking"}
                  type="submit"
                >
                  {authStatus === "checking" ? "Checking…" : "Connect token"}
                </button>
              </form>
            </details>
          </main>
        </div>
      );
    }

  return (
    <div className="app-shell">
      <aside className="side-rail" aria-label="Twiggy Genie">
        <Link className="brand" href="/" aria-label="Twiggy Genie home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 40 40" fill="none">
              <path
                d="M29.5 9.5c-10.8.3-18 4.1-18 12.1 0 4.4 3.2 7.4 7.6 7.4 8.4 0 10.5-10.3 10.4-19.5Z"
                fill="currentColor"
              />
              <path
                d="M11.5 31c3.1-6.7 7.1-10.7 13.8-15"
                stroke="white"
                strokeLinecap="round"
                strokeWidth="2.2"
              />
            </svg>
          </span>
          <span className="brand-name">
            twiggy<span>genie</span>
          </span>
        </Link>

        <div className="rail-caption">YOUR FOOD COMPANION</div>
        <div className="rail-feature">
          <span className="rail-sparkle" aria-hidden="true">
            ✳
          </span>
          <h2>
            Good food,
            <br />
            good company.
          </h2>
          <p>
            Tell Genie what sounds good. We&apos;ll find a meal that feels right
            for you.
          </p>
        </div>

        <div className="rail-guide">
          <div className="rail-guide-title">A little help, a lot of taste</div>
          <div className="guide-row">
            <span className="guide-icon">⌕</span>
            <span>Find restaurants and dishes</span>
          </div>
          <div className="guide-row">
            <span className="guide-icon">♡</span>
            <span>Keep your preferences in mind</span>
          </div>
          <div className="guide-row">
            <span className="guide-icon">✓</span>
            <span>Review before anything is ordered</span>
          </div>
        </div>

        <div className="rail-footer">
          <span className="footer-dot" />
          Your cart and choices stay yours.
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-heading">
            <span className="eyebrow">A BETTER BITE STARTS HERE</span>
            <h1>What are you craving?</h1>
          </div>
          <div className="auth-account-bar">
            <span className="auth-status-dot auth-connected" aria-hidden="true" />
            <div className="auth-account-info">
              <strong>{currentUser?.profile.name ?? "Signed in"}</strong>
              <span>{currentUser?.email ?? "Legacy token session"}</span>
            </div>
            <button
              className="auth-signout-button"
              disabled={isSending}
              onClick={() => void disconnect()}
              type="button"
            >
              Sign out
            </button>
          </div>
        </header>

        <div className="content-grid">
          <section className="chat-panel" aria-label="Chat with Genie">
            <div className="chat-panel-header">
              <div className="genie-avatar" aria-hidden="true">
                <svg viewBox="0 0 40 40" fill="none">
                  <path
                    d="M29.5 9.5c-10.8.3-18 4.1-18 12.1 0 4.4 3.2 7.4 7.6 7.4 8.4 0 10.5-10.3 10.4-19.5Z"
                    fill="currentColor"
                  />
                  <path
                    d="M11.5 31c3.1-6.7 7.1-10.7 13.8-15"
                    stroke="white"
                    strokeLinecap="round"
                    strokeWidth="2.2"
                  />
                </svg>
              </div>
              <div className="chat-title">
                <strong>Genie</strong>
                <span>Here for your next delicious idea</span>
              </div>
              <div
                className={`availability-pill ${
                  authStatus === "connected" ? "is-online" : ""
                }`}
              >
                <span />
                {authStatus === "connected" ? "Ready to help" : "Connect to start"}
              </div>
              {conversationId && (
                <button
                  className="new-chat-button"
                  disabled={isSending}
                  onClick={() => {
                    setConversationId(null);
                    setMessages([]);
                    setPendingPreview(null);
                  }}
                  type="button"
                >
                  <span aria-hidden="true">＋</span>
                  <span className="new-chat-label">New chat</span>
                </button>
              )}
            </div>

            <div className="message-list" role="log" aria-live="polite">
              {messages.length === 0 ? (
                <div className="welcome-state">
                  <div className="welcome-illustration" aria-hidden="true">
                    <span className="plate plate-one" />
                    <span className="plate plate-two" />
                    <span className="plate-leaf">✦</span>
                  </div>
                  <span className="eyebrow">YOUR TABLE IS WAITING</span>
                  <h2>Let&apos;s find your next favourite.</h2>
                  <p>
                    Ask for a restaurant, explore a menu, or check your cart.
                    Genie will keep your preferences in mind.
                  </p>
                  <div className="suggestion-list">
                    {suggestedPrompts.map((prompt) => (
                      <button
                        className="suggestion-chip"
                        disabled={authStatus !== "connected" || isSending}
                        key={prompt}
                        onClick={() => void sendMessage(prompt)}
                        type="button"
                      >
                        {prompt}
                        <span aria-hidden="true">↗</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="messages">
                  {messages.map((message) => (
                    <article
                      className={`message-row message-${message.role}`}
                      key={message.id}
                    >
                      {message.role === "assistant" && (
                        <span className="message-avatar" aria-hidden="true">
                          G
                        </span>
                      )}
                      <div className="message-column">
                        <div className="message-bubble">
                          {message.role === "assistant" ? (
                            <ChatMarkdown>{message.text}</ChatMarkdown>
                          ) : (
                            <p>{message.text}</p>
                          )}
                          {message.role === "assistant" && message.toolCalls && (
                            <ToolActivity calls={message.toolCalls} />
                          )}
                          {message.role === "assistant" && message.preview && (
                            <PreviewCard
                              confirmationRequired={
                                message.preview.confirmationRequired
                              }
                              total={message.preview.total}
                            />
                          )}
                          {message.role === "assistant" && message.order && (
                            <OrderReceipt order={message.order} />
                          )}
                        </div>
                        {message.role === "user" && (
                          <span className="message-caption">You</span>
                        )}
                        {message.role === "assistant" && (
                          <span className="message-caption">Genie</span>
                        )}
                      </div>
                    </article>
                  ))}
                  {isSending && (
                    <div className="message-row message-assistant typing-row">
                      <span className="message-avatar" aria-hidden="true">
                        G
                      </span>
                      <div
                        className="typing-bubble"
                        aria-label="Genie is getting a reply ready"
                      >
                        <p className="typing-label">On it...</p>
                        <span aria-hidden="true" />
                        <span aria-hidden="true" />
                        <span aria-hidden="true" />
                      </div>
                    </div>
                  )}
                  <div ref={messagesEndRef} />
                </div>
              )}
            </div>

            {pendingPreview && messages.length > 0 && (
              <div className="confirmation-reminder">
                <span className="reminder-icon" aria-hidden="true">
                  ✓
                </span>
                <span>
                  Preview ready · {formatCurrency(pendingPreview.total)}
                  {pendingPreview.confirmationRequired
                    ? " · Extra total check required"
                    : ""}
                </span>
                <button
                  disabled={isSending || authStatus !== "connected"}
                  onClick={() => void sendMessage("Confirm order")}
                  type="button"
                >
                  Confirm
                </button>
              </div>
            )}

            {authStatus !== "connected" && (
              <div className="connect-hint">
                <span aria-hidden="true">⌁</span>
                Connect with your access token above to start chatting.
              </div>
            )}
            <form className="composer" onSubmit={handleSend}>
              <label className="visually-hidden" htmlFor="message-input">
                Message Genie
              </label>
              <textarea
                disabled={authStatus !== "connected" || isSending}
                id="message-input"
                maxLength={4000}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={handleComposerKeyDown}
                placeholder={
                  authStatus === "connected"
                    ? "Tell Genie what you're in the mood for…"
                    : "Connect your account to send a message"
                }
                rows={2}
                value={draft}
              />
              <div className="composer-footer">
                <span className="composer-hint">
                  <kbd>Enter</kbd> to send <span>·</span> <kbd>Shift + Enter</kbd>{" "}
                  for a new line
                </span>
                <button
                  aria-label="Send message"
                  className="send-button"
                  disabled={
                    !draft.trim() || authStatus !== "connected" || isSending
                  }
                  type="submit"
                >
                  {isSending ? (
                    <span className="send-spinner" aria-hidden="true" />
                  ) : (
                    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                      <path
                        d="M4 12 20 4l-5 16-3-7-8-1Z"
                        stroke="currentColor"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="1.8"
                      />
                      <path
                        d="m12 13 4-4"
                        stroke="currentColor"
                        strokeLinecap="round"
                        strokeWidth="1.8"
                      />
                    </svg>
                  )}
                </button>
              </div>
            </form>
          </section>

          <aside className="cart-panel" aria-label="Your cart">
            <div className="cart-heading">
              <div>
                <span className="eyebrow">READY WHEN YOU ARE</span>
                <h2>Your cart</h2>
              </div>
              <span className="cart-count">
                {cart?.items.length ?? 0}
              </span>
            </div>
            {cartError && (
              <p className="cart-error" role="status">
                {cartError}
              </p>
            )}
            {!cart ? (
              <div className="cart-empty">
                <div className="empty-bag" aria-hidden="true">
                  <svg viewBox="0 0 48 48" fill="none">
                    <path
                      d="M10 17h28l-2.5 23h-23L10 17Z"
                      stroke="currentColor"
                      strokeLinejoin="round"
                      strokeWidth="1.7"
                    />
                    <path
                      d="M17 18v-4a7 7 0 0 1 14 0v4"
                      stroke="currentColor"
                      strokeLinecap="round"
                      strokeWidth="1.7"
                    />
                  </svg>
                </div>
                <strong>Your cart is empty</strong>
                <p>Ask Genie to find something delicious.</p>
              </div>
            ) : cart.items.length === 0 ? (
              <div className="cart-empty">
                <div className="empty-bag" aria-hidden="true">
                  <svg viewBox="0 0 48 48" fill="none">
                    <path
                      d="M10 17h28l-2.5 23h-23L10 17Z"
                      stroke="currentColor"
                      strokeLinejoin="round"
                      strokeWidth="1.7"
                    />
                    <path
                      d="M17 18v-4a7 7 0 0 1 14 0v4"
                      stroke="currentColor"
                      strokeLinecap="round"
                      strokeWidth="1.7"
                    />
                  </svg>
                </div>
                <strong>Your cart is empty</strong>
                <p>Ask Genie to find something delicious.</p>
              </div>
            ) : (
              <>
                <div className="restaurant-card">
                  <span className="restaurant-icon" aria-hidden="true">
                    ✳
                  </span>
                  <div>
                    <span>ORDERING FROM</span>
                    <strong>{restaurantName}</strong>
                  </div>
                </div>
                <ul className="cart-items">
                  {cart.items.map((item) => (
                    <li className="cart-item" key={item.item_id}>
                      <div className="dish-symbol" aria-hidden="true">
                        <span>✦</span>
                      </div>
                      <div className="dish-details">
                        <strong>{item.name}</strong>
                        <span>
                          {item.quantity} × {formatCurrency(item.unit_price)}
                        </span>
                      </div>
                      <strong className="line-total">
                        {formatCurrency(item.line_total)}
                      </strong>
                    </li>
                  ))}
                </ul>
                <div className="cart-totals">
                  <div>
                    <span>Subtotal</span>
                    <span>{formatCurrency(cart.subtotal)}</span>
                  </div>
                  <div className="cart-total">
                    <strong>Total</strong>
                    <strong>{formatCurrency(cart.total)}</strong>
                  </div>
                </div>
                <div className="cart-footnote">
                  <span className="secure-icon" aria-hidden="true">
                    ✓
                  </span>
                  You&apos;ll review the total before confirming any order.
                </div>
              </>
            )}
          </aside>
        </div>
        <footer className="page-footer">
          <span>Thoughtful choices. Better bites.</span>
          <span>Powered by Twiggy Genie</span>
        </footer>
      </main>
    </div>
  );
}
