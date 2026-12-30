/** Client helpers and validation for email/password authentication. */

const EMAIL_PATTERN = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

/**
 * @param {string} value
 * @returns {string}
 */
export function normalizeEmail(value) {
  return String(value ?? "").trim().toLowerCase();
}

/**
 * @param {string} value
 * @returns {string | null}
 */
export function validateEmail(value) {
  const normalized = normalizeEmail(value);
  if (!normalized) {
    return "Enter your email address.";
  }
  if (normalized.length > 254 || !EMAIL_PATTERN.test(normalized)) {
    return "Enter a valid email address.";
  }
  return null;
}

/**
 * @param {string} value
 * @param {{ isRegistration?: boolean }} [options]
 * @returns {string | null}
 */
export function validatePassword(value, { isRegistration = false } = {}) {
  const raw = String(value ?? "");
  if (!raw || !raw.trim()) {
    return "Enter your password.";
  }
  if (isRegistration && raw.length < 8) {
    return "Password must be at least 8 characters.";
  }
  if (raw.length > 128) {
    return "Password must be 128 characters or fewer.";
  }
  return null;
}

/**
 * @param {{ email: string, password: string }} input
 * @returns {string | null}
 */
export function validateLoginForm({ email, password }) {
  return validateEmail(email) ?? validatePassword(password, { isRegistration: false });
}

/**
 * @param {{ name: string, email: string, password: string, confirmPassword: string, city?: string, defaultBudget?: string | number }} input
 * @returns {string | null}
 */
export function validateRegistrationForm({
  name,
  email,
  password,
  confirmPassword,
  city = "Bengaluru",
  defaultBudget = 5000,
}) {
  if (!String(name ?? "").trim()) {
    return "Enter your name.";
  }
  const emailError = validateEmail(email);
  if (emailError) {
    return emailError;
  }
  const passwordError = validatePassword(password, { isRegistration: true });
  if (passwordError) {
    return passwordError;
  }
  if (String(password) !== String(confirmPassword)) {
    return "Passwords do not match.";
  }
  if (!String(city ?? "").trim()) {
    return "Enter your city.";
  }
  const budgetNumber = Number(defaultBudget);
  if (!Number.isFinite(budgetNumber) || budgetNumber < 0 || budgetNumber > 1_000_000) {
    return "Enter a valid budget between 0 and 1,000,000.";
  }
  return null;
}

/**
 * @param {string} raw
 * @returns {string[]}
 */
export function parseAllergens(raw) {
  return String(raw ?? "")
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
}

/**
 * @param {string} token
 * @returns {{ Authorization: string }}
 */
export function authHeader(token) {
  return { Authorization: `Bearer ${token}` };
}

/**
 * @param {number} status
 * @param {unknown} detail
 * @param {"login" | "register" | "session"} context
 * @returns {string}
 */
export function parseAuthError(status, detail, context) {
  if (status === 429) {
    return "Too many failed attempts. Please wait a few minutes and try again.";
  }
  if (status === 401 && context === "login") {
    return "Invalid email or password.";
  }
  if (status === 401 && context === "session") {
    return "Your session has expired. Please sign in again.";
  }
  if (status === 409 && context === "register") {
    return "An account with this email already exists.";
  }
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }
  if (status === 422) {
    return "Please check your details and try again.";
  }
  return "Unable to complete authentication right now. Please try again.";
}

async function readErrorDetail(response) {
  try {
    const payload = await response.json();
    if (payload && typeof payload === "object" && "detail" in payload) {
      return payload.detail;
    }
  } catch {
    return undefined;
  }
  return undefined;
}

function makeAuthError(status, detail, context) {
  return Object.assign(new Error(parseAuthError(status, detail, context)), {
    status,
  });
}

/**
 * @param {{ name: string, email: string, password: string, city: string, delivery_address: string, diet: string, allergens: string[], default_budget: number }} payload
 * @param {typeof fetch} [fetchImpl]
 */
export async function registerAccount(payload, fetchImpl = fetch) {
  const response = await fetchImpl("/api/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...payload,
      email: normalizeEmail(payload.email),
    }),
  });
  if (!response.ok) {
    throw makeAuthError(response.status, await readErrorDetail(response), "register");
  }
  return response.json();
}

/**
 * @param {{ email: string, password: string }} payload
 * @param {typeof fetch} [fetchImpl]
 */
export async function loginAccount(payload, fetchImpl = fetch) {
  const response = await fetchImpl("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      email: normalizeEmail(payload.email),
      password: payload.password,
    }),
  });
  if (!response.ok) {
    throw makeAuthError(response.status, await readErrorDetail(response), "login");
  }
  return response.json();
}

/**
 * @param {string} token
 * @param {typeof fetch} [fetchImpl]
 */
export async function fetchCurrentUser(token, fetchImpl = fetch) {
  const response = await fetchImpl("/api/auth/me", {
    headers: authHeader(token),
    cache: "no-store",
  });
  if (!response.ok) {
    throw makeAuthError(response.status, await readErrorDetail(response), "session");
  }
  return response.json();
}

/**
 * @param {string} token
 * @param {typeof fetch} [fetchImpl]
 */
export async function logoutAccount(token, fetchImpl = fetch) {
  if (!token) {
    return;
  }
  await fetchImpl("/api/auth/logout", {
    method: "POST",
    headers: authHeader(token),
  });
}
