import assert from "node:assert/strict";
import test from "node:test";
import {
  authHeader,
  fetchCurrentUser,
  loginAccount,
  logoutAccount,
  normalizeEmail,
  parseAllergens,
  parseAuthError,
  registerAccount,
  validateLoginForm,
  validateRegistrationForm,
} from "./auth-client.mjs";

test("normalizes emails and validates login form inputs", () => {
  assert.equal(normalizeEmail("  User@Example.COM "), "user@example.com");
  assert.equal(
    validateLoginForm({ email: "user@example.com", password: "secret" }),
    null,
  );
  assert.equal(
    validateLoginForm({ email: "bad-email", password: "secret" }),
    "Enter a valid email address.",
  );
  assert.equal(
    validateLoginForm({ email: "user@example.com", password: "   " }),
    "Enter your password.",
  );
});

test("validates registration form including password match and length", () => {
  const base = {
    name: "Asha",
    email: "asha@example.com",
    password: "StrongPassword123",
    confirmPassword: "StrongPassword123",
    city: "Bengaluru",
    defaultBudget: 1500,
  };
  assert.equal(validateRegistrationForm(base), null);
  assert.equal(
    validateRegistrationForm({ ...base, name: "  " }),
    "Enter your name.",
  );
  assert.equal(
    validateRegistrationForm({ ...base, password: "short", confirmPassword: "short" }),
    "Password must be at least 8 characters.",
  );
  assert.equal(
    validateRegistrationForm({ ...base, confirmPassword: "MismatchPassword" }),
    "Passwords do not match.",
  );
  assert.deepEqual(parseAllergens(" peanut, dairy , , soy "), ["peanut", "dairy", "soy"]);
});

test("registerAccount normalizes email and handles duplicate error", async () => {
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(
      JSON.stringify({
        user_id: "u1",
        email: "asha@example.com",
        access_token: "opaque-token",
        profile: { user_id: "u1", name: "Asha" },
      }),
      { status: 201, headers: { "Content-Type": "application/json" } },
    );
  };

  const result = await registerAccount(
    {
      name: "Asha",
      email: "  Asha@Example.COM ",
      password: "StrongPassword123",
      city: "Bengaluru",
      delivery_address: "1 Main Road",
      diet: "veg",
      allergens: [],
      default_budget: 1500,
    },
    fakeFetch,
  );
  assert.equal(calls[0].url, "/api/auth/register");
  assert.equal(JSON.parse(calls[0].init.body).email, "asha@example.com");
  assert.equal(result.user_id, "u1");

  const dupFetch = async () =>
    new Response(JSON.stringify({ detail: "duplicate" }), { status: 409 });
  await assert.rejects(
    () =>
      registerAccount(
        {
          name: "Asha",
          email: "asha@example.com",
          password: "StrongPassword123",
          city: "Bengaluru",
          delivery_address: "1 Main Road",
          diet: "veg",
          allergens: [],
          default_budget: 1500,
        },
        dupFetch,
      ),
    (error) => error.message === "An account with this email already exists.",
  );
});

test("loginAccount uses generic invalid-credentials error and sends normalized email", async () => {
  const calls = [];
  const okFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(
      JSON.stringify({
        user_id: "u1",
        email: "asha@example.com",
        access_token: "fresh-token",
        profile: { user_id: "u1", name: "Asha" },
      }),
      { status: 200 },
    );
  };
  const result = await loginAccount(
    { email: " ASHA@example.com ", password: "StrongPassword123" },
    okFetch,
  );
  assert.equal(calls[0].url, "/api/auth/login");
  assert.equal(JSON.parse(calls[0].init.body).email, "asha@example.com");
  assert.equal(result.access_token, "fresh-token");

  const badFetch = async () =>
    new Response(JSON.stringify({ detail: "No such email" }), { status: 401 });
  await assert.rejects(
    () => loginAccount({ email: "nobody@example.com", password: "wrong" }, badFetch),
    (error) => error.message === "Invalid email or password.",
  );
  assert.equal(
    parseAuthError(429, "rate limited", "login"),
    "Too many failed attempts. Please wait a few minutes and try again.",
  );
});

test("fetchCurrentUser and logoutAccount attach Bearer authorization header", async () => {
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(
      JSON.stringify({ user_id: "u1", email: "asha@example.com", profile: {} }),
      { status: 200 },
    );
  };

  await fetchCurrentUser("session-token", fakeFetch);
  await logoutAccount("session-token", fakeFetch);

  assert.deepEqual(authHeader("session-token"), {
    Authorization: "Bearer session-token",
  });
  assert.equal(calls[0].url, "/api/auth/me");
  assert.deepEqual(calls[0].init.headers, { Authorization: "Bearer session-token" });
  assert.equal(calls[1].url, "/api/auth/logout");
  assert.equal(calls[1].init.method, "POST");
  assert.deepEqual(calls[1].init.headers, { Authorization: "Bearer session-token" });
});
