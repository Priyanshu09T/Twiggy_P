const visibleToolNames = new Set([
  "search_restaurants",
  "get_menu",
  "add_to_cart",
  "view_cart",
  "preview_order",
  "place_order",
  "track_order",
  "cancel_order",
]);

/**
 * @param {unknown} value
 * @returns {value is Record<string, unknown>}
 */
function isRecord(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * @param {{ name: string, arguments: Record<string, unknown>, result: Record<string, unknown> }} call
 * @returns {string}
 */
function activityStatus(call) {
  if (typeof call.result.error === "string") {
    if (call.result.error === "explicit_confirmation_required") {
      return "Waiting for your go-ahead";
    }
    if (call.result.error === "preview_requires_user_confirmation") {
      return "Show the order preview first";
    }
    return "I hit a snag";
  }
  if (call.result.confirmation_required === true) {
    return "One more total check needed";
  }
  return "Done";
}

/**
 * @param {Array<{ name: string, arguments: Record<string, unknown>, result: Record<string, unknown> }>} calls
 * @returns {Array<{ name: string, arguments: Record<string, unknown>, result: Record<string, unknown> }>}
 */
export function visibleToolCalls(calls) {
  const seen = new Set();
  return calls.filter((call) => {
    if (
      !isRecord(call) ||
      !visibleToolNames.has(call.name) ||
      !isRecord(call.result) ||
      Object.keys(call.result).length === 0
    ) {
      return false;
    }
    const key = `${call.name}\u0000${activityStatus(call)}`;
    if (seen.has(key)) {
      return false;
    }
    seen.add(key);
    return true;
  });
}
