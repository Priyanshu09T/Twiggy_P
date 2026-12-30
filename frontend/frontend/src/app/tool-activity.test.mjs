import assert from "node:assert/strict";
import test from "node:test";
import { visibleToolCalls } from "./tool-activity.mjs";

test("hides empty and unknown tool activity", () => {
  assert.deepEqual(visibleToolCalls([]), []);
  assert.deepEqual(
    visibleToolCalls([
      { name: "search_restaurants", arguments: {}, result: {} },
      { name: "internal_lookup", arguments: {}, result: { status: "done" } },
      null,
    ]),
    [],
  );
});

test("keeps meaningful distinct activity and removes duplicates", () => {
  const search = {
    name: "search_restaurants",
    arguments: { city: "Bengaluru" },
    result: { restaurants: [] },
  };
  const menu = {
    name: "get_menu",
    arguments: { restaurant_id: "R001" },
    result: { dishes: [] },
  };

  assert.deepEqual(
    visibleToolCalls([search, { ...search }, menu, { ...menu }]),
    [search, menu],
  );
});

test("retains distinct user-friendly statuses for the same action", () => {
  const waiting = {
    name: "preview_order",
    arguments: {},
    result: { error: "explicit_confirmation_required" },
  };
  const confirmed = {
    name: "preview_order",
    arguments: {},
    result: { confirmation_required: true },
  };

  assert.deepEqual(visibleToolCalls([waiting, confirmed]), [waiting, confirmed]);
});
