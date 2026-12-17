const cases = [
  [
    "I was charged twice for Premium this month. Can you check my bill?",
    "billing_charge",
    true,
    "Billing questions need a private account review.",
    "Sorry about the extra charge. Please contact support through the private help channel so a specialist can check both payments. Keep payment details out of public replies.",
  ],
  [
    "Every song pauses after a few seconds on my phone.",
    "playback_bug",
    false,
    "Start with a troubleshooting step that needs no account information.",
    "That sounds frustrating. Could you restart the app and try a different network? Let us know whether downloaded songs pause too.",
  ],
  [
    "I changed phones and can’t get into my account.",
    "login_access",
    true,
    "A specialist can help with account access in a private channel.",
    "Sorry you’re locked out. Please use the official account recovery flow and contact support privately if you still need help. Never share passwords or login codes.",
  ],
];
const $ = (s) => document.querySelector(s);
let current = 0;
function load(i) {
  current = i;
  $("#num").textContent = "EXAMPLE 0" + (i + 1);
  $("#message").textContent = "“" + cases[i][0] + "”";
  $("#result").replaceChildren();
  document
    .querySelectorAll("nav button")
    .forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
}
document
  .querySelectorAll("nav button")
  .forEach((b, i) => (b.onclick = () => load(i)));
document.querySelectorAll(".choices button").forEach(
  (b, i) =>
    (b.onclick = () => {
      const [, intent, hand, why, draft] = cases[current];
      $("#result").innerHTML =
        `<b>${Boolean(i) === hand ? "Matched" : "Compare"} · ${hand ? "Hand off" : "Reply"}</b><p><code>${intent}</code> · ${why}</p><p><strong>Draft</strong> &nbsp;${draft}</p>`;
    }),
);
load(0);
