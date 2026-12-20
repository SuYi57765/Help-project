"use strict";

const el = id => document.getElementById(id);
const threads = [];
let current;
let busy = false;

function drawer(open) {
  document.body.classList.toggle("open", open);
  el("shade").hidden = !open;
  el("menu").setAttribute("aria-expanded", String(open));
}
function syncControls() {
  el("send").disabled = busy || !el("input").value.trim();
  el("new").disabled = busy;
  for (const button of el("threads").children) button.disabled = busy;
}
function threadList() {
  el("threads").replaceChildren();
  for (const thread of threads) {
    const button = document.createElement("button");
    button.textContent = thread.title;
    button.title = thread.title;
    button.setAttribute("aria-current", String(thread === current));
    button.onclick = () => select(thread);
    el("threads").append(button);
  }
  syncControls();
}
function bubble(message) {
  const row = document.createElement("article");
  row.className = "row " + message.role;
  if (message.role === "assistant") row.append(document.querySelector(".brand .wave").cloneNode(true));
  const box = document.createElement("div");
  box.className = "msg";
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = message.role === "user" ? "你" : "弦声客服";
  const body = document.createElement("div");
  body.className = "bubble";
  body.textContent = message.text || (message.error ? "回复中断" : "正在思考…");
  box.append(who, body);
  if (message.error) showError(box, message.error);
  row.append(box);
  el("messages").append(row);
  return body;
}
function showError(box, text) {
  const note = document.createElement("div");
  note.className = "failure";
  note.setAttribute("role", "alert");
  note.textContent = text;
  box.append(note);
}
function select(thread) {
  if (busy) return;
  if (current) current.draft = el("input").value;
  current = thread;
  el("input").value = thread.draft || "";
  el("messages").replaceChildren();
  thread.messages.forEach(bubble);
  el("welcome").hidden = thread.messages.length > 0;
  threadList();
  drawer(false);
  el("scroll").scrollTop = el("scroll").scrollHeight;
}
function newThread() {
  if (!current || current.messages.length) {
    const thread = {id: crypto.randomUUID(), title: "新对话", messages: []};
    threads.unshift(thread);
    select(thread);
  }
  drawer(false);
  el("input").focus();
}
async function* streamEvents(response) {
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new Error(typeof problem.detail === "string" ? problem.detail : "请求失败，请重新发送。");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += value;
      let separator;
      while ((separator = /\r?\n\r?\n/.exec(buffer))) {
        const frame = buffer.slice(0, separator.index);
        buffer = buffer.slice(separator.index + separator[0].length);
        const lines = frame.split(/\r?\n/);
        const name = lines.find(line => line.startsWith("event:"))?.slice(6).trim();
        if (!name) continue;
        const data = lines.filter(line => line.startsWith("data:")).map(line => line.slice(5).trimStart()).join("\n");
        yield {name, data: JSON.parse(data)};
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
async function send(text) {
  if (busy || !text.trim()) return;
  busy = true;
  const thread = current;
  if (!thread.messages.length) thread.title = text.trim().slice(0, 28);
  const user = {role: "user", text};
  const answer = {role: "assistant", text: ""};
  thread.messages.push(user, answer);
  el("input").value = "";
  el("welcome").hidden = true;
  bubble(user);
  const output = bubble(answer);
  const scroll = el("scroll");
  scroll.scrollTop = scroll.scrollHeight;
  threadList();
  el("state").lastChild.textContent = " 正在回复";
  try {
    const resp = await fetch("/chat/stream", {method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({session_id: thread.id, message: text})});
    let ended = false;
    for await (const event of streamEvents(resp)) {
      if (event.name === "error") throw new Error(event.data.message);
      if (event.name === "done") { ended = true; break; }
      if (event.name !== "delta") continue;
      for (const char of event.data.text) {
        const pinned = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 60;
        answer.text += char;
        output.textContent = answer.text;
        if (pinned) scroll.scrollTop = scroll.scrollHeight;
        if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
          await new Promise(resolve => setTimeout(resolve, 14));
      }
    }
    if (!ended) throw new Error("连接中断，请重新发送。");
  } catch (error) {
    answer.error = error instanceof TypeError ? "连接失败，请检查服务并重新发送。" : error.message;
    if (!answer.text) output.textContent = "未收到完整回复";
    showError(output.parentElement, answer.error);
  } finally {
    busy = false;
    el("state").lastChild.textContent = " 等待提问";
    syncControls();
  }
}
el("composer").onsubmit = event => { event.preventDefault(); send(el("input").value); };
el("input").oninput = syncControls;
el("input").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    send(el("input").value);
  }
};
document.querySelectorAll("[data-prompt]").forEach(button => button.onclick = () => send(button.dataset.prompt));
el("new").onclick = newThread;
el("menu").onclick = () => drawer(true);
el("shade").onclick = () => drawer(false);
document.addEventListener("keydown", event => { if (event.key === "Escape") drawer(false); });
newThread();
