// Reversible per-face visibility. Ratings and labels stay independent.
export function removals(onRestore, onError) {
  const stack = [];
  const buttons = [...document.querySelectorAll(".undo-remove")];
  let busy = false;
  async function change(key, hidden) {
    if (busy) return false;
    busy = true;
    buttons.forEach(b => b.disabled = true);
    try {
      const response = await fetch("/api/visibility", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({key, hidden})
      });
      if (!response.ok) throw new Error((await response.json()).error);
      const index = stack.indexOf(key);
      if (index !== -1) stack.splice(index, 1);
      if (hidden) stack.push(key);
      if ("BroadcastChannel" in window) {
        const channel = new BroadcastChannel("face-reviews");
        channel.postMessage({key,hidden});
        channel.close();
      }
      return true;
    } finally {
      busy = false;
      for (const b of buttons) {
        b.disabled = false;
        b.hidden = !stack.length;
        b.title = stack.length ? "Restore #" + stack.at(-1) : "";
      }
    }
  }
  for (const b of buttons) b.onclick = async () => {
    b.blur();
    const key = stack.at(-1);
    if (!key) return;
    try { if (await change(key,false)) onRestore(key); }
    catch (err) { onError(err.message); }
  };
  return {change, get busy() { return busy; }};
}
