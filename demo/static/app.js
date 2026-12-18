"use strict";
const $ = id => document.getElementById(id);
let ready = false, busy = false, completion = "";
const defaults = {sample:"true", "max-new-tokens":128, temperature:0.8, "top-p":0.95, "top-k":64, "repetition-penalty":1.0, seed:""};
let tokenLimit = 512;
const gib = n => (n / 2 ** 30).toFixed(2) + " GiB";
function samplingMode() { $("sampling").disabled = $("sample").value !== "true"; }
async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => { throw new Error(`서버 요청 실패 (${response.status}). 서버 로그를 확인하세요.`); });
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(x => x.msg).join(" · ") : data.detail;
    throw new Error(detail || `요청 실패 (${response.status})`);
  }
  return data;
}
$("sample").addEventListener("change", samplingMode);
$("reset").addEventListener("click", () => {
  for (const [id,value] of Object.entries(defaults)) $(id).value = value;
  $("max-new-tokens").value = Math.min(128, tokenLimit);
  samplingMode();
});
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(completion); $("copy").textContent = "복사 완료"; }
  catch { $("status").textContent = "자동 복사를 사용할 수 없습니다. 결과 텍스트를 선택해 복사하세요."; }
});
$("prompt").addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && ready && !busy) { event.preventDefault(); $("form").requestSubmit(); }
});
$("form").addEventListener("submit", async event => {
  event.preventDefault();
  if (!ready || busy) return;
  const options = {prompt:$("prompt").value, sample:$("sample").value === "true",
    max_new_tokens:Number($("max-new-tokens").value), temperature:Number($("temperature").value),
    top_p:Number($("top-p").value), top_k:Number($("top-k").value),
    repetition_penalty:Number($("repetition-penalty").value), seed:$("seed").value === "" ? null : Number($("seed").value)};
  if (!options.sample) Object.assign(options, {temperature:1, top_p:1, top_k:0, seed:null});
  busy = true; $("submit").disabled = true; $("submit").textContent = "생성 중…";
  $("status").className = ""; $("status").textContent = "생성 중입니다. 첫 요청은 커널 컴파일로 시간이 걸릴 수 있습니다.";
  try {
    const data = await api("/api/generate", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(options)});
    completion = data.text; $("output").classList.remove("empty"); $("output").textContent = completion || "(생성된 텍스트가 없습니다.)";
    $("copy").disabled = !completion; $("copy").textContent = "복사";
    $("status").textContent = `생성 완료 · ${options.sample ? "Sampling" : "Greedy"}`;
    $("stats").hidden = false;
    const memory = data.memory ? ` · VRAM ${gib(data.memory.allocated_bytes)} / peak ${gib(data.memory.peak_allocated_bytes)}` : "";
    $("stats").textContent = `입력 ${data.prompt_tokens} tokens · 생성 ${data.generated_tokens} tokens · ${data.seconds.toFixed(2)}초 · ${data.tokens_per_second.toFixed(1)} tokens/s${memory}`;
  } catch (error) { $("status").className = "error"; $("status").textContent = error.message; }
  finally { busy = false; $("submit").disabled = false; $("submit").textContent = "텍스트 생성"; }
});
api("/api/model").then(model => {
  tokenLimit = Math.min(model.max_new_tokens, model.context_length - 1);
  $("max-new-tokens").max = tokenLimit; $("max-new-tokens").value = Math.min(128, tokenLimit);
  $("model-name").textContent = model.stage;
  $("model-info").textContent = `${model.device} · ${model.precision.toUpperCase()} · context ${model.context_length.toLocaleString()} · 가중치 ${gib(model.parameter_bytes)}${model.step == null ? "" : " · step " + model.step.toLocaleString()}`;
  $("length-hint").textContent = `서버 최대 ${tokenLimit} tokens · 입력 + 생성 ≤ ${model.context_length}`;
  ready = true; $("submit").disabled = false; $("status").textContent = "프롬프트를 입력하고 텍스트를 생성하세요.";
}).catch(error => { $("model-name").textContent = "연결 실패"; $("model-info").textContent = error.message; $("status").textContent = "서버 연결을 확인한 뒤 페이지를 새로고침하세요."; });
