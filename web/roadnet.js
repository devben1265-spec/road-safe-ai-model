/* RoadNet: runs YOUR OWN trained model in the browser (onnxruntime-web), no server or API key needed.
   Put the exported file at model/roadsafe.onnx. If it is missing, the site falls back to the Groq AI as before.
   Model contract (must match train_roadnet.py): input 1x3x256x256 float32, RGB scaled 0..1, image stretched to 256x256.
   Output: either a mask 1x1x256x256 of pothole logits, or 2 class logits [no_pothole, pothole]. */
(function () {
  const SIZE = 256, MODEL = 'model/roadsafe.onnx', ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js';
  let sess = null, tried = false;
  const sig = x => 1 / (1 + Math.exp(-x));
  const sev = f => f > 0.05 ? 'high' : f > 0.015 ? 'medium' : 'low';

  function loadScript(src) {
    return new Promise((ok, no) => {
      if (window.ort) return ok();
      const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => no(new Error('ort load failed'));
      document.head.appendChild(s);
    });
  }
  async function init() {
    if (sess || tried) return sess;
    tried = true;
    try {
      const head = await fetch(MODEL, { method: 'HEAD' });
      if (!head.ok) return null;                    // no model file yet: use cloud AI
      await loadScript(ORT);
      sess = await ort.InferenceSession.create(MODEL, { executionProviders: ['wasm'] });
    } catch (e) { console.warn('RoadNet not available:', e.message); sess = null; }
    return sess;
  }
  function toTensor(dataUrl) {
    return new Promise((ok, no) => {
      const im = new Image();
      im.onload = () => {
        const c = document.createElement('canvas'); c.width = c.height = SIZE;
        const x = c.getContext('2d'); x.drawImage(im, 0, 0, SIZE, SIZE);
        const d = x.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE, f = new Float32Array(3 * n);
        for (let i = 0; i < n; i++) { f[i] = d[i * 4] / 255; f[n + i] = d[i * 4 + 1] / 255; f[2 * n + i] = d[i * 4 + 2] / 255; }
        ok(new ort.Tensor('float32', f, [1, 3, SIZE, SIZE]));
      };
      im.onerror = () => no(new Error('bad image')); im.src = dataUrl;
    });
  }
  function fromMask(out) {
    const n = SIZE * SIZE, cols = [0, 0, 0], names = ['left', 'center', 'right'];
    for (let i = 0; i < n; i++) if (sig(out[i]) > 0.5) cols[Math.min(2, ((i % SIZE) / (SIZE / 3)) | 0)]++;
    const colArea = n / 3;
    return cols.map((c, k) => ({ f: c / colArea, where: names[k] })).filter(c => c.f > 0.004)
      .map(c => ({ type: 'pothole', severity: sev(c.f), where: c.where, note: 'covers ' + (c.f * 100).toFixed(1) + '% of that third' }));
  }
  function fromClass(out) {
    const e0 = Math.exp(out[0]), e1 = Math.exp(out[1]), p = e1 / (e0 + e1);
    return p > 0.5 ? [{ type: 'pothole', severity: p > 0.9 ? 'high' : p > 0.75 ? 'medium' : 'low', where: 'ahead', note: 'confidence ' + Math.round(p * 100) + '%' }] : [];
  }
  async function detect(dataUrl) {
    if (!(await init())) return null;
    try {
      const r = await sess.run({ [sess.inputNames[0]]: await toTensor(dataUrl) });
      const t = r[sess.outputNames[0]], hazards = t.data.length === 2 ? fromClass(t.data) : fromMask(t.data);
      const rank = { low: 1, medium: 2, high: 3 }, top = hazards.reduce((m, h) => Math.max(m, rank[h.severity]), 0);
      return {
        is_road: true, source: 'RoadSafe AI own model', hazards,
        road_risk: ['low', 'low', 'medium', 'high'][top],
        advice: hazards.length ? 'Pothole ahead: slow down and keep a safe line.' : 'No potholes found by the model.'
      };
    } catch (e) { console.warn('RoadNet run failed:', e); return null; }
  }
  window.RoadNet = { detect, init };
  // Use own model first, cloud AI (Groq function) only if the model is missing or fails.
  const cloud = window.vision;
  window.vision = async function (img) { const a = await detect(img); return a || cloud(img); };
})();
