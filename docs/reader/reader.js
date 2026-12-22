// Turns a photo or PDF into text on the viewer's own device. Nothing is uploaded.
// Uses Tesseract.js and PDF.js, both open source under the Apache 2.0 licence.
{
const base = new URL("reader/", document.baseURI).href, loaded = {};
const script = f => loaded[f] ??= new Promise((ok, no) => {
  const s = document.createElement("script");
  s.src = base + f; s.onload = ok;
  s.onerror = () => { delete loaded[f]; no(new Error("The reader could not be loaded. Check your connection and try again.")); };
  document.head.append(s);
});
const MAX_MB = 20, MAX_PAGES = 5;
let worker, tell = () => {};

async function ocr() {
  if (worker) return worker;
  tell("Getting the photo reader ready. The first time takes a little longer.");
  await script("tesseract.min.js");
  // Tesseract.js asks for "eng.traineddata.gz"; this hands it the copy stored in eng.json.
  const boot = `const real = self.fetch.bind(self);
    self.fetch = u => String(u).endsWith("/eng.traineddata.gz")
      ? real(${JSON.stringify(base + "eng.json")}).then(r => r.json()).then(j => new Response(Uint8Array.from(atob(j[0].data), c => c.charCodeAt(0))))
      : real(u);
    importScripts(${JSON.stringify(base + "tesseract-worker.min.js")});`;
  const url = URL.createObjectURL(new Blob([boot], {type: "text/javascript"}));
  let fail;
  const failed = new Promise((_, no) => fail = () => no(new Error("The photo reader could not start. Try again, or type the values in below.")));
  failed.catch(() => {});
  const timer = setTimeout(fail, 90000);
  worker = await Promise.race([failed, Tesseract.createWorker("eng", 1, {
    workerPath: url, workerBlobURL: false, corePath: base.slice(0, -1), langPath: base.slice(0, -1), cacheMethod: "none",
    errorHandler: fail,
    logger: m => m.status == "recognizing text" && tell(`Reading the photo: ${Math.round(m.progress * 100)}%`),
  })]);
  clearTimeout(timer);
  await worker.setParameters({preserve_interword_spaces: "1", tessedit_pageseg_mode: "6"});
  return worker;
}

// Greyscale, sensible size, and even out shadows by dividing by a blurred copy.
function tidy(src, w, h) {
  const big = Math.max(w, h), k = big > 2400 ? 2400 / big : big < 1600 ? 1600 / big : 1;
  const c = document.createElement("canvas"), W = c.width = Math.round(w * k), H = c.height = Math.round(h * k);
  const x = c.getContext("2d", {willReadFrequently: true});
  x.fillStyle = "#fff"; x.fillRect(0, 0, W, H); x.drawImage(src, 0, 0, W, H);
  const s = document.createElement("canvas"), sw = s.width = Math.max(1, W >> 5), sh = s.height = Math.max(1, H >> 5);
  const y = s.getContext("2d"); y.imageSmoothingQuality = "high"; y.drawImage(c, 0, 0, sw, sh);
  const b = document.createElement("canvas"); b.width = W; b.height = H;
  const z = b.getContext("2d", {willReadFrequently: true}); z.imageSmoothingQuality = "high"; z.drawImage(s, 0, 0, W, H);
  const p = x.getImageData(0, 0, W, H), q = z.getImageData(0, 0, W, H).data, d = p.data;
  for (let i = 0; i < d.length; i += 4) {
    const g = d[i] * .3 + d[i + 1] * .59 + d[i + 2] * .11, l = q[i] * .3 + q[i + 1] * .59 + q[i + 2] * .11;
    const v = Math.max(0, Math.min(255, (g / Math.max(l, 1) - .35) * 390));
    d[i] = d[i + 1] = d[i + 2] = v;
  }
  x.putImageData(p, 0, 0);
  return c;
}

async function recognise(canvas) {
  const {data} = await (await ocr()).recognize(canvas, {rotateAuto: true});
  return {text: data.text, unsure: data.words.filter(w => w.confidence < 80).map(w => w.text)};
}

async function photo(file) {
  let bmp;
  try { bmp = await createImageBitmap(file); }
  catch { throw new Error("This photo type can't be opened. Try a JPEG or PNG, or take a screenshot of it."); }
  const c = tidy(bmp, bmp.width, bmp.height);
  bmp.close();
  return recognise(c);
}

async function pdf(file) {
  tell("Opening the PDF.");
  await script("pdf.min.js");
  const url = URL.createObjectURL(new Blob([`importScripts(${JSON.stringify(base + "pdf.worker.min.js")})`], {type: "text/javascript"}));
  pdfjsLib.GlobalWorkerOptions.workerSrc = url;
  let doc;
  try { doc = await pdfjsLib.getDocument({data: await file.arrayBuffer(), isEvalSupported: false}).promise; }
  catch (e) { throw new Error(e.name == "PasswordException" ? "This PDF has a password. Remove it first." : "This PDF can't be opened."); }
  const out = {text: "", unsure: [], pages: []};
  for (let n = 1; n <= Math.min(doc.numPages, MAX_PAGES); n++) {
    const page = await doc.getPage(n), items = (await page.getTextContent()).items;
    let text = "", last = null;
    for (const t of items) {
      if (last != null && Math.abs(t.transform[5] - last) > 3 && !text.endsWith("\n")) text += "\n";
      text += t.str + (t.hasEOL ? "\n" : ""); last = t.transform[5];
    }
    if (text.trim().length < 30) { // a scanned page has no text of its own
      const v = page.getViewport({scale: 2.2}), c = document.createElement("canvas");
      c.width = v.width; c.height = v.height;
      await page.render({canvasContext: c.getContext("2d"), viewport: v}).promise;
      const r = await recognise(tidy(c, c.width, c.height));
      text = r.text; out.unsure.push(...r.unsure); out.pages.push(c.toDataURL("image/jpeg", .7));
    }
    out.text += text + "\n";
  }
  out.note = doc.numPages > MAX_PAGES ? `Only the first ${MAX_PAGES} of ${doc.numPages} pages were read.` : "";
  await doc.destroy(); URL.revokeObjectURL(url);
  return out;
}

self.readFiles = async (files, progress) => {
  tell = progress;
  const out = {text: "", unsure: [], pages: [], note: ""};
  for (const f of files) {
    if (f.size > MAX_MB * 1048576) throw new Error(`Files can be up to ${MAX_MB} MB.`);
    const isPdf = f.type == "application/pdf" || /\.pdf$/i.test(f.name);
    if (!isPdf && f.type && !f.type.startsWith("image/")) throw new Error("Choose a PDF or a photo.");
    const r = isPdf ? await pdf(f) : await photo(f);
    out.text += r.text + "\n"; out.unsure.push(...r.unsure); out.note += r.note || "";
    out.pages.push(...(isPdf ? r.pages : [URL.createObjectURL(f)]));
  }
  return out;
};
}
