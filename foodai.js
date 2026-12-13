/* FoodAI: on-device food recognition (MobileCLIP-S0 vision encoder, 4-bit, via ONNX Runtime Web / WASM).
   Everything runs inside this page. The model is part of the app's own files and is downloaded once
   (then cached in IndexedDB when the browser allows it). No server, no external API. */
(function(){
  var BASE = new URL('./', (document.currentScript && document.currentScript.src) || location.href).href;
  var ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  var MODEL_URL = 'https://huggingface.co/Xenova/mobileclip_s0/resolve/main/onnx/vision_model_q4.onnx';
  var MODEL_KEY = 'model-v1', DB_NAME = 'talia-ai', STORE = 'blobs';
  var state = { session:null, ort:null, emb:null, classes:null, loading:null };

  function loadScript(src){
    return new Promise(function(res, rej){
      var s = document.createElement('script'); s.src = src;
      s.onload = res; s.onerror = function(){ rej(new Error('script ' + src)); };
      document.head.appendChild(s);
    });
  }
  function idb(){
    return new Promise(function(res, rej){
      try{
        var r = indexedDB.open(DB_NAME, 1);
        r.onupgradeneeded = function(){ r.result.createObjectStore(STORE); };
        r.onsuccess = function(){ res(r.result); };
        r.onerror = function(){ rej(r.error); };
      }catch(e){ rej(e); }
    });
  }
  function idbGet(k){
    return idb().then(function(db){ return new Promise(function(res){
      var q = db.transaction(STORE).objectStore(STORE).get(k);
      q.onsuccess = function(){ res(q.result || null); }; q.onerror = function(){ res(null); };
    }); }).catch(function(){ return null; });
  }
  function idbPut(k, v){
    return idb().then(function(db){ return new Promise(function(res){
      var tx = db.transaction(STORE, 'readwrite'); tx.objectStore(STORE).put(v, k);
      tx.oncomplete = function(){ res(true); }; tx.onerror = function(){ res(false); };
    }); }).catch(function(){ return false; });
  }
  function fetchBuf(url, onBytes){
    return fetch(url).then(function(r){
      if(!r.ok) throw new Error('HTTP ' + r.status + ' ' + url);
      var len = +r.headers.get('content-length') || 0;
      if(!r.body || !r.body.getReader){ return r.arrayBuffer().then(function(b){ onBytes && onBytes(b.byteLength); return b; }); }
      var rd = r.body.getReader(), chunks = [], got = 0;
      function pump(){ return rd.read().then(function(x){
        if(x.done){
          var out = new Uint8Array(got), o = 0; chunks.forEach(function(c){ out.set(c, o); o += c.length; });
          return out.buffer;
        }
        chunks.push(x.value); got += x.value.length; onBytes && onBytes(x.value.length); return pump();
      }); }
      return pump();
    });
  }
  function concat(a, b){
    var o = new Uint8Array(a.byteLength + b.byteLength); o.set(new Uint8Array(a), 0); o.set(new Uint8Array(b), a.byteLength); return o.buffer;
  }

  // First call downloads (~48 MB once), later calls only create the session.
  function ready(onProgress){
    if(state.session) return Promise.resolve();
    if(state.loading) return state.loading;
    var TOTAL = 11210254 + 36697020 + 750000, done = 0;
    function tick(n){ done += n; onProgress && onProgress(Math.min(1, done / TOTAL)); }
    state.loading = (function(){
      return loadScript(ORT_CDN + 'ort.wasm.min.js').then(function(){
        var ort = window.ort; state.ort = ort;
        ort.env.wasm.wasmPaths = ORT_CDN; ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
        return idbGet(MODEL_KEY);
      }).then(function(cached){
        if(cached && cached.byteLength === 36697020){ onProgress && onProgress(0.3); return cached; }
        return fetchBuf(MODEL_URL, tick).then(function(all){ idbPut(MODEL_KEY, all); return all; });
      }).then(function(buf){
        return Promise.all([
          fetch(BASE + 'text-emb.txt').then(function(r){ return r.text(); }).then(function(t){ tick(750000); var b = atob(t), u = new Uint8Array(b.length); for(var i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; }),
          fetch(BASE + 'classes.json').then(function(r){ return r.json(); })
        ]).then(function(x){
          state.emb = new Float32Array(x[0]); state.classes = x[1];
          return state.ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        });
      }).then(function(s){ state.session = s; onProgress && onProgress(1); });
    })();
    state.loading.catch(function(){ state.loading = null; });
    return state.loading;
  }

  // Resize shortest edge to 256 (bilinear), centre-crop 256x256, scale to 0..1, CHW float32.
  function preprocess(img){
    var w = img.width, h = img.height, s = 256 / Math.min(w, h);
    var nw = Math.max(256, Math.round(w * s)), nh = Math.max(256, Math.round(h * s));
    var c = document.createElement('canvas'); c.width = 256; c.height = 256;
    var g = c.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.drawImage(img, -Math.round((nw - 256) / 2), -Math.round((nh - 256) / 2), nw, nh);
    var d = g.getImageData(0, 0, 256, 256).data, out = new Float32Array(3 * 256 * 256), n = 256 * 256;
    for(var i = 0; i < n; i++){
      out[i] = d[i * 4] / 255; out[n + i] = d[i * 4 + 1] / 255; out[2 * n + i] = d[i * 4 + 2] / 255;
    }
    return out;
  }
  function decode(file){
    if(window.createImageBitmap){
      return createImageBitmap(file, { imageOrientation: 'from-image' }).catch(function(){ return createImageBitmap(file); });
    }
    return new Promise(function(res, rej){
      var u = URL.createObjectURL(file), im = new Image();
      im.onload = function(){ URL.revokeObjectURL(u); res(im); }; im.onerror = rej; im.src = u;
    });
  }

  // Returns the best matching classes: [{label, foods:[hebrew names], score}]
  function classify(file, topK){
    topK = topK || 8;
    return ready().then(function(){ return decode(file); }).then(function(img){
      var x = preprocess(img); if(img.close) img.close();
      var t = new state.ort.Tensor('float32', x, [1, 3, 256, 256]);
      return state.session.run({ pixel_values: t });
    }).then(function(out){
      var e = out.image_embeds.data, nrm = 0, i;
      for(i = 0; i < e.length; i++) nrm += e[i] * e[i];
      nrm = Math.sqrt(nrm) || 1;
      var D = 512, N = state.classes.length, sc = new Array(N);
      for(var c = 0; c < N; c++){
        var s = 0, o = c * D; for(i = 0; i < D; i++) s += e[i] * state.emb[o + i];
        sc[c] = { i: c, s: s / nrm };
      }
      sc.sort(function(a, b){ return b.s - a.s; });
      return sc.slice(0, topK).map(function(r){ return { label: state.classes[r.i].l, foods: state.classes[r.i].f, score: r.s }; });
    });
  }
  function cached(){ return idbGet(MODEL_KEY).then(function(v){ return !!(v && v.byteLength === 36697020); }); }
  window.FoodAI = { ready: ready, cached: cached, classify: classify, isReady: function(){ return !!state.session; }, size: 48 };
})();
