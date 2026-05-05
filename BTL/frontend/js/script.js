'use strict';
/* ══════════════════════════════════════
   HouseAI – script.js  (TV4 optimized)
   Key UX improvements:
   - User-friendly dropdowns → TE values computed client-side
   - Real-time preview chip
   - Confidence indicator
   - Smooth animations
══════════════════════════════════════ */

const API = 'http://localhost:5000';

/* ── Target Encoding lookup tables (derived from data_processing.py training data) ── */
const TE = {
  loai_hinh: {
    ngo_hem:  87.91,
    mat_pho:  106.56,
    biet_thu: 104.78,
    lien_ke:  103.31,
    khong_ro: 82.95,
  },
  giay_to: {
    co_so:    91.63,
    cho_so:   66.63,
    giay_khac: 63.02,
    khong_ro: 92.57,
  },
  quan: {
    avg:         61.12,
    hoan_kiem:  103.92,
    ba_dinh:    104.18,
    tay_ho:     103.11,
    cau_giay:   107.97,
    dong_da:    103.14,
    hai_ba_trung:92.27,
    thanh_xuan:  95.43,
    nam_tu_liem: 88.11,
    bac_tu_liem: 79.7,
    long_bien:   79.52,
    hoang_mai:   81.28,
    ha_dong:     78.16,
    gia_lam:     58.21,
    thanh_tri:   61.84,
    dong_anh:    37.39,
    soc_son:     22.24,
    me_linh:     26.47,
    hoai_duc:    50.57,
    dan_phuong:  45.93,
    quoc_oai:    28.93,
    thuong_tin:  26.1,
    thanh_oai:   42.11,
    phu_xuyen:   73.46,
    ung_hoa:     50.0,
    my_duc:      27.1,
    ba_vi:       13.68,
    phuc_tho:    69.77,
    son_tay:     20.04,
  },
  huyen: {
    avg:           68.35,
    cau_giay_q:   111.54,
    dong_da_q:    90.14,
    tay_ho_q:     97.4,
    ha_dong_q:     43.06,
    thanh_xuan_q:  101.55,
    hoang_mai_q:   75.24,
    long_bien_q:   50.0,
    dong_anh_h:    50.0,
    gia_lam_h:     50.0,
    thanh_tri_h:   50.0,
  }
};

/* ── State ── */
let history = [];
let catCount = { high: 0, low: 0 };
let chartHist = null, chartCat = null;

/* ── DOM ── */
const form        = document.getElementById('predict-form');
const btnPredict  = document.getElementById('btn-predict');
const btnReset    = document.getElementById('btn-reset');
const btnClear    = document.getElementById('btn-clear');
const previewChip = document.getElementById('preview-chip');
const previewText = document.getElementById('preview-text');
const backTop     = document.getElementById('back-top');

/* ════════════ API HEALTH ════════════ */
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(5000) });
    if (!r.ok) throw 0;
  } catch {
    console.log('API offline');
  }
}

/* ════════════ PREVIEW CHIP ════════════ */
function updatePreview() {
  const dt  = document.getElementById('dien_tich').value;
  const pn  = document.getElementById('so_phong_ngu').value;
  const st  = document.getElementById('so_tang').value;
  const qt  = document.getElementById('quan').options[document.getElementById('quan').selectedIndex]?.text;

  if (dt && pn && st) {
    const loaiOpt = document.getElementById('loai_hinh').options[document.getElementById('loai_hinh').selectedIndex].text;
    previewText.textContent = `${dt}m² · ${pn} phòng ngủ · ${st} tầng · ${loaiOpt}${qt && qt !== '-- Không rõ / Trung bình --' ? ' · ' + qt : ''}`;
    previewChip.classList.add('has-data');
  } else {
    previewText.textContent = 'Điền thông tin để xem tóm tắt...';
    previewChip.classList.remove('has-data');
  }
}

['dien_tich','so_phong_ngu','so_tang','loai_hinh','quan'].forEach(id =>
  document.getElementById(id)?.addEventListener('input', updatePreview)
);


/* ════════════ VALIDATION ════════════ */
function clearErrors() {
  document.querySelectorAll('.fg').forEach(g => g.classList.remove('has-err'));
  document.querySelectorAll('.inp-err').forEach(e => e.textContent = '');
}

function setErr(id, msg) {
  const el = document.getElementById('err-' + id);
  if (el) { el.textContent = msg; el.closest('.fg')?.classList.add('has-err'); }
}

function validate(data) {
  let ok = true; clearErrors();
  if (!data.dien_tich || isNaN(+data.dien_tich) || +data.dien_tich < 10 || +data.dien_tich > 200) {
    setErr('dien_tich', 'Diện tích phải từ 10 – 200 m²'); ok = false;
  }
  if (!data.so_phong_ngu) { setErr('so_phong_ngu', 'Vui lòng chọn số phòng ngủ'); ok = false; }
  if (!data.so_tang)      { setErr('so_tang',      'Vui lòng chọn số tầng');       ok = false; }
  return ok;
}

/* ════════════ BUILD PAYLOAD ════════════ */
function buildPayload() {
  const g = id => document.getElementById(id)?.value;
  return {
    dien_tich:    +g('dien_tich'),
    so_phong_ngu: +g('so_phong_ngu'),
    so_tang:      +g('so_tang'),
    nam:          +g('nam') || 2024,
    thang:        +g('thang') || 5,
    loai_hinh_te: TE.loai_hinh[g('loai_hinh')] ?? 50,
    giay_to_te:   TE.giay_to[g('giay_to')]     ?? 50,
    quan_te:      TE.quan[g('quan')]             ?? 50,
    huyen_te:     TE.huyen[g('huyen')]           ?? 50,
  };
}

/* ════════════ DISPLAY RESULT ════════════ */
function showResult(data, payload) {
  const price  = data.predicted_price;
  const proba  = data.high_price_proba;
  const cat    = data.price_category;
  const area   = payload.dien_tich;
  const total  = price * area;

  // price
  document.getElementById('res-price').textContent = fmtNum(price);
  document.getElementById('res-total').textContent = fmtTotal(total);
  document.getElementById('total-wrap').style.display = total > 0 ? '' : 'none';

  // category
  const catEl = document.getElementById('res-cat');
  catEl.textContent = cat;
  catEl.style.color = cat === 'Giá cao' ? 'var(--yellow)' : 'var(--green)';

  // proba bar
  document.getElementById('res-proba').textContent = (proba * 100).toFixed(1) + '%';
  const fill = document.getElementById('proba-fill');
  fill.style.background = proba >= 0.5
    ? 'linear-gradient(90deg,#f59e0b,#ef4444)'
    : 'linear-gradient(90deg,#10b981,#3b82f6)';
  setTimeout(() => { fill.style.width = (proba * 100).toFixed(1) + '%'; }, 80);

  // summary
  const pnLabel = document.getElementById('so_phong_ngu').options[document.getElementById('so_phong_ngu').selectedIndex]?.text || payload.so_phong_ngu + ' phòng';
  const stLabel = document.getElementById('so_tang').options[document.getElementById('so_tang').selectedIndex]?.text || payload.so_tang + ' tầng';
  document.getElementById('res-summary').textContent = `${area}m² · ${pnLabel} · ${stLabel}`;

  // location
  const qtIdx = document.getElementById('quan').selectedIndex;
  const qtText = document.getElementById('quan').options[qtIdx]?.text || 'Trung bình';
  document.getElementById('res-location').textContent = qtText === '-- Không rõ / Trung bình --' ? 'Không chỉ định' : qtText;

  // Độ tin cậy dựa trên xác suất Logistic Regression (proba xa 0.5 -> càng tự tin)
  let conf = 55 + (Math.abs(proba - 0.5) * 2) * 40; 
  
  // Giảm nhẹ độ tin cậy nếu dữ liệu rơi vào vùng hiếm/bất thường
  if (area < 25 || area > 120) conf -= 12;
  if (payload.so_phong_ngu > 5) conf -= 8;
  if (payload.so_tang > 6) conf -= 10;

  // Giới hạn trong khoảng hợp lý 40% - 98%
  conf = Math.max(40, Math.min(98.5, conf));

  document.getElementById('conf-fill').style.width = conf.toFixed(0) + '%';
  const confText = conf >= 80 ? 'Cao' : conf >= 60 ? 'Trung bình' : 'Thấp';
  document.getElementById('conf-note').textContent = `${conf.toFixed(0)}% · ${confText}`;

  // show
  document.getElementById('result-err').classList.add('hidden');
  document.getElementById('result-ok').classList.remove('hidden');

  // history
  history.push({ label: `#${history.length + 1} · ${area}m²`, price });
  if (cat === 'Giá cao') catCount.high++; else catCount.low++;
  updateCatCounts();
  updateCharts();

  toast(`Dự đoán: ${fmtNum(price)} triệu/m²`, 'ok');
}

function showError(json, status) {
  const msg = json?.error || `HTTP ${status}`;
  document.getElementById('res-err-msg').textContent = msg;
  const ul = document.getElementById('res-err-details');
  ul.innerHTML = '';
  (json?.details || []).forEach(d => {
    const li = document.createElement('li'); li.textContent = d; ul.appendChild(li);
  });
  document.getElementById('result-ok').classList.add('hidden');
  document.getElementById('result-err').classList.remove('hidden');
  toast(msg, 'fail');
}

function showNetErr(err) {
  const msg = err.name === 'TimeoutError'
    ? 'API timeout – Kiểm tra Flask server đang chạy tại port 5000'
    : `Không thể kết nối API: ${err.message}`;
  showError({ error: msg }, 0);
}

/* ════════════ FORMATTERS ════════════ */
function fmtNum(v) {
  return new Intl.NumberFormat('vi-VN', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);
}
function fmtTotal(m) {
  return m >= 1000 ? `≈ ${(m / 1000).toFixed(2)} tỷ đồng` : `≈ ${fmtNum(m)} triệu đồng`;
}

/* ════════════ FORM SUBMIT ════════════ */
form.addEventListener('submit', async e => {
  e.preventDefault();
  const raw = { dien_tich: document.getElementById('dien_tich').value,
                so_phong_ngu: document.getElementById('so_phong_ngu').value,
                so_tang: document.getElementById('so_tang').value };
  if (!validate(raw)) { toast('Kiểm tra lại thông tin đã nhập', 'fail'); return; }

  const payload = buildPayload();
  setLoading(true);

  // Show sections
  ['result-section','chart-section'].forEach(id => document.getElementById(id).classList.remove('hidden'));
  ['result-ok','result-err'].forEach(id => document.getElementById(id).classList.add('hidden'));
  document.getElementById('result-section').scrollIntoView({ behavior: 'smooth', block: 'start' });

  try {
    const r = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(15000),
    });
    const json = await r.json();
    if (json?.success) showResult(json, payload);
    else showError(json, r.status);
  } catch (err) {
    showNetErr(err);
  } finally {
    setLoading(false);
  }
});

/* ════════════ RESET ════════════ */
btnReset.addEventListener('click', () => {
  form.reset();
  clearErrors();
  // Restore defaults
  document.getElementById('so_phong_ngu').value = '3';
  document.getElementById('so_tang').value      = '4';
  document.getElementById('loai_hinh').value    = 'ngo_hem';
  document.getElementById('giay_to').value      = 'co_so';
  document.getElementById('quan').value         = 'avg';
  document.getElementById('huyen').value        = 'avg';
  document.getElementById('nam').value          = '2024';
  document.getElementById('thang').value        = '5';
  updatePreview();
  toast('Đã đặt lại form', 'info');
});

/* ════════════ LOADING ════════════ */
function setLoading(on) {
  btnPredict.disabled = on;
  btnPredict.querySelector('.btn-txt').textContent = on ? 'Đang phân tích...' : '🔮 Dự đoán ngay';
  const spin = btnPredict.querySelector('.btn-spin');
  if (on) spin.classList.remove('hidden'); else spin.classList.add('hidden');
}

/* ════════════ CHARTS ════════════ */
const CHART_OPTS = {
  plugins: {
    legend: { labels: { color: '#475569', font: { family: 'Inter', size: 12 }, boxWidth: 10, padding: 14 } },
    tooltip: { backgroundColor: 'rgba(255,255,255,.95)', borderColor: 'rgba(0,0,0,.1)', borderWidth: 1,
                titleColor: '#0f172a', bodyColor: '#475569', padding: 11, cornerRadius: 10 }
  }
};

function initCharts() {
  chartHist = new Chart(document.getElementById('chart-history').getContext('2d'), {
    type: 'line',
    data: { labels: [], datasets: [{ label: 'Giá dự đoán (triệu/m²)', data: [],
      borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,.1)', borderWidth: 2.5,
      pointBackgroundColor: '#3b82f6', pointRadius: 5, pointHoverRadius: 8, fill: true, tension: 0.4 }] },
    options: { responsive: true, maintainAspectRatio: false,
      animation: { duration: 550, easing: 'easeInOutQuart' },
      scales: {
        x: { ticks: { color: '#64748b', font: { size: 11 } }, grid: { color: 'rgba(0,0,0,.05)' } },
        y: { ticks: { color: '#64748b', font: { size: 11 }, callback: v => v.toFixed(0) + 'tr' },
             grid: { color: 'rgba(0,0,0,.05)' }, beginAtZero: false }
      }, ...CHART_OPTS }
  });

  chartCat = new Chart(document.getElementById('chart-cat').getContext('2d'), {
    type: 'doughnut',
    data: { labels: ['Giá cao', 'Giá thấp'],
      datasets: [{ data: [0, 0],
        backgroundColor: ['rgba(245,158,11,.8)', 'rgba(16,185,129,.8)'],
        borderColor: ['#f59e0b', '#10b981'], borderWidth: 2, hoverOffset: 8 }] },
    options: { responsive: true, maintainAspectRatio: false, cutout: '68%',
      animation: { duration: 650, easing: 'easeInOutBack' }, ...CHART_OPTS }
  });
}

function updateCharts() {
  if (chartHist) {
    chartHist.data.labels = history.map(h => h.label);
    chartHist.data.datasets[0].data = history.map(h => h.price);
    chartHist.update();
  }
  if (chartCat) {
    chartCat.data.datasets[0].data = [catCount.high, catCount.low];
    chartCat.update();
  }
}

function updateCatCounts() {
  document.getElementById('cnt-high').textContent = catCount.high;
  document.getElementById('cnt-low').textContent  = catCount.low;
}

btnClear?.addEventListener('click', () => {
  history = []; catCount = { high: 0, low: 0 };
  updateCharts(); updateCatCounts();
  toast('Đã xoá lịch sử', 'info');
});

/* ════════════ TOAST ════════════ */
function toast(msg, type = 'info', ms = 3500) {
  const ico = { ok: '✅', fail: '❌', info: 'ℹ️' };
  const wrap = document.getElementById('toast-wrap');
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `<span>${ico[type]||'ℹ️'}</span><span>${msg}</span>`;
  wrap.appendChild(el);
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 240); }, ms);
}

/* ════════════ BACK TO TOP ════════════ */
window.addEventListener('scroll', () => {
  backTop.classList.toggle('hidden', window.scrollY < 400);
}, { passive: true });
backTop?.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));

/* ════════════ INIT ════════════ */
document.addEventListener('DOMContentLoaded', () => {
  initCharts();
  checkHealth();
  setInterval(checkHealth, 30_000);
  updatePreview();

  // Animated demo price in hero
  const demoEl  = document.getElementById('demo-price');
  const demoTag = document.getElementById('demo-tag');
  const demos = [
    { price: 143.07, label: 'Giá cao · Cầu Giấy',  tag: 'high-tag' },
    { price: 87.33,  label: 'Giá cao · Đống Đa',   tag: 'high-tag' },
    { price: 62.99,  label: 'Giá thấp · Đông Anh', tag: 'low-tag'  },
    { price: 104.18, label: 'Giá cao · Ba Đình',   tag: 'high-tag' },
  ];
  let demoIdx = 0;
  function animateDemoPrice(target, tag, label) {
    if (!demoEl) return;
    let val = 0;
    const step = () => {
      val = Math.min(val + target / 35, target);
      demoEl.textContent = val.toFixed(2);
      if (val < target) requestAnimationFrame(step);
    };
    step();
    if (demoTag) {
      demoTag.className = `house-tag ${tag}`;
      demoTag.textContent = label;
    }
  }
  animateDemoPrice(demos[0].price, demos[0].tag, demos[0].label);
  setInterval(() => {
    demoIdx = (demoIdx + 1) % demos.length;
    animateDemoPrice(demos[demoIdx].price, demos[demoIdx].tag, demos[demoIdx].label);
  }, 3500);
});
