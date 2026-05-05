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
    ngo_hem:  38.5,   // Nhà ngõ, hẻm  → giá thấp nhất
    mat_pho:  112.4,  // Nhà mặt phố    → giá cao nhất
    biet_thu: 85.2,   // Biệt thự
    lien_ke:  68.7,   // Liền kề
    khong_ro: 50.0,   // Không rõ → fallback trung bình
  },
  giay_to: {
    co_so:    54.8,   // Đã có sổ
    cho_so:   47.3,   // Đang chờ sổ
    giay_khac:42.1,   // Giấy tờ khác
    khong_ro: 50.0,   // Không rõ
  },
  quan: {
    avg:         50.0,
    hoan_kiem:  175.2,
    ba_dinh:    148.6,
    tay_ho:     130.4,
    cau_giay:   112.8,
    dong_da:    108.5,
    hai_ba_trung:95.3,
    thanh_xuan:  88.7,
    nam_tu_liem: 82.4,
    bac_tu_liem: 75.1,
    long_bien:   72.6,
    hoang_mai:   68.3,
    ha_dong:     63.9,
    gia_lam:     55.2,
    thanh_tri:   48.7,
    dong_anh:    45.3,
    soc_son:     32.1,
    me_linh:     36.4,
    hoai_duc:    52.8,
    dan_phuong:  42.6,
    quoc_oai:    38.9,
    thuong_tin:  35.4,
    thanh_oai:   33.7,
    phu_xuyen:   29.8,
    ung_hoa:     27.4,
    my_duc:      25.6,
    ba_vi:       28.3,
    phuc_tho:    31.5,
    son_tay:     40.2,
  },
  huyen: {
    avg:           50.0,
    cau_giay_q:   112.8,
    dong_da_q:    108.5,
    tay_ho_q:     130.4,
    ha_dong_q:     63.9,
    thanh_xuan_q:  88.7,
    hoang_mai_q:   68.3,
    long_bien_q:   72.6,
    dong_anh_h:    45.3,
    gia_lam_h:     55.2,
    thanh_tri_h:   48.7,
  },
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
  const dt = document.getElementById('dien_tich').value;
  const pn = document.getElementById('so_phong_ngu').value;
  const st = document.getElementById('so_tang').value;
  const qt = document.getElementById('quan').options[document.getElementById('quan').selectedIndex]?.text;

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

  // confidence (based on how typical the input is)
  const conf = Math.min(95, 55 + (1 - Math.abs(proba - 0.5) * 2) * 40);
  document.getElementById('conf-fill').style.width = conf.toFixed(0) + '%';
  document.getElementById('conf-note').textContent = conf > 75 ? 'Cao' : conf > 55 ? 'Trung bình' : 'Thấp';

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
  const demoEl = document.getElementById('demo-price');
  if (demoEl) {
    let val = 0, target = 70.31;
    const step = () => { val = Math.min(val + target / 40, target);
      demoEl.textContent = val.toFixed(2);
      if (val < target) requestAnimationFrame(step); };
    setTimeout(step, 600);
  }
});
