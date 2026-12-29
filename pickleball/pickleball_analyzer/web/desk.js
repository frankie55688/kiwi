'use strict'
const $ = s => document.querySelector(s), el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e }
const NAME = { serve: '發球隊', second: '第二拍落點', third: '第三拍球種', fourth: '第四拍', fifth: '第五拍球種', net: '第幾拍到網前', total: '總拍數', winner: '得分隊' }
const post = async (url, body, head = {}) => { const r = await fetch(url, { method: 'POST', headers: { 'X-App': 'pickle.replay', ...head }, body }), d = await r.json(); if (!r.ok) throw Error(d.error); return d }
const ask = (url, d) => post(url, JSON.stringify(d || {}))
let all = [], picked = new Set(JSON.parse(localStorage.getItem('test') || '[]'))
const mmss = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0')

const said = {}  // 哪一場正在放影片進來 → [說什麼, 是不是錯誤, 還在放]
let drawn = ''
const show = () => {  // 有變才重畫；選檔的視窗開著的時候不動
  const now = JSON.stringify([all, said]); if (now === drawn || document.activeElement?.matches('#list input[type=file]')) return
  drawn = now; $('#list').replaceChildren(...all.map(card))
}

async function load() {
  try { all = (await (await fetch('/api/matches')).json()).matches } catch { return }
  $('#box').hidden = $('#trust').hidden = !all.length
  show()
  const now = all.map(m => m.id + m.title).join(); if ($('#pick').dataset.k !== now) {
    $('#pick').dataset.k = now; $('#pick').replaceChildren(...all.map(m => { const l = el('label', 'sw'), i = el('input'); i.type = 'checkbox'; i.checked = picked.has(m.id); i.onchange = () => { i.checked ? picked.add(m.id) : picked.delete(m.id); localStorage.setItem('test', JSON.stringify([...picked])) }; l.append(i, m.title || m.source); l.style.margin = '6px 0'; return l }))
  }
}
function card(m) {
  const d = el('div', 'match'), left = el('div'), act = el('div', 'act'), busy = m.state === 'running' || m.state === 'queued'
  left.append(el('h3', '', m.title || m.source))
  const p = el('p', m.state === 'error' ? 'bad' : '', m.state === 'error' ? m.message : m.state === 'stopped' ? m.message : m.state === 'queued' ? '排隊等分析' : busy ? `${m.stage_name || '準備中'}${m.of ? `：${m.done} / ${m.of} 分` : `：${Math.round(100 * m.progress)}%`}${m.rallies ? '，已經可以開始確認' : ''}` : `分析好了，${mmss(m.length)}，${m.rallies} 分`)
  const s = said[m.id]; if (s && (s[2] || (s[1] && !busy && m.state !== 'done'))) { p.textContent = s[0]; p.className = s[1] ? 'bad' : '' }
  left.append(p); if (m.rallies) left.append(el('p', '', `已看 ${m.seen} / ${m.rallies} 分${m.sample ? `　信度抽樣標完 ${m.sample.done} / ${m.sample.n} 分` : ''}`))
  for (const x of m.note) left.append(el('p', 'warn', x))
  if (m.outdated) left.append(el('p', 'warn', '這一場是用舊版程式算的。要和其他場放在一起比，請按「重新分析」，讓每一場都用同一版。'))
  if (m.rallies) { const l = el('label', 'sw small'), i = el('input'); i.type = 'checkbox'; i.checked = m.tuned; i.onchange = () => ask(`/api/m/${m.id}/tuned`, { on: i.checked }).then(load); l.append(i, '拿來調整程式的（不算準確率）'); left.append(l) }
  const b = (t, fn, cls) => { const e = el('button', cls || '', t); e.onclick = fn; return e }
  if (s && s[2]) { d.append(left); return d }
  if (busy) act.append(b('暫停', () => ask(`/api/m/${m.id}/stop`).then(load))); else if (m.state !== 'done') act.append(b(m.state === 'error' ? '再試一次' : '繼續', () => ask(`/api/m/${m.id}/start`).then(load)))
  if (m.outdated) act.append(b('重新分析', () => again(m)))
  if (m.waiting) { const l = el('label', 'btn', '我有影片檔'), i = el('input'); i.type = 'file'; i.accept = 'video/*,.mkv,.ts'; i.onchange = () => { i.blur(); send(i, `/api/m/${m.id}/video`, (t, bad, going) => { said[m.id] = [t, bad, going]; show() }) }; i.oncancel = () => i.blur(); l.append(i); act.append(l) }
  act.append(b('刪除', () => sure(m), 'quiet'))
  if (m.state === 'done' || (m.rallies && m.file)) { const a = el('a', 'main', m.seen ? '繼續標記' : '開始標記'); a.href = `/m/${m.id}/`; act.append(a)
    if (m.fresh && !m.tuned && !m.sample) a.onclick = e => { e.preventDefault(); dialog(`「${m.title || m.source}」要拿來做信度嗎？`, ['看過軟體答案的分，就不能拿來做信度了。', '要做信度的話先不要打開：等要一起比的幾場都分析好，在下面的「信度」抽樣，再打開來標。'], '先去抽樣', '不做信度，直接打開', () => { location.href = a.href }, () => $('#trust').scrollIntoView({ behavior: 'smooth' })) }
  }
  d.append(left, act); if (busy) { const pb = el('div', 'pb'), i = el('i'); i.style.width = 100 * (m.of ? m.done / m.of : m.progress) + '%'; pb.append(i); d.append(pb) }
  return d
}
function dialog(title, texts, no, yes, fn, back) {
  const d = $('#dlg'), f = el('form'), n = el('button', '', no), y = el('button', 'main', yes); f.method = 'dialog'; f.append(n, y); f.style.gap = '10px'
  y.onclick = fn; n.onclick = back || null; d.replaceChildren(el('h2', '', title), ...texts.map(t => el('p', '', t)), f); d.showModal()
}
const sure = m => dialog(`刪除「${m.title}」？`, ['影片和標記會搬到標記工具資料夾裡的「已刪除」，沒有真的消失，需要時可以搬回來。'], '不要刪', '刪除', () => ask(`/api/m/${m.id}/delete`).then(load))
const again = m => dialog(`用現在這一版重新分析「${m.title}」？`, ['可能要跑和第一次一樣久。你標過的都會留著；軟體的答案會換成新的，舊的也另外存著。', ...(m.sample && m.sample.done ? ['這一場已經標過信度、看過軟體的答案了。換了一版程式，照你的規則就不能再拿來當測試，要換沒用過的比賽。'] : [])], '先不要', '重新分析', () => ask(`/api/m/${m.id}/start`).then(load))
const tell = (e, t, bad) => { e.textContent = t; e.className = bad ? 'bad' : '' }
$('#add').onsubmit = async e => { e.preventDefault(); try { await ask('/api/matches', { source: $('#src').value }); $('#src').value = ''; tell($('#msg'), '加進去了，正在分析。'); load() } catch (x) { tell($('#msg'), x.message, true) } }
$('#file').onchange = e => send(e.target, '/api/upload', (t, bad) => tell($('#msg'), t, bad))
function send(input, url, say) {
  const f = input.files[0]; if (!f) return
  const x = new XMLHttpRequest(); x.open('POST', url); x.setRequestHeader('X-App', 'pickle.replay'); x.setRequestHeader('X-File-Name', encodeURIComponent(f.name))
  x.upload.onprogress = p => say(`正在放進來：${Math.round(100 * p.loaded / p.total)}%`, false, true)
  x.onload = () => { const ok = x.status < 300; say(ok ? '加進去了，正在分析。' : (JSON.parse(x.responseText || '{}').error || '沒有成功'), !ok); load() }
  x.onerror = () => say('中斷了，請再試一次', true); x.send(f); input.value = ''
}
$('#draw').onsubmit = async e => { e.preventDefault(); if (!picked.size) return tell($('#msg2'), '請先在上面選要抽哪幾場', true); try { const d = await ask('/api/draw', { ids: [...picked], n: +$('#n').value }); tell($('#msg2'), `從 ${d.of} 分裡抽了 ${d.n} 分（亂數種子 ${d.seed}）。` + (d.skipped ? `另外 ${d.skipped} 分你已經看過軟體的答案，沒有放進去抽。` : '') + '現在打開那幾場就可以開始標，軟體的答案會先藏起來。'); load() } catch (x) { tell($('#msg2'), x.message, true) } }

// ---------------------------------------------------------------- 一致性報告
const FEW = 60  // 少於這麼多分，kappa 晃得太厲害，不能用來決定
const pct = v => v == null ? '—' : Math.round(100 * v) + '%', dec = v => v == null ? '—' : v.toFixed(2)
function summary(rep, teams) {
  const t = el('table'), h = el('tr'), len = q => Array.isArray(q) ? q.length : q
  for (const x of ['欄位', '幾分', '一致', 'kappa', '無法判斷', '只看有判斷的：一致', 'kappa']) h.append(el('th', '', x)); t.append(h)
  for (const [f, q] of Object.entries(rep.fields)) { const r = el('tr'); for (const x of [NAME[f], q.n, pct(q.agree), dec(q.kappa), pct(q.unsure), pct(q.judged.agree), dec(q.judged.kappa)]) r.append(el('td', x === NAME[f] ? '' : 'num', x)); if (q.kappa != null && q.n >= FEW) r.children[3].classList.add(q.kappa >= .8 ? 'hit' : 'miss'); t.append(r) }
  const box = el('div', 'scroll'); box.append(t); const few = Object.values(rep.fields).some(q => q.n < FEW)
  const d = rep.fields.total && rep.fields.total.diff
  return [el('p', '', `人標 ${len(rep.rallies.truth)} 分，軟體切出 ${len(rep.rallies.auto)} 分；漏掉 ${len(rep.rallies.missed)} 分，多切 ${len(rep.rallies.extra)} 分。` + (rep.rallies.outside ? `標記表另外有 ${rep.rallies.outside} 分不在這段影片裡，沒有比。` : '') + (d ? `總拍數平均差 ${d.mean > 0 ? '+' : ''}${d.mean.toFixed(2)} 拍，不看正負平均差 ${d.abs.toFixed(2)} 拍，差 1 拍以內 ${pct(d.within1)}。` : '')), ...(few ? [el('p', 'warn', `不到 ${FEW} 分的欄位沒有上顏色：太少，數字會晃得很厲害，還不能用來決定。`)] : []), box,
    ...Object.entries(rep.fields).filter(([, q]) => q.table).map(([f, q]) => {
      const e = el('details'), m = el('table'), top = el('tr'); e.append(el('summary', '', NAME[f] + '　混淆矩陣（直的是人，橫的是軟體）')); top.append(el('th', '', '')); const word = l => (f === 'serve' || f === 'winner') && teams[l] || l; q.table.labels.forEach(l => top.append(el('th', '', word(l)))); m.append(top)
      for (const a of q.table.labels) { const r = el('tr'); r.append(el('td', '', word(a))); for (const b of q.table.labels) { const n = q.table.rows[a][b]; r.append(el('td', 'num ' + (n ? a === b ? 'hit' : 'miss' : ''), n || '')) } m.append(r) } e.append(m); return e
    })]
}
function part(title, why, d) {
  return [el('h3', '', title), ...(why ? [el('p', '', why)] : []), el('h4', '', '和你隱藏答案時標的比'), ...(d.peeked ? [el('p', 'warn', `有 ${d.peeked} 分，標之前就在畫面上看過軟體的答案，不能算信度，沒有放進來。`)] : []), ...(d.blind ? summary(d.blind, d.teams) : [el('p', '', '還沒有標完的抽樣。')]), el('h4', '', '和舊標記表比'), ...(d.old ? summary(d.old, d.teams) : [el('p', '', '還沒有放舊標記表。')])]
}
$('#rep').onclick = async () => {
  const d = await (await fetch('/api/report?' + [...picked].join())).json(), box = $('#report'); box.hidden = false
  const up = d.matches.map(m => { const l = el('div', 'add'), f = el('label', '', `${m.title}：放舊標記表（Excel）`), i = el('input'), w = el('input'), why = el('p'); w.type = 'text'; w.placeholder = '場次編號，例如 S1（只有一場就空著）'; i.type = 'file'; i.accept = '.xlsx'; i.onchange = async () => { if (!i.files[0]) return; try { await post(`/api/m/${m.id}/old?${encodeURIComponent(w.value.trim())}`, i.files[0]); $('#rep').click() } catch (x) { tell(why, x.message, true); i.value = '' } }; f.append(i); l.append(w, f, why); return l }) // 錯在哪裡寫在選檔案的旁邊；清掉才能再選同一個檔
  const of = on => d.matches.filter(m => m.tuned === on).map(m => m.title).join('、')
  box.replaceChildren(el('h2', '', '一致性報告'), el('p', '', 'kappa 達到 .80 的欄位（綠色），軟體先填、你確認；沒達到的（紅色），到標記畫面的「設定」關掉，由你自己標。「無法判斷」算不一致，漏掉的分另外列。'),
    ...(d.mixed ? [el('p', 'warn', '這幾場不是用同一版程式和模型算的，合起來的數字不能用。請先在上面按「重新分析」，讓每一場都用同一版。')] : []),
    ...d.same.map(q => el('p', '', q.map(t => `「${t}」`).join('和') + '是同一部影片，同一分不會算兩次：只用分數比較多的那一場。')),
    ...(of(false) ? part('測試的比賽：' + of(false), '', d) : []), ...(of(true) ? part('調整程式用的比賽：' + of(true), '程式就是看著這幾場調整的，數字一定偏高。只能參考，不能當成準確率。', d.tuned) : []), ...up)
  box.scrollIntoView({ behavior: 'smooth' })
}
load(); setInterval(load, 2500)
