'use strict'
const $ = s => document.querySelector(s), el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e }
const ID = location.pathname.split('/')[2], v = $('#v'), UNSURE = '無法判斷'
// 欄位的順序和標記表一樣。[名稱, 按鍵, 選項]
const F = {
  serve: ['發球隊', 'Q', ['A', 'B']], second: ['第二拍落點', 'W', ['中', '後', '無']], third: ['第三拍球種', 'E', ['吊球', '抽球', '其他', '空著']],
  fourth: ['第四拍', 'R', ['高', '低', '高擋', '低擋', '落地', '結束']], fifth: ['第五拍球種', 'T', ['吊球', '抽球', '其他', '無']],
  net: ['第幾拍到網前', 'Y', null], total: ['總拍數', 'U', null], winner: ['得分隊', 'I', ['A', 'B']]
}
const PACE = { KeyS: .5, KeyD: .75 } // 慢速鍵；同一個鍵再按一次，回到正常速度
const SHOW = { all: '全部', check: '要確認的（中、低信心或無法判斷）', left: '還沒看的', sample: '抽樣的（做信度）' }
let D = null, cur = null, act = null, undo = [], slow = 0, stopAt = null, typed = '', typedAt = 0, filter = 'all', asked = null
const R = () => D.sheet.rallies.find(r => r.id === cur)
const who = t => (D.sheet.teams[t] || {}).short || t, team = t => (D.sheet.teams[t] || {}).short || t + ' 隊' // 隊名；兩隊的名字還沒寫就是 A、B
const word = (f, v) => f === 'serve' || f === 'winner' ? who(v) : v
const mmss = t => { const m = Math.floor(t / 60), h = Math.floor(m / 60), s = (t % 60).toFixed(1).padStart(4, '0'); return (h ? h + ':' + String(m % 60).padStart(2, '0') : m) + ':' + s }

// ---------------------------------------------------------------- 和伺服器說話：一個接一個送，送不出去就留著再送
const KEEP = 'unsent ' + ID
let line = JSON.parse(localStorage.getItem(KEEP) || '[]'), busy = false
if (line.every(q => q.ops.every(o => o.do === 'place'))) line = [] // 只剩「看到哪裡了」就不用補存：可能早就存進去了，再送一次會蓋掉後來抽樣指定的那一分
const keep = () => line.length ? localStorage.setItem(KEEP, JSON.stringify(line)) : localStorage.removeItem(KEEP)
function send(ops, back) { line.push({ ops, back: !!back }); keep(); if (back) pending.push(back); flush() }
const pending = []
async function flush() {
  if (busy || !line.length) return
  busy = true
  try {
    const r = await fetch('/api/m/' + ID + '/edit', { method: 'POST', headers: { 'X-App': 'pickle.replay' }, body: JSON.stringify({ ops: line[0].ops }) }), d = await r.json()
    const back = line[0].back ? pending.shift() : null
    line.shift(); keep(); $('#lost').hidden = true
    if (r.ok) { D = d; begin(); draw(); back && back() } else say(d.error)
    busy = false; D || line.length ? flush() : load()
  } catch { busy = false; $('#lost').hidden = false; setTimeout(flush, 1500) }
}
let opened = false
function begin() { // 第一次拿到這一場的資料（可能是補存之後伺服器回的）：從上次的地方接著看
  if (opened) return
  opened = true; filter = D.sheet.place.filter || 'all'; slow = D.sheet.place.slow === true ? .5 : +D.sheet.place.slow || 0; v.src = 'video'
  const l = list(); if (l.length) go((l.find(r => r.id === D.sheet.place.id) || l[0]).id, false)
}
async function load() {
  try {
    const r = await fetch('/api/m/' + ID); if (!r.ok) return location.replace('/')
    if (busy || line.length) return flush() // 有還沒存進去的：先存，伺服器會回最新的那一份
    D = await r.json(); begin()
    if (!cur && list().length) go(list()[0].id, false)
    draw()
  } catch { $('#lost').hidden = !D }
}

// ---------------------------------------------------------------- 哪幾分
const answered = (r, f) => r.own[f] != null
const held = (r, f) => (r.held || []).includes(f)
function worst(r) { // 這一分最沒把握的那一格
  if (r.state === 'skip' || r.hidden) return ''
  let w = r.clash.length ? 'low' : ''
  for (const f in F) {
    if (answered(r, f)) continue
    const a = r.auto[f]
    if (!a || held(r, f) || a.v === UNSURE || a.c === '低') return 'low'
    if (a.c === '中') w = w || 'mid'
  }
  return w
}
const wanted = r => filter === 'check' ? worst(r) !== '' : filter === 'left' ? r.state === '' : filter === 'sample' ? !!(D.sheet.sample && D.sheet.sample.ids.includes(r.id)) : true
const list = () => D.sheet.rallies.filter(r => wanted(r) || r.id === cur)
function go(id, play = true) {
  cur = id; act = null; typed = ''; $('#toast').hidden = true // 上一分的提示不要留到這一分
  const r = R(); asked = r.state === 'done' ? id : null; send([{ do: 'place', place: { id, filter, slow } }])
  draw(); start(play)
}
function step(d) {
  const l = list(), i = l.findIndex(r => r.id === cur), n = l[i + d]
  if (n) go(n.id); else say(d > 0 ? (filter === 'all' ? '這是最後一分' : '「' + SHOW[filter].split('（')[0] + '」都看完了') : '這是第一分')
}

// ---------------------------------------------------------------- 影片
const fps = () => D.match.fps || 30
const span = r => r.play && r.own.start == null && !(r.mine.start != null || r.mine.end != null) ? r.play : [Math.max(0, r.final.start - 1.2), r.final.end + 1]
function start(play = true) { const r = R(); if (!r) return; stopAt = span(r)[1]; v.playbackRate = slow || 1; v.currentTime = span(r)[0]; play ? v.play().catch(() => {}) : v.pause() }
function toggle() { if (v.paused) { const r = R(); if (r && stopAt != null && v.currentTime >= stopAt - .05) return start(); v.play().catch(() => {}) } else v.pause() }
function nudge(d) { v.pause(); v.currentTime = Math.max(0, (Math.round(v.currentTime * fps() - .5) + d + .5) / fps()) }
function jump(n) {
  const r = R(); if (!r) return
  const s = n === 'last' ? r.shots[r.shots.length - 1] : r.shots.find(s => s.n === n)
  if (!s) return say(r.looked ? `軟體沒有找到第 ${n} 拍` : '這一分還沒有細看完，不能跳到第幾拍')
  stopAt = Math.max(span(r)[1], s.t + 1); v.playbackRate = slow || 1
  const now = performance.now(), again = jump.k === r.id + n && now - jump.at < 4000 // 再按一次：停在碰到球的那一格
  jump.k = again ? '' : r.id + n; jump.at = now
  if (again) { v.pause(); v.currentTime = (Math.floor(s.t * fps()) + .5) / fps(); return say(`停在第 ${s.n} 拍碰到球的那一刻，前後可能差一兩格，用 ← → 調整`) }
  v.currentTime = Math.max(0, s.t - .7); v.play().catch(() => {})
}
const bar = $('#bar')
let edge = [0, 1]
function ruler() {
  const r = R(); bar.replaceChildren(); if (!r) return
  const [a, b] = span(r); edge = [Math.min(a, r.final.start) - .3, Math.max(b, r.final.end) + .3]
  const x = t => 100 * (t - edge[0]) / (edge[1] - edge[0]) + '%', i = el('i', 'in'); i.style.left = x(r.final.start); i.style.width = 100 * (r.final.end - r.final.start) / (edge[1] - edge[0]) + '%'; bar.append(i)
  if (!r.hidden) for (const s of r.shots) { const t = el('div', 'tick ' + (s.team || '')); t.style.left = x(s.t); t.append(el('b', '', s.n)); bar.append(t) }
  const n = el('div', 'now'); bar.append(n)
}
function tick() {
  const r = D && R(), t = v.currentTime
  if (r) {
    const n = bar.lastChild; if (n) n.style.left = Math.min(100, Math.max(0, 100 * (t - edge[0]) / (edge[1] - edge[0]))) + '%'
    const c = $('#clock'); if (c) c.textContent = mmss(t)
    if (!v.paused && stopAt != null && t >= stopAt) { v.pause(); v.currentTime = stopAt }
    const s = r.hidden ? null : [...r.shots].reverse().find(s => s.t <= t + .02), box = $('#shot')
    box.hidden = !s || t - s.t > 1.6
    const k = s && r.id + s.n + (s.team ? team(s.team) : '')
    if (s && !box.hidden && box.dataset.k !== k) { box.dataset.k = k; box.replaceChildren(`第 ${s.n} 拍`, ...(s.team ? [el('i', s.team, team(s.team))] : [])) }
  }
  requestAnimationFrame(tick)
}
for (const e of ['play', 'pause']) v.addEventListener(e, () => { $('#play span').textContent = v.paused ? '播放' : '暫停' })
v.addEventListener('click', toggle)
v.addEventListener('error', () => { const w = $('#wait'); w.hidden = false; w.textContent = D && !D.match.file ? '影片還在下載' : '這個瀏覽器放不出這支影片。請用 Chrome 或 Edge 打開；還是不行的話，影片檔可能要先轉成 mp4（H.264）。' })
v.addEventListener('loadeddata', () => { $('#wait').hidden = true })
let drag = false
const seek = e => { const b = bar.getBoundingClientRect(), t = edge[0] + (edge[1] - edge[0]) * Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)); if (t > stopAt) stopAt = edge[1]; v.currentTime = Math.max(0, t) }
bar.addEventListener('pointerdown', e => { drag = true; bar.setPointerCapture(e.pointerId); v.pause(); seek(e) })
bar.addEventListener('pointermove', e => drag && seek(e))
bar.addEventListener('pointerup', () => { drag = false })

// ---------------------------------------------------------------- 改答案
const options = (f, r) => {
  if (f !== 'net') return F[f][2]
  const top = Math.max(13, typeof r.final.total === 'number' ? r.final.total : 0, typeof r.final.net === 'number' ? r.final.net : 0), o = []
  for (let k = 5; k <= Math.min(top, 41); k += 2) o.push(k)
  return [...(r.hidden || o.length < 8 ? o.filter(k => k <= Math.max(13, r.own.net || 0)) : o.filter(k => k <= 13 || k === r.final.net)), '沒到', '無']
}
const HINT = { net: { 5: '5', 7: '7', 9: '9', 11: '1', 13: '3', 沒到: '2', 無: '4' } }
const hint = (f, o, i) => o === UNSURE ? '0' : HINT[f] ? HINT[f][o] || '' : String(i + 1)
function put(f, value) {
  const r = R(); if (!r) return
  const into = r.hidden ? 'blind' : 'mine', old = r[into][f]
  if (old === value) return
  undo.push([{ do: 'set', id: r.id, field: f, value: old == null ? null : old }]); undo = undo.slice(-200); asked = null
  send([{ do: 'set', id: r.id, field: f, value }])
}
function cycle(f, d) {
  const r = R(); if (f === 'total') return
  const o = [...options(f, r), UNSURE], i = o.indexOf(r.final[f]); put(f, o[(i + d + o.length) % o.length] ?? o[0])
}
function number(d) { // 總拍數：直接打數字
  const now = performance.now(); typed = now - typedAt < 1500 ? typed + d : d; typedAt = now
  const n = +typed; if (n >= 1 && n <= 200) { clearTimeout(number.t); const o = $('.row[data-f=total] output'); o.textContent = n; o.className = 'on'; number.n = n; number.t = setTimeout(number.end, 900) }
}
number.end = () => { clearTimeout(number.t); if (number.n) { put('total', number.n); number.n = 0 } }
function bump(d) { const r = R(), k = typeof r.final.total === 'number' ? r.final.total + d : r.shots.length && !r.hidden ? r.shots.length : 1; if (k >= 1) put('total', k) }
function edgeTo(f) { const r = R(), t = Math.round(v.currentTime * 100) / 100; if (f === 'start' ? t >= r.final.end : t <= r.final.start) return say('結束時間要比開始時間晚'); undo.push([{ do: 'set', id: r.id, field: f, value: r.mine[f] ?? null }]); send([{ do: 'set', id: r.id, field: f, value: t }]); say((f === 'start' ? '開始' : '結束') + '時間改成 ' + mmss(t)) }
function skip() { const r = R(); undo.push([{ do: 'state', id: r.id, state: r.state }]); send([{ do: 'state', id: r.id, state: r.state === 'skip' ? '' : 'skip' }]); say(r.state === 'skip' ? '算一分' : '這不是一分，不會算進去。再按一次 Delete 可以改回來') }
function newGame() { const r = R(), on = !(r.new_game ?? (r.auto.new_game || {}).v ?? false); undo.push([{ do: 'game', id: r.id, on: !on }]); send([{ do: 'game', id: r.id, on }]); say(on ? '從這一分開始是新的一局' : '這一分和前一分是同一局') }
function add() {
  const t = Math.round(v.currentTime * 100) / 100, id = 'm' + Math.round(t * 1000)
  send([{ do: 'add', id, start: t, end: Math.round((t + 8) * 100) / 100 }], () => { go(id, false); say('多了一分。播到球死的時候按 ] 設定結束時間') })
}
function back() { const o = undo.pop(); if (!o) return say('沒有可以復原的了'); const id = o[0].id; send(o, () => { if (id && id !== cur) go(id, false); say('復原了') }) }
function done() {
  number.end()
  const r = R(); if (!r) return
  if (r.hidden) {
    const miss = Object.keys(F).filter(f => r.own[f] == null)
    if (miss.length) { act = miss[0]; draw(); return say(`還有 ${miss.length} 格沒填：${miss.map(f => F[f][0]).join('、')}。看不出來就選「無法判斷」`) }
  }
  if (r.clash.length && asked !== r.id) { asked = r.id; return say(`${r.clash[0]}。沒有標錯的話，再按一次 Enter ${r.hidden ? '就鎖住' : '到下一分'}`) } // 按錯鍵的時候，不會一下子就跳過去
  if (r.hidden) {
    return send([{ do: 'state', id: r.id, state: 'done' }], () => say('標完了，這一分的答案已經鎖住。現在顯示軟體的答案，再按一次 Enter 到下一分'))
  }
  const l = list(), i = l.findIndex(q => q.id === cur), next = l[i + 1]
  if (r.state === '') { undo.push([{ do: 'state', id: r.id, state: '' }]); send([{ do: 'state', id: r.id, state: 'done' }]) }
  if (!next && filter === 'sample') { const n = D.sheet.rallies.filter(q => wanted(q) && !q.locked).length; return say(n ? `這是抽樣的最後一分，前面還有 ${n} 分沒標完` : '抽樣的都標完了。要確認其他的分：上面改選「全部」，再關掉「隱藏軟體答案」') }
  next ? go(next.id) : say(filter === 'all' ? '這是最後一分，全部看完了' : '「' + SHOW[filter].split('（')[0] + '」都看完了')
}

// ---------------------------------------------------------------- 畫面
let toastT; function say(t) { const e = $('#toast'); e.textContent = t; e.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => { e.hidden = true }, 1800 + 60 * t.length) }
function draw() {
  if (!D) return
  const { match: m, sheet: s } = D, r = R()
  document.title = $('#title').textContent = m.title || '標記'; $('#title').title = m.title
  const n = s.rallies.filter(r => r.state !== 'skip').length, seen = s.rallies.filter(r => r.state === 'done').length
  $('#work').textContent = `已看 ${seen} / ${n} 分` + (m.state === 'running' ? `　軟體：${m.stage_name.split('（')[0]}${m.of ? ` ${m.done} / ${m.of}` : ` ${Math.round(100 * m.progress)}%`}` : m.state === 'queued' ? '　排隊等分析' : m.state === 'error' ? '　分析停下來了' : '')
  $('#work').title = m.message || m.note.join('\n')
  const sel = $('#filter'); if (document.activeElement !== sel) { sel.replaceChildren(...Object.entries(SHOW).filter(([k]) => k !== 'sample' || s.sample).map(([k, t]) => { const o = el('option', '', `${t.split('（')[0]}　${k === 'all' ? n : s.rallies.filter(r => { const f = filter; filter = k; const w = wanted(r); filter = f; return w }).length} 分`); o.value = k; return o })); sel.value = filter }
  $('#blind').checked = s.blind; for (const k in PACE) $(`[data-k=${k}]`).classList.toggle('on', slow === PACE[k])
  games(s); $('#right').style.visibility = r ? '' : 'hidden'
  if (!r) { const w = $('#wait'); w.hidden = false; w.textContent = m.state === 'error' ? m.message : m.state === 'done' ? '這支影片裡沒有找到回合。可以播放影片，在發球的時候按 N 自己加。' : '正在切出每一分，切好就會出現在這裡'; if (m.state === 'done') w.hidden = true; return }
  const [g, k] = r.n || [0, 0]
  $('#which').textContent = r.state === 'skip' ? '這不是一分' : `第 ${g} 局　第 ${k} 回合`
  const pts = el('span', 'board num'); if (r.score) pts.append(el('b', 'A', team('A')), el('b', '', r.score[0]), el('b', 'B', team('B')), el('b', '', r.score[1])) // 上下兩排，和轉播的計分板一樣
  $('#pts').replaceChildren(...(r.score ? ['打完', pts] : []))
  const fact = (k, t) => { const s = el('span', '', k); s.append(el('b', '', t)); return s }
  $('#auto').replaceChildren('自動算：', fact('結束　', r.ending ? `第 ${r.ending[0]} 拍，${team(r.ending[1])}` : '—'), fact('第三拍效果　', r.effect || '—'))
  const st = $('#state'); st.textContent = r.state === 'done' ? (r.locked ? '標完、已鎖住' : '看過了') : r.state === 'skip' ? '不算' : '還沒看'; st.className = r.state
  $('#hid').hidden = !r.hidden && !(r.locked && s.blind); $('#hid').textContent = r.hidden ? '軟體的答案藏起來了。先標完每一格，再按 Enter 看軟體的答案。' : '虛線框是軟體的答案。你原本的答案已經鎖住，之後再改的會另外記。'
  $('#clash').hidden = !r.clash.length; $('#clash').textContent = r.clash.join('。')
  rows(r); jumps(r); ruler(); times(r)
  $('#ok span').textContent = r.hidden ? '標完，看軟體的答案' : r.state === 'done' ? '下一分' : '確認，下一分'
}
function rows(r) {
  const box = $('#rows'), at = box.scrollTop, note = $('#note'), typing = note && document.activeElement === note
  const out = Object.entries(F).map(([f, [name, key]]) => {
    const row = el('div', 'row' + (act === f ? ' act' : '')), b = el('button', '', ''), chips = el('div', 'chips'), a = r.auto[f], hold = held(r, f), val = hold ? null : r.final[f]
    row.dataset.f = f; b.type = 'button'; b.append(el('kbd', '', key), name); b.onclick = () => { act = act === f ? null : f; draw() }
    const soft = r.locked && a && !hold ? a.v : undefined, chip = (o, i) => { const c = el('button', (o === val ? 'on ' : '') + (o === UNSURE ? 'un ' : '') + (o === soft ? 'soft' : '')); c.type = 'button'; c.append(el('i', '', hint(f, o, i)), String(word(f, o))); if (word(f, o) !== o) c.classList.add('num'); c.setAttribute('aria-pressed', o === val); c.onclick = () => { put(f, o); act = null }; return c }
    if (f === 'total') {
      const m = el('button', 'step', '−'), p = el('button', 'step', '＋'), o = el('output', typeof val === 'number' ? 'on' : 'no', typeof val === 'number' ? val : '？'); m.type = p.type = 'button'; m.onclick = () => bump(-1); p.onclick = () => bump(1)
      chips.append(m, o, p, chip(UNSURE, 9))
      if (typeof soft === 'number') chips.append(el('span', 'say', `軟體：${soft}`))
    } else chips.append(...options(f, r).map(chip), chip(UNSURE, 9))
    const s = el('div', 'say'), own = r.mine[f] ?? r.blind[f], tag = (t, c) => b.append(el('small', c || '', t))
    if (r.locked && a && r.own[f] != null && a.v !== (r.blind[f] ?? r.own[f])) row.classList.add('diff')
    if (!r.hidden) {
      if (r.mine[f] != null || (own != null && !r.locked)) { tag('你改的'); s.append(a ? `軟體：${word(f, a.v)}（信心${a.c}）` : '') }
      else if (r.own[f] != null && own == null) { tag('照總拍數'); s.append(a && a.v !== r.own[f] ? `軟體：${word(f, a.v)}` : '') }
      else if (hold) tag('由你自己標')
      else if (a && (r.kept || {})[f] != null && r.kept[f] !== a.v) { tag('你確認過'); s.append(`你確認之後，軟體重算的答案變成 ${word(f, a.v)}（信心${a.c}）`) }
      else if (a) { if (!r.locked) r.looked || D.match.state !== 'running' || f === 'serve' || f === 'winner' ? tag('信心 ' + a.c, a.c) : tag('還在算'); s.append(a.why || '') }
      else tag(r.looked || D.match.state === 'done' ? '請自己標' : '還沒分析到')
    }
    const body = el('div', 'body'); body.append(chips); if (f === 'serve') body.append(...pair(val)); if (s.textContent) body.append(s)
    row.append(b, body); return row
  })
  const nr = el('div', 'row'), nb = el('button'), ni = typing ? note : el('input'); nb.type = 'button'; nb.append(el('kbd', '', 'O'), '備註'); nb.onclick = () => ni.focus()
  if (!typing) { ni.id = 'note'; ni.type = 'text'; ni.maxLength = 500; ni.value = r.final.note || ''; ni.placeholder = '重播遮住、切鏡頭、看不清楚…'; const id = r.id; ni.onchange = () => { const q = D.sheet.rallies.find(q => q.id === id); undo.push([{ do: 'set', id, field: 'note', value: q.mine.note ?? null }]); send([{ do: 'set', id, field: 'note', value: ni.value.trim() }]) } }
  nr.append(nb, ni); out.push(nr)
  if (typing && note.isConnected) { [...box.children].slice(0, -1).forEach((c, i) => c.replaceWith(out[i])) } else box.replaceChildren(...out)
  box.scrollTop = at
}
function pair(t) { // 發球隊後面：發球的是哪一對，寫全名
  const q = D.sheet.teams[t]
  if (who('A') === 'A') { const b = el('button', 'pair', '寫上兩隊的名字'); b.type = 'button'; b.onclick = () => $('#more').click(); return [b] }
  return q && q.name !== q.short ? [el('div', 'pair ' + t, '發球：' + q.name)] : []
}
function near() { const c = $('.cell.now'); if (c && near.k !== cur) { near.k = cur; c.scrollIntoView({ block: 'nearest' }) } }
function jumps(r) {
  $('#jump').replaceChildren(...[1, 2, 3, 4, 5, 'last'].map(n => {
    const b = el('button'), s = n === 'last' ? r.shots[r.shots.length - 1] : r.shots.find(s => s.n === n); b.type = 'button'
    b.append(el('kbd', '', n === 'last' ? 6 : n), n === 'last' ? '最後一拍' : `第 ${n} 拍`); b.onclick = () => jump(n); b.disabled = !s || (n === 'last' && r.hidden); return b
  }))
}
function times(r) {
  const t = $('#times'), clock = $('#clock') || Object.assign(el('span', 'num'), { id: 'clock' }), b = (k, text, fn) => { const e = el('button'); e.type = 'button'; e.append(el('kbd', '', k), text); e.onclick = fn; return e }
  t.replaceChildren('現在', clock, '開始', el('span', 'num', mmss(r.final.start)), b('[', '設成現在', () => edgeTo('start')), '結束', el('span', 'num', mmss(r.final.end)), b(']', '設成現在', () => edgeTo('end')))
}
function games(s) {
  const g = new Map(); let last = 1
  for (const r of s.rallies) { if (r.n) last = r.n[0]; g.has(last) || g.set(last, []); g.get(last).push(r) }
  $('#games').replaceChildren(...[...g].map(([k, rs]) => { const row = el('div', 'game'), d = el('div'); row.append(el('span', '', `第 ${k} 局`), d); for (const r of rs) { const c = el('button', `cell ${r.state === 'done' ? 'seen' : r.state} ${r.state === 'done' && !r.clash.length ? '' : worst(r)} ${r.id === cur ? 'now' : ''} ${wanted(r) ? '' : 'off'}`, r.n ? r.n[1] : '×'); c.type = 'button'; c.title = mmss(r.final.start); c.onclick = () => go(r.id); d.append(c) } return row }))
  near()
}

// ---------------------------------------------------------------- 視窗
function dialog(...kids) { const d = $('#dlg'), f = el('form'), b = el('button', 'main', '關閉'); f.method = 'dialog'; f.append(b); d.replaceChildren(...kids, f); d.showModal(); v.pause() }
$('#help').onclick = () => {
  const dl = el('dl'), rows = [['空白', '播放、暫停'], ['0', '從頭重播這一分'], ['1 2 3 4 5', '跳到第幾拍，從前面一點開始播；再按一次，停在碰到球的那一格'], ['6', '跳到最後一拍'], ['S', '0.5 倍速；再按一次，回到正常速度'], ['D', '0.75 倍速；再按一次，回到正常速度'], ['← →', '退一格、進一格（按住 Shift 是 1 秒）'], ['Enter', '確認，到下一分'], ['⌫', '回上一分'],
    ['Q W E R T Y U I', '選一個欄位；再按數字選答案。同一個鍵再按一次，換下一個答案'], ['＋ －', '總拍數加一、減一'], ['O', '寫備註'], ['[ ]', '把開始、結束時間設成現在這一刻'], ['Delete', '這不是一分（重播、熱身）；再按一次改回來'], ['N', '軟體漏掉一分：停在發球的那一刻按'], ['G', '從這一分開始是新的一局'], ['Ctrl Z', '復原']]
  for (const [k, t] of rows) { const dt = el('dt'); dt.append(...k.split(' ').map(x => el('kbd', '', x))); dl.append(dt, el('dd', '', t)) }
  dialog(el('h2', '', '按鍵說明'), dl)
}
$('#more').onclick = () => {
  const s = D.sheet, t = el('div'), names = el('dl')
  for (const k of ['A', 'B']) { const i = el('input'); i.type = 'text'; i.maxLength = 80; i.value = (s.teams[k] || {}).name || ''; i.placeholder = 'Alex Rivera / Sam Okafor'; i.onchange = () => send([{ do: 'team', team: k, name: i.value.trim() }]); const q = el('label', '', (s.teams[k] || {}).where || k + ' 隊'), dt = el('dt'), dd = el('dd'); i.id = 'team' + k; q.htmlFor = i.id; dt.append(q); dd.append(i); names.append(dt, dd) }
  for (const f in F) { const l = el('label', 'sw'), i = el('input'); i.type = 'checkbox'; i.checked = s.fill[f] !== false; i.onchange = () => send([{ do: 'fill', field: f, on: i.checked }]); l.append(i, F[f][0]); l.style.margin = '7px 0'; t.append(l) }
  dialog(el('h2', '', '設定'), el('h3', '', '兩隊的名字'), el('p', '', '寫兩位球員的英文全名，中間用 / 隔開。兩隊都寫好，畫面和 Excel 就會用名字，不用 A、B。'), names, el('h3', '', '哪些欄位讓軟體先填'), el('p', '', '信度沒有達到 .80 的欄位，關掉就由你自己標，軟體只負責跳到那一拍。'), t, ...(D.match.note.length ? [el('h3', '', '軟體的提醒'), ...D.match.note.map(n => el('p', '', n))] : []))
}
$('#filter').onchange = e => {
  filter = e.target.value; e.target.blur()
  const pick = () => { const l = list().filter(wanted); if (l.length && !l.some(r => r.id === cur)) go(l[0].id); else { send([{ do: 'place', place: { id: cur, filter, slow } }]); draw(); if (!l.length) say('沒有這樣的分') } }
  filter === 'sample' ? send([{ do: 'blind', on: true }], () => { pick(); say('做信度的分，軟體的答案先藏起來') }) : pick() // 先藏好再換過去，才不會先閃出來。已經藏著也再說一次：剛按了「不隱藏」、還沒回覆的時候，這裡看到的是舊的
}
$('#blind').onchange = e => { const on = e.target.checked; e.target.blur(); send([{ do: 'blind', on }], () => say(on ? '軟體的答案藏起來了' : '顯示軟體的答案')) }
function keys(code, e) {
  const digit = /^(Digit|Numpad)(\d)$/.exec(code), f = Object.keys(F).find(f => code === 'Key' + F[f][1])
  if (e.ctrlKey || e.metaKey) { if (code === 'KeyZ') { back(); return true } return false }
  if (e.altKey) return false
  if (e.key === '?') { $('#help').click(); return true }
  if (digit && act) {
    const n = digit[2]
    if (act === 'total' && (n !== '0' || typed)) { number(n); return true }
    const o = [...(act === 'total' ? [] : options(act, R())), UNSURE], i = o.findIndex((x, i) => hint(act, x, i) === n)
    if (i >= 0) { const f = act; act = null; put(f, o[i]); draw() }
    return true
  }
  if (digit) { const n = +digit[2]; if (n === 0) start(); else if (n <= 5) jump(n); else if (n === 6 && !R().hidden) jump('last'); return n <= 6 }
  if (f) { if (act === f) cycle(f, e.shiftKey ? -1 : 1); else { number.end(); act = f; typed = ''; draw(); $('.row.act').scrollIntoView({ block: 'nearest' }) } return true }
  switch (code) {
    case 'Space': toggle(); return true
    case 'KeyS': case 'KeyD': slow = slow === PACE[code] ? 0 : PACE[code]; v.playbackRate = slow || 1; send([{ do: 'place', place: { id: cur, filter, slow } }]); draw(); return true
    case 'ArrowLeft': case 'ArrowRight': { const d = code === 'ArrowLeft' ? -1 : 1; e.shiftKey ? (v.currentTime = Math.max(0, v.currentTime + d)) : nudge(d); return true }
    case 'Enter': case 'NumpadEnter': if (act === 'total' && number.n) { number.end(); act = null; draw(); return true } if (!e.repeat) done(); return true
    case 'Backspace': case 'PageUp': step(-1); return true
    case 'PageDown': step(1); return true
    case 'Escape': act = null; draw(); return true
    case 'Equal': case 'NumpadAdd': bump(1); return true
    case 'Minus': case 'NumpadSubtract': bump(-1); return true
    case 'KeyO': $('#note').focus(); return true
    case 'BracketLeft': edgeTo('start'); return true
    case 'BracketRight': edgeTo('end'); return true
    case 'Delete': skip(); return true
    case 'KeyN': add(); return true
    case 'KeyG': newGame(); return true
  }
  return false
}
addEventListener('keydown', e => {
  if ($('#dlg').open || !D) return
  if (e.target.id === 'note') { if (e.key === 'Enter' && !e.isComposing || e.key === 'Escape') { e.target.blur(); e.preventDefault() } return }
  if (/^(INPUT|SELECT)$/.test(e.target.tagName) && e.target.type !== 'checkbox') return
  if (!cur && e.code !== 'KeyN' && e.code !== 'Space') return
  if (e.isComposing || keys(e.code, e)) e.preventDefault() // 中文輸入法開著也能用快速鍵：看的是按鍵的位置
}, true)
document.querySelectorAll('[data-k]').forEach(b => { b.onclick = () => { b.blur(); keys(b.dataset.k, {}) } })
addEventListener('click', e => { const b = e.target.closest('button'); if (b && !b.closest('dialog')) b.blur() }) // 按過滑鼠之後，空白鍵還是播放
load(); requestAnimationFrame(tick); setInterval(() => { if (!document.hidden && (!D || D.match.state !== 'done')) load() }, 2500)
if (line.length) flush()
