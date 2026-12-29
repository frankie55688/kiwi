// 用真的瀏覽器操作確認畫面（只用鍵盤），把每一步之後伺服器存了什麼印出來。node mark_page.js <網址> <比賽代號>
const { chromium } = require('playwright'), assert = require('node:assert/strict')
const [base, id] = process.argv.slice(2)
const keys = async (p, ...ks) => { for (const k of ks) { await p.keyboard.press(k); await p.waitForTimeout(40) } }
;(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1366, height: 680 } }), errors = []
  p.on('pageerror', e => errors.push(String(e))); p.on('console', m => m.type() === 'error' && !/Failed to load/.test(m.text()) && errors.push(m.text()))
  const sheet = async () => (await (await p.request.get(`${base}/api/m/${id}`)).json()).sheet
  const row = async i => (await sheet()).rallies[i], wait = async (what, f) => { for (let k = 0; k < 200; k++) { if (await f()) return; await p.waitForTimeout(50) } assert.fail(what) }
  const at = () => p.evaluate(() => document.querySelector('#v').currentTime), text = s => p.locator(s).innerText()
  await p.goto(`${base}/m/${id}/`); await p.waitForFunction(() => document.querySelector('#v').readyState >= 2 && document.querySelector('#which').textContent)
  assert.match(await text('#which'), /第 1 局.*第 1 回合/)

  assert.match(await text('#pts'), /A 隊\s+1\s+B 隊\s+0/); await p.locator('button.pair').click() // 兩隊的名字：寫好之後整個畫面都用名字，存的還是 A、B
  await p.locator('#teamA').fill('Alex Rivera / Sam Okafor'); await p.locator('#teamB').fill('Kit Moreau / Lee Tanaka'); await keys(p, 'Escape'); await wait('隊名', async () => /Moreau/.test(await text('#pts')))
  assert.match(await text('#pts'), /Rivera \/ Okafor\s+1\s+Moreau \/ Tanaka\s+0/); assert.match(await text('.row[data-f=serve]'), /Rivera \/ Okafor\s+Moreau \/ Tanaka\s+無法判斷\s+發球：Alex Rivera \/ Sam Okafor/)
  assert.doesNotMatch(await text('#right'), /(^|[^A-Za-z])[AB]([^A-Za-z]|$)/m); assert.equal((await row(0)).final.serve, 'A')

  await keys(p, 'KeyE', 'Digit2'); await wait('第三拍', async () => (await row(0)).mine.third === '抽球')
  await keys(p, 'Equal'); await wait('加一拍', async () => (await row(0)).mine.total === 10)
  await keys(p, 'Control+KeyZ'); await wait('復原一次', async () => !('total' in (await row(0)).mine))
  await keys(p, 'Control+KeyZ'); await wait('復原兩次', async () => !('third' in (await row(0)).mine))
  await keys(p, 'KeyU', 'Digit1', 'Digit2', 'Enter'); await wait('直接打總拍數', async () => (await row(0)).mine.total === 12)
  await keys(p, 'KeyR', 'KeyR'); await wait('同一個鍵換下一個答案', async () => (await row(0)).mine.fourth === '高擋')  // 低 → 高擋
  await keys(p, 'KeyY', 'Digit9'); await wait('到網前', async () => (await row(0)).mine.net === 9)
  await keys(p, 'KeyW', 'Digit0'); await wait('無法判斷', async () => (await row(0)).mine.second === '無法判斷')
  await keys(p, 'Enter'); await wait('確認之後到下一分', async () => (await row(0)).state === 'done' && /第 2 回合/.test(await text('#which')))

  const s = await row(1)
  await keys(p, 'Digit3'); await p.waitForTimeout(150); assert.ok(Math.abs(await at() - (s.shots[2].t - .7)) < .5, '跳到第 3 拍')
  await keys(p, 'Digit3'); await p.waitForTimeout(150); assert.ok(await p.evaluate(() => document.querySelector('#v').paused) && Math.abs(await at() - s.shots[2].t) <= .06, '再按一次，停在碰到球的那一格')
  await keys(p, 'Digit3'); await p.waitForTimeout(100); assert.ok(!await p.evaluate(() => document.querySelector('#v').paused), '第三次又從前面播')
  for (const [k, want] of [['KeyS', .5], ['KeyS', 1], ['KeyD', .75], ['KeyS', .5], ['KeyD', .75]]) { await keys(p, k); assert.equal(await p.evaluate(() => document.querySelector('#v').playbackRate), want); assert.equal(await p.locator('.keys .on').count(), +(want < 1)) } // 兩種慢速；同一個鍵再按一次是正常速度
  await keys(p, 'Space'); const t = await at(); await keys(p, 'ArrowRight', 'ArrowRight', 'ArrowRight'); await p.waitForTimeout(150)
  assert.ok(Math.abs(await at() - t - 3 / 10) < .11, `逐格：${await at() - t}`)
  await keys(p, 'KeyO'); await p.keyboard.type('重播遮住'); await keys(p, 'Enter'); await wait('備註', async () => (await row(1)).mine.note === '重播遮住')
  await keys(p, 'Digit5'); await p.waitForTimeout(100); await keys(p, 'BracketRight'); await wait('結束時間', async () => 'end' in (await row(1)).mine)

  await p.route('**/edit', r => r.abort())  // 黑色視窗被關掉了：改的東西先留著，連上再補存
  await keys(p, 'KeyE', 'Digit3'); await p.waitForSelector('#lost:not([hidden])'); await p.reload(); await p.unroute('**/edit')
  await wait('斷線時改的補存進去', async () => (await row(1)).mine.third === '其他')
  await p.waitForFunction(() => document.querySelector('#v').readyState >= 1 && /第 2 回合/.test(document.querySelector('#which').textContent), null, { timeout: 5000 }) // 還有東西沒存就重新打開：畫面和影片照樣出來
  await p.reload(); await p.waitForFunction(() => document.querySelector('#which').textContent)
  assert.match(await text('#which'), /第 2 回合/, '關掉再開，從上次的地方繼續'); assert.ok(await p.locator('[data-k=KeyD].on').isVisible())

  await keys(p, 'Enter'); await wait('第 3 分', async () => /第 3 回合/.test(await text('#which')))
  await p.locator('#blind').click(); await wait('隱藏', async () => (await sheet()).blind)
  await p.waitForSelector('#hid:not([hidden])'); assert.equal(await p.locator('#rows .on').count(), 0); assert.doesNotMatch(await text('#right'), /信心 (高|中|低)/)
  await keys(p, 'Enter'); await p.waitForTimeout(200); assert.match(await text('#toast'), /還有 8 格沒填/); assert.ok(!(await row(2)).locked)
  await keys(p, 'KeyQ', 'Digit1', 'KeyW', 'Digit2', 'KeyE', 'Digit1', 'KeyR', 'Digit2', 'KeyT', 'Digit1', 'KeyY', 'Digit7', 'KeyU', 'Digit9', 'KeyI', 'Digit2'); await p.waitForTimeout(1100)
  await keys(p, 'Enter'); await wait('標完就鎖住', async () => !!(await row(2)).locked)
  assert.deepEqual((await row(2)).blind, { serve: 'A', second: '後', third: '吊球', fourth: '低', fifth: '吊球', net: 7, total: 9, winner: 'B' })
  await p.waitForSelector('#rows .soft'); await keys(p, 'KeyE', 'Digit2'); await wait('鎖住之後改的另外記', async () => (await row(2)).mine.third === '抽球' && (await row(2)).blind.third === '吊球')
  await keys(p, 'Enter'); await wait('第 4 分', async () => /第 4 回合/.test(await text('#which')))
  assert.ok(await p.locator('#toast').isHidden(), '上一分的提示不留到下一分')
  await keys(p, 'Delete'); await wait('不是一分', async () => (await row(3)).state === 'skip'); await keys(p, 'Delete'); await wait('改回來', async () => (await row(3)).state === '')
  await keys(p, 'KeyG'); await wait('新的一局', async () => (await row(3)).n.join() === '2,1')
  await p.locator('#blind').click(); await wait('不隱藏', async () => !(await sheet()).blind)
  await keys(p, 'KeyT', 'Digit1', 'KeyU', 'Digit2', 'Enter'); await p.waitForSelector('#clash:not([hidden])')
  await keys(p, 'Enter'); await p.waitForTimeout(200); assert.match(await text('#toast'), /總共 2 拍，第五拍球種應該填「無」.*再按一次 Enter/); assert.equal((await row(3)).state, '', '對不起來的先停一下')
  await keys(p, 'Enter'); await wait('再按一次就照這樣存', async () => (await row(3)).state === 'done')
  await p.locator('#filter').selectOption('check'); await wait('只看要確認的', async () => (await sheet()).place.filter === 'check')
  await p.locator('#filter').selectOption('all'); await p.locator('#games .cell').nth(4).click(); const third = p.locator('.row[data-f=third]')
  await wait('確認之後軟體又改了，要說出來', async () => /你確認過/.test(await third.innerText()) && /變成 吊球/.test(await third.innerText())); assert.match(await third.locator('.on').innerText(), /抽球/, '最後採用的還是確認過的')
  const drawn = await p.request.post(`${base}/api/draw`, { headers: { 'X-App': 'pickle.replay' }, data: { ids: [id], n: 1 } }); assert.ok(drawn.ok(), await drawn.text())
  await p.evaluate(k => localStorage.setItem(k, JSON.stringify([{ ops: [{ do: 'place', place: { id: 'r004', filter: 'all' } }], back: false }])), 'unsent ' + id) // 關掉的時候還沒回覆的「看到哪裡了」
  await p.reload(); await p.waitForSelector('#hid:not([hidden])'); assert.match(await text('#which'), /第 2 局.*第 3 回合/, '抽完樣一打開就是抽到的那一分，答案藏起來'); assert.equal(await p.locator('#rows .on').count(), 0)
  await p.locator('#filter').selectOption('all'); await p.locator('#games .cell').nth(0).click(); await p.locator('#blind').click(); await wait('先不隱藏', async () => !(await sheet()).blind)
  await p.locator('#filter').selectOption('sample'); await wait('選抽樣的就自動隱藏', async () => (await sheet()).blind && /第 2 局.*第 3 回合/.test(await text('#which'))); assert.equal(await p.locator('#rows .on').count(), 0)
  await keys(p, '?'); assert.ok(await p.locator('#dlg').evaluate(d => d.open)); await keys(p, 'Escape')
  assert.deepEqual(errors, [])
  console.log('通過'); await b.close()
})().catch(e => { console.error(e); process.exit(1) })
