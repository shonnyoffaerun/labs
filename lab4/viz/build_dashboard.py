"""Офлайн-дашборд. Запуск: python build_dashboard.py. Только стандартная библиотека."""
import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
CODES = ['payment', 'delivery', 'return', 'product']


def read(name):
    path = ROOT / name
    if not path.exists():
        path = ROOT.parent / name
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def matrix(rows, field):
    out = [[0] * 4 for _ in CODES]
    for row in rows:
        out[CODES.index(row['category'])][CODES.index(row[field])] += 1
    return out


def f1(m):
    scores = []
    for i in range(4):
        denominator = sum(m[i]) + sum(row[i] for row in m)
        scores.append(2 * m[i][i] / denominator if denominator else 0)
    return sum(scores) / 4


def main():
    rows = read('predictions.csv')
    dataset = read('dataset.csv')
    if len(dataset) != 32 or len({r['clip_id'] for r in dataset}) != 32:
        raise ValueError('В dataset.csv должны быть 32 уникальные записи')
    by_id = {r['clip_id']: r for r in dataset}
    for r in rows:
        original = by_id[r['clip_id']]
        for field in ('category', 'split', 'transcript_manual'):
            if original[field] != r[field]:
                raise ValueError(r['clip_id'] + ': dataset и predictions расходятся в ' + field)
    for r in dataset:
        if not r['transcript_manual'].strip():
            raise ValueError(r['clip_id'] + ': пустой ручной текст')
        audio = ROOT / 'audio' / (r['clip_id'] + '.wav')
        if not audio.exists():
            audio = ROOT.parent / 'audio' / (r['clip_id'] + '.wav')
        if not audio.exists():
            raise ValueError('Нет аудио: ' + str(audio))
    if len(rows) != 16 or len({r['clip_id'] for r in rows}) != 16:
        raise ValueError('Ожидались 16 уникальных тестовых записей')
    if Counter(r['category'] for r in rows) != Counter(dict.fromkeys(CODES, 4)):
        raise ValueError('В каждом классе должно быть четыре тестовых записи')
    for r in rows:
        if r['split'] != 'test':
            raise ValueError('В predictions.csv есть не тестовая запись')
        for field in ('category', 'prediction_manual', 'prediction_asr'):
            if r[field] not in CODES:
                raise ValueError('Неизвестный класс: ' + r[field])
    matrices = [matrix(rows, 'prediction_manual'), matrix(rows, 'prediction_asr')]
    warnings = []
    for name, expected in zip(('confusion_manual.csv', 'confusion_asr.csv'), matrices):
        supplied = read(name)
        if len(supplied) != 4:
            raise ValueError(name + ': ожидались четыре строки')
        values = [[int(r[c]) for c in CODES] for r in supplied]
        if values != expected:
            raise ValueError(name + ': значения расходятся с predictions.csv')
        if [r.get('true_category', r.get('true_label')) for r in supplied] != CODES:
            warnings.append(name + ': строки обозначены числами; соответствие порядку payment, delivery, return, product подтверждено пересчётом по predictions.csv.')
    a, b = [f1(m) for m in matrices]
    changed = sum(r['prediction_manual'] != r['prediction_asr'] for r in rows)
    empty = sum(not r['transcript_asr'].strip() for r in rows)
    cases = sorted(rows, key=lambda r: (
        not (r['prediction_manual'] == r['category'] and r['prediction_asr'] != r['category']),
        r['prediction_manual'] == r['prediction_asr'],
        r['prediction_manual'] == r['category'], r['clip_id']))[:3]
    payload = dict(rows=rows, dataset=dataset, matrices=matrices, f1=[a, b], changed=changed,
                   empty=empty, cases=[r['clip_id'] for r in cases], warnings=warnings)
    # JSON встроен в HTML: файл можно передать отдельно и открыть без сервера.
    data = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    html = TEMPLATE.replace('__DATA__', data)
    (ROOT / 'index.html').write_text(html, encoding='utf-8')
    summary = (f'Полный датасет: 32 записи, ручные тексты и WAV проверены\nРеальные результаты, 16 test-клипов\n'
               f'Macro-F1 manual: {a:.6f}\nMacro-F1 ASR: {b:.6f}\n'
               f'ASR - manual: {b-a:+.6f}\nСмен категории: {changed}\nПустых ASR: {empty}\n'
               + '\n'.join(warnings))
    (ROOT / 'dashboard_check.txt').write_text(summary, encoding='utf-8')
    print(summary)
    print('Создан index.html. Откройте двойным щелчком.')


TEMPLATE = r'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Голосовая диспетчерская · Анна · ЛР4</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--card:#152238;--muted:#adbed3;--line:#30445e;--accent:#7dd3fc}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top right,#163950,transparent 65%),var(--bg);color:#edf5ff;font:16px/1.6 'Segoe UI',Arial,sans-serif}main{max-width:1120px;margin:auto;padding:36px 20px}h1{font-size:clamp(27px,5vw,44px);line-height:1.15}h2{font-size:23px}p{color:var(--muted)}section{margin:22px 0;background:var(--card);border:1px solid var(--line);border-radius:20px;padding:24px}.eyebrow{color:var(--accent);font-size:13px;letter-spacing:2px}.pill{display:inline-block;border:1px solid #467164;border-radius:30px;padding:4px 12px;color:#86efac;font-size:13px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.stat,.text{padding:16px;background:#0d192b;border:1px solid var(--line);border-radius:13px}.stat strong{display:block;font-size:30px;color:var(--accent)}.small{font-size:13px;color:var(--muted)}button,select{font:inherit;color:inherit;background:#203955;border:1px solid #526c8b;border-radius:9px;padding:9px 13px;margin:4px 4px 4px 0;max-width:100%;cursor:pointer}button.on{background:#7dd3fc;color:#081827}button:focus-visible,select:focus-visible{outline:3px solid #facc15}.bins{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:20px}.bin{padding:16px 6px;border:2px dashed var(--line);border-radius:12px;text-align:center;transition:transform .3s,background .3s}.bin.active{border-style:solid;background:#24435a;transform:translateY(-6px)}.bin.wrong{animation:shake .35s}.flow{display:flex;justify-content:space-between;gap:8px;color:var(--accent);padding:14px 0;position:relative;overflow:hidden}.flow:after{content:'📄';position:absolute;bottom:0;left:0;animation:travel 5s linear infinite}.flow span{padding-bottom:22px}mark{color:#ffe4e6;background:#803a50;padding:1px 3px;border-radius:4px}.bar{height:20px;background:#0b1220;border-radius:8px;overflow:hidden;margin:8px 0 16px}.bar i{display:block;height:100%;background:linear-gradient(90deg,#34d399,#7dd3fc);width:0;transition:width 1.2s}table{width:100%;border-spacing:4px;font-size:13px}th{font-weight:500;color:var(--muted)}td{text-align:center;border-radius:6px;padding:12px 5px}.diag{outline:1px solid #6ee7b7}.label{color:#7dd3fc;font-weight:600;margin-bottom:10px}.text{white-space:pre-wrap;overflow-wrap:anywhere}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}.cards button{font-size:12px;text-align:left;margin:0}details{margin-top:16px;color:var(--muted)}audio{width:100%;margin-top:12px}footer{color:var(--muted);font-size:13px;margin-top:25px}.status{color:#86efac}.warn{color:#fde68a}@keyframes travel{from{left:0}to{left:100%}}@keyframes shake{25%{transform:translateX(-5px)}75%{transform:translateX(5px)}}@media(max-width:760px){.grid,.stats{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}.bins,.cards{grid-template-columns:1fr 1fr}.flow{font-size:12px}section{padding:16px}table{font-size:11px}}@media(prefers-reduced-motion:reduce){*,*:after{animation:none!important;transition:none!important}html{scroll-behavior:auto}}
</style>
<main><div class="eyebrow">ЛАБОРАТОРНАЯ №4 / ВАРИАНТ 01</div><h1>Куда отправить<br>голосовую заявку?</h1>
<p>Интернет-магазин · Визуализация: Примакова Анна</p><span class="pill">Реальные результаты · полностью офлайн</span>
<section><h2>Один классификатор — два текста</h2><p>Модель обучили на ручных расшифровках 16 обучающих записей. Здесь сравниваются её ответы на других 16 записях: по дословному тексту человека и по результату Vosk. Модель речи Vosk в этой работе не дообучалась.</p><div class="flow"><span>🎙 Запись</span><span>→ 📝 Человек / Vosk</span><span>→ ⚖ TF-IDF + логрег</span><span>→ Категория</span></div></section>
<section><h2>Результаты эксперимента</h2><div id="stats" class="stats"></div><p class="small">Macro-F1 усредняет F1 всех четырёх классов; это не доля правильных ответов. Разница = автоматический − ручной.</p><div id="bars"></div><div id="counts" class="small"></div></section>
<section><h2>Диспетчерская</h2><p>Выберите заявку. Переключатель показывает, в какую корзину модель направила каждый из двух текстов.</p><select id="select" aria-label="Тестовая запись"></select><div><button id="manual" class="on" aria-pressed="true">📝 Ручной текст</button><button id="asr" aria-pressed="false">🦻 Текст Vosk</button></div><p id="truth"></p><div id="bins" class="bins"></div><br><div class="grid"><div><div class="label">Дословный текст человека</div><div id="tm" class="text"></div></div><div><div class="label">Распознавание Vosk</div><div id="ta" class="text"></div></div></div><p class="small">Розовым отмечены добавленные или заменённые слова в автоматическом тексте (сравнение по последовательности слов). Пропуски видны при сравнении двух текстов.</p><details><summary>Прослушать запись с компьютера</summary><p class="small">Аудио не было в присланной папке. Выберите соответствующий WAV: он откроется локально и никуда не отправится.</p><input type="file" id="wav" accept="audio/*,.wav" aria-label="Выбрать WAV"><div id="audioName" class="small"></div><audio id="audio" controls></audio></details></section>
<section><h2>Где модель путается</h2><p class="small">Строка — истинный класс, столбец — предсказание. Зелёная диагональ — правильные ответы. Обе матрицы пересчитаны из predictions.csv и сверены с присланными CSV.</p><div class="grid"><div><h3>📝 Ручной текст</h3><div id="mm"></div></div><div><h3>🦻 Vosk</h3><div id="ma"></div></div></div></section>
<section><h2>Три заявки для разбора</h2><p class="small">Сначала случаи «верно на ручном → ошибка на ASR», затем смены класса и другие ошибки. Подсветка показывает различия слов, но сама по себе не доказывает причину решения классификатора.</p><div id="cases"></div></section>
<section><h2>Все 32 записи</h2><p>📚 Обучение: 16 ручных текстов, на которых обучали классификатор. Для них нет тестовых предсказаний.</p><div id="trainCards" class="cards"></div><div id="trainText" class="text" style="margin-top:16px">Выберите обучающую карточку, чтобы прочитать текст и прослушать запись.</div><audio id="trainAudio" controls></audio><p>🎓 Проверка: 16 других записей. Только они входят в метрики и матрицы.</p><div id="cards" class="cards"></div><details><summary>Проверка исходных файлов</summary><div id="warnings"></div><p>Ручные тексты всех 16 тестовых записей сверены с dataset.csv. Аудио всех 32 карточек включено в комплект. Исходные результаты Даниила не изменялись. Пустые ASR сохраняются и учитываются.</p></details></section>
<footer>Открывайте index.html двойным щелчком. Интернет, VPN, Python и сервер для просмотра не нужны. Для обновления после получения новых результатов: python build_dashboard.py. Все вычисления и данные встроены в этот HTML.</footer></main>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('payload').textContent);
const C=['payment','delivery','return','product'],N=['💳 Оплата','🚚 Доставка','↩ Возврат','📦 Товар'];
const $=id=>document.getElementById(id),name=c=>N[C.indexOf(c)]||c;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>n.toFixed(3), pct=n=>(n*100).toFixed(1)+'%';
let selected=0,mode='manual',audioURL=null;
const norm=s=>s.toLowerCase().replace(/ё/g,'е').match(/[a-zа-я0-9]+/gi)||[];
function diff(asr,manual){
 const a=norm(manual),b=norm(asr),dp=Array.from({length:a.length+1},()=>new Uint16Array(b.length+1));
 for(let i=a.length-1;i>=0;i--)for(let j=b.length-1;j>=0;j--)dp[i][j]=a[i]===b[j]?1+dp[i+1][j+1]:Math.max(dp[i+1][j],dp[i][j+1]);
 const same=new Set();let i=0,j=0;while(i<a.length&&j<b.length){if(a[i]===b[j]){same.add(j);i++;j++;}else if(dp[i+1][j]>=dp[i][j+1])i++;else j++;}
 let k=0;return asr.replace(/[a-zа-яё0-9]+/gi,w=>same.has(k++)?esc(w):'<mark>'+esc(w)+'</mark>');
}
$('stats').innerHTML=[['Ручной · Macro-F1',fmt(D.f1[0])],['Vosk · Macro-F1',fmt(D.f1[1])],['ASR − ручной',(D.f1[1]-D.f1[0]>=0?'+':'')+fmt(D.f1[1]-D.f1[0])],['Смен категории',D.changed+' / 16']].map(x=>'<div class="stat"><span class="small">'+x[0]+'</span><strong>'+x[1]+'</strong></div>').join('');
$('bars').innerHTML=D.f1.map((v,i)=>'<span>'+['📝 Ручной','🦻 Vosk'][i]+' '+pct(v)+'</span><div class="bar"><i data-width="'+(v*100)+'"></i></div>').join('');
requestAnimationFrame(()=>requestAnimationFrame(()=>document.querySelectorAll('[data-width]').forEach(e=>e.style.width=e.dataset.width+'%')));
$('counts').textContent='Пустых автоматических расшифровок: '+D.empty+'. Тестовых записей: '+D.rows.length+'.';
$('select').innerHTML=D.rows.map((r,i)=>'<option value="'+i+'">'+esc(r.clip_id)+' · '+name(r.category)+'</option>').join('');
function render(){const r=D.rows[selected],pred=r['prediction_'+mode];$('select').value=selected;$('truth').textContent='Истинно: '+name(r.category)+' · Предсказано: '+name(pred)+(pred===r.category?' ✓ верно':' ✕ ошибка');$('tm').textContent=r.transcript_manual;$('ta').innerHTML=r.transcript_asr.trim()?diff(r.transcript_asr,r.transcript_manual):'⟨пустая расшифровка⟩';$('bins').innerHTML=C.map((c,i)=>'<div class="bin '+(c===pred?'active '+(c!==r.category?'wrong':''):'')+'">'+N[i]+'</div>').join('');['manual','asr'].forEach(m=>{$(m).classList.toggle('on',m===mode);$(m).setAttribute('aria-pressed',String(m===mode));});if($('audio').dataset.clip!==r.clip_id){$('audio').pause();$('audio').src='audio/'+encodeURIComponent(r.clip_id)+'.wav';$('audio').dataset.clip=r.clip_id;$('audio').load();$('wav').value='';}$('audioName').textContent='Включено в комплект: '+r.clip_id+'.wav';}
$('select').onchange=e=>{selected=+e.target.value;render();};['manual','asr'].forEach(m=>$(m).onclick=()=>{mode=m;render();});
$('wav').onchange=e=>{const f=e.target.files[0];if(!f)return;if(audioURL)URL.revokeObjectURL(audioURL);audioURL=URL.createObjectURL(f);$('audio').src=audioURL;$('audioName').textContent=f.name+(f.name!==D.rows[selected].clip_id+'.wav'?' — внимание: имя отличается от выбранной карточки':'');};
function matrix(id,m){$(id).innerHTML='<table><tr><th>Истина ↓</th>'+C.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+m.map((row,i)=>'<tr><th>'+N[i]+'</th>'+row.map((v,j)=>'<td class="'+(i===j?'diag':'')+'" style="background:rgba('+(i===j?'52,211,153':'251,113,133')+','+(v?0.15+v*.15:0.03)+')">'+v+'</td>').join('')+'</tr>').join('')+'</table>';}
matrix('mm',D.matrices[0]);matrix('ma',D.matrices[1]);
$('cases').innerHTML=D.cases.map(id=>{const r=D.rows.find(x=>x.clip_id===id);return '<details open><summary><b>'+esc(id)+'</b> · '+name(r.category)+'</summary><p>Ручной → '+name(r.prediction_manual)+'; Vosk → '+name(r.prediction_asr)+'</p><div class="grid"><div class="text">'+esc(r.transcript_manual)+'</div><div class="text">'+(r.transcript_asr?diff(r.transcript_asr,r.transcript_manual):'⟨пустая расшифровка⟩')+'</div></div></details>';}).join('');
$('cards').innerHTML=D.rows.map((r,i)=>'<button data-row="'+i+'">'+esc(r.clip_id)+'<br>'+name(r.category)+(r.prediction_manual!==r.prediction_asr?' · ⇄':'')+'</button>').join('');
$('cards').onclick=e=>{const b=e.target.closest('[data-row]');if(b){selected=+b.dataset.row;render();$('select').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth',block:'center'});}};
$('warnings').innerHTML=D.warnings.length?D.warnings.map(w=>'<p class="warn">'+esc(w)+'</p>').join(''):'<p class="status">Матрицы согласованы с predictions.csv.</p>';
const train=D.dataset.filter(r=>r.split==='train');
$('trainCards').innerHTML=train.map((r,i)=>'<button data-train="'+i+'">'+esc(r.clip_id)+'<br>'+name(r.category)+'</button>').join('');
$('trainCards').onclick=e=>{const b=e.target.closest('[data-train]');if(!b)return;const r=train[+b.dataset.train];$('trainText').textContent=r.clip_id+' · '+name(r.category)+' · '+r.speaker_id+'\n\n'+r.transcript_manual;$('trainAudio').src='audio/'+encodeURIComponent(r.clip_id)+'.wav';$('trainAudio').load();};
document.querySelector('#wav').closest('details').open=true;
document.querySelector('#wav').closest('details').querySelector('summary').textContent='Прослушать запись';
document.querySelector('#wav').closest('details').querySelector('p').textContent='Нажмите ▶ в плеере: соответствующий WAV включён в комплект. Выбор файла ниже — запасной способ. Записи воспроизводятся локально, без отправки в интернет.';
render();
</script></html>'''


if __name__ == '__main__':
    main()
